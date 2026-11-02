"""Recording/replay round-trip and no-vendor-SDK import tests
(taskbook section 11, items 11-12)."""

from __future__ import annotations

import importlib
import sys

import numpy as np
import pytest
from conftest import (
    DEFAULT_CONFIG_PATH,
    FIXTURE_RECORDING,
    INTRINSICS,
    make_config,
    make_frame,
    red_square_image,
)

from dofbot_rgbd.camera.replay import ReplayCameraBackend
from dofbot_rgbd.config import Config
from dofbot_rgbd.io.recorder import RecordingWriter


def test_import_without_vendor_sdk():
    """Project imports cleanly and never pulls in pyorbbecsdk (offline env)."""
    for mod in (
        "dofbot_rgbd",
        "dofbot_rgbd.models",
        "dofbot_rgbd.config",
        "dofbot_rgbd.pipeline",
        "dofbot_rgbd.cli",
        "dofbot_rgbd.camera.base",
        "dofbot_rgbd.camera.replay",
        "dofbot_rgbd.camera.orbbec",  # must not import the SDK at module level
        "dofbot_rgbd.vision.red_detector",
        "dofbot_rgbd.vision.annotate",
        "dofbot_rgbd.depth.estimator",
        "dofbot_rgbd.geometry.deproject",
        "dofbot_rgbd.io.recorder",
        "dofbot_rgbd.io.jsonl_writer",
    ):
        importlib.import_module(mod)
    assert "pyorbbecsdk" not in sys.modules
    from dofbot_rgbd.camera.orbbec import sdk_available

    assert sdk_available() is None  # no SDK on this offline Windows box


# --- 11. recording round-trip preserves color, depth and metadata


def _write_recording(tmp_path, cfg):
    writer = RecordingWriter(
        str(tmp_path),
        meta_extra={
            "depth_scale": 1.0,
            "depth_scale_unit": "mm",
            "color_shape": [240, 320, 3],
            "depth_shape": [240, 320],
            "intrinsics": INTRINSICS.as_dict(),
            "is_depth_aligned_to_color": True,
            "alignment_verified": False,
            "alignment_method": "software",
            "source": {"backend": "unit_test"},
            "config": cfg.snapshot_dict(),
        },
    )
    frames = []
    for i in range(3):
        depth = np.full((240, 320), 0.4 + 0.1 * i, np.float32)
        depth[100:160, 80:140] = 0.55  # target plane
        # sprinkle tricky raw values: 0 stays 0, 65.535 m clips to 65535 raw
        depth[0, 0] = 0.0
        depth[0, 1] = 65.535
        frame = make_frame(
            frame_number=i,
            color=red_square_image(center=(110, 130), size=60),
            depth=depth,
            sync_delta_ms=5.0 * i,
            color_ts_ms=1000.0 + 33.0 * i,
        )
        writer.write_frame(frame)
        frames.append(frame)
    writer.close()
    return frames


def test_recording_roundtrip(tmp_path):
    cfg = make_config()
    frames = _write_recording(tmp_path, cfg)

    backend = ReplayCameraBackend(str(tmp_path))
    with backend:
        info = backend.probe_info()
        assert info["frame_count"] == 3
        assert info["depth_scale"] == 1.0
        assert info["depth_scale_unit"] == "mm"
        assert info["is_depth_aligned_to_color"] is True
        assert info["alignment_verified"] is False
        assert info["intrinsics"]["fx"] == pytest.approx(300.0)

        for _i, original in enumerate(frames):
            replayed = backend.get_frame()
            assert replayed is not None
            # color: lossless PNG -> bit-exact
            assert np.array_equal(replayed.color_bgr, original.color_bgr)
            # depth: 16-bit PNG stores raw exactly; meter round-trip is within
            # half a raw unit (0.5 mm here) + float32 error
            assert np.allclose(replayed.depth, original.depth, atol=0.0011)
            # the 0 raw value survives as 0 meters
            assert replayed.depth[0, 0] == 0.0
            assert replayed.depth[0, 1] == pytest.approx(65.535, abs=0.0011)
            assert replayed.frame_number == original.frame_number
            assert replayed.sync_delta_ms == pytest.approx(original.sync_delta_ms)
            assert replayed.is_depth_aligned_to_color
            assert not replayed.alignment_verified
            assert replayed.intrinsics.fx == pytest.approx(300.0)
        assert backend.get_frame() is None  # end of recording


def test_replay_loop(tmp_path):
    cfg = make_config()
    _write_recording(tmp_path, cfg)
    backend = ReplayCameraBackend(str(tmp_path), loop=True)
    with backend:
        for _ in range(7):  # wraps around past the 3 recorded frames
            assert backend.get_frame() is not None


def test_replay_rejects_non_recording_dir(tmp_path):
    backend = ReplayCameraBackend(str(tmp_path))
    with pytest.raises(Exception, match="not a dofbot_rgbd recording"):
        backend.open()


def test_committed_fixture_replayable():
    """The tiny committed fixture must load and replay end to end."""
    backend = ReplayCameraBackend(str(FIXTURE_RECORDING))
    with backend:
        info = backend.probe_info()
        assert info["frame_count"] == 5
        assert info["is_depth_aligned_to_color"] is True
        n = 0
        while backend.get_frame() is not None:
            n += 1
        assert n == 5


def test_shipped_default_config_is_valid():
    cfg = Config.from_yaml(str(DEFAULT_CONFIG_PATH))
    assert cfg.camera.max_sync_delta_ms == 80.0
    assert len(cfg.detection.hsv_red_ranges) == 2
