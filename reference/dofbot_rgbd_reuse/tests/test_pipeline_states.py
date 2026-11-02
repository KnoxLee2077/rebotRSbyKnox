"""Pipeline state-machine tests (taskbook section 11, items 10 and 13,
plus fatal-setup guards)."""

from __future__ import annotations

import numpy as np
import pytest
from conftest import FakeBackend, make_config, make_frame, red_square_image, standard_frames

from dofbot_rgbd.io.jsonl_writer import JsonlWriter, read_jsonl
from dofbot_rgbd.models import CameraIntrinsics, ObservationStatus
from dofbot_rgbd.pipeline import CameraFailure, Pipeline


def make_pipeline(frames, cfg=None, jsonl_path=None):
    cfg = cfg or make_config(camera={"max_consecutive_failures": 3})
    jsonl = JsonlWriter(str(jsonl_path)) if jsonl_path else None
    pipeline = Pipeline(FakeBackend(frames), cfg, jsonl=jsonl)
    return pipeline


# --- 13. sync error: no XYZ output when timestamps drift


def test_sync_error_produces_no_xyz():
    cfg = make_config(camera={"max_sync_delta_ms": 80.0})
    frames = [
        make_frame(0, sync_delta_ms=10.0),  # ok
        make_frame(1, sync_delta_ms=250.0),  # too far apart
    ]
    pipeline = make_pipeline(frames, cfg)
    obs0 = pipeline.step()
    assert obs0.status == ObservationStatus.OK
    assert obs0.point_camera_m is not None
    obs1 = pipeline.step()
    assert obs1.status == ObservationStatus.SYNC_ERROR
    assert obs1.point_camera_m is None
    assert obs1.depth_m is None
    assert obs1.sync_delta_ms == pytest.approx(250.0)
    pipeline.close()


def test_sync_error_still_reports_detection():
    frames = [make_frame(0, sync_delta_ms=250.0)]
    pipeline = make_pipeline(frames)
    obs = pipeline.step()
    assert obs.status == ObservationStatus.SYNC_ERROR
    assert obs.detection.found  # detection still shown for the operator
    pipeline.close()


# --- 10. target lost -> no stale results, smoother reset


def test_target_loss_no_stale_depth():
    cfg = make_config(depth={"smoothing_window": 5})
    frames = [
        *standard_frames(3, target_m=0.5),  # three ok frames @ 0.5 m
        make_frame(3, color=red_square_image(color=(0, 220, 0))),  # no red -> lost
        *standard_frames(2, target_m=0.9),  # re-acquired at 0.9 m
    ]
    pipeline = make_pipeline(frames, cfg)
    pipeline.step()
    pipeline.step()
    obs = pipeline.step()
    assert obs.status == ObservationStatus.OK
    assert obs.depth_m == pytest.approx(0.5, abs=1e-3)
    lost = pipeline.step()
    assert lost.status == ObservationStatus.TARGET_NOT_FOUND
    assert lost.point_camera_m is None and lost.depth_m is None
    obs = pipeline.step()
    assert obs.status == ObservationStatus.OK
    # history was reset on loss: new depth is 0.9, not a blend with old 0.5
    assert obs.depth_m == pytest.approx(0.9, abs=1e-3)
    pipeline.close()


def test_depth_invalid_gives_no_fake_coordinates():
    frames = [make_frame(0, color=red_square_image(), depth=np.zeros((240, 320), np.float32))]
    pipeline = make_pipeline(frames)
    obs = pipeline.step()
    assert obs.status == ObservationStatus.DEPTH_INVALID
    assert obs.point_camera_m is None
    assert obs.depth_m is None
    pipeline.close()


# --- fatal setup guards: broken geometry must stop, not produce garbage


def test_unaligned_frame_is_fatal():
    frames = [make_frame(0, aligned=False)]
    pipeline = make_pipeline(frames)
    with pytest.raises(CameraFailure, match="aligned"):
        pipeline.step()
    pipeline.close()


def test_zero_intrinsics_is_fatal():
    frames = [
        make_frame(
            0,
            intrinsics=CameraIntrinsics(320, 240, 0.0, 0.0, 0.0, 0.0, stream="color_aligned"),
        )
    ]
    pipeline = make_pipeline(frames)
    with pytest.raises(CameraFailure, match="invalid"):
        pipeline.step()
    pipeline.close()


def test_intrinsics_size_mismatch_is_fatal():
    frames = [
        make_frame(
            0,
            intrinsics=CameraIntrinsics(640, 480, 600, 600, 320, 240, stream="color_aligned"),
        )
    ]
    pipeline = make_pipeline(frames)
    with pytest.raises(CameraFailure, match="does not match"):
        pipeline.step()
    pipeline.close()


# --- camera timeout: bounded retries then fatal


def test_timeout_then_camera_failure():
    cfg = make_config(camera={"max_consecutive_failures": 3})
    pipeline = make_pipeline([], cfg)  # FakeBackend always returns None
    for _ in range(3):
        obs = pipeline.step()
        assert obs.status == ObservationStatus.CAMERA_TIMEOUT
        assert obs.point_camera_m is None
    with pytest.raises(CameraFailure, match="consecutive"):
        pipeline.step()
    pipeline.close()


def test_timeout_recovers():
    cfg = make_config(camera={"max_consecutive_failures": 3})
    frames = [None, None, *standard_frames(1)]
    pipeline = make_pipeline(frames, cfg)
    assert pipeline.step().status == ObservationStatus.CAMERA_TIMEOUT
    assert pipeline.step().status == ObservationStatus.CAMERA_TIMEOUT
    assert pipeline.step().status == ObservationStatus.OK  # recovered
    pipeline.close()


# --- jsonl output


def test_jsonl_output(tmp_path):
    out = tmp_path / "obs.jsonl"
    frames = [
        make_frame(0),  # ok
        make_frame(1, sync_delta_ms=300.0),  # sync error
        make_frame(2, color=red_square_image(color=(0, 220, 0))),  # lost
    ]
    pipeline = make_pipeline(frames, jsonl_path=out)
    for _ in range(3):
        pipeline.step()
    pipeline.close()
    records = list(read_jsonl(str(out)))
    assert records[0]["type"] == "meta"
    assert records[0]["units"] == "meters"
    assert records[0]["frame"] == "camera_optical"
    assert "config_hash" in records[0]
    obs = records[1:]
    assert [r["status"] for r in obs] == ["ok", "sync_error", "target_not_found"]
    assert obs[0]["point_camera_m"] is not None
    assert obs[1]["point_camera_m"] is None
    assert obs[2]["point_camera_m"] is None
    assert all("detection" in r for r in obs)
    assert obs[0]["depth_m"] == pytest.approx(0.5, abs=1e-3)


# --- run() loop with stats


def test_run_stats_and_stop_condition():
    # 100 frames: enough work to exceed the ~15 ms clock tick granularity
    frames = standard_frames(100)
    pipeline = make_pipeline(frames)
    stats = pipeline.run(max_frames=100)
    assert stats.frames == 100
    assert stats.status_counts["ok"] == 100
    assert stats.duration_s > 0
    pipeline.close()


def test_left_right_sign_convention_in_pipeline():
    """Left red block -> X < 0; right red block -> X > 0 (section 8.5)."""
    cfg = make_config()
    frames = [
        make_frame(0, color=red_square_image(center=(60, 150), size=50)),
        make_frame(1, color=red_square_image(center=(260, 150), size=50)),
    ]
    pipeline = make_pipeline(frames, cfg)
    left = pipeline.step()
    assert left.status == ObservationStatus.OK
    assert left.detection.horizontal_region == "left"
    assert left.point_camera_m[0] < 0
    right = pipeline.step()
    assert right.status == ObservationStatus.OK
    assert right.detection.horizontal_region == "right"
    assert right.point_camera_m[0] > 0
    pipeline.close()
