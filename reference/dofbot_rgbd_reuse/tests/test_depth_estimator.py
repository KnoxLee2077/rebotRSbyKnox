"""Depth estimator tests (taskbook section 11, items 6-7)."""

from __future__ import annotations

import numpy as np
import pytest
from conftest import make_config

from dofbot_rgbd.depth.estimator import DepthEstimator


def make_estimator(**depth_overrides) -> DepthEstimator:
    cfg = make_config(
        depth={
            "mask_erode_iterations": 0,
            "min_samples": 30,
            "mad_scale": 2.5,
            "smoothing_window": 1,  # pure per-frame median for these tests
            "max_stale_frames": 15,
            **depth_overrides,
        }
    )
    return DepthEstimator(cfg.depth)


def region_mask(w=200, h=200, bbox=(50, 50, 100, 100)):
    mask = np.zeros((h, w), np.uint8)
    x, y, bw, bh = bbox
    mask[y : y + bh, x : x + bw] = 255
    return mask


# --- 6. sampling ignores 0 / NaN / Inf / outliers and returns the true median


def test_median_robust_to_invalid_values():
    est = make_estimator()
    w = h = 200
    mask = region_mask(w, h)  # 100x100 region
    depth = np.full((h, w), 0.5, np.float32)
    y0, x0 = 50, 50
    depth[y0 : y0 + 40, x0 : x0 + 40] = 0.0  # zeros inside the region
    depth[y0 + 10 : y0 + 20, x0 + 10 : x0 + 20] = np.nan
    depth[y0 + 20 : y0 + 30, x0 + 20 : x0 + 30] = np.inf
    depth[y0 + 30 : y0 + 40, x0 + 30 : x0 + 40] = 9.0  # out of range (max_m=2.5)
    depth[y0 + 40 : y0 + 45, x0 + 40 : x0 + 60] = 2.0  # in range but outlier
    result = est.estimate(depth, mask, frame_number=0)
    assert result.valid
    assert result.depth_m == pytest.approx(0.5, abs=1e-4)
    # 10000 px - 1300 zeros (some overwritten by NaN/Inf/9.0 blocks)
    # - 100 NaN - 100 Inf - 100 out-of-range - 100 MAD outliers = 8300 inliers
    assert result.sample_count == 8300
    assert result.depth_m == pytest.approx(0.5, abs=1e-4)


def test_explicit_nan_inf_zero_ignored():
    est = make_estimator()
    w = h = 60
    mask = np.ones((h, w), np.uint8) * 255
    depth = np.full((h, w), 0.4, np.float32)
    depth[10:40, 10:40] = 0.0
    depth[0:5, 0:5] = np.nan
    depth[5:10, 5:10] = np.inf
    depth[40:50, 40:50] = -0.2  # negative -> invalid
    result = est.estimate(depth, mask, frame_number=0)
    assert result.valid
    assert result.depth_m == pytest.approx(0.4, abs=1e-4)


# --- 7. insufficient valid samples -> invalid result, no fake coordinates


def test_insufficient_samples_invalid():
    est = make_estimator(min_samples=30)
    w = h = 100
    mask = region_mask(w, h, bbox=(20, 20, 5, 5))  # 25 px < 30 required
    depth = np.zeros((h, w), np.float32)  # everything invalid anyway
    result = est.estimate(depth, mask, frame_number=0, bbox_xywh=(20, 20, 5, 5))
    assert not result.valid
    assert result.depth_m is None
    assert "samples" in result.reason.lower()


def test_fallback_window_recovers():
    # Strong erosion shrinks the 80x80 mask to ~4x4, so the eroded-mask
    # sample (16 px of the 10x10 valid center) is below min_samples;
    # the bbox-center fallback window then recovers the full 100 valid px.
    est = make_estimator(
        min_samples=30,
        mask_erode_iterations=38,
        fallback_window_fraction=0.3,
        max_fallback_attempts=2,
    )
    w = h = 200
    mask = region_mask(w, h, bbox=(60, 60, 80, 80))
    depth = np.zeros((h, w), np.float32)
    depth[95:105, 95:105] = 0.7  # 10x10 = 100 valid pixels in the bbox center
    result = est.estimate(depth, mask, frame_number=0, bbox_xywh=(60, 60, 80, 80))
    assert result.valid
    assert result.depth_m == pytest.approx(0.7, abs=1e-3)
    assert result.fallback_used
    assert result.sample_count >= 30


def test_shape_mismatch_invalid():
    est = make_estimator()
    mask = region_mask(100, 100)
    depth = np.zeros((50, 50), np.float32)
    result = est.estimate(depth, mask, frame_number=0)
    assert not result.valid
    assert "shape" in result.reason


# --- temporal smoothing behavior


def test_smoothing_median_window():
    est = make_estimator(smoothing_window=3)
    w = h = 100
    mask = region_mask(w, h)
    for i, z in enumerate([0.4, 0.6, 0.5]):
        depth = np.full((h, w), z, np.float32)
        result = est.estimate(depth, mask, frame_number=i)
    assert result.depth_m == pytest.approx(0.5, abs=1e-4)
    assert result.raw_median_m == pytest.approx(0.5, abs=1e-4)


def test_stale_history_cleared():
    est = make_estimator(smoothing_window=5, max_stale_frames=15)
    w = h = 100
    mask = region_mask(w, h)
    depth = np.full((h, w), 0.5, np.float32)
    est.estimate(depth, mask, frame_number=0)
    est.estimate(depth, mask, frame_number=1)
    # long gap (frame 100): history must be cleared
    depth2 = np.full((h, w), 0.9, np.float32)
    result = est.estimate(depth2, mask, frame_number=100)
    assert result.depth_m == pytest.approx(0.9, abs=1e-4)  # not blended with 0.5


def test_reset_clears_history():
    est = make_estimator(smoothing_window=5)
    w = h = 100
    mask = region_mask(w, h)
    depth = np.full((h, w), 0.5, np.float32)
    est.estimate(depth, mask, frame_number=0)
    est.reset()  # target lost
    depth2 = np.full((h, w), 0.8, np.float32)
    result = est.estimate(depth2, mask, frame_number=1)
    assert result.depth_m == pytest.approx(0.8, abs=1e-4)


# --- units: estimator works in meters end to end (0.5 m plane stays 0.5)


def test_meters_convention_preserved():
    est = make_estimator()
    w = h = 100
    mask = region_mask(w, h)
    depth = np.full((h, w), 500.0, np.float32)  # someone fed raw mm by mistake
    result = est.estimate(depth, mask, frame_number=0)
    assert not result.valid  # out of configured meter range -> rejected, not silently used
