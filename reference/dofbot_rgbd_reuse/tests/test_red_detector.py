"""Red detector tests (taskbook section 11, items 1-5)."""

from __future__ import annotations

import numpy as np
import pytest
from conftest import BG_BGR, RED_BGR, RED_WRAP_BGR, make_config, red_square_image

from dofbot_rgbd.vision.red_detector import RedDetector, horizontal_region


@pytest.fixture
def detector():
    cfg = make_config(
        detection={
            "gaussian_blur_ksize": 3,
            "morph_open_ksize": 3,
            "morph_close_ksize": 3,
            "min_area_px": 400,
        }
    )
    return RedDetector(cfg.detection)


# --- 1. synthetic red block is detected with the correct center


def test_detect_center(detector):
    img = red_square_image(center=(200, 150), size=60)
    det = detector.detect(img)
    assert det.found
    u, v = det.center_uv
    assert abs(u - 200) <= 3 and abs(v - 150) <= 3
    assert det.bbox_xywh is not None
    assert det.candidate_count == 1
    assert 0.0 < det.quality <= 1.0


# --- 2. both ends of the red hue circle are recognized


def test_hue_both_ends(detector):
    low_hue = red_square_image(color=RED_BGR)  # H ~ 0
    high_hue = red_square_image(color=RED_WRAP_BGR)  # H ~ 178
    assert detector.detect(low_hue).found
    assert detector.detect(high_hue).found


def test_non_red_not_detected(detector):
    img = red_square_image(color=(220, 0, 0))  # pure blue in BGR
    assert not detector.detect(img).found
    img2 = red_square_image(color=(0, 220, 0))  # pure green
    assert not detector.detect(img2).found


# --- 3. small noise is filtered by area + morphology


def test_small_noise_filtered(detector):
    img = red_square_image(center=(200, 150), size=60)
    rng = np.random.default_rng(7)
    for _ in range(40):  # 2x2 red noise dots
        u = rng.integers(0, img.shape[1])
        v = rng.integers(0, img.shape[0])
        img[v : v + 2, u : u + 2] = RED_BGR
    det = detector.detect(img)
    assert det.found
    assert det.candidate_count == 1  # noise did not become a candidate
    u, v = det.center_uv
    assert abs(u - 200) <= 4 and abs(v - 150) <= 4  # center unaffected


def test_only_noise_not_detected(detector):
    img = np.zeros((240, 320, 3), np.uint8)
    img[:] = BG_BGR
    for u, v in [(30, 30), (150, 60), (280, 200)]:
        img[v : v + 2, u : u + 2] = RED_BGR
    assert not detector.detect(img).found


# --- 4. multiple red blobs: the largest valid one wins


def test_largest_candidate_wins(detector):
    img = red_square_image(center=(80, 150), size=40)  # small
    big = red_square_image(center=(240, 150), size=70)  # large
    img = np.where(big == RED_BGR, big, img)
    det = detector.detect(img)
    assert det.found
    u, v = det.center_uv
    assert abs(u - 240) <= 3 and abs(v - 150) <= 3
    assert det.candidate_count == 2  # both valid, largest selected


# --- 5. left/center/right classification does not depend on resolution


@pytest.mark.parametrize("res", [(320, 240), (1280, 960)])
def test_region_resolution_independent(res):
    w, h = res
    cfg = make_config(detection={"min_area_px": 300})
    det_obj = RedDetector(cfg.detection)
    band = cfg.detection.center_band
    for frac, expected in [(0.25, "left"), (0.5, "center"), (0.75, "right")]:
        img = red_square_image(w=w, h=h, center=(int(frac * w), h // 2), size=80)
        d = det_obj.detect(img)
        assert d.found, f"no detection at res {res} frac {frac}"
        assert d.horizontal_region == expected, f"res {res} frac {frac}"
        assert horizontal_region(int(frac * w), w, band) == expected


def test_center_band_boundaries():
    band = (0.35, 0.65)
    w = 1000
    assert horizontal_region(349, w, band) == "left"
    assert horizontal_region(350, w, band) == "center"
    assert horizontal_region(650, w, band) == "center"
    assert horizontal_region(651, w, band) == "right"


# --- defensive inputs


def test_detect_rejects_wrong_shape(detector):
    with pytest.raises(ValueError):
        detector.detect(np.zeros((100, 100), np.uint8))
    with pytest.raises(ValueError):
        detector.detect(None)
