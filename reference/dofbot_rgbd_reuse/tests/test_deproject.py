"""Deprojection tests (taskbook section 11, items 8-9; section 8.5 sign check)."""

from __future__ import annotations

import pytest
from conftest import make_frame, make_intrinsics

from dofbot_rgbd.geometry.deproject import deproject, validate_frame, validate_intrinsics
from dofbot_rgbd.models import CameraIntrinsics


def test_known_values():
    intr = make_intrinsics(640, 480, fx=600.0, fy=600.0)
    x, y, z = deproject((320, 240), 0.5, intr, 480, 640)
    assert (x, y, z) == pytest.approx((0.0, 0.0, 0.5), abs=1e-9)


def test_offsets_and_signs():
    intr = make_intrinsics(640, 480, fx=600.0, fy=600.0)
    # left of center -> X < 0 (taskbook section 8.5: left target must be negative)
    x, _, z = deproject((200, 240), 0.5, intr, 480, 640)
    assert x == pytest.approx(-0.1, abs=1e-9) and x < 0 and z == pytest.approx(0.5)
    # right of center -> X > 0
    x, _, _ = deproject((440, 240), 0.5, intr, 480, 640)
    assert x == pytest.approx(0.1, abs=1e-9) and x > 0
    # below center -> Y > 0 (image +Y points down)
    _, y, _ = deproject((320, 360), 0.5, intr, 480, 640)
    assert y == pytest.approx(0.1, abs=1e-9) and y > 0
    # above center -> Y < 0
    _, y, _ = deproject((320, 120), 0.5, intr, 480, 640)
    assert y == pytest.approx(-0.1, abs=1e-9) and y < 0


def test_scale_with_depth():
    intr = make_intrinsics(640, 480, fx=600.0, fy=600.0)
    x, _, z = deproject((200, 240), 2.0, intr, 480, 640)
    assert x == pytest.approx(-0.4, abs=1e-9)
    assert z == pytest.approx(2.0)


# --- 9. refuse to compute on invalid intrinsics / mismatches / unaligned frames


def test_rejects_zero_intrinsics():
    bad = CameraIntrinsics(640, 480, 0.0, 0.0, 0.0, 0.0, stream="color_aligned")
    with pytest.raises(ValueError):
        deproject((320, 240), 0.5, bad, 480, 640)


def test_rejects_nan_intrinsics():
    bad = CameraIntrinsics(640, 480, float("nan"), 600.0, 320.0, 240.0, stream="color_aligned")
    with pytest.raises(ValueError):
        deproject((320, 240), 0.5, bad, 480, 640)


def test_rejects_size_mismatch():
    intr = make_intrinsics(640, 480)  # intrinsics for 640x480
    with pytest.raises(ValueError, match="does not match"):
        deproject((160, 120), 0.5, intr, 240, 320)  # image is 320x240


def test_validate_intrinsics_reports_problems():
    assert validate_intrinsics(make_intrinsics(320, 240), 240, 320) == []
    problems = validate_intrinsics(CameraIntrinsics(0, 0, 0, 0, 0, 0), 240, 320)
    assert any("invalid" in p for p in problems)
    problems = validate_intrinsics(make_intrinsics(640, 480), 240, 320)
    assert any("does not match" in p for p in problems)
    assert validate_intrinsics(None, 240, 320)


def test_rejects_unaligned_frame():
    frame = make_frame(aligned=False)
    problems = validate_frame(frame)
    assert any("not aligned" in p for p in problems)


def test_rejects_wrong_intrinsics_stream():
    frame = make_frame(intrinsics=CameraIntrinsics(320, 240, 300, 300, 160, 120, stream="depth"))
    problems = validate_frame(frame)
    assert any("stream" in p for p in problems)


def test_rejects_bad_depth_and_pixels():
    intr = make_intrinsics(640, 480)
    for bad_z in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            deproject((320, 240), bad_z, intr, 480, 640)
    with pytest.raises(ValueError, match="outside"):
        deproject((640, 240), 0.5, intr, 480, 640)
    with pytest.raises(ValueError, match="outside"):
        deproject((-1, 240), 0.5, intr, 480, 640)


def test_valid_frame_passes_validation():
    frame = make_frame(aligned=True)
    assert validate_frame(frame) == []
