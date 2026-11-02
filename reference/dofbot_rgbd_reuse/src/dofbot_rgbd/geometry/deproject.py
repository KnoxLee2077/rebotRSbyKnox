"""Back-projection from (u, v, Z) to camera coordinates (X, Y, Z).

    X = (u - cx) * Z / fx
    Y = (v - cy) * Z / fy
    Z = depth

Conventions (also in README.md):
- origin: camera optical center;
- +X: to the RIGHT in the image;
- +Y: DOWNWARDS in the image;
- +Z: FORWARD (depth);
- unit: meters.

The intrinsics used MUST describe the aligned-to-color geometry
(CameraIntrinsics.stream == "color_aligned"), otherwise the pixel and the
depth sample refer to different coordinate systems and the result is garbage.
Refuse to compute on: invalid/zero intrinsics, shape mismatch, out-of-bounds
pixel, non-positive/non-finite depth, or non-aligned frames.
"""

from __future__ import annotations

import math

from dofbot_rgbd.models import CameraIntrinsics, RgbdFrame


def validate_intrinsics(
    intrinsics: CameraIntrinsics, color_height: int, color_width: int
) -> list[str]:
    """Return a list of problems (empty = OK)."""
    problems: list[str] = []
    if intrinsics is None:
        return ["intrinsics missing (None)"]
    if not intrinsics.is_valid():
        problems.append(
            f"intrinsics invalid: width={intrinsics.width} height={intrinsics.height} "
            f"fx={intrinsics.fx} fy={intrinsics.fy} cx={intrinsics.cx} cy={intrinsics.cy} "
            "(width/height must be > 0, focal lengths finite and > 0)"
        )
    if not intrinsics.matches_shape(color_height, color_width):
        problems.append(
            f"intrinsics size {intrinsics.width}x{intrinsics.height} does not match "
            f"color image {color_width}x{color_height}"
        )
    return problems


def validate_frame(frame: RgbdFrame) -> list[str]:
    """Frame-level preconditions for deprojection."""
    problems = validate_intrinsics(
        frame.intrinsics, frame.color_bgr.shape[0], frame.color_bgr.shape[1]
    )
    if not frame.is_depth_aligned_to_color:
        problems.append("depth is not aligned to color; deprojection refused")
    if frame.intrinsics is not None and frame.intrinsics.stream != "color_aligned":
        problems.append(
            f"intrinsics describe '{frame.intrinsics.stream}' stream, "
            "need 'color_aligned' for deprojection"
        )
    return problems


def deproject(
    uv: tuple[int, int],
    depth_m: float,
    intrinsics: CameraIntrinsics,
    color_height: int,
    color_width: int,
) -> tuple[float, float, float]:
    """Back-project one pixel. Raises ValueError with a fix hint on bad input."""
    if not (isinstance(depth_m, (int, float)) and math.isfinite(depth_m) and depth_m > 0.0):
        raise ValueError(f"depth_m must be a finite positive number (meters), got {depth_m!r}")
    u, v = uv
    if not (0 <= u < color_width and 0 <= v < color_height):
        raise ValueError(f"pixel ({u},{v}) outside color image {color_width}x{color_height}")
    problems = validate_intrinsics(intrinsics, color_height, color_width)
    if problems:
        raise ValueError("; ".join(problems))
    x = (u - intrinsics.cx) * depth_m / intrinsics.fx
    y = (v - intrinsics.cy) * depth_m / intrinsics.fy
    z = depth_m
    if not all(math.isfinite(v2) for v2 in (x, y, z)):
        raise ValueError(f"deprojection produced non-finite point ({x},{y},{z})")
    return (float(x), float(y), float(z))
