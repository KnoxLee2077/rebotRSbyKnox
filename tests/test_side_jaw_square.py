"""Regression: lateral templates in the shipped default.yaml must close the
jaw SQUARE to the block faces.

Background (2026-11-19, Log/stop/20261119-123217_red_rectangular_block):
compose_grasp_pose (utils/ik_geometry.py) rotates only the approach
direction by heading_offset_deg; the jaw axis is the block axis PROJECTED
perpendicular to that approach, so any non-zero heading skews the jaw
horizontally by ~heading*cos^2(el) and tilts it (fingers at unequal
heights). The run picked side_short/h+15 (tool_y.z=+0.08, ~13 deg skew) and
the gripper visibly closed crooked on the block. The heading sweep was
therefore removed from the side templates; these tests lock that in and
document the geometry so it is not silently re-enabled.

Offline only: real yaml + real compose code, synthetic block frame.
"""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GRASP_ROOT = ROOT / "reference" / "reBot-DevArm-Grasp"
sys.path.insert(0, str(GRASP_ROOT))

from utils.camera_utils import load_config  # noqa: E402
from utils.ik_geometry import FingerGeom, IKTemplate, compose_grasp_pose  # noqa: E402
from utils.ik_plan import TemplateSweepSource  # noqa: E402

# Tolerances are numerical-noise bounds, not tunables: with heading 0 the
# jaw axis IS the block axis by construction (exact up to float rounding).
NUM_EPS_DEG = 1e-6
NUM_EPS = 1e-9


def _templates():
    cfg = load_config(GRASP_ROOT / "config" / "default.yaml")
    raw = cfg["grasp_pipeline"]["grasp"]["ik_candidates"]["templates"]
    return [IKTemplate.from_dict(d) for d in raw]


def _frame(psi_deg: float):
    """Block frame at 0.45 m, short axis at azimuth psi."""
    psi = math.radians(psi_deg)
    e_short = np.array([math.cos(psi), math.sin(psi), 0.0])
    e_long = np.array([-math.sin(psi), math.cos(psi), 0.0])
    c = np.array([0.45, -0.20])
    return {
        "e_short": e_short, "e_long": e_long, "center_xy": c,
        "radial": np.array([c[0], c[1], 0.0]) / np.linalg.norm(c),
        "z_top": 0.03, "ambiguous": {"short": True, "long": True},
    }


def _skew_deg(y: np.ndarray, axis: np.ndarray) -> float:
    """Unsigned horizontal angle between two LINES (mod 180)."""
    d = math.degrees(math.atan2(y[1], y[0]) - math.atan2(axis[1], axis[0]))
    return abs((d + 90.0) % 180.0 - 90.0)


class SideTemplateConfigTests(unittest.TestCase):
    def test_side_templates_have_no_heading_sweep(self):
        side = [t for t in _templates() if t.approach_axis != "vertical"]
        self.assertTrue(side, "no lateral templates found in default.yaml")
        for t in side:
            self.assertEqual(t.heading_offset_deg, 0.0, t.name)
            self.assertNotIn("heading_offset_deg", t.sweep or {},
                             f"{t.name}: heading sweep skews the jaw — see module doc")

    def test_generated_side_candidates_close_square(self):
        tpls = [t for t in _templates() if t.approach_axis != "vertical"]
        src = TemplateSweepSource(tpls, table_z_fn=lambda x, y: 0.0,
                                  finger=FingerGeom(beyond_tcp_m=0.005),
                                  clearance_m=0.005, max_raise_m=0.015)
        n = 0
        for psi in (0.0, 30.0, 47.0, 90.0, 135.0):
            fr = _frame(psi)
            for c in src.generate(fr):
                if c.T_grasp is None:
                    continue
                n += 1
                y = c.T_grasp[:3, 1]
                axis = fr["e_" + c.template.jaw_axis]
                self.assertLess(_skew_deg(y, axis), NUM_EPS_DEG,
                                f"{c.variant_key} psi={psi}: jaw skewed")
                self.assertLess(abs(float(y[2])), NUM_EPS,
                                f"{c.variant_key} psi={psi}: fingers at unequal height")
                self.assertNotIn("/h", c.variant_key)
        self.assertGreater(n, 0, "no composable lateral candidate generated")


class HeadingGeometryDocTests(unittest.TestCase):
    """Documents WHY the sweep was removed: a non-zero heading on the same
    compose code skews the jaw (values match the 20261119 field log)."""

    def _compose(self, name: str, head: float):
        t = next(t for t in _templates() if t.name == name)
        d = {k: getattr(t, k) for k in (
            "name", "label", "approach_axis", "tilt_below_horizontal_deg",
            "jaw_axis", "tool_z_hint", "offset_short_m", "offset_long_m",
            "tcp_height_m", "q_taught_deg")}
        d["heading_offset_deg"] = head
        fr = _frame(0.0)
        T, _ = compose_grasp_pose(IKTemplate.from_dict(d), fr, jaw_sign=1.0,
                                  table_z_fn=lambda x, y: 0.0,
                                  finger=FingerGeom(), clearance_m=0.0,
                                  max_raise_m=1.0)
        self.assertIsNotNone(T)
        return T, fr["e_" + t.jaw_axis]

    def test_heading_15_skews_side_short_like_field_log(self):
        T, axis = self._compose("side_short", 15.0)
        self.assertAlmostEqual(_skew_deg(T[:3, 1], axis), 13.4, delta=0.2)
        self.assertAlmostEqual(abs(float(T[2, 1])), 0.08, delta=0.01)

    def test_heading_zero_is_square(self):
        for name in ("side_short", "side_long"):
            T, axis = self._compose(name, 0.0)
            self.assertLess(_skew_deg(T[:3, 1], axis), NUM_EPS_DEG)
            self.assertLess(abs(float(T[2, 1])), NUM_EPS)


if __name__ == "__main__":
    unittest.main()
