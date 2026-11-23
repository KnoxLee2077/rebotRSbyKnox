"""T2-D (2026-11-21 --side task book): radial_align scoring term.

Two feasible lateral candidates at the same tilt used to tie when one
approached along the base->object radial and the other cut tangentially —
the tangential winner then dragged J1 through the stick-slip band during
the push-in. The term is the raw dot product in [-1, 1] (+1 = approach
along the arm's radial); prefer_side carries w=-0.25 so an aligned
candidate scores 0.25 LOWER (better) than a tangential one — the same
negative-weight convention as prefer_side's tilt_pref: -1.0.

Offline only: namespace contexts, identity/rotated grasp poses, no
hardware, no pinocchio.
"""

import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO = Path(__file__).resolve().parents[1]
GRASP_ROOT = REPO / "reference" / "reBot-DevArm-Grasp"
sys.path.insert(0, str(GRASP_ROOT))
sys.path.insert(0, str(GRASP_ROOT.parent / "reBotArm_control_py"))

from utils.attitude_candidates import (  # noqa: E402
    AttitudeCandidate, AttitudeConfig, AttitudeContext, CandidateResult,
    compute_terms, parse_attitude_config, to_score_policy)
from utils.ik_plan import ScorePolicy, score_total  # noqa: E402
from utils.camera_utils import load_config  # noqa: E402

CFG = load_config(GRASP_ROOT / "config" / "default.yaml")
GCFG = dict(CFG["grasp_pipeline"]["grasp"])


def _ctx(target_xy):
    """Namespace context — same shape as the OpeningPenaltyTests one."""
    return AttitudeContext(
        target=np.array([target_xy[0], target_xy[1], 0.03]),
        open_xy=np.array([1.0, 0.0, 0.0]),
        j1_azimuth=0.0, z_floor_m=0.0, min_base_z_m=-0.01,
        fingertip_clearance_m=0.005, pregrasp_offset_m=0.045,
        insertion_depth_m=0.026, fingertip_beyond_tcp_m=0.0,
        grasp=SimpleNamespace(jaw_width_m=0.026, object_length_m=0.061),
        table_z_fn=lambda x, y: 0.0, z_top=0.035,
        block_frame=None, ik_cfg={},
        finger=SimpleNamespace(points_local=lambda: np.zeros((2, 3))),
        max_open_m=0.075, steepest_max_tilt_deg=40.0,
        steepest_step_deg=5.0, steepest_square_ratio=1.3,
        max_joint_vel=0.9)


def _cand_res(tool_x_xy):
    """Side param candidate whose grasp tool_x = (x, y, 0) horizontal.

    tool_x = approach axis; with tilt the z-component is nonzero but the
    term only reads the XY projection. Columns orthonormalised so the
    matrix stays a proper rotation for the other term measurements."""
    x, y = (float(v) for v in tool_x_xy)
    n = math.hypot(x, y)
    x, y = x / n, y / n
    R = np.array([[x, -y, 0.0],
                  [y, x, 0.0],
                  [0.0, 0.0, 1.0]])           # yaw-only rotation about z
    T = np.eye(4)
    T[:3, :3] = R
    cand = AttitudeCandidate(
        source="param", source_kind="param", variant_key="p",
        order=0, family="side", tilt_deg=75.0, heading_offset_deg=0.0,
        open_axis="short", dir_label="outward",
        T_grasp=T, T_pre=T.copy(), prior_q=None,
        pregrasp_offset_m=0.045, pre_min_m=0.045)
    res = CandidateResult(cand=cand, feasible=True,
                          q_pre=np.zeros(6), q_g=np.zeros(6), q_m=np.zeros(6))
    return cand, res


def _terms(cand, res, ctx):
    return compute_terms(cand, res, ctx, np.zeros(6), None, ScorePolicy())


class RadialAlignTermTests(unittest.TestCase):
    """The term itself: +1 aligned, 0 tangential, -1 anti-radial."""

    def test_aligned_is_one_tangential_zero(self):
        ctx = _ctx((0.30, 0.0))                       # radial dir = +x
        t_al = _terms(*_cand_res((1.0, 0.0)), ctx)
        t_tan = _terms(*_cand_res((0.0, 1.0)), ctx)
        t_anti = _terms(*_cand_res((-1.0, 0.0)), ctx)
        self.assertAlmostEqual(t_al["radial_align"], 1.0, places=6)
        self.assertAlmostEqual(t_tan["radial_align"], 0.0, places=6)
        self.assertAlmostEqual(t_anti["radial_align"], -1.0, places=6)

    def test_target_on_j1_axis_is_neutral(self):
        ctx = _ctx((0.0, 0.0))
        t = _terms(*_cand_res((1.0, 0.0)), ctx)
        self.assertAlmostEqual(t["radial_align"], 0.0, places=9)


class RadialAlignScoreTests(unittest.TestCase):
    """prefer_side w=-0.25: aligned wins by exactly 0.25 at equal tilt."""

    def _policy(self):
        att = AttitudeConfig(
            mode="scored", side_min_tilt_deg=60.0, ik_margin_deg=10.0,
            param_sweep=None,
            weights={"tilt_pref": -1.0, "wrist_twist": 0.2, "branch": 0.3,
                     "path": 0.1, "margin_pen": 0.3, "sing_pen": 0.2,
                     "clear_pen": 0.1, "opening_pen": 0.3,
                     "radial_align": -0.25},
            presets={}, finger_half_thickness_m=0.010, servo_non_top=False,
            failed_mode="penalize", failed_penalty=5.0, sv_ref=0.15,
            top_k_report=8, post_grasp_lift=True)
        return to_score_policy(att)

    def test_aligned_beats_tangential_by_full_weight(self):
        policy = self._policy()
        self.assertAlmostEqual(policy.w_radial_align, -0.25)
        ctx = _ctx((0.30, 0.0))
        c_al, r_al = _cand_res((1.0, 0.0))
        c_tan, r_tan = _cand_res((0.0, 1.0))
        s_al = score_total(compute_terms(c_al, r_al, ctx, np.zeros(6),
                                       None, policy), policy)
        s_tan = score_total(compute_terms(c_tan, r_tan, ctx, np.zeros(6),
                                          None, policy), policy)
        self.assertAlmostEqual(s_tan - s_al, 0.25, places=6)

    def test_zero_weight_leaves_scoring_bit_identical(self):
        # prefer_top/balanced keep radial_align 0 -> scored output unchanged.
        terms = {"dmax_norm": 0.1, "dsum_norm": 0.2, "path_norm": 0.3,
                 "margin_pen": 0.4, "sing_pen": 0.5, "radial_align": 0.9}
        policy = ScorePolicy()
        before = score_total({k: v for k, v in terms.items()
                              if k != "radial_align"}, policy)
        self.assertAlmostEqual(score_total(terms, policy), before, places=12)


class RadialAlignYamlTests(unittest.TestCase):
    """default.yaml carries the key in weights + all presets (parser
    demands exactly the WEIGHT_KEYS set)."""

    def test_yaml_parses_and_prefer_side_maps_negative(self):
        g = dict(GCFG)
        att_raw = dict(g["attitude_select"])
        att_raw["mode"] = "scored"
        att_raw["weights"] = "prefer_side"
        g["attitude_select"] = att_raw
        cfg = parse_attitude_config(g)
        self.assertAlmostEqual(cfg.weights["radial_align"], -0.25)
        self.assertAlmostEqual(to_score_policy(cfg).w_radial_align, -0.25)

    def test_all_presets_carry_the_key(self):
        raw = GCFG["attitude_select"]
        for name, w in raw["presets"].items():
            self.assertIn("radial_align", w, name)


if __name__ == "__main__":
    unittest.main()
