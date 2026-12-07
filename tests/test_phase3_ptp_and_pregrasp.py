#!/usr/bin/env python3
"""Phase-3 T3/T4 offline gate (task book 20261123-02).

T3 — descend full-joint-PTP closure:
  * _exit_clearance_planner must read the finger half thickness from the
    CORRECT yaml level (grasp_pipeline.grasp.ik_candidates) — the old
    top-level read silently fell back to 0.010 m instead of the
    configured 0.008 m, which is 1.82 mm of phantom clearance and was
    the first link in the 7-segment descend-PTP fallback chain
    (Log/trace/20261123-124608_exit.npz).
  * Replay those 7 legs with the corrected floor (palm/fingertip full
    envelope + confirm-frame top-up): the corrected grasp6d must pass
    _home_leg_clearance 7/7 (clr_why is None).

T4 — conservative adaptive pregrasp retraction (gray rollout):
  * compute_adaptive_pregrasp_offset_m(front_clear_m=0.010) on the 14
    real --side executions of the 20261123-12 batch (embedded geometry
    table when no Log/ exists): every offset inside [0.048, 0.062],
    no shortened candidate's real fingertip front-face clearance below
    +6.0 mm, the long-axis shortened group's minimum >= +10.0 mm, and
    the short long-block group stays pinned at 0.062 m.

Run: python -m unittest tests/test_phase3_ptp_and_pregrasp.py
"""

import json
import math
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GRASP_ROOT = ROOT / "reference" / "reBot-DevArm-Grasp"
SDK_ROOT = GRASP_ROOT.parent / "reBotArm_control_py"
sys.path.insert(0, str(GRASP_ROOT))
if str(SDK_ROOT) not in sys.path:
    sys.path.insert(0, str(SDK_ROOT))

from utils import safe_exit  # noqa: E402
from utils.attitude_candidates import (  # noqa: E402
    compute_adaptive_pregrasp_offset_m,
)
from utils.base_frame_grasp import palm_housing_floor_drop_m  # noqa: E402
from utils.ik_geometry import FingerGeom  # noqa: E402
from utils.transforms import pose6d_to_mat4  # noqa: E402


# -- T3-1: _exit_clearance_planner reads the NESTED yaml level --------------

class ExitClearancePlannerConfigTests(unittest.TestCase):
    """grasp_pipeline.grasp.ik_candidates.finger_half_thickness_m == 0.008
    must reach the planner's FingerGeom — the legacy top-level read saw
    {} and silently used the 0.010 m fallback."""

    @staticmethod
    def _planner_fht(cfg: dict) -> float:
        captured: dict = {}

        class _Planner:
            def __init__(self, _the, _lim, finger, _fn, **_kw):
                captured["finger"] = finger

        ctrl = types.SimpleNamespace(_model=object(), _n=6)
        with mock.patch("utils.ik_candidates.ArmPlanner", _Planner), \
                mock.patch("utils.camera_utils.load_hand_eye",
                           return_value=(np.eye(4), "eye_in_hand")):
            planner = safe_exit._exit_clearance_planner(ctrl, cfg)
        if planner is None or "finger" not in captured:
            raise AssertionError("planner construction failed")
        return float(captured["finger"].half_thickness_m)

    @staticmethod
    def _cfg(fht=None, att_fht=None) -> dict:
        ikc: dict = {"finger_len_m": 0.042, "motion": {}}
        if fht is not None:
            ikc["finger_half_thickness_m"] = fht
        grasp: dict = {
            "ik_candidates": ikc,
            "fingertip_clearance_m": 0.005,
            "finger_half_span_m": 0.04,
            "fingertip_beyond_tcp_m": 0.005,
            "table_z_m": 0.0,
        }
        if att_fht is not None:
            grasp["attitude_select"] = {
                "finger_half_thickness_m": att_fht}
        return {
            "grasp_pipeline": {"grasp": grasp},
            "camera": {"type": "gemini"},
        }

    def test_nested_ikc_fht_reaches_finger(self):
        self.assertAlmostEqual(
            self._planner_fht(self._cfg(fht=0.008)), 0.008, places=9)

    def test_attitude_select_fallback_then_default(self):
        # Nested ikc without the key -> attitude_select value wins.
        self.assertAlmostEqual(
            self._planner_fht(self._cfg(att_fht=0.009)), 0.009, places=9)
        # Neither level -> measured 0.008 m default (never the old 0.010).
        self.assertAlmostEqual(
            self._planner_fht(self._cfg()), 0.008, places=9)


# -- T3-2: replay the 7 formerly-fallback descend legs --------------------

class DescendHomeLegReplayTests(unittest.TestCase):
    """For every descend leg that used to die at _home_leg_clearance
    (finger drop inside 5 mm of the table), re-derive the terminal pose
    through the Phase-3 floor — palm/fingertip full-envelope floor +
    confirm-frame top-up — and re-run the SAME joint-sweep clearance
    gate with the corrected 0.008 m finger half thickness. 7/7 must
    pass (clr_why is None)."""

    SESSIONS = ("124056", "124124", "124152", "124216",
                "124333", "124353", "124542")

    def test_seven_descend_legs_clear(self):
        stop_root = GRASP_ROOT / "Log" / "stop"
        trace = GRASP_ROOT / "Log" / "trace" / "20261123-124608_exit.npz"
        if not trace.exists() or not stop_root.exists():
            self.skipTest("no Log/ replay fixtures on this host")
        from utils.ik_candidates import ArmPlanner, MotionLimits
        from reBotArm_control_py.kinematics import load_robot_model

        model = load_robot_model()
        n_pass = 0
        for stamp in self.SESSIONS:
            hits = list(stop_root.glob(f"20261123-{stamp}_*/info.json"))
            if not hits:
                self.fail(f"missing session {stamp}")
            info = json.loads(hits[0].read_text(encoding="utf-8"))
            g6d = [float(v) for v in info["final_grasp6d"]]
            pre6d = [float(v) for v in info["final_pregrasp6d"]]
            vs = info.get("visual_servo") or {}
            tbl = vs.get("live_table_z_m")
            if tbl is None:
                self.fail(f"{stamp}: no live_table_z_m")
            beyond = float(vs.get("fingertip_beyond_tcp_m") or 0.005)
            finger = FingerGeom(
                half_span_m=0.04, beyond_tcp_m=beyond,
                finger_len_m=0.042, half_thickness_m=0.008)
            lim = MotionLimits()
            planner = ArmPlanner(
                np.asarray(info["T_hand_eye"], dtype=np.float64),
                lim, finger, (lambda _x, _y, _t=float(tbl): _t),
                model=model, n=6)

            # Corrected terminal z: same envelope _make_result enforces.
            R_g = pose6d_to_mat4(0.0, 0.0, 0.0, *g6d[3:])[:3, :3]
            palm_drop = palm_housing_floor_drop_m(R_g)
            tip_drop = max(0.0, float(-np.min(
                (finger.points_local() @ R_g.T)[:, 2])))
            floor = float(tbl) + max(
                palm_drop + 0.009, tip_drop + 0.005 + 0.001)
            g_corr = list(g6d)
            g_corr[2] = max(float(g6d[2]), floor)

            q_seed = np.asarray(
                info["attitude_select"]["q_grasp_deg"], dtype=np.float64)
            q_seed = np.radians(q_seed)
            T_pre = pose6d_to_mat4(*pre6d)
            T_g = pose6d_to_mat4(*g_corr)
            mid = 0.5 * (planner.lo + planner.hi)
            q_pre, _i = planner.ik(
                T_pre, seeds=[q_seed, mid], prefer=q_seed)
            self.assertIsNotNone(q_pre, f"{stamp}: pregrasp IK failed")
            q_g, _i = planner.ik(
                T_g, seeds=[q_pre, q_seed, mid], prefer=q_pre)
            self.assertIsNotNone(q_g, f"{stamp}: grasp IK failed")
            why = safe_exit._home_leg_clearance(planner, q_pre, q_g)
            if why is None:
                n_pass += 1
            else:
                print(f"  {stamp}: z_corr={g_corr[2] * 1000:.1f}mm "
                      f"(was {g6d[2] * 1000:.1f}) floor={floor * 1000:.1f} "
                      f"-> {why}")
            self.assertIsNone(
                why, f"{stamp}: corrected descend still fails clearance")
        self.assertEqual(n_pass, 7, f"expected 7/7, got {n_pass}")


# -- T4: adaptive pregrasp retraction replay ------------------------------

# 14 executed --side param winners of the 20261123-12 batch
# (Log/stop/*/info.json): (stamp, tilt_deg, heading_deg, open_axis,
# jaw_width_m, object_length_m, object_top_z_m, live_table_z_m).
_SIDE_14 = [
    ("123523", 55.0, 0.0, "long", 0.0345732644200325,
     0.06120402365922928, 0.03859667010190198, 0.008570267492720135),
    ("123548", 65.0, 0.0, "short", 0.030037058517336845,
     0.06304676830768585, 0.04396746112595784, 0.011429224587237455),
    ("123618", 65.0, 0.0, "long", 0.03254839777946472,
     0.06268975883722305, 0.04415453609495759, 0.005285999371828581),
    ("124056", 65.0, 0.0, "short", 0.03351903706789017,
     0.06726115196943283, 0.04551218152903917, 0.0011211221080148215),
    ("124124", 65.0, 0.0, "short", 0.031684476882219315,
     0.06587236374616623, 0.04285608481675723, 0.004336690210851479),
    ("124152", 65.0, 0.0, "long", 0.026175960898399353,
     0.06340772658586502, 0.0361714336147214, 0.008351654599444897),
    ("124252", 65.0, 0.0, "long", 0.03419185057282448,
     0.06394380331039429, 0.04948464998093863, 0.00921291918110187),
    ("124313", 60.0, 0.0, "short", 0.02890578657388687,
     0.061725471168756485, 0.042277450865732855, 0.007557991690651883),
    ("124333", 65.0, -15.0, "short", 0.033687103539705276,
     0.06464101374149323, 0.04556917078079983, 0.0077909945704897066),
    ("124353", 65.0, -15.0, "short", 0.03409963846206665,
     0.06457645446062088, 0.0470110656640068, 0.007119187846410427),
    ("124414", 65.0, 0.0, "short", 0.03153771162033081,
     0.06521531939506531, 0.04593840344722516, 0.008956655296233837),
    ("124440", 65.0, 0.0, "short", 0.031845346093177795,
     0.052110567688941956, 0.07854940689693177, 0.009607754371928429),
    ("124502", 55.0, 0.0, "long", 0.029471173882484436,
     0.05047877877950668, 0.06658008141156019, 0.0018464610057134234),
    ("124542", 55.0, -15.0, "short", 0.028391767293214798,
     0.0645267441868782, 0.03456811708248758, -0.002782854208528862),
]

FWD_PUSH = 0.012
BEYOND = 0.005
FHT = 0.008


def _a_proj(axis, jw, olen, dpsi_rad):
    w, l = min(jw, olen), max(jw, olen)
    if axis == "long":
        a_in, a_open = 0.5 * w, 0.5 * l
    else:
        a_in, a_open = 0.5 * l, 0.5 * w
    return (a_in * abs(math.cos(dpsi_rad))
            + a_open * abs(math.sin(dpsi_rad)))


def _front_clear_actual_m(off_m, tilt_deg, head_deg, axis, jw, olen):
    """Infeed-direction fingertip front-face clearance the computed
    back-off actually realises — inverse of the helper's d_raw."""
    th = math.radians(tilt_deg)
    a_proj = _a_proj(axis, jw, olen, math.radians(abs(head_deg)))
    return ((off_m - FWD_PUSH - BEYOND) * math.sin(th)
            - a_proj - FHT * math.cos(th))


def _live_log_rows():
    """Same 14-row geometry pulled from Log/stop when present."""
    stop_root = GRASP_ROOT / "Log" / "stop"
    rows = []
    for p in sorted(stop_root.glob("20261123-12*/info.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if d.get("mode") != "side_grasp":
            continue
        att = d.get("attitude_select") or {}
        if att.get("source_kind") != "param":
            continue
        tbl = (d.get("visual_servo") or {}).get("live_table_z_m")
        if tbl is None or att.get("tilt_deg") is None:
            continue
        rows.append((
            p.parent.name.split("-")[1].split("_")[0],
            float(att["tilt_deg"]),
            float(att.get("heading_offset_deg") or 0.0),
            str(att.get("open_axis") or "short"),
            float(d["jaw_width_m"]),
            float(d["object_length_m"]),
            float(d["object_top_z_m"]),
            float(tbl),
        ))
    return rows


class AdaptivePregraspReplayTests(unittest.TestCase):
    """front_clear_m=0.010 (Step-3 gray value) over the 14 real side
    winners: bounds, per-candidate clearance floor, group invariants."""

    def _rows(self):
        rows = _live_log_rows()
        return rows if rows else list(_SIDE_14)

    def _offsets(self, front_clear):
        out = []
        for stamp, tilt, head, axis, jw, olen, ztop, tbl in self._rows():
            off = compute_adaptive_pregrasp_offset_m(
                default_offset_m=0.062,
                front_clear_m=front_clear,
                tilt_rad=math.radians(tilt),
                heading_offset_rad=math.radians(head),
                open_axis=axis,
                jaw_width_m=jw,
                object_length_m=olen,
                block_height_m=(float(ztop) - float(tbl)),
                forward_push_m=FWD_PUSH,
                fingertip_beyond_tcp_m=BEYOND,
                finger_half_thickness_m=FHT,
                offset_min_m=0.048,
                high_block_min_m=0.052,
            )
            out.append((stamp, tilt, head, axis, jw, olen, off))
        return out

    def test_gray_off_is_bit_identical(self):
        for _s, _t, _h, _a, _j, _o, off in self._offsets(None):
            self.assertAlmostEqual(off, 0.062, places=12)

    def test_front_clear_10mm_bounds_and_clearances(self):
        rows = self._offsets(0.010)
        self.assertEqual(len(rows), 14, "expected the 14 side rows")
        long_shortened_min = float("inf")
        for stamp, tilt, head, axis, jw, olen, off in rows:
            self.assertGreaterEqual(off, 0.048 - 1e-12,
                                    f"{stamp}: off {off}")
            self.assertLessEqual(off, 0.062 + 1e-12,
                                 f"{stamp}: off {off}")
            c_act = _front_clear_actual_m(
                off, tilt, head, axis, jw, olen)
            if off < 0.062 - 1e-9:
                self.assertGreaterEqual(
                    c_act, 0.006 - 1e-9,
                    f"{stamp}: shortened candidate clearance "
                    f"{c_act * 1000:.2f} mm < 6 mm")
                if axis == "long":
                    long_shortened_min = min(long_shortened_min, c_act)
            else:
                self.assertAlmostEqual(off, 0.062, places=12)
            if axis == "short" and olen >= 0.060:
                self.assertAlmostEqual(
                    off, 0.062, places=12,
                    msg=f"{stamp}: short long-block must stay 0.062")
        self.assertGreaterEqual(
            long_shortened_min, 0.010 - 1e-9,
            f"long shortened group min clearance "
            f"{long_shortened_min * 1000:.2f} mm < 10 mm")
        print(f"\n[adaptive] long-axis shortened min clearance "
              f"{long_shortened_min * 1000:+.2f} mm over {len(rows)} rows")
        for stamp, tilt, head, axis, jw, olen, off in rows:
            c_act = _front_clear_actual_m(
                off, tilt, head, axis, jw, olen)
            print(f"  {stamp} t{tilt:g} h{head:+g} {axis:5s} "
                  f"off={off * 1000:5.1f}mm clr={c_act * 1000:+5.2f}mm")

    def test_edge_inputs_return_default(self):
        d = 0.062
        for kw in (
            dict(jaw_width_m=None),
            dict(jaw_width_m=0.0),
            dict(object_length_m=None),
            dict(open_axis="bogus"),
            dict(tilt_rad=math.radians(10.0)),   # sin<=0.2 -> default
        ):
            base = dict(
                default_offset_m=d, front_clear_m=0.010,
                tilt_rad=math.radians(65.0), heading_offset_rad=0.0,
                open_axis="long", jaw_width_m=0.03,
                object_length_m=0.06)
            base.update(kw)
            self.assertAlmostEqual(
                compute_adaptive_pregrasp_offset_m(**base), d, places=12)


# -- Phase-3B T1: yaml gray value + top_rect_m dimension source -----------

class ParamSweepYamlTests(unittest.TestCase):
    """The shipped default.yaml must carry the Phase-3B gray rollout adapted
    for the Fin-Ray soft gripper (2026-12-07): pregrasp_front_clear_m 0.010
    with Fin-Ray retraction bounds [0.062, 0.080] and high-block floor 0.066."""

    @classmethod
    def setUpClass(cls):
        from utils.camera_utils import load_config
        cls.cfg = load_config(GRASP_ROOT / "config" / "default.yaml")

    def test_param_sweep_gray_values(self):
        ps = ((self.cfg.get("grasp_pipeline") or {}).get("grasp") or {}
              ).get("attitude_select", {}).get("param_sweep") or {}
        self.assertAlmostEqual(float(ps["pregrasp_front_clear_m"]), 0.010)
        self.assertAlmostEqual(float(ps["pregrasp_offset_min_m"]), 0.062)
        self.assertAlmostEqual(float(ps["pregrasp_high_block_min_m"]), 0.066)
        self.assertAlmostEqual(float(ps["pregrasp_offset_m"]), 0.080)
        self.assertAlmostEqual(float(ps["forward_push_m"]), 0.0)


def _param_ctx(grasp, block_frame, max_open_m=0.090):
    from utils.attitude_candidates import AttitudeContext
    return AttitudeContext(
        target=np.array([0.30, -0.10, 0.04]),
        open_xy=np.array([0.0, 1.0, 0.0]),
        j1_azimuth=math.atan2(-0.10, 0.30),
        z_floor_m=0.006, min_base_z_m=-0.02,
        fingertip_clearance_m=0.005,
        pregrasp_offset_m=0.062, insertion_depth_m=0.02,
        fingertip_beyond_tcp_m=0.005,
        grasp=grasp, table_z_fn=lambda _x, _y: 0.0,
        z_top=0.045, block_frame=block_frame,
        ik_cfg={},
        finger=FingerGeom(half_span_m=0.04, beyond_tcp_m=0.005,
                          finger_len_m=0.042, half_thickness_m=0.008),
        max_open_m=max_open_m,
        steepest_max_tilt_deg=40.0, steepest_step_deg=5.0,
        steepest_square_ratio=0.9, max_joint_vel=1.0)


def _param_cfg():
    from utils.attitude_candidates import AttitudeConfig
    return AttitudeConfig(mode="scored", param_sweep={
        "tilt_deg": [65.0],
        "heading_offset_deg": [0.0],
        "open_axes": ["short", "long"],
        "try_inward": False,
        "pregrasp_offset_m": 0.062,
        "forward_push_m": FWD_PUSH,
        "pregrasp_front_clear_m": 0.010,
        "pregrasp_offset_min_m": 0.048,
        "pregrasp_high_block_min_m": 0.052,
    })


def _expected_off(axis, jw, ol, block_h=0.045):
    return compute_adaptive_pregrasp_offset_m(
        default_offset_m=0.062, front_clear_m=0.010,
        tilt_rad=math.radians(65.0), heading_offset_rad=0.0,
        open_axis=axis, jaw_width_m=jw, object_length_m=ol,
        block_height_m=block_h, forward_push_m=FWD_PUSH,
        fingertip_beyond_tcp_m=BEYOND, finger_half_thickness_m=FHT,
        offset_min_m=0.048, high_block_min_m=0.052)


class ParamCandidateDimSourceTests(unittest.TestCase):
    """iter_param_candidates must feed compute_adaptive_pregrasp_offset_m
    the measured 3D top_rect_m dims when block_frame is present, the
    detector jaw_width_m/object_length_m otherwise — while the long-axis
    admission gate keeps reading the 2D detector object_length_m."""

    def test_top_rect_m_preferred_over_detector(self):
        from utils.attitude_candidates import iter_param_candidates
        grasp = types.SimpleNamespace(jaw_width_m=0.030, object_length_m=0.065)
        frame = {"top_rect_m": (0.026, 0.070)}
        ctx = _param_ctx(grasp, frame)
        cands = {c.open_axis: c for c in
                 iter_param_candidates(ctx, _param_cfg())}
        self.assertEqual(set(cands), {"short", "long"})
        for axis, cand in cands.items():
            self.assertAlmostEqual(
                cand.pregrasp_offset_m,
                _expected_off(axis, 0.026, 0.070), places=12,
                msg=f"{axis}: must use measured top_rect_m, not 2D dims")
        # 'short' saturates at 0.062 under BOTH dim sets (by design the
        # long-block short-axis group stays pinned); 'long' is where the
        # dim source changes the number.
        self.assertNotAlmostEqual(
            cands["long"].pregrasp_offset_m,
            _expected_off("long", 0.030, 0.065), places=12,
            msg="long: detector dims must NOT be picked")

    def test_block_frame_none_falls_back_to_detector(self):
        from utils.attitude_candidates import iter_param_candidates
        grasp = types.SimpleNamespace(jaw_width_m=0.030, object_length_m=0.065)
        ctx = _param_ctx(grasp, None)
        cands = {c.open_axis: c for c in
                 iter_param_candidates(ctx, _param_cfg())}
        self.assertEqual(set(cands), {"short", "long"})
        for axis, cand in cands.items():
            self.assertAlmostEqual(
                cand.pregrasp_offset_m,
                _expected_off(axis, 0.030, 0.065), places=12)

    def test_invalid_rect_falls_back_to_detector(self):
        from utils.attitude_candidates import iter_param_candidates
        grasp = types.SimpleNamespace(jaw_width_m=0.030, object_length_m=0.065)
        for bad in ({"top_rect_m": (0.0, 0.070)},
                    {"top_rect_m": (float("nan"), 0.070)},
                    {"top_rect_m": None}, {}):
            ctx = _param_ctx(grasp, bad)
            cand = next(iter_param_candidates(ctx, _param_cfg()))
            self.assertAlmostEqual(
                cand.pregrasp_offset_m,
                _expected_off("short", 0.030, 0.065), places=12,
                msg=f"bad rect {bad}: must fall back to detector dims")

    def test_long_axis_gate_still_reads_detector(self):
        from utils.attitude_candidates import iter_param_candidates
        frame = {"top_rect_m": (0.026, 0.070)}
        # Detector length missing -> 'long' dropped even with a valid rect.
        grasp = types.SimpleNamespace(jaw_width_m=0.030, object_length_m=None)
        axes = {c.open_axis for c in
                iter_param_candidates(_param_ctx(grasp, frame), _param_cfg())}
        self.assertEqual(axes, {"short"})
        # Detector length over max_open_m -> 'long' dropped.
        grasp = types.SimpleNamespace(jaw_width_m=0.030, object_length_m=0.095)
        axes = {c.open_axis for c in
                iter_param_candidates(_param_ctx(grasp, frame), _param_cfg())}
        self.assertEqual(axes, {"short"})
        # Detector length inside jaw reach -> 'long' admitted, measured dims
        # (not detector dims) drive the offset.
        grasp = types.SimpleNamespace(jaw_width_m=0.030, object_length_m=0.065)
        cands = {c.open_axis: c for c in
                 iter_param_candidates(_param_ctx(grasp, frame), _param_cfg())}
        self.assertIn("long", cands)
        self.assertAlmostEqual(
            cands["long"].pregrasp_offset_m,
            _expected_off("long", 0.026, 0.070), places=12)


# -- Phase-3B T4: direct-gate verdict (synthetic sessions) ----------------

_AUDIT_SPEC = None


def _audit():
    """Load phase4_direct_gate_audit.py as a module (same importlib
    pattern test_grasp_main_stop uses for scripts/main.py)."""
    global _AUDIT_SPEC
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "phase4_direct_gate_audit",
        GRASP_ROOT / "scripts" / "analysis" / "phase4_direct_gate_audit.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class DirectGateVerdictTests(unittest.TestCase):
    """reobserve.mode:direct admission rule — PASS iff n>=10 and the
    |dy_tool_y| P95 stays under the 10.0 mm gate."""

    @classmethod
    def setUpClass(cls):
        cls.audit = _audit()

    def test_p95_7_5mm_n10_passes(self):
        v = self.audit.direct_gate_verdict([7.5] * 10)
        self.assertTrue(v["pass"], v)
        self.assertEqual(v["verdict"], "DIRECT_GATE: PASS")
        self.assertAlmostEqual(v["p95_mm"], 7.5, places=6)

    def test_p95_14_2mm_holds(self):
        v = self.audit.direct_gate_verdict([14.2] * 10)
        self.assertFalse(v["pass"], v)
        self.assertIn("HOLD", v["verdict"])

    def test_below_min_n_holds(self):
        v = self.audit.direct_gate_verdict([1.0] * 9)
        self.assertFalse(v["pass"], v)
        self.assertIn("HOLD", v["verdict"])

    def test_empty_holds(self):
        v = self.audit.direct_gate_verdict([])
        self.assertFalse(v["pass"], v)

    def test_report_b_gate_line_uses_verdict(self):
        # Sanity: report_b's verdict object is the same direct_gate_verdict
        # rule (dy list empty on synthetic dirs -> HOLD).
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            rep = self.audit.report_b(Path(td), [])
            self.assertIn("HOLD", rep["verdict"]["verdict"])


if __name__ == "__main__":
    unittest.main()
