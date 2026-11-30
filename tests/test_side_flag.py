"""Offline tests for main.py --side / --side-bias (GRASP_SIDE_FLAG_SWE).

Layers covered:
  * config: presets.prefer_side override in memory, yaml untouched, bias only
    amplifies tilt_pref, bias bounds / standalone use rejected;
  * §2 startup gates: every refusal exits 2 before ANY hardware init;
  * §3-§5 per-candidate gates (utils.side_gates.check_side_candidate) with a
    stub planner: per-sample clearance elimination, lift pre-verification,
    opening margin, grip-height band, template branch limit, joint margin;
  * §6 side_confirm_prompt: y/Enter confirm, everything else aborts;
  * §7 side_fallback top/reject through the real select_attitude_grasp on
    the RS URDF (same harness as tests/test_attitude_select.py).

Run: python -m unittest tests/test_side_flag.py
"""

import importlib.util
import io
import math
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np
import yaml

GRASP_ROOT = Path(__file__).resolve().parents[1] / "reference" / "reBot-DevArm-Grasp"
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GRASP_ROOT))
sys.path.insert(0, str(GRASP_ROOT.parent / "reBotArm_control_py"))
spec = importlib.util.spec_from_file_location("grasp_main_side", GRASP_ROOT / "scripts" / "main.py")
main = importlib.util.module_from_spec(spec)
spec.loader.exec_module(main)

from utils.attitude_candidates import (  # noqa: E402
    AttitudeCandidate, AttitudeConfig, CandidateResult, apply_side_preset,
    parse_attitude_config, select_attitude_grasp,
)
from utils.camera_utils import load_config  # noqa: E402
from utils.side_gates import (  # noqa: E402
    SideGateEnv, check_side_candidate, densify_joint_samples,
    geodesic_q_samples, side_confirm_prompt,
)
from utils.transforms import pose6d_to_mat4  # noqa: E402
from utils.ordinary_grasp import GraspPose  # noqa: E402
from utils.motion_trace import MotionTrace, load_trace  # noqa: E402
from utils import grasp_flow as _gf  # noqa: E402
import utils.base_frame_grasp as _bfg  # noqa: E402
import utils.estop as _estop_mod  # noqa: E402
from utils.estop import EStopAbort  # noqa: E402
import json  # noqa: E402
from contextlib import ExitStack  # noqa: E402

_mtr_spec = importlib.util.spec_from_file_location(
    "motion_trace_report_side", GRASP_ROOT / "scripts" / "analysis" / "motion_trace_report.py")
_mtr = importlib.util.module_from_spec(_mtr_spec)
_mtr_spec.loader.exec_module(_mtr)

W_TOP = {
    "tilt_pref": 1.0, "wrist_twist": 0.0, "branch": 0.0, "path": 0.0,
    "margin_pen": 0.0, "sing_pen": 0.0, "clear_pen": 0.0, "opening_pen": 0.0,
    "radial_align": 0.0,
}
W_SIDE = {
    "tilt_pref": -1.0, "wrist_twist": 0.2, "branch": 0.3, "path": 0.1,
    "margin_pen": 0.3, "sing_pen": 0.2, "clear_pen": 0.1, "opening_pen": 0.3,
    "radial_align": -0.25,
}


def _grasp_cfg(fht=0.010, preset=None):
    return {
        "attitude_select": {
            "mode": "legacy",
            "weights": dict(W_TOP),
            "presets": {"prefer_side": dict(W_SIDE if preset is None else preset)},
            "finger_half_thickness_m": fht,
        }
    }


def _side_yaml(fht, *, beyond=0.02, smooth=True, monitor=True, grasp_extra=None,
               robot_extra=None, estop_extra=None):
    grasp = _grasp_cfg(fht=fht)
    grasp.update({
        "fingertip_beyond_tcp_m": beyond,
        "pregrasp_offset_m": 0.08,
        "insertion_depth_m": 0.026,
        "table_z_m": 0.0,
        "min_base_z_m": -0.01,
        "fingertip_clearance_m": 0.005,
        "finger_half_span_m": 0.04,
        "approach_mode": "steepest",
        "measure_mode": "top_surface",
        "steepest_max_tilt_deg": 40.0,
        "steepest_step_deg": 5.0,
        "steepest_square_ratio": 1.3,
        "steepest_max_open_m": 0.075,
        "max_reach_m": 0.6,
        "ik_candidates": {},
    })
    if grasp_extra:
        grasp.update(grasp_extra)
    robot = {"motion_smoothing": {"enabled": smooth},
             "ready_pose": {"x": 0.21, "y": -0.21, "z": 0.3, "pitch": 0.7,
                            "yaw": -0.785, "duration": 3.0}}
    if robot_extra:
        robot.update(robot_extra)
    estop = {"monitor": {"enabled": monitor}}
    if estop_extra:
        estop.update(estop_extra)
    return {"grasp_pipeline": {"grasp": grasp},
            "robot": robot, "estop": estop,
            "camera": {"type": "fake"}}


def _run_main(argv):
    buf = io.StringIO()
    prev_j1cfg = _gf._J1LEAD_CFG
    prev_vis = _bfg._USE_CPP_VISION
    try:
        with mock.patch.object(sys, "argv", argv), redirect_stdout(buf):
            rc = main.main()
    finally:
        _gf._J1LEAD_CFG = prev_j1cfg
        _bfg.set_cpp_vision_enabled(prev_vis)
    return rc, buf.getvalue()


class SideOverrideTests(unittest.TestCase):
    def test_side_overrides_cfg_and_leaves_yaml_untouched(self):
        gcfg = _grasp_cfg()
        apply_side_preset(gcfg)
        asel = gcfg["attitude_select"]
        self.assertEqual(asel["mode"], "scored")
        self.assertEqual(asel["weights"], W_SIDE)
        self.assertEqual(asel["presets"]["prefer_side"], W_SIDE)
        parsed = parse_attitude_config(gcfg)
        self.assertEqual(parsed.mode, "scored")
        self.assertEqual(parsed.weights, W_SIDE)
        self.assertEqual(parsed.finger_half_thickness_m, 0.010)
        self.assertTrue(parsed.side_confirm)
        self.assertEqual(parsed.side_fallback, "top")
        self.assertIsNone(parsed.side_extra_clearance_m)

        with tempfile.TemporaryDirectory() as tmp:
            yp = Path(tmp) / "side.yaml"
            yp.write_text(yaml.safe_dump(_side_yaml(0.010)), encoding="utf-8")
            before = yp.read_bytes()
            cfg = load_config(yp)
            apply_side_preset(cfg["grasp_pipeline"]["grasp"])
            self.assertEqual(yp.read_bytes(), before)
            reloaded = load_config(yp)
            self.assertEqual(
                reloaded["grasp_pipeline"]["grasp"]["attitude_select"]["mode"], "legacy")

    def test_side_bias_amplifies_only_tilt_pref(self):
        gcfg = _grasp_cfg()
        apply_side_preset(gcfg, bias=2.5)
        w = gcfg["attitude_select"]["weights"]
        self.assertAlmostEqual(w["tilt_pref"], W_SIDE["tilt_pref"] * 2.5)
        for k, v in W_SIDE.items():
            if k != "tilt_pref":
                self.assertEqual(w[k], v, f"{k} must keep preset value")
        # the preset itself is not rewritten
        self.assertEqual(gcfg["attitude_select"]["presets"]["prefer_side"]["tilt_pref"], -1.0)
        parsed = parse_attitude_config(gcfg)
        self.assertAlmostEqual(parsed.weights["tilt_pref"], -2.5)

    def test_side_bias_bounds_and_bad_values(self):
        for bad in (-0.1, 5.1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                apply_side_preset(_grasp_cfg(), bias=bad)
        # bias=0 and 5 are the inclusive bounds — both legal
        apply_side_preset(_grasp_cfg(), bias=0.0)
        apply_side_preset(_grasp_cfg(), bias=5.0)

    def test_side_bias_cli_rejected(self):
        # 20261128-01: fused default rejects --side-bias without explicit
        # --side at argparse time (SystemExit); --legacy keeps the old
        # prepare_live_startup gate.
        rc, out = _run_main(["main.py", "--legacy", "--side-bias", "2.0"])
        self.assertEqual(rc, 2)
        self.assertIn("--side", out)
        for bad in ("-0.5", "9"):
            rc, out = _run_main(["main.py", "--side", "--side-bias", bad])
            self.assertEqual(rc, 2, f"bias {bad} must exit 2")
            self.assertIn("side-bias", out)

    def test_missing_preset_or_bad_weights_raise(self):
        gcfg = _grasp_cfg()
        del gcfg["attitude_select"]["presets"]["prefer_side"]
        with self.assertRaises(ValueError):
            apply_side_preset(gcfg)
        bad = _grasp_cfg(preset={"tilt_pref": -1.0})
        with self.assertRaises(ValueError):
            apply_side_preset(bad)
        self.assertEqual(bad["attitude_select"]["mode"], "legacy")

    def test_side_field_parse_validation(self):
        g = _grasp_cfg()
        g["attitude_select"]["mode"] = "scored"
        g["attitude_select"]["side_fallback"] = "bogus"
        with self.assertRaises(ValueError):
            parse_attitude_config(g)
        g["attitude_select"]["side_fallback"] = None
        with self.assertRaises(ValueError):
            parse_attitude_config(g)
        g["attitude_select"]["side_confirm"] = "yes"
        with self.assertRaises(ValueError):
            parse_attitude_config(g)
        g["attitude_select"]["side_extra_clearance_m"] = -0.01
        with self.assertRaises(ValueError):
            parse_attitude_config(g)
        g["attitude_select"]["side_extra_clearance_m"] = 0.004
        g["attitude_select"]["side_confirm"] = False
        g["attitude_select"]["side_fallback"] = "reject"
        p = parse_attitude_config(g)
        self.assertEqual(p.side_extra_clearance_m, 0.004)
        self.assertFalse(p.side_confirm)
        self.assertEqual(p.side_fallback, "reject")


class StartupGateTests(unittest.TestCase):
    """§2: every gate prints a reason and exits 2 before cam/robot init."""

    def _assert_gate(self, argv, yaml_dict, needle):
        with tempfile.TemporaryDirectory() as tmp:
            yp = Path(tmp) / "g.yaml"
            yp.write_text(yaml.safe_dump(yaml_dict), encoding="utf-8")
            cam = mock.Mock()
            drv = mock.Mock()
            with mock.patch.object(main, "make_camera", return_value=cam) as mc, \
                    mock.patch.object(main, "GraspDriver", drv):
                rc, out = _run_main(argv + ["--config", str(yp)])
            self.assertEqual(rc, 2, f"expected exit 2, got {rc}:\n{out}")
            self.assertIn(needle, out)
            mc.assert_not_called()
            drv.assert_not_called()

    def test_fht_null_exits_2_before_hardware(self):
        self._assert_gate(["main.py", "--side"], _side_yaml(None),
                          "finger_half_thickness_m")

    def test_beyond_tcp_zero_exits_2(self):
        self._assert_gate(["main.py", "--side"], _side_yaml(0.010, beyond=0.0),
                          "fingertip_beyond_tcp_m")

    def test_side_no_estop_exits_2(self):
        self._assert_gate(["main.py", "--side", "--no-estop"], _side_yaml(0.010),
                          "--no-estop")

    def test_smoothing_disabled_exits_2(self):
        self._assert_gate(["main.py", "--side"], _side_yaml(0.010, smooth=False),
                          "motion_smoothing")

    def test_monitor_disabled_exits_2(self):
        self._assert_gate(["main.py", "--side"], _side_yaml(0.010, monitor=False),
                          "estop.monitor")

    def test_side_ik_exits_2(self):
        from contextlib import redirect_stderr
        err = io.StringIO()
        with redirect_stderr(err), self.assertRaises(SystemExit) as cm:
            _run_main(["main.py", "--side", "--IK"])
        self.assertEqual(cm.exception.code, 2)
        self.assertIn("--IK", err.getvalue())

    def test_missing_preset_exits_2(self):
        yd = _side_yaml(0.010)
        yd["grasp_pipeline"]["grasp"]["attitude_select"]["presets"] = {}
        self._assert_gate(["main.py", "--side"], yd, "prefer_side")

    def test_require_evdev_on_side_exits_2(self):
        """2026-11-22 --side S6 task book T1: estop.require_evdev_on_side=true
        + no readable /dev/input keyboard node -> exit 2 BEFORE cam/driver."""
        yd = _side_yaml(0.010, estop_extra={"require_evdev_on_side": True})
        with mock.patch.object(_estop_mod, "_keyboard_event_nodes",
                               return_value=[]):
            self._assert_gate(["main.py", "--side"], yd,
                              "require_evdev_on_side")

    def test_require_evdev_on_side_readable_node_passes(self):
        """A readable keyboard node clears the gate — the run continues past
        the §2 checks (later hardware init still fails offline, but never on
        the evdev gate)."""
        yd = _side_yaml(0.010, estop_extra={"require_evdev_on_side": True})
        with tempfile.TemporaryDirectory() as tmp:
            yp = Path(tmp) / "ok.yaml"
            yp.write_text(yaml.safe_dump(yd), encoding="utf-8")
            buf = io.StringIO()
            cam = mock.Mock()
            cam.open.side_effect = RuntimeError("offline")
            prev_j1cfg = _gf._J1LEAD_CFG
            prev_vis = _bfg._USE_CPP_VISION
            try:
                with mock.patch.object(
                        _estop_mod, "_keyboard_event_nodes",
                        return_value=["/etc/hostname"]), \
                        mock.patch.object(
                            sys, "argv",
                            ["main.py", "--side", "--config", str(yp)]), \
                        mock.patch.object(main, "make_camera",
                                          return_value=cam), \
                        mock.patch.object(main, "GraspDriver", mock.Mock()), \
                        redirect_stdout(buf):
                    try:
                        main.main()
                    except Exception:
                        pass
            finally:
                _gf._J1LEAD_CFG = prev_j1cfg
                _bfg.set_cpp_vision_enabled(prev_vis)
            out = buf.getvalue()
            self.assertNotIn("estop.require_evdev_on_side is true", out)

    def test_all_gates_pass_reaches_banner(self):
        """Positive control: a complete yaml passes every §2 gate — the
        横向偏好 banner prints before hardware init fails offline."""
        with tempfile.TemporaryDirectory() as tmp:
            yp = Path(tmp) / "ok.yaml"
            yp.write_text(yaml.safe_dump(_side_yaml(0.010)), encoding="utf-8")
            buf = io.StringIO()
            cam = mock.Mock()
            cam.open.side_effect = RuntimeError("offline")
            prev_j1cfg = _gf._J1LEAD_CFG
            prev_vis = _bfg._USE_CPP_VISION
            try:
                with mock.patch.object(sys, "argv",
                                       ["main.py", "--side", "--config", str(yp)]), \
                        mock.patch.object(main, "make_camera", return_value=cam), \
                        mock.patch.object(main, "GraspDriver", mock.Mock()), \
                        redirect_stdout(buf):
                    try:
                        main.main()
                    except Exception:
                        pass
            finally:
                _gf._J1LEAD_CFG = prev_j1cfg
                _bfg.set_cpp_vision_enabled(prev_vis)
            out = buf.getvalue()
            self.assertIn("横向偏好已开启 preset=prefer_side bias=1", out)
            self.assertNotIn("[Error] --side", out)


# ---------------------------------------------------------------------------
# §3-§5 gate-logic tests — stub planner, synthetic candidate/result/context
# ---------------------------------------------------------------------------

class _StubLim:
    finger_clearance_m = 0.005
    body_clearance_m = 0.02


class StubPlanner:
    """Minimal ArmPlanner stand-in: check_points/margin_deg/table_z_fn plus
    an optional per-q finger/body clearance function for gate tests."""

    def __init__(self, finger_fn=None, body_fn=None, margin_deg=30.0):
        self.lim = _StubLim()
        self.table_z_fn = lambda x, y: 0.0
        self._finger_fn = finger_fn or (lambda q: 0.05)
        self._body_fn = body_fn or (lambda q: 0.05)
        self._margin = margin_deg
        self.collision_modes = []

    def check_points(self, q):
        return {"finger": float(self._finger_fn(q)),
                "body": float(self._body_fn(q)),
                "camera": 0.05}

    def margin_deg(self, q):
        return float(self._margin)

    def check_collision_traj(self, pts, scene, block_mode="none", step_deg=None):
        self.collision_modes.append(block_mode)
        return True, {"checked": int(len(pts))}


def _ik_map(T, q):
    """Deterministic fake IK: joint0 tracks TCP height so mid-leg samples
    sweep a controllable range (chaining in geodesic_q_samples is ignored —
    the mapping is absolute per T)."""
    out = np.zeros(6)
    out[0] = 2.0 * float(T[2, 3])
    return out


def _ik_none(T, q):
    return None


def _side_env(planner=None, **kw):
    base = dict(
        planner=planner if planner is not None else StubPlanner(),
        lift_ik_check=_ik_map,
        collision_enabled=False,
        ik_margin_deg=10.0,
        extra_clearance_m=None,
        wrap_margin_m=0.004,
        max_open_m=0.075,
        max_lift_m=0.08,
        min_lift_m=0.02,
        lift_step_m=0.01,
    )
    base.update(kw)
    return SideGateEnv(**base)


def _ctx(**kw):
    base = dict(
        table_z_fn=lambda x, y: 0.0,
        z_top=0.05,
        fingertip_clearance_m=0.005,
        block_frame=None,
        grasp=types.SimpleNamespace(jaw_width_m=0.035, object_length_m=0.067),
        max_joint_vel=0.9,
        finger=types.SimpleNamespace(
            points_local=lambda: np.zeros((4, 3))),
    )
    base.update(kw)
    return types.SimpleNamespace(**base)


def _att_cfg(**kw):
    base = dict(finger_half_thickness_m=0.008, ik_margin_deg=10.0)
    base.update(kw)
    return types.SimpleNamespace(**base)


def _side_candidate(**kw):
    T_g = pose6d_to_mat4(0.30, -0.10, 0.03, 0.0, 1.2, -0.5)
    T_pre = pose6d_to_mat4(0.30, -0.10, 0.11, 0.0, 1.2, -0.5)
    base = dict(
        source="steepest", source_kind="steepest", variant_key="v1", order=0,
        family="side", tilt_deg=70.0, heading_offset_deg=0.0,
        open_axis="short", dir_label="outward",
        T_grasp=T_g, T_pre=T_pre, prior_q=None,
        pregrasp_offset_m=0.08, pre_min_m=0.08, pose_info={},
    )
    base.update(kw)
    return AttitudeCandidate(**base)


def _side_res(cand=None, **kw):
    cand = cand if cand is not None else _side_candidate()
    res = CandidateResult(cand=cand, feasible=True,
                          q_pre=np.zeros(6), q_g=np.full(6, 0.1),
                          T_pre_used=cand.T_pre)
    res.__dict__.update({k: v for k, v in kw.items()})
    return res


KIN = types.SimpleNamespace(
    fk=lambda q: pose6d_to_mat4(0.30, -0.10, 0.05, 0.0, 1.2, -0.5),
    lo=np.full(6, -3.0), hi=np.full(6, 3.0),
    sv_min=lambda q: 0.2)
Q_SEED = np.zeros(6)


class SideGateLogicTests(unittest.TestCase):
    def _check(self, res=None, env=None, ctx=None, att=None, ik=None):
        return check_side_candidate(
            res if res is not None else _side_res(),
            ctx if ctx is not None else _ctx(),
            att if att is not None else _att_cfg(),
            env if env is not None else _side_env(),
            ik_check=ik if ik is not None else _ik_map,
            q_seed=Q_SEED, kin=KIN)

    def test_clean_candidate_passes_and_reports_legs(self):
        v = self._check()
        self.assertTrue(v["ok"], v.get("dead_reason"))
        legs = v["detail"]["legs"]
        self.assertEqual(set(legs), {"to_pregrasp", "pregrasp_to_grasp",
                                     "post_grasp_lift"})
        self.assertIsNotNone(v["detail"]["lift_dz_m"])
        self.assertGreater(v["detail"]["min_joint_margin_deg"], 0)

    def test_per_sample_clearance_eliminates(self):
        """Endpoints feasible, a MID-leg sample below threshold -> dead.
        q[0]=2*z sweeps 0.10->0.22->0.06->0.22 across the legs; flag the
        (0.12,0.20) band so only interior samples violate."""
        planner = StubPlanner(
            finger_fn=lambda q: -0.02 if 0.12 < q[0] < 0.20 else 0.05)
        v = self._check(env=_side_env(planner=planner))
        self.assertFalse(v["ok"])
        self.assertEqual(v["dead_stage"], "side_clearance")
        self.assertIn("finger", v["dead_reason"])

    def test_extra_clearance_margin_eliminates(self):
        """side_extra_clearance_m adds to the thresholds: 4 mm finger
        clearance passes at extra=None but fails with extra=0.037."""
        planner = StubPlanner(finger_fn=lambda q: 0.009)  # 9 mm > 5 mm base
        ok_env = _side_env(planner=planner, extra_clearance_m=None)
        self.assertTrue(self._check(env=ok_env)["ok"])
        bad_env = _side_env(planner=planner, extra_clearance_m=0.037)
        v = self._check(env=bad_env)
        self.assertFalse(v["ok"])
        self.assertEqual(v["dead_stage"], "side_clearance")

    def test_lift_preverify_rejects_when_no_dz(self):
        env = _side_env(lift_ik_check=_ik_none)
        v = self._check(env=env)
        self.assertFalse(v["ok"])
        self.assertEqual(v["dead_stage"], "side_lift")

    def test_opening_margin_rejects(self):
        cand = _side_candidate(open_axis="long")
        ctx = _ctx(grasp=types.SimpleNamespace(
            jaw_width_m=0.035, object_length_m=0.12))
        v = self._check(res=_side_res(cand), ctx=ctx)
        self.assertFalse(v["ok"])
        self.assertEqual(v["dead_stage"], "side_opening")

    def test_grip_height_band_rejects(self):
        cand = _side_candidate(T_grasp=pose6d_to_mat4(
            0.30, -0.10, 0.06, 0.0, 1.2, -0.5))  # above block top 0.05
        v = self._check(res=_side_res(cand))
        self.assertFalse(v["ok"])
        self.assertEqual(v["dead_stage"], "side_grip_height")

    def test_branch_limit_rejects_template(self):
        tpl = types.SimpleNamespace(jaw_axis="short")
        cand = _side_candidate(source="side_short", source_kind="template",
                               prior_q=np.zeros(6), template=tpl)
        res = _side_res(cand, q_g=np.full(6, 1.0))  # ~57 deg > 45 deg tol
        v = self._check(res=res)
        self.assertFalse(v["ok"])
        self.assertEqual(v["dead_stage"], "side_branch")
        # diagnostics: signed per-joint deltas (ik_plan dq_vs_taught_deg
        # name) + the dead reason names the worst joint. J1 is exempt from
        # the gate (azimuth, not branch) — with every joint off the argmax
        # lands on J2 and the reason still reports the exempt J1 delta.
        dq = v["detail"].get("dq_vs_taught_deg")
        self.assertIsNotNone(dq)
        self.assertEqual(len(dq), 6)
        for d in dq:
            self.assertAlmostEqual(d, 57.3, places=0)
        self.assertIn("J2", v["dead_reason"])
        self.assertIn("+57.3", v["dead_reason"])
        self.assertIn("exempt", v["dead_reason"])

    def test_branch_j1_exempt_but_tail_checked(self):
        """J1-only mismatch passes the gate (azimuth vs branch); any
        J2..J6 joint over branch_tol_deg still kills the candidate."""
        tpl = types.SimpleNamespace(jaw_axis="short")
        cand = _side_candidate(source="side_short", source_kind="template",
                               prior_q=np.zeros(6), template=tpl)
        # J1 90 deg off, J2..J6 near taught -> passes side_branch
        q_g = np.zeros(6)
        q_g[0] = math.radians(90.0)
        q_g[1:] = 0.05
        res = _side_res(cand, q_g=q_g)
        v = self._check(res=res)
        self.assertTrue(v["ok"], v.get("dead_reason"))
        # same candidate with J2 also 90 deg off -> still dies, reason names J2
        q_g2 = q_g.copy()
        q_g2[1] = math.radians(90.0)
        v2 = self._check(res=_side_res(cand, q_g=q_g2))
        self.assertFalse(v2["ok"])
        self.assertEqual(v2["dead_stage"], "side_branch")
        self.assertIn("J2", v2["dead_reason"])
        self.assertIn("exempt", v2["dead_reason"])

    def test_joint_margin_rejects(self):
        env = _side_env(planner=StubPlanner(margin_deg=5.0))
        v = self._check(env=env)
        self.assertFalse(v["ok"])
        self.assertEqual(v["dead_stage"], "side_margin")

    def test_missing_planner_fails_closed(self):
        env = _side_env(planner=None)
        env.planner = None
        env.planner_error = "no model"
        v = self._check(env=env)
        self.assertFalse(v["ok"])
        self.assertEqual(v["dead_stage"], "side_planner")

    def test_collision_hit_rejects(self):
        planner = StubPlanner()
        calls = {"n": 0}

        def _hit(pts, scene, block_mode="none", step_deg=None):
            calls["n"] += 1
            planner.collision_modes.append(block_mode)
            # pass legs 1-2, hit on the lift leg -> all three modes seen
            return calls["n"] < 3, {"checked": 5,
                                    "hits": ["link3<->block @sample2"]}
        planner.check_collision_traj = _hit
        env = _side_env(planner=planner, collision_enabled=True)
        v = self._check(env=env)
        self.assertFalse(v["ok"])
        self.assertEqual(v["dead_stage"], "side_collision")
        # block-mode convention: approach leg 'no_fingers', descend leg
        # 'all', lift leg 'none' — asserted in leg order.
        self.assertEqual(planner.collision_modes, ["no_fingers", "all", "none"])

    def test_collision_unchecked_model_rejects(self):
        planner = StubPlanner()

        def _unavail(pts, scene, block_mode="none", step_deg=None):
            return True, {"checked": 0, "unchecked": True,
                          "skipped": "collision model unavailable: x"}
        planner.check_collision_traj = _unavail
        env = _side_env(planner=planner, collision_enabled=True)
        v = self._check(env=env)
        self.assertFalse(v["ok"])
        self.assertEqual(v["dead_stage"], "side_collision")

    def test_no_shrink_rule_for_lateral_templates(self):
        """§5: under --side a non-top template candidate must NOT shrink its
        pregrasp offset — full offset IK failure => pregrasp_ik death, not a
        shortened offset. Verified at validate_candidate level."""
        from utils.attitude_candidates import _pre_from_grasp, validate_candidate
        from utils.ik_plan import ScorePolicy

        T_g = pose6d_to_mat4(0.30, -0.10, 0.03, 0.0, 1.2, -0.5)
        tpl = types.SimpleNamespace(jaw_axis="short")
        cand = _side_candidate(
            source="side_short", source_kind="template",
            T_pre=_pre_from_grasp(T_g, 0.08),
            pregrasp_offset_m=0.08, pre_min_m=0.03, template=tpl)
        ctx = _ctx()
        att = AttitudeConfig(mode="scored", finger_half_thickness_m=0.008)

        def ik(T, q):
            # nominal back-off (T z≈0.105) fails; a shrunk one (z<=0.10) works
            return None if float(T[2, 3]) >= 0.102 else np.zeros(6)

        # without side: the shrink loop finds a shorter offset -> feasible
        res_plain = validate_candidate(
            cand, ctx, att, ik_check=ik, q_seed=Q_SEED, kin=KIN,
            policy=ScorePolicy(), side=None)
        # with side: lateral candidate may not shrink -> pregrasp_ik death
        res_side = validate_candidate(
            cand, ctx, att, ik_check=ik, q_seed=Q_SEED, kin=KIN,
            policy=ScorePolicy(), side=_side_env())
        self.assertTrue(res_plain.feasible,
                        f"plain run should pass via shrink, got "
                        f"{res_plain.dead_stage}: {res_plain.dead_reason}")
        self.assertLess(res_plain.pregrasp_offset_used_m,
                        cand.pregrasp_offset_m)
        self.assertFalse(res_side.feasible)
        self.assertEqual(res_side.dead_stage, "pregrasp_ik")


class SidePathPreJointTests(unittest.TestCase):
    """2026-11-22 task book T4 (P4, the 0.49 m mid-range replay): under
    --side a non-top winner executes observe->pregrasp as the joint-space
    _pregrasp_ptp leg, so path_pre must validate THAT leg — not the
    Cartesian 20-pt geodesic that killed the candidate at observe
    J3=7.7 deg while the joint replay passes the full 2.00 s leg."""

    def _att(self):
        return AttitudeConfig(mode="scored", finger_half_thickness_m=0.008)

    def _run(self, cand, side, q_seed):
        """validate_candidate with a BROKEN Cartesian geodesic and a
        passing joint min-jerk — routing decided by dead_stage/call counts."""
        import utils.attitude_candidates as ac
        from utils.attitude_candidates import validate_candidate
        from utils.ik_plan import ScorePolicy

        def fail_psd(ik_check, q0, T0, T1, **kw):
            return None, {"failed_sample": 0}

        def ok_psd_joint(q0, q1, **kw):
            return 2.0, {"duration_s": 2.0}

        with mock.patch.object(ac, "plan_safe_duration",
                               side_effect=fail_psd) as m_cart, \
                mock.patch.object(ac, "plan_safe_duration_joint",
                                  side_effect=ok_psd_joint) as m_jt:
            res = validate_candidate(
                cand, _ctx(), self._att(),
                ik_check=_ik_map, q_seed=q_seed, kin=KIN,
                policy=ScorePolicy(), side=side)
        return res, m_cart, m_jt

    def test_side_nontop_path_pre_survives_cartesian_death(self):
        # q_seed carries the measured observe seed: J3=7.7 deg (<10 deg
        # margin) — the 193209/193220 replay configuration.
        q_seed = np.array([0.0, 0.0, math.radians(7.7), 0.0, 0.0, 0.0])
        res, m_cart, m_jt = self._run(
            _side_candidate(), _side_env(), q_seed)
        # path_pre passed on the joint leg; only path_grasp (still
        # Cartesian, per spec) may now stop the candidate.
        self.assertNotEqual(res.dead_stage, "path_pre")
        self.assertEqual(res.dead_stage, "path_grasp")
        self.assertEqual(m_jt.call_count, 1,
                         "side non-top must validate path_pre via "
                         "plan_safe_duration_joint")

    def test_nontop_without_side_keeps_cartesian_path_pre(self):
        q_seed = np.array([0.0, 0.0, math.radians(7.7), 0.0, 0.0, 0.0])
        res, m_cart, m_jt = self._run(_side_candidate(), None, q_seed)
        self.assertEqual(res.dead_stage, "path_pre")
        self.assertEqual(m_jt.call_count, 0)

    def test_top_family_under_side_keeps_cartesian_path_pre(self):
        q_seed = np.array([0.0, 0.0, math.radians(7.7), 0.0, 0.0, 0.0])
        res, m_cart, m_jt = self._run(
            _side_candidate(family="top", tilt_deg=0.0), _side_env(), q_seed)
        self.assertEqual(res.dead_stage, "path_pre")
        self.assertEqual(m_jt.call_count, 0)


class EffectiveObserveTiltTests(unittest.TestCase):
    """2026-11-22 task book T5 (P5): reach-adaptive side-observe tilt —
    short reach observes straight down (squint pose fails IK), far reach
    keeps the full configured tilt, linear ramp in between."""

    def _tilt(self, cfg, reach, family=None):
        return main._effective_side_observe_tilt(cfg, reach, winner_family=family)

    def test_spec_values(self):
        self.assertEqual(self._tilt(35.0, 0.38), 0.0)
        self.assertAlmostEqual(self._tilt(35.0, 0.47), 17.5)
        self.assertEqual(self._tilt(35.0, 0.58), 35.0)
        self.assertEqual(self._tilt(35.0, 0.60, family="top"), 0.0)

    def test_boundaries(self):
        self.assertEqual(self._tilt(35.0, 0.42), 0.0)
        self.assertEqual(self._tilt(35.0, 0.52), 35.0)
        self.assertAlmostEqual(self._tilt(35.0, 0.52 - 1e-9), 35.0, places=6)

    def test_passthrough(self):
        self.assertIsNone(self._tilt(None, 0.60))
        self.assertEqual(self._tilt(0.0, 0.60), 0.0)
        self.assertEqual(self._tilt(-5.0, 0.60), -5.0)


class GeodesicSamplingTests(unittest.TestCase):
    def test_geodesic_samples_count_and_densify_step(self):
        qs = geodesic_q_samples(_ik_map, Q_SEED,
                                pose6d_to_mat4(0, 0, 0.05, 0, 0, 0),
                                pose6d_to_mat4(0, 0, 0.15, 0, 0, 0))
        self.assertIsNotNone(qs)
        self.assertEqual(len(qs), 20)
        dense = densify_joint_samples(qs)
        diffs = np.abs(np.diff(dense, axis=0))
        self.assertLessEqual(float(diffs.max()), math.radians(2.0) + 1e-9)

    def test_geodesic_samples_ik_failure_returns_none(self):
        out = geodesic_q_samples(_ik_none, Q_SEED,
                                 pose6d_to_mat4(0, 0, 0, 0, 0, 0),
                                 pose6d_to_mat4(0, 0, 1, 0, 0, 0))
        self.assertIsNone(out)


class SideConfirmTests(unittest.TestCase):
    def _prompt(self, **kw):
        lines = ["[Side] test summary"]
        base = dict(line_poll=lambda: "y\n", key_poll=lambda: -1,
                    estop_check=None, log=lambda *a, **k: None)
        base.update(kw)
        return side_confirm_prompt(lines, **base)

    def test_terminal_y_confirms(self):
        self.assertEqual(self._prompt(line_poll=lambda: "y\n"), "confirm")
        self.assertEqual(self._prompt(line_poll=lambda: "YES\n"), "confirm")

    def test_window_enter_confirms(self):
        self.assertEqual(self._prompt(key_poll=lambda: 13, line_poll=lambda: None),
                         "confirm")
        self.assertEqual(self._prompt(key_poll=lambda: ord("Y"), line_poll=lambda: None),
                         "confirm")

    def test_other_inputs_abort(self):
        for line in ("n\n", "q\n", "\n", "maybe\n"):
            self.assertEqual(self._prompt(line_poll=lambda line=line: line),
                             "abort", f"line {line!r} must abort")
        for key in (27, ord("n"), ord(" "), ord("q")):
            self.assertEqual(self._prompt(key_poll=lambda key=key: key,
                                          line_poll=lambda: None),
                             "abort", f"key {key} must abort")

    def test_eof_stdin_aborts(self):
        self.assertEqual(self._prompt(line_poll=lambda: ""), "abort")

    def test_estop_propagates(self):
        from utils.estop import EStopAbort

        def _boom():
            raise EStopAbort("latched")
        with self.assertRaises(EStopAbort):
            self._prompt(estop_check=_boom)

    def test_ctrl_c_aborts(self):
        def _ki():
            raise KeyboardInterrupt
        self.assertEqual(self._prompt(key_poll=_ki, line_poll=lambda: None),
                         "abort")


# ---------------------------------------------------------------------------
# §7 side_fallback through the real select_attitude_grasp (RS URDF offline)
# ---------------------------------------------------------------------------

try:
    from utils.base_frame_grasp import build_base_frame_grasp  # noqa: F401
    from utils.grasp_flow import _ik_chain_for_plan  # noqa: F401
    from utils.attitude_candidates import kinematics_for as _kg  # noqa: F401
    _HAS_PIN = True
except Exception:
    _HAS_PIN = False

BLOCK_Z_M = 0.035
READY_CFG = {"x": 0.212132, "y": -0.212132, "z": 0.3,
             "roll": 0.0, "pitch": 0.7, "yaw": -0.7853981634}

_CFG = None
_GCFG = None
_IK_CFG = None
_KIN = None
_IK = None
_QSEED = None


def _setup():
    global _CFG, _GCFG, _IK_CFG, _KIN, _IK, _QSEED
    if _CFG is not None:
        return
    _CFG = load_config(GRASP_ROOT / "config" / "default.yaml")
    _GCFG = dict(_CFG["grasp_pipeline"]["grasp"])
    _IK_CFG = dict(_GCFG.get("ik_candidates") or {})
    from utils.attitude_candidates import kinematics_for
    _KIN = kinematics_for()
    _IK, _QSEED = _ik_chain_for_plan(None, READY_CFG,
                                   min_joint_margin_rad=math.radians(10.0))


def _make_block_detection(*a, **kw):
    from scripts.checks.ik_steepest_offline_check import _make_block_detection as fn
    return fn(*a, **kw)


def _att_scored(**kw):
    base = dict(
        mode="scored", side_min_tilt_deg=60.0, ik_margin_deg=10.0,
        param_sweep=None, weights=dict(W_SIDE), presets={},
        finger_half_thickness_m=0.008, servo_non_top=False,
        failed_mode="penalize", failed_penalty=5.0, sv_ref=0.15,
        top_k_report=8, post_grasp_lift=True,
        side_extra_clearance_m=None, side_confirm=True, side_fallback="top")
    base.update(kw)
    return AttitudeConfig(**base)


def _select_side_cell(reach=0.45, az=0.0, orient=0.0, att=None, side=None):
    """Run select_attitude_grasp on a synthetic block with the --side env.
    ``side=None`` -> plain scored (control); a SideGateEnv -> gates on."""
    _setup()
    p = np.array([reach * math.cos(math.radians(az)),
                  reach * math.sin(math.radians(az)), BLOCK_Z_M])
    azr = math.radians(az)
    psi = math.atan2(math.cos(azr), -math.sin(azr)) + math.radians(orient)
    short = np.array([math.cos(psi), math.sin(psi), 0.0])
    grasp, depth, K, T_cb = _make_block_detection(
        p, short_dir_xy=short, jaw_width_m=0.035, object_length_m=0.067)
    return select_attitude_grasp(
        grasp, depth, K, T_cb,
        table_z_fn=lambda x, y: 0.0,
        ik_check=_IK, q_seed=_QSEED, kin=_KIN,
        att_cfg=att if att is not None else _att_scored(),
        grasp_cfg=_GCFG, ik_cfg=_IK_CFG,
        max_joint_vel=0.9, log=lambda *a, **k: None,
        measure_mode="center_pixel",
        pregrasp_offset_m=0.08, insertion_depth_m=0.026,
        table_z_m=0.0, min_base_z_m=-0.01, fingertip_clearance_m=0.005,
        top_band_m=0.008, erode_px=3, min_cloud_points=30,
        steepest_max_tilt_deg=40.0, steepest_step_deg=5.0,
        steepest_square_ratio=1.3, steepest_max_open_m=0.075,
        fingertip_beyond_tcp_m=0.0, max_reach_m=0.0, side=side)


@unittest.skipUnless(_HAS_PIN, "pinocchio / reBotArm_control_py not importable")
class SideFallbackSelectTests(unittest.TestCase):
    """§7 end-to-end on the real URDF: a planner that fails clearance on
    EVERY non-top candidate leaves only top-family feasible -> fallback."""

    @classmethod
    def setUpClass(cls):
        _setup()

    def _dead_planner_env(self, fallback):
        planner = StubPlanner(
            finger_fn=lambda q: -0.05,   # every sample violates -> all non-top die
            body_fn=lambda q: 0.05)
        return _side_env(planner=planner, lift_ik_check=_ik_none), fallback

    def test_fallback_reject_skips_grasp(self):
        env, fb = self._dead_planner_env("reject")
        att = _att_scored(side_fallback="reject")
        g6, p6, info = _select_side_cell(att=att, side=env)
        self._assert_fallback(info, g6, p6, "reject")

    def test_fallback_top_returns_vertical_with_warn(self):
        env, fb = self._dead_planner_env("top")
        att = _att_scored(side_fallback="top")
        g6, p6, info = _select_side_cell(att=att, side=env)
        self._assert_fallback(info, g6, p6, "top")

    def _assert_fallback(self, info, g6, p6, mode):
        asel = info.get("attitude_select") or {}
        side_info = asel.get("side") or {}
        self.assertTrue(side_info.get("enabled"), "side block missing")
        self.assertEqual(side_info.get("side_fallback"), mode)
        if mode == "reject":
            self.assertIsNone(g6)
            self.assertIn("side_fallback", str(info.get("rejected", "")))
        else:
            # fell back to a feasible TOP candidate
            if g6 is not None:
                self.assertEqual(asel.get("family"), "top")
                self.assertEqual(side_info.get("fallback"), "top")
            else:
                # no feasible candidate at all in this cell — still honest
                self.assertIn("rejected", info)

    def test_working_planner_keeps_lateral_winner(self):
        """Control: clearance passes -> a non-top winner proceeds to the
        confirm stage (confirm_required flag set, gates recorded)."""
        env = _side_env(planner=StubPlanner(), lift_ik_check=_ik_map)
        g6, p6, info = _select_side_cell(side=env)
        asel = info.get("attitude_select") or {}
        side_info = asel.get("side") or {}
        self.assertTrue(side_info.get("enabled"))
        if asel.get("family") in ("oblique", "side"):
            self.assertTrue(side_info.get("confirm_required"))
            self.assertIn("winner_gates", side_info)
            self.assertIn("legs", side_info["winner_gates"])
        # top winner is also legal (weights decide); just assert the record
        self.assertIn("best_top_score", side_info)
        self.assertIn("best_side_score", side_info)


# ---------------------------------------------------------------------------
# --side --log unified info.json lifecycle (offline fakes, no hardware)
# ---------------------------------------------------------------------------

_SIDE_GRASP6D = (0.35, -0.15, 0.02, 0.0, 1.57079632679, 0.0)
_SIDE_PRE6D = (0.35, -0.15, 0.10, 0.0, 1.57079632679, 0.0)


def _side_bf_info():
    return {
        "attitude_select": {
            "family": "side", "source": "template", "tilt_deg": 30.0,
            "score": 0.42, "variant_key": "side_short",
            "side": {"confirm_required": True,
                     "winner_gates": {"legs": {}, "lift_dz_m": None},
                     "collision_status": "unchecked",
                     "collision_unchecked": True},
        },
        "measure": {"source": "top_surface"},
        "object_top_xyz_m": [0.35, -0.15, 0.05],
        "z_floor_table_m": 0.0,
        "calculated_grasp_z_m": 0.02,
        "z_clamped": False,
        "grasp6d": _SIDE_GRASP6D,
        "pregrasp6d": _SIDE_PRE6D,
        "rejected": None,
    }


def _fake_grasp_pose():
    return GraspPose(
        class_name="block", conf=0.9,
        bbox_xyxy=(100, 100, 220, 220), center_px=(160, 160),
        position=np.array([0.3, -0.1, 0.05], dtype=np.float64),
        rotation=np.eye(3), tcp_rotation=np.eye(3),
        jaw_width_m=0.04, object_length_m=0.08, angle_deg=10.0,
        rect_points=np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float),
        short_edge_points=np.array([[0, 0], [1, 0]], float),
        valid_depth_pixels=120,
        mask=np.zeros((480, 640), dtype=bool))


class _FakeCam:
    def __init__(self):
        self.K = np.array([[500.0, 0.0, 320.0],
                           [0.0, 500.0, 240.0],
                           [0.0, 0.0, 1.0]], dtype=np.float32)
        self._color = np.full((480, 640, 3), 127, dtype=np.uint8)
        self._depth = np.full((480, 640), 800, dtype=np.uint16)

    def open(self):
        pass

    def warm_up(self, n):
        pass

    def get_frame(self):
        return self._color, self._depth

    def close(self):
        pass


class _FakeYolo:
    def predict(self, *a, **k):
        return None


class _FakeCtrl:
    def __init__(self):
        self.calls = []
        self._q_target = np.zeros(6)
        self._send_thread = None
        self.rebotarm = mock.Mock()
        self.rebotarm.get_state.return_value = (
            np.zeros(7), np.zeros(7), np.zeros(7))

    def move_to_traj(self, *a, **k):
        self.calls.append(("move", a, k))
        return True


class _FakeDrv:
    def __init__(self, grasp_ok=True, estop_on_close=False, trace=None):
        self.calls = []
        self._model = types.SimpleNamespace(
            lowerPositionLimit=np.full(6, -2.8),
            upperPositionLimit=np.full(6, 2.8))
        self._trace = trace
        self._target_pos = 0.0
        self._state = "idle"
        self._grasp_result = None
        self._last_gripper_state = (0.04, 0.0, 0.3)
        self._tcp = pose6d_to_mat4(*_SIDE_GRASP6D)
        self._grasp_ok = grasp_ok
        self._estop_on_close = estop_on_close

    def start(self):
        pass

    def attach_teach_lock(self, s):
        pass

    def set_monitor_enabled(self, v):
        pass

    def open_gripper(self, *a):
        self.calls.append(("open",))

    def open_grasp(self):
        pass

    def grasp(self):
        self.calls.append(("close",))
        if self._estop_on_close:
            raise EStopAbort("test estop")
        self._grasp_result = self._grasp_ok
        return self._grasp_ok

    def rest_gripper(self):
        self.calls.append(("rest",))

    def release_gripper(self):
        self.calls.append(("release",))

    def get_tcp_pose(self):
        return self._tcp

    def get_gripper_state(self):
        return (0.02, 0.0, 0.4)


class _FakeEstop:
    def __init__(self):
        self.latched = False
        self.report = {"trigger_source": "test"}
        self.context = ""

    def status_text(self):
        return "E-STOP"

    def wait_finished(self, poll):
        pass

    def release(self, controller):
        return {"end_kind": "ready", "verified": True}

    def mark_rest(self, q):
        pass


class _FakeHotkeys:
    global_ok = True

    def stop(self):
        pass


def _side_env_stub():
    return types.SimpleNamespace(
        collision_status="disabled", planner=None,
        planner_error="offline test", extra_clearance_m=None)


def _run_side_main(tmp, *, log=True, confirm="confirm", grasp_ok=True,
                   estop_on_close=False, trace=False, grasp_extra=None,
                   sel_mock=None, prompt_mock=None, reobserve_mock=None,
                   extra_patches=None, out_mocks=None, argv_extra=None):
    """Drive main.main() through one --side G press with every hardware /
    vision / planning seam faked. Returns (rc, info_dict, info_paths, drv).

    ``grasp_extra`` merges into the grasp yaml section (e.g. reobserve);
    ``sel_mock``/``prompt_mock``/``reobserve_mock`` replace the default
    patch targets so a test can set side_effects and inspect call args;
    ``out_mocks`` receives those handles back."""
    yaml_path = tmp / "cfg.yaml"
    data = _side_yaml(fht=0.010, grasp_extra=grasp_extra)
    data["grasp_pipeline"]["grasp"]["attitude_select"]["post_grasp_lift"] = False
    data["calibration"] = {"hand_eye_compensation_m": {"x": 0.01, "y": 0.02, "z": 0.03}}
    yaml_path.write_text(yaml.safe_dump(data), encoding="utf-8")

    cam = _FakeCam()
    ctrl = _FakeCtrl()
    drv = _FakeDrv(grasp_ok=grasp_ok, estop_on_close=estop_on_close,
                   trace=MotionTrace() if trace else None)
    T_eye = np.eye(4)
    keys = iter([ord("g")] + [ord("q")] * 50)
    # 20261128-01: --legacy keeps the pre-fusion --side semantics these
    # suites were written against (yaml-driven reobserve.side_mode); the
    # fused default would force continuous_retarget.
    argv = ["main.py", "--config", str(yaml_path), "--side", "--legacy"]
    if log:
        argv.append("--log")
    if argv_extra:
        argv.extend(argv_extra)
    if sel_mock is None:
        sel_mock = mock.Mock(return_value=(_SIDE_GRASP6D, _SIDE_PRE6D,
                                           _side_bf_info()))
    if prompt_mock is None:
        prompt_mock = mock.Mock(return_value=confirm)
    patches = [
        mock.patch.object(sys, "argv", argv),
        mock.patch.object(main, "PROJECT_ROOT", tmp),
        mock.patch.object(main, "make_camera", return_value=cam),
        mock.patch.object(main, "load_hand_eye",
                          return_value=(T_eye, "eye_in_hand")),
        mock.patch.object(main, "load_yolo", return_value=(_FakeYolo(), {})),
        mock.patch.object(main, "RebotArm", return_value=mock.Mock()),
        mock.patch.object(main, "RebotArmEndPose",
                          side_effect=lambda *a, **k: ctrl),
        mock.patch.object(main, "GraspDriver",
                          side_effect=lambda *a, **k: drv),
        mock.patch.object(main, "selected_arm_config",
                          return_value=types.SimpleNamespace(
                              arm_type="rs", controller_mode="mit")),
        mock.patch.object(main, "ensure_rebot_sdk_in_syspath",
                          return_value=None),
        mock.patch.object(main, "build_side_env", return_value=_side_env_stub()),
        mock.patch.object(main, "select_attitude_grasp", new=sel_mock),
        mock.patch.object(main, "_ik_chain_for_plan",
                          return_value=(lambda T, q: np.zeros(6),
                                        np.zeros(6))),
        mock.patch.object(main, "kinematics_for", return_value=None),
        mock.patch.object(main, "estimate_grasps",
                          return_value=[_fake_grasp_pose()]),
        mock.patch.object(main, "side_confirm_prompt", new=prompt_mock),
        mock.patch.object(main, "_mount_free_j1",
                          return_value=(None, np.zeros(6), 0.0)),
        mock.patch.object(main, "_stiffen_j1_and_update_ready",
                          return_value=(None, True)),
        mock.patch.object(main, "_wait_motion"),
        mock.patch.object(main, "safe_exit", return_value="ok"),
        mock.patch.object(_estop_mod, "install",
                          return_value=(_FakeEstop(), _FakeHotkeys())),
        mock.patch.object(main.cv2, "namedWindow"),
        mock.patch.object(main.cv2, "imshow"),
        mock.patch.object(main.cv2, "destroyAllWindows"),
        mock.patch.object(main.cv2, "getWindowProperty", return_value=1),
        mock.patch.object(main.cv2, "waitKey",
                          side_effect=lambda *a: next(keys)),
    ]
    if reobserve_mock is not None:
        patches.append(mock.patch.object(main, "_reobserve",
                                         new=reobserve_mock))
    patches.extend(extra_patches or [])
    # main() calls set_j1lead_config(cfg) which caches into the module
    # global _J1LEAD_CFG — restore it so later test modules still see
    # default.yaml (same pollution guard as the j1lead tests use). A
    # non-legacy fused run likewise leaves bfg._USE_CPP_VISION on — restore
    # it too so downstream suites keep the Python baseline assertion.
    prev_j1cfg = _gf._J1LEAD_CFG
    prev_vis = _bfg._USE_CPP_VISION
    try:
        with ExitStack() as stack:
            for pt in patches:
                stack.enter_context(pt)
            rc = main.main()
    finally:
        _gf._J1LEAD_CFG = prev_j1cfg
        _bfg.set_cpp_vision_enabled(prev_vis)
    if out_mocks is not None:
        out_mocks.update(select=sel_mock, prompt=prompt_mock,
                         reobserve=reobserve_mock)
    infos = sorted((tmp / "Log" / "stop").glob("*/info.json"))
    info = json.loads(infos[-1].read_text(encoding="utf-8")) if infos else None
    return rc, info, infos, drv, ctrl, cam


def _assert_common_record(testcase, info):
    """Context fields every --side info.json must carry (change 3)."""
    testcase.assertIsNotNone(info)
    for key in ("conf", "center_px", "angle_deg", "jaw_width_m",
                "object_length_m", "reach_m", "obj_azimuth_deg",
                "object_top_xyz_m", "object_top_z_m", "reobserve",
                "raw_grasp6d", "final_grasp6d", "final_pregrasp6d",
                "grasp_cfg", "hand_eye_compensation_m", "attitude_select",
                "side_confirm", "execution", "artifacts", "base_frame_grasp"):
        testcase.assertIn(key, info, f"missing {key}")
    testcase.assertEqual(info["mode"], "side_grasp")
    testcase.assertEqual(info["class_name"], "block")
    testcase.assertAlmostEqual(info["conf"], 0.9)
    testcase.assertEqual(len(info["raw_grasp6d"]), 6)
    testcase.assertEqual(info["artifacts"]["servo_dir"], None)
    testcase.assertIsInstance(info["artifacts"]["images"], list)
    testcase.assertIn("table_z_m", info["grasp_cfg"])
    testcase.assertEqual(info["hand_eye_compensation_m"], {"x": 0.01, "y": 0.02, "z": 0.03})


class SideRunLogTests(unittest.TestCase):
    """One coherent Log/stop/<stamp>_<class>/info.json per --side G, with
    execution outcome + cross-directory artifact links (offline fakes)."""

    def test_side_success_writes_full_record_and_images(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            rc, info, infos, drv, ctrl, cam = _run_side_main(
                tmp, log=True, confirm="confirm", trace=True)
            self.assertEqual(rc, 0)
            self.assertEqual(len(infos), 1, "exactly one info.json per run")
            _assert_common_record(self, info)
            ex = info["execution"]
            self.assertTrue(ex["ok"])
            self.assertEqual(ex["status"], "holding")
            self.assertFalse(ex["estop_triggered"])
            self.assertFalse(ex["held_low"])
            self.assertIsNotNone(ex["tracking"])
            self.assertEqual(len(ex["q_err_deg"]), 6)
            self.assertIsNotNone(ex["close_info"])
            self.assertIsNone(ex["post_grasp_lift_dz_m"])
            self.assertEqual(ex["final_grasp6d"], list(_SIDE_GRASP6D))
            self.assertEqual(info["side_confirm"], "confirm")
            # artifacts: trace npz linked + all five --log images on disk
            tp = info["artifacts"]["trace_path"]
            self.assertIsNotNone(tp)
            trace_file = tmp / tp
            self.assertTrue(trace_file.is_file(), tp)
            for name in ("snapshot.png", "depth_mm.png", "mask.png",
                         "annotated.jpg", "at_grasp.jpg"):
                self.assertTrue((infos[0].parent / name).is_file(), name)
                self.assertIn(name, info["artifacts"]["images"])
            self.assertIn(("close",), drv.calls)
            # semantic marks survive into the dumped npz and the report parses
            tr = load_trace(trace_file)
            labels = {m["label"] for m in tr["marks"]}
            self.assertTrue(
                {"to_pregrasp", "descend", "close_gripper",
                 "return_ready"} <= labels, labels)
            segs = _mtr.analyze(tr)
            self.assertIsInstance(segs, list)

    def test_side_empty_grasp_writes_execution_failure(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            rc, info, infos, drv, ctrl, cam = _run_side_main(
                tmp, log=True, confirm="confirm", grasp_ok=False, trace=True)
            self.assertEqual(rc, 0)
            self.assertEqual(len(infos), 1)
            _assert_common_record(self, info)
            ex = info["execution"]
            self.assertFalse(ex["ok"])
            self.assertEqual(ex["status"], "empty_grasp")
            self.assertFalse(ex["estop_triggered"])
            self.assertIsNotNone(info["artifacts"]["trace_path"])
            self.assertTrue((tmp / info["artifacts"]["trace_path"]).is_file())
            self.assertIn(("close",), drv.calls)

    def test_side_estop_writes_estop_execution(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            rc, info, infos, drv, ctrl, cam = _run_side_main(
                tmp, log=True, confirm="confirm", estop_on_close=True,
                trace=True)
            self.assertEqual(rc, 0)
            self.assertEqual(len(infos), 1)
            _assert_common_record(self, info)
            ex = info["execution"]
            self.assertFalse(ex["ok"])
            self.assertEqual(ex["status"], "estop")
            self.assertTrue(ex["estop_triggered"])
            self.assertIsNotNone(info["artifacts"]["trace_path"])
            self.assertIn(("close",), drv.calls)

    def test_side_confirm_abort_writes_abort_execution(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            rc, info, infos, drv, ctrl, cam = _run_side_main(
                tmp, log=True, confirm="abort", trace=True)
            self.assertEqual(rc, 0)
            self.assertEqual(len(infos), 1)
            _assert_common_record(self, info)
            self.assertEqual(info["side_confirm"], "abort")
            ex = info["execution"]
            self.assertFalse(ex["ok"])
            self.assertEqual(ex["status"], "abort")
            self.assertFalse(ex["estop_triggered"])
            # no grasp motion ran: no close, no trace dump -> trace_path null
            self.assertNotIn(("close",), drv.calls)
            self.assertIsNone(ex["tracking"])
            self.assertIsNone(info["artifacts"]["trace_path"])
            # planning images were still written under --log
            for name in ("snapshot.png", "depth_mm.png", "mask.png",
                         "annotated.jpg"):
                self.assertTrue((infos[0].parent / name).is_file(), name)
            self.assertNotIn("at_grasp.jpg", info["artifacts"]["images"])

    def test_side_without_log_has_null_artifacts(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            rc, info, infos, drv, ctrl, cam = _run_side_main(
                tmp, log=False, confirm="confirm", trace=False)
            self.assertEqual(rc, 0)
            self.assertEqual(len(infos), 1)
            _assert_common_record(self, info)
            self.assertTrue(info["execution"]["ok"])
            self.assertIsNone(info["artifacts"]["trace_path"])
            self.assertEqual(info["artifacts"]["images"], [])
            # no Log/stop images without --log
            self.assertFalse((infos[0].parent / "snapshot.png").exists())

    def test_at_grasp_photo_failure_does_not_break_grasp(self):
        """pre_close_photo raising must not interrupt the close."""
        ctrl = _FakeCtrl()
        drv = _FakeDrv()
        boom = mock.Mock(side_effect=RuntimeError("cam dead"))
        rep: dict = {}
        with mock.patch.object(main, "_wait_motion"):
            ok = main._execute_grasp(
                ctrl, drv, _SIDE_GRASP6D, _SIDE_PRE6D,
                {"x": 0.25, "y": 0.0, "z": 0.35, "roll": 0.0,
                 "pitch": 1.2, "yaw": 0.0, "duration": 3.0},
                dry_run=False, table_z_m=0.0, pregrasp_offset_m=0.08,
                finger_half_span_m=0.04, exec_report=rep,
                pre_close_photo=boom)
        self.assertTrue(ok)
        self.assertIn(("close",), drv.calls)
        boom.assert_called_once()
        self.assertEqual(rep["status"], "holding")
        self.assertTrue(rep["ok"])
        self.assertIsNotNone(rep["tracking"])
        self.assertIsNotNone(rep["close_info"])


_PREPLAN_REOBS = {
    "enabled": True, "cam_dist_m": 0.32, "side_cam_dist_m": 0.30,
    "side_observe_tilt_deg": 35.0, "max_reassoc_px": 250.0,
}

# Infeed-azimuth fixture: tool_x tilted 70 deg off straight-down with
# horizontal approach azimuth -62 deg (the 170318 cell). The _B variant is
# the SAME grasp rotated 180 deg about tool_x (jaw_sign=-1 template
# convention): tool_x and its azimuth are unchanged while tool_z flips
# -62 -> +118 deg — a psi read off R[:, 2] is wrong-by-pi on _B only.
_PSI_RAD = math.radians(-62.0)
_OBLIQUE_RY = math.radians(90.0 - 70.0)
_G6_A = (0.35, -0.15, 0.02, 0.0, _OBLIQUE_RY, _PSI_RAD)
_G6_B = (0.35, -0.15, 0.02, math.pi, _OBLIQUE_RY, _PSI_RAD)
_P6 = (0.315, -0.084, 0.047, 0.0, _OBLIQUE_RY, _PSI_RAD)


def _preplan_bf_info(grasp6d=_G6_A, pre6d=_P6, rejected=None):
    info = _side_bf_info()
    info["grasp6d"] = grasp6d
    info["pregrasp6d"] = pre6d
    info["rejected"] = rejected
    return info


class SideReadyPreplanTests(unittest.TestCase):
    """2026-11-21 --side ready-preplan state machine: the full
    select_attitude_grasp + [Side] confirm run while the arm still sits at
    ready (reject/abort = zero arm motion); a confirm then flies the
    azimuth-blended observe and refines only the ready Top-3."""

    def test_side_preplan_abort_at_ready_zero_motion(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            mocks = {}
            rc, info, infos, drv, ctrl, cam = _run_side_main(
                tmp, log=True, confirm="abort",
                grasp_extra={"reobserve": dict(_PREPLAN_REOBS)},
                reobserve_mock=mock.Mock(return_value={}),
                out_mocks=mocks)
            self.assertEqual(rc, 0)
            self.assertEqual(mocks["prompt"].call_count, 1)
            self.assertEqual(mocks["reobserve"].call_count, 0)
            self.assertEqual(mocks["select"].call_count, 1)
            # zero arm motion for this G: only the startup ready move ran
            self.assertEqual(len(ctrl.calls), 1, ctrl.calls)
            self.assertNotIn(("close",), drv.calls)
            self.assertEqual(len(infos), 1)
            self.assertEqual(info["side_confirm"], "abort")
            self.assertEqual(info["execution"]["status"], "abort")
            self.assertEqual(info["mode"], "side_grasp")

    def test_side_preplan_rejected_at_ready_zero_motion(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            mocks = {}
            sel = mock.Mock(side_effect=[(None, None, {"rejected": "test"})])
            rc, info, infos, drv, ctrl, cam = _run_side_main(
                tmp, log=True, confirm="confirm",
                grasp_extra={"reobserve": dict(_PREPLAN_REOBS)},
                sel_mock=sel,
                reobserve_mock=mock.Mock(return_value={}),
                out_mocks=mocks)
            self.assertEqual(rc, 0)
            self.assertEqual(mocks["prompt"].call_count, 0)
            self.assertEqual(mocks["reobserve"].call_count, 0)
            self.assertEqual(sel.call_count, 1)
            self.assertEqual(len(ctrl.calls), 1, ctrl.calls)
            self.assertNotIn(("close",), drv.calls)
            self.assertEqual(len(infos), 1)
            self.assertEqual(info["side_confirm"], "rejected")
            self.assertEqual(info["execution"]["status"], "rejected")

    def test_side_preplan_confirm_runs_reobserve_once_without_second_prompt(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            order = []
            reobs_ret = {
                "used": True, "moved_to_observe": True,
                "best": _fake_grasp_pose(),
                "color": np.full((480, 640, 3), 127, np.uint8),
                "depth": np.full((480, 640), 800, np.uint16),
                "grasps": [_fake_grasp_pose()],
                "results": None,
                "T_cam2base": np.eye(4),
                "observe6d": (0.3, -0.1, 0.3, 0.0, 1.0, 0.0),
                "observe_azimuth_blended": True,
            }
            sel = mock.Mock(side_effect=lambda *a, **k: (
                order.append("select"),
                (_G6_A, _P6, _preplan_bf_info()))[1])
            prompt = mock.Mock(side_effect=lambda *a, **k: (
                order.append("prompt"), "confirm")[1])
            reobs_m = mock.Mock(side_effect=lambda *a, **k: (
                order.append("reobserve"), reobs_ret)[1])
            rc, info, infos, drv, ctrl, cam = _run_side_main(
                tmp, log=True,
                grasp_extra={"reobserve": dict(_PREPLAN_REOBS)},
                sel_mock=sel, prompt_mock=prompt, reobserve_mock=reobs_m)
            self.assertEqual(rc, 0)
            # one preplan select + one ready confirm + one observe + one
            # Top-3 refine — and the prompt fires before any observe move
            self.assertEqual(
                order, ["select", "prompt", "reobserve", "select"])
            self.assertEqual(prompt.call_count, 1, "no second confirm")
            self.assertIsNone(
                sel.call_args_list[0].kwargs.get("prefer_variant_keys"))
            self.assertEqual(
                sel.call_args_list[1].kwargs.get("prefer_variant_keys"),
                ["side_short"])
            # _psi comes from tool_x (R[:,0]): _G6_A's infeed azimuth -62deg
            self.assertAlmostEqual(
                reobs_m.call_args.kwargs.get("side_observe_azimuth_rad"),
                _PSI_RAD, places=9)
            self.assertTrue(
                reobs_m.call_args.kwargs.get("observe_joint_ptp"))
            self.assertEqual(len(infos), 1)
            self.assertEqual(info["side_confirm"], "confirm")
            self.assertEqual(info["execution"]["status"], "holding")

    def test_side_post_observe_reject_returns_ready(self):
        """_reobserve moved the arm but the short-list refine reports no
        feasible candidate -> retreat to ready first, never linger."""
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            sel = mock.Mock(side_effect=[
                (_SIDE_GRASP6D, _SIDE_PRE6D, _side_bf_info()),
                (None, None, {"rejected": "refine"}),
            ])
            reobs_m = mock.Mock(return_value={
                "used": False, "moved_to_observe": True,
                "reason": "assoc_lost"})
            mrg = mock.Mock(return_value=None)
            rc, info, infos, drv, ctrl, cam = _run_side_main(
                tmp, log=True,
                grasp_extra={"reobserve": dict(_PREPLAN_REOBS)},
                sel_mock=sel, reobserve_mock=reobs_m,
                extra_patches=[mock.patch.object(main, "_move_ready_g",
                                                 new=mrg)])
            self.assertEqual(rc, 0)
            mrg.assert_called_once()
            self.assertEqual(sel.call_count, 2)
            # near-miss re-verify re-checks the ready winner's key only
            self.assertEqual(
                sel.call_args_list[1].kwargs.get("prefer_variant_keys"),
                ["side_short"])
            self.assertEqual(len(infos), 1)
            self.assertEqual(info["side_confirm"], "rejected")


class ReturnSingularityGuardTests(unittest.TestCase):
    """20261128-03: default-off return singularity guard plumbing."""

    def test_blended_lift_to_pose_respects_explicit_min_lift_over_sing_guard(self):
        class _Core:
            def __init__(self):
                self.cfgs = []

            def plan_blended_lift_return(self, T, qa, q_seed, cfg):
                self.cfgs.append(dict(cfg))
                return {
                    "ok": True, "reason": "", "duration_s": 0.10,
                    "dz_lift_m": 0.05,
                    "Q": np.zeros((2, 6)), "V": np.zeros((2, 6)),
                    "A": np.zeros((2, 6)),
                }

        core = _Core()
        bundle = {
            "core": core, "tz": (0.0, 0.0, 0.0),
            "finger_pts": np.zeros((1, 3)),
            "housing_pts": np.zeros((1, 3)),
            "body_frames": [], "T_he": None,
            "finger_clearance_m": 0.005, "body_clearance_m": 0.02,
        }
        ctrl = types.SimpleNamespace(
            _model=object(), _running=True, _n=6,
            _q_target=np.zeros(6))
        drv = _FakeDrv()
        cfg = {
            "grasp_pipeline": {"grasp": {
                "pregrasp_offset_m": 0.062,
                "ik_candidates": {"motion": {}},
                "reobserve": {
                    "direct_return_sing_guard_enabled": True,
                    "direct_return_max_lift_j2_inc_deg": 2.0,
                    "direct_return_max_lift_j3_inc_deg": 15.0,
                    "direct_return_sing_min_lift_m": 0.035,
                },
            }},
            "robot": {"motion_smoothing": {"stop_decel_s": 0.15}},
            "estop": {"monitor": {}},
        }
        ready = {"x": 0.25, "y": 0.0, "z": 0.35,
                 "roll": 0.0, "pitch": 1.2, "yaw": 0.0}
        with mock.patch.object(_gf, "_j1lead_full_cfg", return_value=cfg), \
                mock.patch.object(_gf, "_controller_cpp_planner_bundle",
                                  return_value=bundle), \
                mock.patch.object(_gf, "_read_arm_joint_positions",
                                  return_value=np.zeros(6)), \
                mock.patch.object(_gf, "_make_watchdog", return_value=None), \
                mock.patch.object(_gf, "_run_path", return_value=None), \
                mock.patch.object(_gf, "_trace_mark", lambda *_a, **_k: None), \
                mock.patch.object(_gf, "_estop_get", return_value=None):
            dz_ready = _gf._move_ready_blended(ctrl, drv, ready)
            dz_place = _gf._blended_lift_to_pose(
                ctrl, drv, np.eye(4), min_lift_m=0.060)
        self.assertAlmostEqual(dz_ready, 0.05)
        self.assertAlmostEqual(dz_place, 0.05)
        self.assertEqual(len(core.cfgs), 2)
        ready_cfg, place_cfg = core.cfgs
        self.assertAlmostEqual(ready_cfg["max_lift_j2_inc_deg"], 2.0)
        self.assertAlmostEqual(ready_cfg["max_lift_j3_inc_deg"], 15.0)
        self.assertAlmostEqual(ready_cfg["sing_min_lift_m"], 0.035)
        self.assertNotIn("max_lift_j2_inc_deg", place_cfg)
        self.assertNotIn("max_lift_j3_inc_deg", place_cfg)
        self.assertNotIn("sing_min_lift_m", place_cfg)
        self.assertAlmostEqual(place_cfg["min_lift_m"], 0.060)

    def test_parse_side_mode_return_sing_guard_and_fallback_lift(self):
        out = _gf.parse_side_reobserve_cfg({})
        self.assertIs(out["direct_return_sing_guard_enabled"], False)
        self.assertAlmostEqual(out["direct_return_max_lift_j2_inc_deg"], 2.0)
        self.assertAlmostEqual(out["direct_return_max_lift_j3_inc_deg"], 15.0)
        self.assertAlmostEqual(out["direct_return_sing_min_lift_m"], 0.035)
        out_on = _gf.parse_side_reobserve_cfg({
            "direct_return_sing_guard_enabled": True,
            "direct_return_max_lift_j2_inc_deg": 3.0,
            "direct_return_max_lift_j3_inc_deg": 12.0,
            "direct_return_sing_min_lift_m": 0.040,
        })
        self.assertIs(out_on["direct_return_sing_guard_enabled"], True)
        self.assertAlmostEqual(out_on["direct_return_max_lift_j2_inc_deg"], 3.0)
        self.assertAlmostEqual(out_on["direct_return_max_lift_j3_inc_deg"], 12.0)
        self.assertAlmostEqual(out_on["direct_return_sing_min_lift_m"], 0.040)
        for key, bad_vals in (
            ("direct_return_sing_guard_enabled", (1, "true", 0.0)),
            ("direct_return_max_lift_j2_inc_deg", (True, 0.0, -0.1, 20.1, float("nan"))),
            ("direct_return_max_lift_j3_inc_deg", (True, 0.0, -0.1, 45.1, float("inf"))),
            ("direct_return_sing_min_lift_m", (True, 0.029, -0.1, 0.066, float("nan"))),
        ):
            for val in bad_vals:
                with self.assertRaises(ValueError, msg=f"{key}={val!r}"):
                    _gf.parse_side_reobserve_cfg({key: val})

        default_cfg = yaml.safe_load(
            (GRASP_ROOT / "config" / "default.yaml").read_text(encoding="utf-8"))
        q_now = np.deg2rad([37.1, 145.2, 125.8, -39.3, 16.5, 25.0])
        base_z = float(_SIDE_GRASP6D[2])

        def ik_height(T, q, *, always_bad=False):
            dz = float(T[2, 3] - base_z)
            high = always_bad or dz >= 0.045
            out = np.asarray(q, dtype=np.float64).copy()
            out[1] += math.radians(3.0 if high else 1.0)
            out[2] += math.radians(20.0 if high else 10.0)
            return out

        def run_lift(enabled, *, always_bad=False):
            cfg = yaml.safe_load(yaml.safe_dump(default_cfg))
            reobs = cfg["grasp_pipeline"]["grasp"]["reobserve"]
            reobs["direct_return_sing_guard_enabled"] = bool(enabled)
            ctrl = _FakeCtrl()
            drv = _FakeDrv(trace=MotionTrace())
            rep = {}
            pre6d = list(_SIDE_PRE6D)
            pre6d[2] = 0.08
            with mock.patch.object(main, "_wait_motion"), \
                    mock.patch.object(_gf, "_j1lead_full_cfg", return_value=cfg), \
                    mock.patch.object(
                        _gf, "_lift_ik_check",
                        return_value=(
                            lambda T, q: ik_height(T, q, always_bad=always_bad),
                            q_now)):
                ok = main._execute_grasp(
                    ctrl, drv, _SIDE_GRASP6D, tuple(pre6d),
                    {"x": 0.25, "y": 0.0, "z": 0.35, "roll": 0.0,
                     "pitch": 1.2, "yaw": 0.0, "duration": 3.0},
                    dry_run=False, table_z_m=0.0, pregrasp_offset_m=0.060,
                    finger_half_span_m=0.04,
                    pregrasp_adjust_hook=lambda **kw: None,
                    post_grasp_lift=True, exec_report=rep)
            return ok, rep

        ok_off, rep_off = run_lift(False)
        self.assertTrue(ok_off)
        self.assertAlmostEqual(rep_off["post_grasp_lift_dz_m"], 0.060, places=6)
        ok_on, rep_on = run_lift(True)
        self.assertTrue(ok_on)
        self.assertAlmostEqual(rep_on["post_grasp_lift_dz_m"], 0.040, places=6)
        ok_bad, rep_bad = run_lift(True, always_bad=True)
        self.assertTrue(ok_bad)
        self.assertAlmostEqual(rep_bad["post_grasp_lift_dz_m"], 0.060, places=6)
        self.assertFalse(rep_bad["held_low"])


class SemanticTraceMarkTests(unittest.TestCase):
    """tr.mark labels land in the 500 Hz trace for the report tool."""

    def _marks_of(self, drv):
        return [m["label"] for m in drv._trace._marks]

    def test_execute_grasp_marks_core_segments(self):
        ctrl = _FakeCtrl()
        drv = _FakeDrv(trace=MotionTrace())
        with mock.patch.object(main, "_wait_motion"):
            main._execute_grasp(
                ctrl, drv, _SIDE_GRASP6D, _SIDE_PRE6D,
                {"x": 0.25, "y": 0.0, "z": 0.35, "roll": 0.0,
                 "pitch": 1.2, "yaw": 0.0, "duration": 3.0},
                dry_run=False, table_z_m=0.0, pregrasp_offset_m=0.08,
                finger_half_span_m=0.04)
        labels = self._marks_of(drv)
        for seg in ("to_pregrasp", "descend", "close_gripper",
                    "return_ready"):
            self.assertIn(seg, labels)

    def test_visual_servo_and_lift_marks(self):
        ctrl = _FakeCtrl()
        drv = _FakeDrv(trace=MotionTrace())
        lift6d = (0.35, -0.15, 0.07, 0.0, 1.57079632679, 0.0)
        rep: dict = {}
        with mock.patch.object(main, "_wait_motion"), \
                mock.patch.object(_gf, "_lift_ik_check",
                                  return_value=(lambda T, q: np.zeros(6),
                                                np.zeros(6))), \
                mock.patch.object(_gf, "_feasible_lift6d",
                                  return_value=lift6d):
            ok = main._execute_grasp(
                ctrl, drv, _SIDE_GRASP6D, _SIDE_PRE6D,
                {"x": 0.25, "y": 0.0, "z": 0.35, "roll": 0.0,
                 "pitch": 1.2, "yaw": 0.0, "duration": 3.0},
                dry_run=False, table_z_m=0.0, pregrasp_offset_m=0.08,
                finger_half_span_m=0.04,
                pregrasp_adjust_hook=lambda **kw: None,
                post_grasp_lift=True, exec_report=rep)
        self.assertTrue(ok)
        labels = self._marks_of(drv)
        self.assertIn("visual_servo", labels)
        self.assertIn("post_grasp_lift", labels)
        self.assertAlmostEqual(rep["post_grasp_lift_dz_m"], 0.05, places=6)

    def test_reobserve_and_retreat_marks(self):
        # reobserve: mark fires even when the second detection is lost
        ctrl = _FakeCtrl()
        drv = _FakeDrv(trace=MotionTrace())
        cam = _FakeCam()
        with mock.patch.object(main, "_wait_motion"), \
                mock.patch.object(_gf, "estimate_grasps", return_value=[]):
            rec = main._reobserve(
                ctrl, cam, _FakeYolo(), drv, {}, np.eye(3), 0.75,
                np.array([0.35, -0.15, 0.05]), "block", np.eye(4), {},
                {"cam_dist_m": 0.27, "max_reassoc_px": 80.0})
        self.assertIn("reobserve", self._marks_of(drv))
        # retreat path (stop_hook -> _retreat_to_ready)
        drv2 = _FakeDrv(trace=MotionTrace())
        ctrl2 = _FakeCtrl()
        with mock.patch.object(main, "_wait_motion"):
            main._execute_grasp(
                ctrl2, drv2, _SIDE_GRASP6D, _SIDE_PRE6D,
                {"x": 0.25, "y": 0.0, "z": 0.35, "roll": 0.0,
                 "pitch": 1.2, "yaw": 0.0, "duration": 3.0},
                dry_run=False, table_z_m=0.0, pregrasp_offset_m=0.08,
                finger_half_span_m=0.04,
                stop_hook=lambda g, p: _SIDE_PRE6D)
        labels2 = self._marks_of(drv2)
        self.assertIn("retreat_pregrasp", labels2)
        self.assertIn("return_ready", labels2)


class EmptyGraspBlendedReturnTests(unittest.TestCase):
    """20261130-04 T3: an empty grasp (ok=False) rides the same C++
    _move_ready_blended arc — the ok-gate left the blended branch while
    skip_return_ready's ok-gate (placement carry) is untouched."""

    def _run_attempt(self, grasp_ok, *, skip_return_ready=False):
        ctrl = _FakeCtrl()
        drv = _FakeDrv(grasp_ok=grasp_ok)
        blended = []
        rep: dict = {}
        with mock.patch.object(main, "_wait_motion"), \
                mock.patch.object(
                    _gf, "_move_ready_blended",
                    side_effect=lambda *a, **k: blended.append((a, k)) or 0.05), \
                mock.patch.object(_gf, "_move_ready_g", return_value=None):
            ok = main._execute_grasp(
                ctrl, drv, _SIDE_GRASP6D, _SIDE_PRE6D,
                {"x": 0.25, "y": 0.0, "z": 0.35, "roll": 0.0,
                 "pitch": 1.2, "yaw": 0.0, "duration": 3.0},
                dry_run=False, table_z_m=0.0, pregrasp_offset_m=0.08,
                finger_half_span_m=0.04,
                post_grasp_lift=True, direct_return_blended_arc=True,
                skip_return_ready=skip_return_ready, exec_report=rep)
        return ok, blended, rep

    def test_empty_grasp_rides_blended_arc_and_returns_false(self):
        ok, blended, rep = self._run_attempt(False)
        self.assertFalse(ok)
        self.assertEqual(len(blended), 1,
                         "empty_grasp must take the blended return arc")
        self.assertAlmostEqual(rep["post_grasp_lift_dz_m"], 0.05)
        self.assertNotIn("holding_at_grasp", rep)

    def test_skip_return_ready_still_gated_by_ok(self):
        """skip_return_ready (pick-and-place direct carry) keeps its ok
        gate — an empty grasp must NEVER enter the placement chain."""
        ok, blended, rep = self._run_attempt(False, skip_return_ready=True)
        self.assertFalse(ok)
        self.assertEqual(len(blended), 1,
                         "empty grasp still retreats via the blended arc")
        self.assertNotIn("holding_at_grasp", rep)

        ok2, blended2, rep2 = self._run_attempt(True, skip_return_ready=True)
        self.assertTrue(ok2)
        self.assertEqual(len(blended2), 0,
                         "holding + skip_return_ready carries at the pose")
        self.assertTrue(rep2["holding_at_grasp"])

    def test_default_yaml_return_switches_on_code_defaults_off(self):
        """default.yaml turns both return-speed switches ON while the
        parsers keep their False code defaults."""
        cfg = yaml.safe_load(
            (GRASP_ROOT / "config" / "default.yaml").read_text(encoding="utf-8"))
        grasp = cfg["grasp_pipeline"]["grasp"]
        self.assertIs(
            grasp["reobserve"]["direct_return_sing_guard_enabled"], True)
        self.assertIs(
            grasp["j1_lead"]["joint_fold_when_small_j1"], True)
        # code defaults unchanged (empty config -> False / absent)
        self.assertIs(
            _gf.parse_side_reobserve_cfg({})["direct_return_sing_guard_enabled"],
            False)
        jl = _gf.parse_j1lead_config({})
        self.assertTrue(jl is None
                        or jl.get("joint_fold_when_small_j1", False) is False)


# ---------------------------------------------------------------------------
# 2026-11-21 --side ready-preplan state machine (task book T4, reobserve.on)
# ---------------------------------------------------------------------------

def _run_preplan_main(tmp, *, log=True, confirm="confirm",
                      select_returns=None, reobserve_rec=None):
    """One --side G press with reobserve.enabled in the yaml — drives the
    2026-11-21 ready-preplan state machine. ``select_returns`` is the
    ordered list of (grasp6d, pre6d, bf_info) returned by successive
    select_attitude_grasp calls. Returns (rc, info, infos, drv, ctrl, mocks).
    """
    yaml_path = tmp / "cfg.yaml"
    data = _side_yaml(fht=0.010, grasp_extra={
        "reobserve": {
            "enabled": True,
            "cam_dist_m": 0.32,
            "side_cam_dist_m": 0.30,
            "side_observe_tilt_deg": 35.0,
            "side_preplan_enabled": True,
            "side_observe_azimuth_blend": 0.5,
            "max_reassoc_px": 250.0,
        }})
    data["grasp_pipeline"]["grasp"]["attitude_select"]["post_grasp_lift"] = False
    data["calibration"] = {"hand_eye_compensation_m": {"x": 0.01, "y": 0.02, "z": 0.03}}
    yaml_path.write_text(yaml.safe_dump(data), encoding="utf-8")

    cam = _FakeCam()
    ctrl = _FakeCtrl()
    drv = _FakeDrv()
    T_eye = np.eye(4)
    keys = iter([ord("g")] + [ord("q")] * 50)
    # 20261128-01: --legacy keeps the pre-fusion --side semantics these
    # suites were written against (yaml-driven reobserve.side_mode); the
    # fused default would force continuous_retarget.
    argv = ["main.py", "--config", str(yaml_path), "--side", "--legacy"]
    if log:
        argv.append("--log")

    good = (_G6_A, _P6, _preplan_bf_info())
    select_mock = mock.Mock(side_effect=list(select_returns or (good, good)))
    if reobserve_rec is None:
        reobserve_rec = {
            "used": True, "moved_to_observe": True,
            "best": _fake_grasp_pose(), "color": cam._color,
            "depth": cam._depth, "grasps": [_fake_grasp_pose()],
            "results": None, "T_cam2base": np.eye(4)}
    reobserve_mock = mock.Mock(return_value=reobserve_rec)
    move_ready_mock = mock.Mock()
    move_ready_g_mock = mock.Mock()
    prompt_mock = mock.Mock(return_value=confirm)
    mount_mock = mock.Mock(return_value=(None, np.zeros(6), 0.0))

    patches = [
        mock.patch.object(sys, "argv", argv),
        mock.patch.object(main, "PROJECT_ROOT", tmp),
        mock.patch.object(main, "make_camera", return_value=cam),
        mock.patch.object(main, "load_hand_eye",
                          return_value=(T_eye, "eye_in_hand")),
        mock.patch.object(main, "load_yolo", return_value=(_FakeYolo(), {})),
        mock.patch.object(main, "RebotArm", return_value=mock.Mock()),
        mock.patch.object(main, "RebotArmEndPose",
                          side_effect=lambda *a, **k: ctrl),
        mock.patch.object(main, "GraspDriver",
                          side_effect=lambda *a, **k: drv),
        mock.patch.object(main, "selected_arm_config",
                          return_value=types.SimpleNamespace(
                              arm_type="rs", controller_mode="mit")),
        mock.patch.object(main, "ensure_rebot_sdk_in_syspath",
                          return_value=None),
        mock.patch.object(main, "build_side_env", return_value=_side_env_stub()),
        mock.patch.object(main, "select_attitude_grasp", select_mock),
        mock.patch.object(main, "_ik_chain_for_plan",
                          return_value=(lambda T, q: np.zeros(6),
                                        np.zeros(6))),
        mock.patch.object(main, "kinematics_for", return_value=None),
        mock.patch.object(main, "estimate_grasps",
                          return_value=[_fake_grasp_pose()]),
        mock.patch.object(main, "side_confirm_prompt", prompt_mock),
        mock.patch.object(main, "_reobserve", reobserve_mock),
        mock.patch.object(main, "_move_ready", move_ready_mock),
        mock.patch.object(main, "_move_ready_g", move_ready_g_mock),
        mock.patch.object(main, "_mount_free_j1", mount_mock),
        mock.patch.object(main, "_stiffen_j1_and_update_ready",
                          return_value=(None, True)),
        mock.patch.object(main, "_wait_motion"),
        mock.patch.object(main, "safe_exit", return_value="ok"),
        mock.patch.object(_estop_mod, "install",
                          return_value=(_FakeEstop(), _FakeHotkeys())),
        mock.patch.object(main.cv2, "namedWindow"),
        mock.patch.object(main.cv2, "imshow"),
        mock.patch.object(main.cv2, "destroyAllWindows"),
        mock.patch.object(main.cv2, "getWindowProperty", return_value=1),
        mock.patch.object(main.cv2, "waitKey",
                          side_effect=lambda *a: next(keys)),
    ]
    prev_j1cfg = _gf._J1LEAD_CFG
    prev_vis = _bfg._USE_CPP_VISION
    try:
        with ExitStack() as stack:
            for pt in patches:
                stack.enter_context(pt)
            rc = main.main()
    finally:
        _gf._J1LEAD_CFG = prev_j1cfg
        _bfg.set_cpp_vision_enabled(prev_vis)
    infos = sorted((tmp / "Log" / "stop").glob("*/info.json"))
    info = json.loads(infos[-1].read_text(encoding="utf-8")) if infos else None
    mocks = {
        "select": select_mock, "reobserve": reobserve_mock,
        "move_ready": move_ready_mock, "move_ready_g": move_ready_g_mock,
        "prompt": prompt_mock, "mount": mount_mock,
    }
    return rc, info, infos, drv, ctrl, mocks


class ReadyPreplanTests(unittest.TestCase):
    """reobserve.enabled=True + side_preplan_enabled: the four-step
    ready-position state machine (select -> confirm -> blended observe +
    Top-3 refine -> no-second-confirm execution)."""

    def test_abort_at_ready_is_zero_motion(self):
        """① abort at the ready confirm: _reobserve never runs and the arm
        never received a single move command."""
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            rc, info, infos, drv, ctrl, m = _run_preplan_main(
                tmp, confirm="abort",
                select_returns=[(_G6_A, _P6, _preplan_bf_info())])
            self.assertEqual(rc, 0)
            self.assertEqual(m["select"].call_count, 1)
            self.assertEqual(m["reobserve"].call_count, 0)
            self.assertEqual(ctrl.calls, [], "arm moved despite ready abort")
            self.assertEqual(m["move_ready_g"].call_count, 0)
            self.assertEqual(m["prompt"].call_count, 1)
            self.assertTrue(m["mount"].called, "Free-J1 remount missing")
            self.assertEqual(len(infos), 1)
            self.assertEqual(info["side_confirm"], "abort")
            self.assertEqual(info["execution"]["status"], "abort")
            self.assertFalse(info["execution"]["ok"])

    def test_preplan_no_solution_never_moves(self):
        """② ready preplan finds nothing: _reobserve never runs, the reject
        is written to disk, the arm stays at ready."""
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            rej = _preplan_bf_info(rejected="no attitude candidate feasible")
            rc, info, infos, drv, ctrl, m = _run_preplan_main(
                tmp, select_returns=[(None, None, rej)])
            self.assertEqual(rc, 0)
            self.assertEqual(m["select"].call_count, 1)
            self.assertEqual(m["reobserve"].call_count, 0)
            self.assertEqual(ctrl.calls, [])
            self.assertEqual(m["prompt"].call_count, 0)
            self.assertTrue(m["mount"].called)
            self.assertEqual(len(infos), 1)
            self.assertEqual(info["side_confirm"], "rejected")
            self.assertEqual(info["execution"]["status"], "rejected")
            self.assertIn("no attitude candidate", str(info.get("rejected")))

    def _assert_confirm_flow(self, grasp6d):
        good = (grasp6d, _P6, _preplan_bf_info(grasp6d, _P6))
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            rc, info, infos, drv, ctrl, m = _run_preplan_main(
                tmp, confirm="confirm", select_returns=[good, good])
            self.assertEqual(rc, 0)
            # ready preplan + observe refine — exactly two selections
            self.assertEqual(m["select"].call_count, 2)
            kw0 = m["select"].call_args_list[0].kwargs
            kw1 = m["select"].call_args_list[1].kwargs
            self.assertNotIn("prefer_variant_keys", kw0)
            self.assertEqual(kw1["prefer_variant_keys"], ["side_short"])
            # blended side observe via joint-space PTP
            self.assertEqual(m["reobserve"].call_count, 1)
            ro_kw = m["reobserve"].call_args.kwargs
            self.assertIs(ro_kw["observe_joint_ptp"], True)
            self.assertAlmostEqual(ro_kw["side_observe_azimuth_blend"], 0.5)
            self.assertAlmostEqual(ro_kw["side_observe_azimuth_rad"],
                                   _PSI_RAD, places=9,
                                   msg="observe azimuth must come from tool_x")
            # one prompt only — the refine skips the second confirm
            self.assertEqual(m["prompt"].call_count, 1)
            self.assertTrue(info["execution"]["ok"])
            self.assertEqual(info["execution"]["status"], "holding")
            self.assertEqual(info["side_confirm"], "confirm")
            pp = (info["attitude_select"] or {}).get("preplan_at_ready")
            self.assertIsNotNone(pp)
            self.assertEqual(pp["variant_key"], "side_short")
            self.assertAlmostEqual(pp["psi_deg"], math.degrees(_PSI_RAD),
                                   places=1)
            self.assertEqual(pp["prefer_keys"], ["side_short"])
            self.assertIn(("close",), drv.calls)
            return m

    def test_confirm_flies_blended_observe_and_refines_shortlist(self):
        """③ confirm -> _reobserve receives the tool_x approach azimuth +
        observe_joint_ptp=True; the post-observe refine gets the Top-3
        prefer_variant_keys shortlist; run ends holding."""
        self._assert_confirm_flow(_G6_A)

    def test_azimuth_uses_tool_x_not_tool_z(self):
        """③b jaw_sign=-1 invariance: rotating the same grasp 180 deg about
        tool_x flips tool_z but must NOT change the observe azimuth (a
        tool_z read would come out +118 deg on _G6_B)."""
        m = self._assert_confirm_flow(_G6_B)
        ro_kw = m["reobserve"].call_args.kwargs
        self.assertAlmostEqual(ro_kw["side_observe_azimuth_rad"],
                               _PSI_RAD, places=9)

    def test_refine_reject_after_observe_returns_ready(self):
        """④ arm already at observe (moved_to_observe=True) and the refine
        finds nothing: _move_ready_g must run before Free-J1 remount."""
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            good = (_G6_A, _P6, _preplan_bf_info())
            rej = _preplan_bf_info(rejected="no attitude candidate feasible")
            rc, info, infos, drv, ctrl, m = _run_preplan_main(
                tmp, confirm="confirm", select_returns=[good, (None, None, rej)])
            self.assertEqual(rc, 0)
            self.assertEqual(m["select"].call_count, 2)
            self.assertEqual(m["reobserve"].call_count, 1)
            self.assertEqual(m["move_ready_g"].call_count, 1,
                             "arm left parked at observe after refine reject")
            self.assertTrue(m["mount"].called)
            self.assertEqual(info["side_confirm"], "rejected")
            self.assertEqual(info["execution"]["status"], "rejected")


# ---------------------------------------------------------------------------
# 2026-11-23 Phase-2 T5 — diagnose_evdev_access session diagnosis
# ---------------------------------------------------------------------------

class DiagnoseEvdevAccessTests(unittest.TestCase):
    """(ok, reason) pairs: any R_OK node wins; empty list -> no_device;
    in /etc/group but gid not inherited -> relogin_needed; otherwise
    not_in_group (incl. grp/pwd lookup failures)."""

    def test_any_readable_node_ok(self):
        calls = []

        def acc(p, mode):
            calls.append(p)
            return p.endswith("event12")
        with mock.patch.object(_estop_mod.os, "access", side_effect=acc):
            self.assertEqual(
                _estop_mod.diagnose_evdev_access(
                    ["/dev/input/event7", "/dev/input/event12"]),
                (True, "ok"))

    def test_no_nodes_no_device(self):
        self.assertEqual(_estop_mod.diagnose_evdev_access([]),
                         (False, "no_device"))

    def test_unreadable_not_in_group(self):
        """grp.getgrnam/pwd lookups failing -> not_in_group fallback."""
        with mock.patch.object(_estop_mod.os, "access", return_value=False), \
                mock.patch("grp.getgrnam", side_effect=KeyError("input")):
            self.assertEqual(
                _estop_mod.diagnose_evdev_access(["/dev/input/event7"]),
                (False, "not_in_group"))

    def test_relogin_needed(self):
        """User IS in /etc/group 'input' but the session predates the
        usermod -> the gid is not in os.getgroups() -> relogin_needed."""
        fake_gr = types.SimpleNamespace(gr_gid=995, gr_mem=["knox"])
        fake_pw = types.SimpleNamespace(pw_gid=1000, pw_name="knox")
        with mock.patch.object(_estop_mod.os, "access", return_value=False), \
                mock.patch("grp.getgrnam", return_value=fake_gr), \
                mock.patch("pwd.getpwuid", return_value=fake_pw), \
                mock.patch.object(_estop_mod.os, "getuid", return_value=1000), \
                mock.patch.object(_estop_mod.os, "getgroups",
                                  return_value=[1000]):
            self.assertEqual(
                _estop_mod.diagnose_evdev_access(["/dev/input/event7"]),
                (False, "relogin_needed"))

    def test_in_group_but_nodes_unreadable(self):
        """Gid already inherited (995 in getgroups) yet no node is R_OK ->
        not_in_group: a device-node problem, not a session one."""
        fake_gr = types.SimpleNamespace(gr_gid=995, gr_mem=["knox"])
        fake_pw = types.SimpleNamespace(pw_gid=1000, pw_name="knox")
        with mock.patch.object(_estop_mod.os, "access", return_value=False), \
                mock.patch("grp.getgrnam", return_value=fake_gr), \
                mock.patch("pwd.getpwuid", return_value=fake_pw), \
                mock.patch.object(_estop_mod.os, "getuid", return_value=1000), \
                mock.patch.object(_estop_mod.os, "getgroups",
                                  return_value=[995, 1000]):
            self.assertEqual(
                _estop_mod.diagnose_evdev_access(["/dev/input/event7"]),
                (False, "not_in_group"))

    def test_main_gate_relogin_branch(self):
        """require_evdev_on_side + relogin_needed -> exit 2 with the
        'has not refreshed group' message (prefix kept for the old test)."""
        yd = _side_yaml(0.010, estop_extra={"require_evdev_on_side": True})
        with mock.patch.object(_estop_mod, "_keyboard_event_nodes",
                               return_value=["/dev/input/event7"]), \
                mock.patch.object(_estop_mod, "diagnose_evdev_access",
                                  return_value=(False, "relogin_needed")):
            rc, out = _run_gate(["main.py", "--side"], yd)
        self.assertEqual(rc, 2)
        self.assertIn("estop.require_evdev_on_side is true", out)
        self.assertIn("has not refreshed group", out)

    def test_main_gate_not_in_group_branch(self):
        """not_in_group keeps the usermod hint."""
        yd = _side_yaml(0.010, estop_extra={"require_evdev_on_side": True})
        with mock.patch.object(_estop_mod, "_keyboard_event_nodes",
                               return_value=["/dev/input/event7"]), \
                mock.patch.object(_estop_mod, "diagnose_evdev_access",
                                  return_value=(False, "not_in_group")):
            rc, out = _run_gate(["main.py", "--side"], yd)
        self.assertEqual(rc, 2)
        self.assertIn("estop.require_evdev_on_side is true", out)
        self.assertIn("usermod", out)
        self.assertNotIn("has not refreshed group", out)


# ---------------------------------------------------------------------------
# 2026-11-23 Phase-2 T4 — EStop FREEZE quartic soft-brake + qdd_out
# ---------------------------------------------------------------------------

class EStopFreezeQuarticTests(unittest.TestCase):
    """FREEZE ramp is the stop_profile quartic q = q0 + v0*T*(s - s^3 +
    s^4/2): no first-frame jump, qdd_out exactly 0 at both boundaries,
    terminal pose exactly _q_hold = q0 + v0*T/2."""

    def _freeze(self, v0, T=0.15):
        es = _estop_mod.EStop({"enabled": True}, n=6)
        es._state = _estop_mod.FREEZE
        es._q0 = np.zeros(6)
        es._v0 = np.asarray(v0, dtype=np.float64)
        es._T_ramp = float(T)
        es._q_hold = es._q0 + es._v0 * es._T_ramp / 2.0
        es._t0 = 100.0
        return es

    def test_first_frame_no_jump(self):
        es = self._freeze([0.9, -0.4, 0.3, 0.0, -0.2, 0.0])
        q = es.control_tick(np.full(6, 0.777), 100.0)
        np.testing.assert_allclose(q, es._q0, atol=1e-12)
        np.testing.assert_array_equal(es.qdd_out, np.zeros(6))
        np.testing.assert_allclose(es.qd_out, es._v0, atol=1e-9)

    def test_mid_ramp_smooth_decel(self):
        es = self._freeze([0.9, -0.4, 0.3, 0.0, -0.2, 0.0])
        q_half = es.control_tick(np.zeros(6), 100.0 + 0.075)
        # s=0.5: q = q0 + v0*T*(0.5 - 0.125 + 0.03125) = q0 + v0*T*0.40625
        np.testing.assert_allclose(
            q_half, es._v0 * 0.15 * 0.40625, atol=1e-12)
        # qd = v0*(1 - 3s^2 + 2s^3) -> 0.5*v0 at s=0.5 (still braking)
        np.testing.assert_allclose(es.qd_out, 0.5 * es._v0, atol=1e-9)
        # peak |qdd| at s=0.5 is 1.5*v0/T per the quartic derivative
        np.testing.assert_allclose(
            np.abs(es.qdd_out), np.abs(es._v0) * 1.5 / 0.15, atol=1e-9)
        # ramp end approached: qdd -> 0 before the HOLD switch
        es.control_tick(np.zeros(6), 100.0 + 0.15 - 1e-4)
        self.assertLess(float(np.max(np.abs(es.qdd_out))), 0.05)

    def test_terminal_exact_hold_and_zero_acc(self):
        es = self._freeze([0.9, -0.4, 0.3, 0.0, -0.2, 0.0])
        q = es.control_tick(np.zeros(6), 100.0 + 0.15)
        np.testing.assert_array_equal(q, es._q_hold)
        np.testing.assert_array_equal(es.qdd_out, np.zeros(6))
        np.testing.assert_array_equal(es.qd_out, np.zeros(6))
        self.assertEqual(es.state, _estop_mod.HOLD)
        # stays held on the next tick as well
        q = es.control_tick(np.zeros(6), 100.0 + 0.30)
        np.testing.assert_array_equal(q, es._q_hold)
        np.testing.assert_array_equal(es.qdd_out, np.zeros(6))

    def test_terminal_pose_is_q0_plus_half_v0T(self):
        """The quartic's geometric stop is unchanged from the linear ramp:
        the arm still lands at q0 + v0*T/2 — only the accel profile is
        smooth now."""
        es = self._freeze([0.9, -0.4, 0.3, 0.0, -0.2, 0.0])
        q = es.control_tick(np.zeros(6), 100.0 + 0.1499)
        expected = es._v0 * 0.15 * (0.9993 - 0.9993**3 + 0.5 * 0.9993**4)
        np.testing.assert_allclose(q, expected, atol=1e-9)
        np.testing.assert_allclose(
            es._q_hold, es._v0 * 0.15 * 0.5, atol=1e-12)


class J1AimDirectStateMachineTests(unittest.TestCase):
    """2026-11-23 Phase-4 (20261123-05 Rev.1) --side-mode j1_aim_direct:
    the five-step direct chain runs aim -> ready-refresh -> 2-frame drain
    -> resnap -> select(q_seed=q_aim) -> confirm -> execute, while the
    incumbent _reobserve never fires."""

    _DIRECT_YAML_EXTRA = {
        "reobserve": dict(_PREPLAN_REOBS),
        "visual_servo": {"enabled": True, "mode": "oneshot",
                         "oneshot_non_top": True,
                         "oneshot_plane_2d": True},
    }

    def _direct_info(self):
        info = _preplan_bf_info()
        # d_cand 62 mm -> d_land lands at the 76 mm cap, extra = 14 mm
        info["attitude_select"]["pregrasp_offset_used_m"] = 0.062
        info["attitude_select"]["open_axis"] = "short"
        return info

    def _late(self, order, *, moved):
        # installed lazily: _FakeCtrl is created inside _run_side_main —
        # the patches below only reference main-module names, so they are
        # safe to install up front.
        def _fake_aim(controller, driver, q1_goal, cfg, **kw):
            order.append("aim")
            controller._q_target[0] = float(q1_goal)
            return {"moved": moved, "dq_deg": 18.0,
                    "q1_goal_deg": math.degrees(q1_goal),
                    "q1_after_deg": math.degrees(q1_goal),
                    "duration_s": 0.5}

        def _fake_refresh(j1, orig, model, n, ready_cfg, log=None):
            order.append("refresh")
            ready_cfg["j1_rad"] = float(j1)
            return {"j1_rad": float(j1), "j1_deg": math.degrees(j1),
                    "ready_cfg": dict(ready_cfg)}

        def _ik_chain(controller, ready_cfg, **kw):
            order.append("seed")
            return (lambda T, q: np.zeros(6),
                    controller._q_target.copy())

        return [
            mock.patch.object(main, "_j1_aim_at_ready",
                              side_effect=_fake_aim),
            mock.patch.object(main, "_update_ready_cfg_for_j1",
                              side_effect=_fake_refresh),
            mock.patch.object(main, "_ik_chain_for_plan",
                              side_effect=_ik_chain),
            mock.patch.object(main, "_reobserve",
                              new=mock.Mock(
                                  side_effect=lambda *a, **k: (
                                      order.append("reobserve"), {})[1])),
        ]

    @staticmethod
    def _exec_side_effect(order):
        def _run(*_a, **kw):
            order.append("execute")
            rep = kw.get("exec_report")
            if rep is not None:
                rep.update(ok=True, status="holding")
            return True
        return _run

    def test_direct_five_step_order_and_q_seed(self):
        with tempfile.TemporaryDirectory() as td:
            order = []
            sel = mock.Mock(side_effect=lambda *a, **k: (
                order.append("select"),
                (_G6_A, _P6, self._direct_info()))[1])
            prompt = mock.Mock(side_effect=lambda *a, **k: (
                order.append("prompt"), "confirm")[1])
            rc, info, infos, drv, ctrl, cam = _run_side_main(
                Path(td), log=True,
                grasp_extra=dict(self._DIRECT_YAML_EXTRA),
                sel_mock=sel, prompt_mock=prompt,
                argv_extra=["--side-mode", "j1_aim_direct"],
                extra_patches=(
                    self._late(order, moved=True)
                    + [mock.patch.object(
                        main, "_execute_grasp",
                        new=mock.Mock(
                            side_effect=self._exec_side_effect(order)))]))
            self.assertEqual(rc, 0)
            # strict five-step order, _reobserve never fires
            self.assertEqual(
                order, ["aim", "refresh", "seed", "select", "prompt",
                        "execute"], order)
            self.assertNotIn("reobserve", order)
            # q_seed == q_aim: the selection seed is the same measured
            # configuration the arm actually stands on (J1 rewritten by
            # the fake aim before _ik_chain_for_plan sampled _q_target).
            qs = sel.call_args.kwargs.get("q_seed")
            self.assertIsNotNone(qs)
            np.testing.assert_allclose(
                float(np.asarray(qs)[0]), float(ctrl._q_target[0]))
            # J1 aim goal honoured the object base azimuth: obj_est0 of
            # the fake pose lands inside the J1 clamp either way — the
            # record lives in info.json.
            reo = info["reobserve"]
            self.assertEqual(reo["mode"], "j1_aim_direct")
            self.assertTrue(reo["j1_aim"]["moved"])
            self.assertEqual(reo["j1_aim"]["dq_deg"], 18.0)
            self.assertEqual(info["execution"]["status"], "holding")

    def test_direct_deadband_skips_refresh_and_resnap(self):
        with tempfile.TemporaryDirectory() as td:
            order = []
            sel = mock.Mock(side_effect=lambda *a, **k: (
                order.append("select"),
                (_G6_A, _P6, self._direct_info()))[1])
            prompt = mock.Mock(side_effect=lambda *a, **k: (
                order.append("prompt"), "confirm")[1])
            rc, info, infos, drv, ctrl, cam = _run_side_main(
                Path(td), log=True,
                grasp_extra=dict(self._DIRECT_YAML_EXTRA),
                sel_mock=sel, prompt_mock=prompt,
                argv_extra=["--side-mode", "j1_aim_direct"],
                extra_patches=(
                    self._late(order, moved=False)
                    + [mock.patch.object(
                        main, "_execute_grasp",
                        new=mock.Mock(
                            side_effect=lambda *a, **k: (
                                order.append("execute"), True)[1]))]))
            self.assertEqual(rc, 0)
            self.assertEqual(
                order, ["aim", "seed", "select", "prompt", "execute"], order)
            self.assertNotIn("refresh", order)

    def test_direct_abort_zero_descend_and_remount(self):
        with tempfile.TemporaryDirectory() as td:
            order = []
            exec_m = mock.Mock(return_value=True)
            sel = mock.Mock(side_effect=lambda *a, **k: (
                order.append("select"),
                (_G6_A, _P6, self._direct_info()))[1])
            prompt = mock.Mock(side_effect=lambda *a, **k: (
                order.append("prompt"), "abort")[1])
            rc, info, infos, drv, ctrl, cam = _run_side_main(
                Path(td), log=True,
                grasp_extra=dict(self._DIRECT_YAML_EXTRA),
                sel_mock=sel, prompt_mock=prompt,
                argv_extra=["--side-mode", "j1_aim_direct"],
                extra_patches=(
                    self._late(order, moved=True)
                    + [mock.patch.object(main, "_execute_grasp",
                                         new=exec_m)]))
            self.assertEqual(rc, 0)
            self.assertEqual(
                order, ["aim", "refresh", "seed", "select", "prompt"], order)
            exec_m.assert_not_called()
            self.assertNotIn(("close",), drv.calls)
            self.assertEqual(info["side_confirm"], "abort")
            self.assertEqual(info["execution"]["status"], "abort")

    def test_default_mode_still_reobserve(self):
        """Without --side-mode the incumbent state machine is byte-for-byte:
        _j1_aim_at_ready never runs and _reobserve still fires."""
        with tempfile.TemporaryDirectory() as td:
            order = []
            aim_m = mock.Mock()
            sel = mock.Mock(side_effect=lambda *a, **k: (
                order.append("select"),
                (_G6_A, _P6, self._direct_info()))[1])
            rc, info, infos, drv, ctrl, cam = _run_side_main(
                Path(td), log=True,
                grasp_extra={"reobserve": dict(_PREPLAN_REOBS)},
                sel_mock=sel, reobserve_mock=mock.Mock(
                    side_effect=lambda *a, **k: (
                        order.append("reobserve"), {
                            "used": True, "moved_to_observe": True,
                            "best": _fake_grasp_pose(),
                            "color": np.full((480, 640, 3), 127, np.uint8),
                            "depth": np.full((480, 640), 800, np.uint16),
                            "grasps": [_fake_grasp_pose()],
                            "results": None, "T_cam2base": np.eye(4)})[1]),
                extra_patches=[mock.patch.object(
                    main, "_j1_aim_at_ready", new=aim_m)])
            self.assertEqual(rc, 0)
            aim_m.assert_not_called()
            self.assertIn("reobserve", order)


def _run_gate(argv, yd):
    """Write yaml to a temp file and run main() through the §2 gates;
    returns (rc, captured_stdout)."""
    with tempfile.TemporaryDirectory() as tmp:
        yp = Path(tmp) / "c.yaml"
        yp.write_text(yaml.safe_dump(yd), encoding="utf-8")
        return _run_main([*argv, "--config", str(yp)])


if __name__ == "__main__":
    unittest.main()
