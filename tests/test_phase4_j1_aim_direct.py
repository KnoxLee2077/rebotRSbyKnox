"""Offline tests for Phase-4 --side-mode j1_aim_direct (20261123-05 Rev.1).

Layers covered (no hardware — fakes/synthetic data only):
  * T1 reobserve.side_mode contract: shipped default "reobserve", CLI
    override, bool/range validation inside parse_side_reobserve_cfg;
  * T2 _j1_aim_at_ready: j1_needed_rad sign (-Z base axis), 8 deg deadband,
    J1-only delegation to rotate_j1_to_rad, stillness + estop re-baseline;
  * T3 compute_direct_landing_backoff_m: [max(d_cand,58mm), 76mm] clip,
    reachable_fn ladder, d_cand fallback;
  * T4 S6 deterministic advance_tool_x_m (tool_x lock 0.0 on res.offset),
    TARGET_LOST retreat + ServoAbort held_low fix in _execute_grasp;
  * T0 phase4_direct_gate_audit report_c_j1_aim + audit_kinematics_replay.

Run: python -m unittest tests.test_phase4_j1_aim_direct
"""

import importlib.util
import math
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import yaml

GRASP_ROOT = Path(__file__).resolve().parents[1] / "reference" / "reBot-DevArm-Grasp"
sys.path.insert(0, str(GRASP_ROOT))
sys.path.insert(0, str(GRASP_ROOT.parent))

from utils import grasp_flow  # noqa: E402
from utils.attitude_candidates import (  # noqa: E402
    compute_direct_landing_backoff_m)
from utils.base_frame_grasp import j1_needed_rad  # noqa: E402
from utils.transforms import pose6d_to_mat4  # noqa: E402
from utils.visual_servo import (  # noqa: E402
    ServoAbort, ServoConfig, Termination, parse_servo_config,
    run_visual_servo)

_aud_spec = importlib.util.spec_from_file_location(
    "phase4_audit",
    GRASP_ROOT / "scripts" / "analysis" / "phase4_direct_gate_audit.py")
audit = importlib.util.module_from_spec(_aud_spec)
_aud_spec.loader.exec_module(audit)


# ---------------------------------------------------------------------------
# T1 — reobserve.side_mode contract
# ---------------------------------------------------------------------------

class SideModeConfigTests(unittest.TestCase):

    def test_missing_side_mode_defaults_reobserve(self):
        for reobs in (None, {}, {"enabled": True}, {"side_mode": None}):
            out = grasp_flow.parse_side_reobserve_cfg(reobs)
            self.assertEqual(out["side_mode"], "reobserve", reobs)
            self.assertEqual(out["j1_aim_min_delta_deg"], 8.0)
            self.assertEqual(out["j1_aim_settle_s"], 0.12)
            self.assertEqual(out["direct_front_clear_m"], 0.020)
            self.assertEqual(out["direct_land_max_m"], 0.076)

    def test_cli_override_beats_yaml(self):
        out = grasp_flow.parse_side_reobserve_cfg(
            {"side_mode": "reobserve"}, cli_override="j1_aim_direct")
        self.assertEqual(out["side_mode"], "j1_aim_direct")
        out = grasp_flow.parse_side_reobserve_cfg(
            {"side_mode": "j1_aim_direct"}, cli_override="reobserve")
        self.assertEqual(out["side_mode"], "reobserve")

    def test_bad_mode_and_bool_rejected(self):
        for bad in ("bogus", "", True, 1, 0.5, ["reobserve"]):
            with self.assertRaises(ValueError, msg=str(bad)):
                grasp_flow.parse_side_reobserve_cfg({"side_mode": bad})

    def test_numeric_bounds(self):
        with self.assertRaises(ValueError):
            grasp_flow.parse_side_reobserve_cfg({"j1_aim_min_delta_deg": -0.1})
        with self.assertRaises(ValueError):
            grasp_flow.parse_side_reobserve_cfg({"j1_aim_settle_s": -0.01})
        with self.assertRaises(ValueError):
            grasp_flow.parse_side_reobserve_cfg({"direct_front_clear_m": 0.0})
        with self.assertRaises(ValueError):
            grasp_flow.parse_side_reobserve_cfg({"direct_land_max_m": 0.057})
        for key in ("j1_aim_min_delta_deg", "j1_aim_settle_s",
                    "direct_front_clear_m", "direct_land_max_m"):
            with self.assertRaises(ValueError, msg=key):
                grasp_flow.parse_side_reobserve_cfg({key: True})
            with self.assertRaises(ValueError, msg=key):
                grasp_flow.parse_side_reobserve_cfg({key: float("nan")})

    def test_shipped_default_yaml_stays_reobserve(self):
        cfg = yaml.safe_load(
            (GRASP_ROOT / "config" / "default.yaml").read_text(
                encoding="utf-8"))
        reobs = cfg["grasp_pipeline"]["grasp"]["reobserve"]
        self.assertEqual(reobs["side_mode"], "reobserve")
        self.assertEqual(reobs["j1_aim_min_delta_deg"], 20.0)
        # frozen safety constants — the task book's untouched red lines
        vs = cfg["grasp_pipeline"]["grasp"]["visual_servo"]
        self.assertEqual(vs["cumulative_limit_m"], 0.030)
        self.assertEqual(reobs["side_observe_azimuth_blend"], 0)

    def test_direct_switches_default_off(self):
        """20261124-04 T5 (Muse #2/#3): the three gray switches and the
        line-dev override are ALL False/None at merge — missing keys,
        shipped yaml, and reobserve mode all resolve identically."""
        for reobs in (None, {}, {"side_mode": "j1_aim_direct"}):
            out = grasp_flow.parse_side_reobserve_cfg(reobs)
            self.assertIs(out["direct_s6_advance"], False)
            self.assertIs(out["direct_outbound_phase_sync"], False)
            self.assertIs(out["direct_return_blended_arc"], False)
            self.assertEqual(out["direct_return_vel_scale"], 1.0)
            self.assertIsNone(out["direct_descend_line_dev_m"])
        cfg = yaml.safe_load(
            (GRASP_ROOT / "config" / "default.yaml").read_text(
                encoding="utf-8"))
        out = grasp_flow.parse_side_reobserve_cfg(
            cfg["grasp_pipeline"]["grasp"]["reobserve"])
        self.assertIs(out["direct_s6_advance"], False)
        self.assertIs(out["direct_outbound_phase_sync"], True)
        self.assertIs(out["direct_return_blended_arc"], True)
        self.assertAlmostEqual(out["direct_return_vel_scale"], 1.75)
        self.assertAlmostEqual(out["direct_return_lift_min_s"], 0.48)
        self.assertAlmostEqual(out["direct_descend_line_dev_m"], 0.004)

    def test_observe_speedup_cfg_defaults_and_bounds(self):
        for reobs in (None, {}, {"observe_nominal_s": None,
                                 "observe_vel_scale": None,
                                 "observe_jerk_scale": None}):
            out = grasp_flow.parse_side_reobserve_cfg(reobs)
            self.assertEqual(out["observe_nominal_s"], 2.0)
            self.assertEqual(out["observe_vel_scale"], 1.0)
            self.assertEqual(out["observe_jerk_scale"], 1.0)
        out = grasp_flow.parse_side_reobserve_cfg(
            {"observe_nominal_s": 1.0, "observe_vel_scale": 1.25,
             "observe_jerk_scale": 2.5})
        self.assertEqual(out["observe_nominal_s"], 1.0)
        self.assertEqual(out["observe_vel_scale"], 1.25)
        self.assertEqual(out["observe_jerk_scale"], 2.5)
        for key, bad_vals in (
            ("observe_nominal_s", (0.0, -0.5, 10.1, True, float("nan"))),
            ("observe_vel_scale", (0.0, -1.0, 2.1, True, float("inf"))),
            ("observe_jerk_scale", (0.0, -1.0, 5.1, True, float("nan"))),
        ):
            for val in bad_vals:
                with self.assertRaises(ValueError, msg=f"{key}={val!r}"):
                    grasp_flow.parse_side_reobserve_cfg({key: val})

    def test_shipped_default_yaml_observe_speedup(self):
        cfg = yaml.safe_load(
            (GRASP_ROOT / "config" / "default.yaml").read_text(
                encoding="utf-8"))
        self.assertEqual(cfg["robot"]["motion_smoothing"]["vel_ff_max"], 2.7)
        out = grasp_flow.parse_side_reobserve_cfg(
            cfg["grasp_pipeline"]["grasp"]["reobserve"])
        self.assertEqual(out["observe_nominal_s"], 1.0)
        self.assertEqual(out["observe_vel_scale"], 1.4)
        self.assertEqual(out["observe_jerk_scale"], 3.5)

    def test_shipped_default_yaml_side_confirm_disabled(self):
        cfg = yaml.safe_load(
            (GRASP_ROOT / "config" / "default.yaml").read_text(
                encoding="utf-8"))
        self.assertIs(
            cfg["grasp_pipeline"]["grasp"]["attitude_select"]["side_confirm"],
            False)

    def test_open_gripper_wait_flag(self):
        from drivers.robot.grasp_driver import GraspDriver
        drv = GraspDriver.__new__(GraspDriver)
        drv._angle_open = 4.8
        drv._open_lo = 0.0
        drv._open_hi = 4.8
        drv._ensure_running = mock.Mock()
        drv._estop_check = mock.Mock()
        drv._set_position_target = mock.Mock()
        drv._wait_until = mock.Mock(return_value=True)
        drv._position_done = mock.Mock(return_value=True)

        drv.open_gripper(distance_m=0.090, wait=False)
        drv._set_position_target.assert_called_once()
        drv._wait_until.assert_not_called()

        drv._set_position_target.reset_mock()
        drv.open_gripper(distance_m=0.090)
        drv._set_position_target.assert_called_once()
        drv._wait_until.assert_called_once_with(drv._position_done, 3.0)

    def test_reobserve_joint_ptp_applies_observe_scales(self):
        ctrl = mock.MagicMock()
        ctrl.move_to_traj.return_value = False
        drv = mock.MagicMock()
        v_base = np.array([0.9, 0.9, 0.9, 1.5, 1.5, 1.5], dtype=np.float64)
        j_base = np.array([5.6, 12.1, 7.4, 7.5, 12.2, 9.2], dtype=np.float64)
        calls = []

        def fake_ptp(controller, grasp_driver, T_goal, **kw):
            calls.append(kw)
            return False

        with mock.patch.object(grasp_flow, "_pregrasp_ptp",
                               side_effect=fake_ptp):
            grasp_flow._reobserve(
                ctrl, None, None, drv, {}, np.eye(3), 0.75,
                np.array([0.30, -0.15, 0.05]), "block", np.eye(4), {},
                {"cam_dist_m": 0.27},
                observe_joint_ptp=True,
                max_joint_vel=v_base,
                max_joint_jerk=j_base,
            )
            grasp_flow._reobserve(
                ctrl, None, None, drv, {}, np.eye(3), 0.75,
                np.array([0.30, -0.15, 0.05]), "block", np.eye(4), {},
                {"cam_dist_m": 0.27, "observe_nominal_s": 1.0,
                 "observe_vel_scale": 1.25, "observe_jerk_scale": 2.5},
                observe_joint_ptp=True,
                max_joint_vel=v_base,
                max_joint_jerk=j_base,
            )
            grasp_flow._reobserve(
                ctrl, None, None, drv, {}, np.eye(3), 0.75,
                np.array([0.30, -0.15, 0.05]), "block", np.eye(4), {},
                {"cam_dist_m": 0.27, "observe_nominal_s": 1.0,
                 "observe_vel_scale": 1.25, "observe_jerk_scale": 2.5},
                observe_joint_ptp=True,
                max_joint_vel=0.9,
                max_joint_jerk=None,
            )

        self.assertEqual(len(calls), 3)
        self.assertEqual(calls[0]["nominal_s"], 2.0)
        np.testing.assert_allclose(calls[0]["max_joint_vel"], v_base)
        np.testing.assert_allclose(calls[0]["max_joint_jerk"], j_base)
        self.assertEqual(calls[1]["nominal_s"], 1.0)
        np.testing.assert_allclose(calls[1]["max_joint_vel"], v_base * 1.25)
        np.testing.assert_allclose(calls[1]["max_joint_jerk"], j_base * 2.5)
        self.assertEqual(calls[2]["nominal_s"], 1.0)
        self.assertAlmostEqual(calls[2]["max_joint_vel"], 0.9 * 1.25)
        self.assertIsNone(calls[2]["max_joint_jerk"])

    def test_direct_switches_validation(self):
        """Non-bool switches and out-of-range / non-null-able line-dev
        values refuse to parse (a yaml '1' must never silently arm the
        C++ paths)."""
        for key in ("direct_s6_advance", "direct_outbound_phase_sync",
                    "direct_return_blended_arc"):
            out = grasp_flow.parse_side_reobserve_cfg({key: True})
            self.assertIs(out[key], True)
            for bad in (1, "yes", 0.5, [True]):
                with self.assertRaises(ValueError, msg=f"{key}={bad!r}"):
                    grasp_flow.parse_side_reobserve_cfg({key: bad})
        for bad in (0.0, 0.001, 0.006, True, float("nan"), "0.004"):
            with self.assertRaises(ValueError, msg=f"line_dev={bad!r}"):
                grasp_flow.parse_side_reobserve_cfg(
                    {"direct_descend_line_dev_m": bad})
        out = grasp_flow.parse_side_reobserve_cfg(
            {"direct_descend_line_dev_m": 0.004})
        self.assertAlmostEqual(out["direct_descend_line_dev_m"], 0.004)
        for bad in (0.0, -1.0, 2.5, True, float("nan"), "1.55"):
            with self.assertRaises(ValueError, msg=f"ret_scale={bad!r}"):
                grasp_flow.parse_side_reobserve_cfg(
                    {"direct_return_vel_scale": bad})
        self.assertAlmostEqual(
            grasp_flow.parse_side_reobserve_cfg(
                {"direct_return_vel_scale": 1.55})["direct_return_vel_scale"],
            1.55)


# ---------------------------------------------------------------------------
# T2 — _j1_aim_at_ready
# ---------------------------------------------------------------------------

class _QCtrl:
    def __init__(self, q6):
        self._q_target = np.asarray(q6, dtype=np.float64).copy()
        self._n = 6
        self._send_thread = None


class J1AimAtReadyTests(unittest.TestCase):

    def test_j1_needed_rad_negative_z_axis_sign(self):
        # RS base J1 axis points -Z: object at (+0.40, -0.25) base-xy must
        # produce +32.01 deg, never the mirror.
        got = math.degrees(j1_needed_rad((0.40, -0.25)))
        self.assertAlmostEqual(got, 32.01, places=2)
        self.assertAlmostEqual(
            math.degrees(j1_needed_rad((0.40, 0.25))), -32.01, places=2)

    def test_deadband_below_8deg_zero_motion(self):
        q0 = [0.0, 0.1, -0.2, 0.3, 0.4, -0.5]
        ctrl = _QCtrl(q0)
        q1_goal = math.radians(5.5)  # |dq| = 5.5 deg < 8 deg
        with mock.patch.object(grasp_flow, "rotate_j1_to_rad") as rot:
            rec = grasp_flow._j1_aim_at_ready(
                ctrl, mock.Mock(), q1_goal, {"enabled": True},
                min_delta_deg=8.0, settle_s=0.12)
        self.assertFalse(rec["moved"])
        self.assertEqual(rec["reason"], "within_deadband")
        self.assertAlmostEqual(rec["dq_deg"], 5.5, places=6)
        self.assertAlmostEqual(rec["q1_goal_deg"], 5.5, places=6)
        rot.assert_not_called()
        np.testing.assert_allclose(ctrl._q_target, np.asarray(q0))

    def test_moved_35deg_j1_only_and_rebaseline(self):
        q0 = np.array([0.0, 0.11, -0.22, 0.33, 0.44, -0.55])
        ctrl = _QCtrl(q0)
        q1_goal = math.radians(35.0)
        seen = {}

        def _rot(controller, driver, goal, cfg, **kw):
            seen["goal"] = float(goal)
            seen["cfg"] = dict(cfg)
            # rotate_j1_to_rad's own contract: qb = qa with only [0]
            # rewritten — emulate by touching J1 only.
            controller._q_target[0] = float(goal)
            return True

        es = mock.Mock()
        with mock.patch.object(grasp_flow, "rotate_j1_to_rad",
                               side_effect=_rot) as rot, \
                mock.patch.object(grasp_flow, "_wait_arm_still") as ws, \
                mock.patch.object(grasp_flow, "_estop_get",
                                  return_value=es), \
                mock.patch.object(grasp_flow, "_trace_mark") as tm:
            rec = grasp_flow._j1_aim_at_ready(
                ctrl, mock.Mock(), q1_goal,
                {"enabled": False, "j1_vel_rad_s": 0.5},
                min_delta_deg=8.0, settle_s=0.12)
        self.assertTrue(rec["moved"])
        self.assertAlmostEqual(rec["dq_deg"], 35.0, places=6)
        self.assertAlmostEqual(rec["q1_after_deg"], 35.0, places=6)
        rot.assert_called_once()
        self.assertAlmostEqual(seen["goal"], q1_goal, places=9)
        # cfg forced enabled with our deadband/velocity
        self.assertTrue(seen["cfg"]["enabled"])
        self.assertEqual(seen["cfg"]["min_delta_deg"], 8.0)
        self.assertEqual(seen["cfg"]["j1_vel_rad_s"], 0.5)
        # J2..J6 untouched by the aim
        np.testing.assert_allclose(ctrl._q_target[1:], q0[1:])
        self.assertEqual(ctrl._q_target[0], q1_goal)
        ws.assert_called_once_with(mock.ANY, 0.12, max_wait_s=0.60)
        es.mark_rest.assert_called_once_with(ctrl._q_target)
        tm.assert_called_once_with(mock.ANY, "j1_aim")

    def test_rotate_failure_reports_unmoved(self):
        ctrl = _QCtrl(np.zeros(6))
        with mock.patch.object(grasp_flow, "rotate_j1_to_rad",
                               return_value=False):
            rec = grasp_flow._j1_aim_at_ready(
                ctrl, mock.Mock(), math.radians(30.0), {"enabled": True})
        self.assertFalse(rec["moved"])
        self.assertEqual(rec["reason"], "rotate_failed")

    def test_estop_propagates(self):
        from utils.estop import EStopAbort
        ctrl = _QCtrl(np.zeros(6))
        with mock.patch.object(grasp_flow, "rotate_j1_to_rad",
                               side_effect=EStopAbort("latched")):
            with self.assertRaises(EStopAbort):
                grasp_flow._j1_aim_at_ready(
                    ctrl, mock.Mock(), math.radians(30.0),
                    {"enabled": True})


# ---------------------------------------------------------------------------
# T3 — compute_direct_landing_backoff_m
# ---------------------------------------------------------------------------

class DirectLandingBackoffTests(unittest.TestCase):

    _KW = dict(
        tilt_rad=math.radians(60.0),
        heading_offset_rad=0.0,
        open_axis="short",
        jaw_width_m=0.035,
        object_length_m=0.067,
        block_height_m=0.040,
        forward_push_m=0.012,
        fingertip_beyond_tcp_m=0.012,
        finger_half_thickness_m=0.008,
        front_clear_m=0.020,
        land_max_m=0.076,
    )

    def test_bounds_and_extra(self):
        d_land, extra = compute_direct_landing_backoff_m(
            d_cand_m=0.062, **self._KW)
        self.assertGreaterEqual(d_land, 0.062)
        self.assertLessEqual(d_land, 0.076)
        self.assertAlmostEqual(extra, d_land - 0.062)

    def test_reachable_ladder_falls_down(self):
        seen = []

        def reach(d):
            seen.append(d)
            return False  # nothing reachable

        d_land, extra = compute_direct_landing_backoff_m(
            d_cand_m=0.062, reachable_fn=reach, **self._KW)
        self.assertEqual(d_land, 0.062)
        self.assertEqual(extra, 0.0)
        self.assertGreaterEqual(len(seen), 2)

    def test_first_reachable_wins(self):
        def reach(d):
            return d <= 0.066  # d_want fails, the midpoint rung lands

        d_land, extra = compute_direct_landing_backoff_m(
            d_cand_m=0.062, reachable_fn=reach, **self._KW)
        self.assertLessEqual(d_land, 0.076)
        self.assertGreaterEqual(d_land, 0.062)
        self.assertAlmostEqual(extra, d_land - 0.062)

    def test_missing_dims_uses_land_max(self):
        kw = dict(self._KW)
        kw.update(jaw_width_m=None, object_length_m=None, open_axis="")
        d_land, extra = compute_direct_landing_backoff_m(
            d_cand_m=0.062, **kw)
        self.assertEqual(d_land, 0.076)
        self.assertAlmostEqual(extra, 0.014)


# ---------------------------------------------------------------------------
# T4 — S6 deterministic advance_tool_x_m + TARGET_LOST retreat
# ---------------------------------------------------------------------------

SIDE_GRASP6D = (0.30, 0.00, 0.02, 0.0, 0.0, 0.0)
SIDE_PRE6D = (0.30, 0.00, 0.10, 0.0, 0.0, 0.0)
SIDE_INS = 0.026


def _side_target0():
    from utils.visual_servo import object_ref_from_grasp6d
    return object_ref_from_grasp6d(SIDE_GRASP6D, SIDE_INS)


class _World:
    """Deterministic synthetic rig (same convention as
    tests/test_oneshot_servo.py FakeWorld): camera +Z points down
    (-base Z); a single base-frame object point re-encoded into a
    camera-space pick.position on every frame."""

    def __init__(self, obj_base, pre_xyz, *, cam_z_above_tcp=0.20):
        self.obj = np.asarray(obj_base, dtype=np.float64).reshape(3)
        self.tcp_xyz = np.asarray(pre_xyz, dtype=np.float64).reshape(3)
        self.K = np.array(
            [[600.0, 0.0, 640.0], [0.0, 600.0, 360.0], [0.0, 0.0, 1.0]],
            dtype=np.float64)
        self.R_cb = np.diag([1.0, -1.0, -1.0])
        self.T_tcp2cam = np.eye(4)
        self.T_tcp2cam[:3, :3] = self.R_cb
        self.T_tcp2cam[:3, 3] = np.array([0.0, 0.0, cam_z_above_tcp])
        self.color = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.depth_mm = np.full((720, 1280), 254, dtype=np.uint16)

    def cam_to_base(self):
        T = self.T_tcp2cam.copy()
        T[:3, 3] = self.tcp_xyz + self.T_tcp2cam[:3, 3]
        return T

    def get_frame(self):
        return self.color, self.depth_mm


def _world_grasps(world):
    """estimate_grasps side_effect: cam-space position encoding obj."""
    from utils.base_frame_grasp import predict_pixel
    from utils.ordinary_grasp import GraspPose
    T = world.cam_to_base()
    p_cam = np.linalg.inv(T[:3, :3]) @ (world.obj - T[:3, 3])
    px = predict_pixel(world.obj, T, world.K) or (640.0, 360.0)
    cx, cy = int(round(px[0])), int(round(px[1]))
    rect = np.array(
        [[cx - 10, cy - 20], [cx + 10, cy - 20],
         [cx + 10, cy + 20], [cx - 10, cy + 20]], dtype=np.float32)
    g = GraspPose(
        class_name="block", conf=0.9,
        bbox_xyxy=(cx - 12, cy - 22, cx + 12, cy + 22),
        center_px=(cx, cy),
        position=np.asarray(p_cam, dtype=np.float64),
        rotation=np.eye(3), tcp_rotation=np.eye(3),
        jaw_width_m=0.035, object_length_m=0.067, angle_deg=0.0,
        rect_points=rect,
        short_edge_points=np.array(
            [[cx - 10.0, cy], [cx + 10.0, cy]], dtype=np.float32),
        valid_depth_pixels=200,
        mask=np.ones((720, 1280), dtype=bool))
    return [g]


class _FakeMove:
    def __init__(self):
        self.calls = []

    def move(self, pose6d, dur):
        self.calls.append((tuple(float(v) for v in pose6d), float(dur)))
        return True

    def wait_motion(self, _dur):
        pass

    def sleep(self, _s):
        pass

    def feedback_ok(self):
        return True


def _side_cfg(**kw):
    base = dict(
        enabled=True,
        mode="oneshot",
        oneshot_plane_2d=True,
        oneshot_align_move=True,
        convergence_threshold_m=0.003,
        max_frame_failures=3,
        max_reassoc_px=250.0,
        oneshot_limit_m=0.018,
        oneshot_settle_s=0.0,
        settle_time_s=0.0,
        oneshot_side_insertion_m=0.015,
        oneshot_z_down_limit_m=0.012,
        oneshot_z_up_limit_m=0.018,
        oneshot_live_table_clear_m=0.009,
    )
    base.update(kw)
    return ServoConfig(**base)


def _run_side_servo(world, cfg, *, advance=0.0, fm=None, detect_fn=None):
    from utils.visual_servo import ServoContext, ServoLogger
    fm = fm or _FakeMove()
    with tempfile.TemporaryDirectory() as td:
        logger = ServoLogger(Path(td) / "servo")
        ctx = ServoContext(
            get_frame=world.get_frame,
            detect=(detect_fn if detect_fn is not None
                    else (lambda _img: [object()])),
            cam_to_base=world.cam_to_base,
            measure_table_z_fn=None,
            move=fm.move,
            wait_motion=fm.wait_motion,
            feedback_ok=fm.feedback_ok,
            estop_check=lambda: None,
            estop_present=lambda: True,
            sleep=fm.sleep,
            K=world.K,
            depth_quantile=0.75,
            class_name="block",
            ik_precheck=None,
            fingertip_beyond_tcp_m=0.0,
            finger_half_thickness_m=0.008,
            allowed_sources=("cam_position",),
            jaw_is_full_open=True,
            on_annotated_frame=None,
            wait_still=None,
            T_hand_eye=None,
        )
        with mock.patch("utils.visual_servo.estimate_grasps",
                        side_effect=lambda *_a, **_k: _world_grasps(world)):
            res = run_visual_servo(
                ctx, cfg, grasp6d=SIDE_GRASP6D, pre6d=SIDE_PRE6D,
                insertion_depth_m=SIDE_INS, logger=logger,
                advance_tool_x_m=float(advance))
    return res, fm


class ServoAdvanceToolXTests(unittest.TestCase):
    """T4 铁律: advance_tool_x_m is a pure geometric scalar (d_land-d_cand)
    merged into the physical align move — res.offset's tool_x component is
    locked to 0.0 either way (tool_y here == base_y, tool_x == base_x)."""

    def test_within_limit_single_move_merges_advance(self):
        target0 = _side_target0()
        zg = SIDE_GRASP6D[2]
        obj = target0 + np.array([0.0, 0.010, zg + 0.015 - target0[2]])
        world = _World(obj, np.array(SIDE_PRE6D[:3]))
        fm = _FakeMove()
        res, fm = _run_side_servo(world, _side_cfg(), advance=0.014, fm=fm)
        self.assertTrue(res.land_adv_done)
        # tool_x correction strictly zero
        np.testing.assert_allclose(float(res.offset[0]), 0.0, atol=1e-12)
        self.assertAlmostEqual(float(res.offset[1]), 0.010, places=9)
        # one physical move: +10 mm lateral AND +14 mm forward (base_x)
        self.assertEqual(len(fm.calls), 1, fm.calls)
        move_xyz = np.asarray(fm.calls[0][0][:3])
        pre = np.array(SIDE_PRE6D[:3])
        self.assertAlmostEqual(float(move_xyz[0] - pre[0]), 0.014, places=6)
        self.assertAlmostEqual(float(move_xyz[1] - pre[1]), 0.010, places=6)

    def test_over_limit_splits_step1_pure_lateral(self):
        target0 = _side_target0()
        zg = SIDE_GRASP6D[2]
        obj = target0 + np.array([0.0, 0.024, zg + 0.015 - target0[2]])
        world = _World(obj, np.array(SIDE_PRE6D[:3]))
        fm = _FakeMove()
        res, fm = _run_side_servo(world, _side_cfg(), advance=0.014, fm=fm)
        self.assertTrue(len(fm.calls) >= 2, fm.calls)
        pre = np.array(SIDE_PRE6D[:3])
        step1 = np.asarray(fm.calls[0][0][:3])
        # step_1: half lateral only — tool_x displacement must be zero
        self.assertAlmostEqual(float(step1[0] - pre[0]), 0.0, places=9)
        self.assertAlmostEqual(float(step1[1] - pre[1]), 0.012, places=6)
        # step_2 carries the remaining lateral + the 14 mm forward advance
        step2 = np.asarray(fm.calls[1][0][:3])
        self.assertAlmostEqual(float(step2[0] - step1[0]), 0.014, places=6)
        self.assertTrue(res.land_adv_done)
        np.testing.assert_allclose(float(res.offset[0]), 0.0, atol=1e-12)

    def test_deadband_lateral_still_advances(self):
        """Lateral/Z already inside the deadband but advance pending -> one
        pure-advance move to land on the standard pre6d."""
        target0 = _side_target0()
        world = _World(target0, np.array(SIDE_PRE6D[:3]))
        fm = _FakeMove()
        res, fm = _run_side_servo(world, _side_cfg(), advance=0.014, fm=fm)
        self.assertTrue(res.land_adv_done)
        np.testing.assert_allclose(float(res.offset[0]), 0.0, atol=1e-12)
        self.assertEqual(len(fm.calls), 1, fm.calls)
        move_xyz = np.asarray(fm.calls[0][0][:3])
        self.assertAlmostEqual(
            float(move_xyz[0] - SIDE_PRE6D[0]), 0.014, places=6)
        self.assertAlmostEqual(
            float(move_xyz[1] - SIDE_PRE6D[1]), 0.0, places=6)

    def test_no_advance_keeps_legacy_bits(self):
        target0 = _side_target0()
        zg = SIDE_GRASP6D[2]
        obj = target0 + np.array([0.0, 0.010, zg + 0.015 - target0[2]])
        world = _World(obj, np.array(SIDE_PRE6D[:3]))
        res, fm = _run_side_servo(world, _side_cfg(), advance=0.0)
        self.assertFalse(res.land_adv_done)
        np.testing.assert_allclose(
            np.asarray(res.offset), np.array([0.0, 0.010, 0.0]), atol=1e-9)

    def test_step2_non_split_keeps_full_adv_vec(self):
        """20261124-04 R1 regression: step_1 (non-split) already landed
        +adv_vec with land_adv_done=True — the step_2 target must STILL
        carry the full advance. The old code sent xp+cum+step_2+0 and the
        arm physically reversed back to pre6d_land."""
        target0 = _side_target0()
        zg = SIDE_GRASP6D[2]
        obj0 = target0 + np.array([0.0, 0.010, zg + 0.015 - target0[2]])
        world = _World(obj0, np.array(SIDE_PRE6D[:3]))
        fm = _FakeMove()
        orig_move = fm.move

        def move_shift(pose6d, dur):
            out = orig_move(pose6d, dur)
            if len(fm.calls) == 1:
                # target drifts +8 mm laterally after step_1 -> the
                # confirm frame sees an 8 mm residual (> 5 mm confirm
                # deadband, < 18 mm split limit) -> step_2 fires.
                world.obj = obj0 + np.array([0.0, 0.008, 0.0])
            return out

        fm.move = move_shift
        res, _ = _run_side_servo(world, _side_cfg(), advance=0.014, fm=fm)
        self.assertTrue(res.land_adv_done)
        self.assertGreaterEqual(len(fm.calls), 2, fm.calls)
        pre = np.array(SIDE_PRE6D[:3])
        # EVERY move target's tool_x (base_x here) keeps the full advance —
        # a target < pre+adv_x means the arm drove BACK under the land plane.
        for i, (pose6d, _d) in enumerate(fm.calls):
            self.assertGreaterEqual(
                float(pose6d[0]), pre[0] + 0.014 - 1e-9,
                f"move {i} target x={pose6d[0]:.4f} regressed below "
                f"pre6d_land+adv ({pre[0] + 0.014:.4f})")

    def test_parse_retreat_flag(self):
        vs = parse_servo_config({"oneshot_retreat_on_target_lost": True})
        self.assertTrue(vs.oneshot_retreat_on_target_lost)
        vs = parse_servo_config({})
        self.assertFalse(vs.oneshot_retreat_on_target_lost)
        with self.assertRaises(Exception):
            parse_servo_config({"oneshot_retreat_on_target_lost": "yes"})


# ---------------------------------------------------------------------------
# T4b — _execute_grasp: TARGET_LOST retreat / ServoAbort held_low
# ---------------------------------------------------------------------------

class _ExecCtrl:
    def __init__(self):
        self.moves = []

    def move_to_traj(self, *pose6d, duration=1.5, **kw):
        self.moves.append(tuple(float(v) for v in pose6d))
        return True


class _ExecDrv:
    def __init__(self):
        self.calls = []

    def open_gripper(self, *a, **k):
        pass

    def grasp(self):
        self.calls.append("close")
        return True

    def rest_gripper(self):
        self.calls.append("rest")


class ExecuteGraspTargetLostTests(unittest.TestCase):

    _READY = {"x": 0.25, "y": 0.0, "z": 0.35,
              "roll": 0.0, "pitch": 0.7, "yaw": 0.0}

    def _run(self, hook_exc, *, retreat):
        rep: dict = {}
        held: list = []
        drv = _ExecDrv()

        def _hook(*_a, **_k):
            raise hook_exc

        with mock.patch.object(grasp_flow, "_wait_motion",
                               lambda *_a, **_k: None), \
                mock.patch.object(grasp_flow, "_attempt_close") as ac, \
                mock.patch.object(grasp_flow, "_move_ready_g") as mrg:
            ok = grasp_flow._execute_grasp(
                _ExecCtrl(), drv, SIDE_GRASP6D, SIDE_PRE6D,
                dict(self._READY),
                dry_run=False, table_z_m=0.0, pregrasp_offset_m=0.08,
                pregrasp_adjust_hook=_hook,
                servo_retreat_on_target_lost=retreat,
                held_out=held, exec_report=rep)
        return ok, rep, held, drv, ac, mrg

    def test_target_lost_retreats_to_ready(self):
        ok, rep, held, drv, ac, mrg = self._run(
            ServoAbort(Termination.TARGET_LOST), retreat=True)
        self.assertFalse(ok)
        ac.assert_not_called()          # never a blind push-in / close
        mrg.assert_called_once()
        self.assertEqual(rep["status"], "servo_target_lost")
        self.assertEqual(held, [])
        self.assertIn("rest", drv.calls)

    def test_target_lost_without_retreat_holds(self):
        """retreat off keeps the incumbent abort contract (hold in place)."""
        ok, rep, held, drv, ac, mrg = self._run(
            ServoAbort(Termination.TARGET_LOST), retreat=False)
        self.assertFalse(ok)
        ac.assert_not_called()
        mrg.assert_not_called()
        self.assertEqual(rep["status"], "servo_abort")
        self.assertEqual(held, [True])

    def test_feedback_lost_holds_low_and_locks(self):
        ok, rep, held, drv, ac, mrg = self._run(
            ServoAbort(Termination.FEEDBACK_LOST), retreat=True)
        self.assertFalse(ok)
        ac.assert_not_called()
        mrg.assert_not_called()
        self.assertEqual(rep["status"], "servo_abort")
        self.assertEqual(held, [True])


# ---------------------------------------------------------------------------
# T3b — _execute_grasp: pregrasp_land_extra_m lands the PTP target
# ---------------------------------------------------------------------------

class ExecuteGraspLandingBackoffTests(unittest.TestCase):

    _READY = {"x": 0.25, "y": 0.0, "z": 0.35,
              "roll": 0.0, "pitch": 0.7, "yaw": 0.0}

    def test_land_extra_backs_off_move_target(self):
        rep: dict = {}
        drv = _ExecDrv()
        ctrl = _ExecCtrl()
        g6d = (0.30, 0.0, 0.02, 0.0, math.pi / 2, 0.0)
        p6d = (0.30, 0.0, 0.10, 0.0, math.pi / 2, 0.0)
        with mock.patch.object(grasp_flow, "_wait_motion",
                               lambda *_a, **_k: None):
            grasp_flow._execute_grasp(
                ctrl, drv, g6d, p6d, dict(self._READY),
                dry_run=False, table_z_m=0.0, pregrasp_offset_m=0.08,
                pregrasp_land_extra_m=0.014, exec_report=rep)
        # first move leg target = p6d - 14 mm * tool_x; tool_x of
        # R_y(90deg) is (+x? -> check numerically) — assert magnitude.
        tgt = np.asarray(ctrl.moves[0][:3])
        want = np.asarray(p6d[:3]) - 0.014 * pose6d_to_mat4(
            0, 0, 0, *p6d[3:])[:3, 0]
        np.testing.assert_allclose(tgt, want, atol=1e-9)


# ---------------------------------------------------------------------------
# T0 — phase4_direct_gate_audit report C + kinematics replay
# ---------------------------------------------------------------------------

def _write_session(root: Path, name: str, info: dict) -> Path:
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "info.json").write_text(
        __import__("json").dumps(info), encoding="utf-8")
    return d


def _direct_info_dict(dy_raw=0.005, moved=True, dq=20.0, status="holding"):
    return {
        "mode": "side_grasp", "class_name": "block",
        "reobserve": {"mode": "j1_aim_direct",
                      "j1_aim": {"moved": moved, "dq_deg": dq}},
        "execution": {"status": status},
        "grasp_cfg": {},
        "attitude_select": {"family": "side", "tilt_deg": 60.0,
                            "open_axis": "short"},
    }


class AuditReportCTests(unittest.TestCase):

    def test_report_c_hold_on_no_direct_sessions(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rep = audit.report_c_j1_aim(root, [])
            self.assertEqual(rep["direct_sessions"], 0)
            self.assertFalse(rep["verdict"]["pass"])
            self.assertIn("HOLD", rep["verdict"]["verdict"])

    def test_report_c_counts_direct_sessions(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sessions = []
            # 12 direct runs, |dy_raw| ~5mm -> gate should still HOLD
            # because dy data lives in servo_log.json (not written here) —
            # verdict requires n>=10 dy samples.
            for i in range(12):
                sessions.append(_write_session(
                    root, f"20261123-210{i:02d}_block",
                    _direct_info_dict(dq=20.0 + i)))
            rep = audit.report_c_j1_aim(root, sessions)
            self.assertEqual(rep["direct_sessions"], 12)
            self.assertEqual(rep["j1_aim"]["moved"], 12)
            self.assertIn("HOLD", rep["verdict"]["verdict"])
            # one servo_target_lost session is counted
            sessions.append(_write_session(
                root, "20261123-220000_block",
                _direct_info_dict(status="servo_target_lost")))
            rep = audit.report_c_j1_aim(root, sessions)
            self.assertEqual(rep["servo_target_lost"], 1)

    def test_report_c_dy_gate_from_servo_log(self):
        import json as _json
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sessions = []
            for i in range(10):
                sess = _write_session(
                    root, f"20261123-210{i:02d}_block",
                    _direct_info_dict())
                sd = sess / "servo"
                sd.mkdir()
                (sd / "servo_log.json").write_text(_json.dumps({
                    "iterations": [{"iter": 0,
                                    "plane2d_diag": {"dy_raw_m": 0.004}}],
                    "land_adv_done": True}), encoding="utf-8")
                sessions.append(sess)
            rep = audit.report_c_j1_aim(root, sessions)
            self.assertEqual(rep["dy_tool_y_stats_mm"]["n"], 10)
            self.assertLess(rep["dy_tool_y_stats_mm"]["p95"], 10.0)
            self.assertTrue(rep["verdict"]["pass"], rep["verdict"])
            self.assertIn("PASS", rep["verdict"]["verdict"])
            self.assertEqual(rep["land_adv_done"]["hits"], 10)


class AuditKinematicsReplayTests(unittest.TestCase):

    def test_empty_sessions_returns_ok_or_skipped(self):
        rep = audit.audit_kinematics_replay([], log=lambda *a: None)
        self.assertIn(rep.get("status"), ("ok", "skipped"))
        self.assertEqual(rep.get("sessions", 0), 0)

    @unittest.skipUnless(
        (GRASP_ROOT / "Log" / "stop").is_dir(), "no Log/stop on this rig")
    def test_real_log_replay_runs(self):
        sessions = audit._session_dirs(GRASP_ROOT / "Log" / "stop")
        rep = audit.audit_kinematics_replay(sessions, log=lambda *a: None)
        self.assertIn(rep.get("status"), ("ok", "skipped"))
        if rep.get("status") == "ok":
            self.assertGreaterEqual(rep["sessions"], 1)


if __name__ == "__main__":
    unittest.main()
