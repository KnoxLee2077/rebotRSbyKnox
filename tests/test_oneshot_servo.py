"""Offline tests for S6 oneshot visual servo (2026-11-22 task book).

Covers:
  * zero-move rule: mode="oneshot" never calls ctx.move for 0/8/25 mm
    offsets, and sleeps oneshot_settle_s BEFORE get_frame (the dwell covers
    the pregrasp_settle_s that grasp_flow skips while a hook is mounted);
  * dead band + amplitude cap: raw < 3 mm -> zero offset (CONVERGED),
    raw 24 mm -> clamped to the 18 mm oneshot_limit_m;
  * IK precheck: full offset rejected but half accepted -> half returned;
    both rejected -> zero offset, reason=ik_failed, grasp still proceeds;
  * --side wiring: allowed_sources ("top_surface",) suppresses the
    cam_position/rgb_centroid 2D fallbacks (oblique front-face bias), the
    run_s6_servo / run_top_wrap_retry gates keep pre_close_check top-only;
  * _pregrasp_ptp line check uses a LOCAL pinocchio.Data (not
    controller._data, which the 500 Hz gravity loop races), with a
    controller._data fallback only when the model lacks createData.

Run: python -m unittest tests/test_oneshot_servo.py
"""

import math
import sys
import tempfile
import time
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

from utils import grasp_flow  # noqa: E402
from utils.attitude_candidates import servo_allowed  # noqa: E402
from utils.base_frame_grasp import (  # noqa: E402
    centroid_to_base_xy,
    predict_pixel,
)
from utils.ordinary_grasp import GraspPose  # noqa: E402
from utils.transforms import pose6d_to_mat4  # noqa: E402
from utils.visual_servo import (  # noqa: E402
    ServoConfig,
    ServoConfigError,
    ServoContext,
    ServoLogger,
    Termination,
    measure_object_base,
    parse_servo_config,
    run_visual_servo,
)


def _make_grasp(
    *,
    class_name: str = "block",
    center_px: tuple[float, float] = (640.0, 360.0),
    position: np.ndarray | None = None,
    valid: bool = True,
    mask: np.ndarray | None = None,
    conf: float = 0.9,
) -> GraspPose:
    """Same minimal GraspPose fixture as visual_servo_offline_check."""
    cx, cy = int(round(center_px[0])), int(round(center_px[1]))
    if position is None and valid:
        position = np.array([0.0, 0.0, 0.15], dtype=np.float64)
    rect = np.array(
        [[cx - 10, cy - 20], [cx + 10, cy - 20],
         [cx + 10, cy + 20], [cx - 10, cy + 20]],
        dtype=np.float32,
    )
    return GraspPose(
        class_name=class_name,
        conf=conf,
        bbox_xyxy=(cx - 12, cy - 22, cx + 12, cy + 22),
        center_px=(cx, cy),
        position=position,
        rotation=np.eye(3, dtype=np.float64) if valid else None,
        tcp_rotation=np.eye(3, dtype=np.float64) if valid else None,
        jaw_width_m=0.04,
        object_length_m=0.08,
        angle_deg=0.0,
        rect_points=rect,
        short_edge_points=np.array([[cx - 10.0, cy], [cx + 10.0, cy]], dtype=np.float32),
        valid_depth_pixels=100 if valid else 0,
        rejected_reason=None if valid else "invalid_depth",
        mask=mask,
    )


class FakeWorld:
    """Synthetic camera rig where camera +Z points down (-base Z) — same
    geometry as visual_servo_offline_check.FakeWorld."""

    def __init__(self, obj_base, pre_xyz, *, cam_z_above_tcp: float = 0.20):
        self.obj_base = np.asarray(obj_base, dtype=np.float64).reshape(3)
        self.tcp_xyz = np.asarray(pre_xyz, dtype=np.float64).reshape(3)
        self.K = np.array(
            [[600.0, 0.0, 640.0], [0.0, 600.0, 360.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        self.R_cb = np.diag([1.0, -1.0, -1.0])
        self.T_tcp2cam = np.eye(4, dtype=np.float64)
        self.T_tcp2cam[:3, :3] = self.R_cb
        self.T_tcp2cam[:3, 3] = np.array([0.0, 0.0, cam_z_above_tcp], dtype=np.float64)
        self.color = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.depth_mm = np.full((720, 1280), 254, dtype=np.uint16)

    def cam_to_base(self) -> np.ndarray:
        T = self.T_tcp2cam.copy()
        T[:3, 3] = self.tcp_xyz + self.T_tcp2cam[:3, 3]
        return T

    def get_frame(self):
        return self.color, self.depth_mm


class FakeMove:
    def __init__(self, world: FakeWorld | None = None):
        self.calls: list = []
        self.world = world
        self.sleeps: list[float] = []

    def move(self, pose6d, dur) -> bool:
        self.calls.append((tuple(float(x) for x in pose6d), float(dur)))
        return True

    def wait_motion(self, _dur) -> None:
        pass

    def sleep(self, s) -> None:
        self.sleeps.append(float(s))

    def feedback_ok(self) -> bool:
        return True


def _fake_world_grasps(world: FakeWorld) -> list:
    T = world.cam_to_base()
    p_cam = np.linalg.inv(T[:3, :3]) @ (world.obj_base - T[:3, 3])
    px = predict_pixel(world.obj_base, T, world.K) or (640.0, 360.0)
    return [_make_grasp(class_name="block", center_px=px, position=p_cam, valid=True)]


GRASP6D = (0.30, 0.00, 0.04, 0.0, 0.7, 0.0)
PRE6D = (0.30, 0.00, 0.12, 0.0, 0.7, 0.0)
INS = 0.026


def _target0() -> np.ndarray:
    from utils.visual_servo import object_ref_from_grasp6d
    return object_ref_from_grasp6d(GRASP6D, INS)


def _oneshot_cfg(**kw) -> ServoConfig:
    base = dict(
        enabled=True,
        mode="oneshot",
        convergence_threshold_m=0.003,
        max_frame_failures=3,
        max_reassoc_px=250.0,
        oneshot_limit_m=0.018,
        oneshot_settle_s=0.15,
        settle_time_s=0.0,
    )
    base.update(kw)
    return ServoConfig(**base)


def _run_oneshot(world: FakeWorld, fm: FakeMove, cfg: ServoConfig, *,
                 events: list | None = None, ik_precheck=None,
                 allowed_sources=None, grasps_fn=None, dry_run: bool = False,
                 td: Path):
    logger = ServoLogger(td / "servo")

    def _get_frame():
        if events is not None:
            events.append("get_frame")
        return world.get_frame()

    def _sleep(s):
        if events is not None:
            events.append(("sleep", float(s)))
        fm.sleep(s)

    ctx = ServoContext(
        get_frame=_get_frame,
        detect=lambda _img: [object()],
        cam_to_base=world.cam_to_base,
        move=fm.move,
        wait_motion=fm.wait_motion,
        feedback_ok=fm.feedback_ok,
        estop_check=lambda: None,
        estop_present=lambda: True,
        sleep=_sleep,
        K=world.K,
        depth_quantile=0.75,
        class_name="block",
        ik_precheck=ik_precheck,
        allowed_sources=(allowed_sources if allowed_sources is not None
                         else ("top_surface", "cam_position", "rgb_centroid")),
    )
    fn = grasps_fn or (lambda *_a, **_k: _fake_world_grasps(world))
    with mock.patch("utils.visual_servo.estimate_grasps", side_effect=fn):
        res = run_visual_servo(
            ctx, cfg, grasp6d=GRASP6D, pre6d=PRE6D, insertion_depth_m=INS,
            logger=logger, dry_run=dry_run,
        )
    return res


class OneshotZeroMoveTests(unittest.TestCase):
    """T4-1: whatever the measured offset, ctx.move is NEVER called and the
    settle dwell fires before the single frame grab."""

    def test_zero_move_and_settle_order(self):
        target0 = _target0()
        for dx_mm, label in ((0.0, "0mm"), (0.008, "8mm"), (0.025, "25mm")):
            with self.subTest(offset=label), tempfile.TemporaryDirectory() as td:
                events: list = []
                world = FakeWorld(target0 + np.array([dx_mm, 0.0, 0.0]),
                                  np.array(PRE6D[:3]))
                fm = FakeMove(world)
                res = _run_oneshot(world, fm, _oneshot_cfg(),
                                   events=events, td=Path(td))
                self.assertEqual(len(fm.calls), 0,
                                 f"{label}: oneshot must never call ctx.move")
                self.assertEqual(events[0], ("sleep", 0.15),
                                 "oneshot_settle_s must precede get_frame")
                self.assertEqual(events[1], "get_frame")
                self.assertEqual(res.iterations, 1)


class OneshotDeadbandAndClampTests(unittest.TestCase):
    """T4-2: 2.1 mm inside the 3 mm dead band -> zero offset (CONVERGED);
    24 mm clamps to the 18 mm oneshot_limit_m."""

    def test_deadband_returns_zero_offset(self):
        with tempfile.TemporaryDirectory() as td:
            world = FakeWorld(_target0() + np.array([0.0021, 0.0, 0.0]),
                              np.array(PRE6D[:3]))
            fm = FakeMove(world)
            res = _run_oneshot(world, fm, _oneshot_cfg(), td=Path(td))
            self.assertEqual(res.reason, Termination.CONVERGED)
            self.assertTrue(res.converged)
            np.testing.assert_allclose(np.asarray(res.offset), np.zeros(2), atol=1e-12)

    def test_clamp_to_oneshot_limit(self):
        with tempfile.TemporaryDirectory() as td:
            world = FakeWorld(_target0() + np.array([0.024, 0.0, 0.0]),
                              np.array(PRE6D[:3]))
            fm = FakeMove(world)
            res = _run_oneshot(world, fm, _oneshot_cfg(), td=Path(td))
            self.assertEqual(res.reason, Termination.CONVERGED)
            np.testing.assert_allclose(
                np.asarray(res.offset), np.array([0.018, 0.0]), atol=1e-9)
            # final_grasp6d carries the same correction for the record
            self.assertAlmostEqual(res.final_grasp6d[0], GRASP6D[0] + 0.018, places=9)

    def test_within_limit_unclamped(self):
        with tempfile.TemporaryDirectory() as td:
            world = FakeWorld(_target0() + np.array([0.008, 0.0, 0.0]),
                              np.array(PRE6D[:3]))
            fm = FakeMove(world)
            res = _run_oneshot(world, fm, _oneshot_cfg(), td=Path(td))
            np.testing.assert_allclose(
                np.asarray(res.offset), np.array([0.008, 0.0]), atol=1e-9)


class OneshotIkPrecheckTests(unittest.TestCase):
    """T4-3: full offset rejected but half accepted -> half returned;
    both rejected -> zero offset, reason=ik_failed (grasp proceeds on the
    original grasp6d downstream)."""

    def test_halving_when_full_fails(self):
        calls: list[tuple[float, ...]] = []

        def precheck(cand6d) -> bool:
            calls.append(tuple(cand6d))
            # 16 mm fails, 8 mm passes
            return abs(float(cand6d[0]) - (GRASP6D[0] + 0.008)) < 1e-9

        with tempfile.TemporaryDirectory() as td:
            world = FakeWorld(_target0() + np.array([0.016, 0.0, 0.0]),
                              np.array(PRE6D[:3]))
            fm = FakeMove(world)
            res = _run_oneshot(world, fm, _oneshot_cfg(),
                               ik_precheck=precheck, td=Path(td))
            self.assertEqual(len(calls), 2)
            self.assertAlmostEqual(calls[0][0], GRASP6D[0] + 0.016, places=9)
            self.assertAlmostEqual(calls[1][0], GRASP6D[0] + 0.008, places=9)
            np.testing.assert_allclose(
                np.asarray(res.offset), np.array([0.008, 0.0]), atol=1e-9)
            self.assertEqual(res.reason, Termination.CONVERGED)

    def test_both_rejected_returns_zero(self):
        calls: list = []

        def precheck(cand6d) -> bool:
            calls.append(tuple(cand6d))
            return False

        with tempfile.TemporaryDirectory() as td:
            world = FakeWorld(_target0() + np.array([0.016, 0.0, 0.0]),
                              np.array(PRE6D[:3]))
            fm = FakeMove(world)
            res = _run_oneshot(world, fm, _oneshot_cfg(),
                               ik_precheck=precheck, td=Path(td))
            self.assertEqual(len(calls), 2, "full then half candidates")
            self.assertEqual(res.reason, Termination.IK_FAILED)
            self.assertFalse(res.converged)
            np.testing.assert_allclose(np.asarray(res.offset), np.zeros(2), atol=1e-12)
            self.assertEqual(len(fm.calls), 0)

    def test_target_lost_returns_zero(self):
        with tempfile.TemporaryDirectory() as td:
            world = FakeWorld(_target0(), np.array(PRE6D[:3]))
            fm = FakeMove(world)
            res = _run_oneshot(world, fm, _oneshot_cfg(),
                               grasps_fn=lambda *_a, **_k: [], td=Path(td))
            self.assertEqual(res.reason, Termination.TARGET_LOST)
            np.testing.assert_allclose(np.asarray(res.offset), np.zeros(2), atol=1e-12)
            self.assertEqual(len(fm.calls), 0)


class OneshotSideIsolationTests(unittest.TestCase):
    """T4-4: --side oblique views isolate top_surface-only measuring and
    keep the vertical pixel wrap check unmounted."""

    def test_top_surface_only_suppresses_rgb_centroid(self):
        """Depthless detection (no mask/position): with the --side source
        whitelist ("top_surface",) the measure reports nothing instead of
        degrading to the 2D rgb_centroid — zero offset, target_lost."""
        K = np.array([[600.0, 0.0, 640.0], [0.0, 600.0, 360.0], [0.0, 0.0, 1.0]])
        T = np.eye(4)
        T[:3, :3] = np.diag([1.0, -1.0, -1.0])
        T[:3, 3] = np.array([0.30, 0.00, 0.20])
        target_top = np.array([0.30, 0.00, 0.05])
        obj_true = np.array([0.31, -0.01, 0.05])
        px_obj = predict_pixel(obj_true, T, K)
        self.assertIsNotNone(px_obj)
        inv_g = _make_grasp(center_px=px_obj, valid=False)
        color = np.zeros((720, 1280, 3), dtype=np.uint8)
        depth = np.zeros((720, 1280), dtype=np.uint16)

        # Sanity: the 3-source fallback still resolves rgb_centroid.
        with mock.patch("utils.visual_servo.estimate_grasps", return_value=[inv_g]):
            m_fb = measure_object_base(
                color, depth, detect=lambda _: [], K=K, T_cam2base=T,
                class_name="block", target_top_xyz=target_top,
                max_reassoc_px=80.0, depth_quantile=0.75,
                sources=("top_surface", "cam_position", "rgb_centroid"))
        self.assertIsNotNone(m_fb)
        self.assertEqual(m_fb.source, "rgb_centroid")

        # Side whitelist: same frame -> no source produces -> target_lost.
        with tempfile.TemporaryDirectory() as td:
            world = FakeWorld(_target0() + np.array([0.010, 0.0, 0.0]),
                              np.array(PRE6D[:3]))
            fm = FakeMove(world)

            def _depthless(*_a, **_k):
                return [_make_grasp(class_name="block",
                                    center_px=px_obj, position=None, valid=False)]

            res = _run_oneshot(world, fm, _oneshot_cfg(),
                               allowed_sources=("top_surface",),
                               grasps_fn=_depthless, td=Path(td))
            self.assertEqual(res.reason, Termination.TARGET_LOST)
            np.testing.assert_allclose(np.asarray(res.offset), np.zeros(2), atol=1e-12)
            self.assertEqual(len(fm.calls), 0)

    def test_gate_math_keeps_wrap_retry_top_only(self):
        """The main.py gate split: oneshot_non_top mounts the S6 hook on
        non-top families (2026-11-22 --side S6 task book P4: decoupled from
        the top-level mode — a configured "iterative" must not switch the
        --side S6 off), while run_top_wrap_retry stays False (vertical
        finger_gap_px wrap and the tilt-comp retry never mount)."""
        vs_raw = {
            "enabled": True, "mode": "oneshot", "oneshot_non_top": True,
            "oneshot_limit_m": 0.018, "oneshot_settle_s": 0.15,
        }
        vs_cfg = parse_servo_config(vs_raw)
        att_cfg = types.SimpleNamespace(servo_non_top=False)
        att_non_top = bool(True and not servo_allowed(att_cfg, "side"))
        self.assertTrue(att_non_top)
        run_s6_servo = bool(
            vs_cfg.enabled
            and (not att_non_top or vs_cfg.oneshot_non_top))
        run_top_wrap_retry = bool(vs_cfg.enabled and not att_non_top)
        self.assertTrue(run_s6_servo)
        self.assertFalse(run_top_wrap_retry)
        # P4 decoupling: an iterative top-level mode must NOT switch the
        # --side S6 off — eff_vs_cfg forces oneshot for non-top.
        vs_iter = parse_servo_config({**vs_raw, "mode": "iterative"})
        self.assertTrue(bool(
            vs_iter.enabled
            and (not att_non_top or vs_iter.oneshot_non_top)))
        # top family keeps the full legacy stack
        att_top = bool(True and not servo_allowed(att_cfg, "top"))
        self.assertFalse(att_top)
        self.assertTrue(bool(vs_cfg.enabled and not att_top))
        # oneshot_non_top=False must not silently enable the hook either
        vs_off = parse_servo_config({**vs_raw, "oneshot_non_top": False})
        self.assertFalse(bool(
            vs_off.enabled
            and (not att_non_top or vs_off.oneshot_non_top)))

    def test_main_source_keeps_wrap_retry_under_gate(self):
        """Wiring guard: scripts/main.py forwards run_top_wrap_retry into
        utils/side_session.py::build_servo_adjust_hook, where pre_close_check
        and _run_retry remain gated under run_top_wrap_retry (decoupled from
        run_s6_servo)."""
        main_src = (GRASP_ROOT / "scripts" / "main.py").read_text(encoding="utf-8")
        self.assertIn("run_top_wrap_retry = bool(", main_src)
        self.assertIn("build_servo_adjust_hook(", main_src)
        self.assertIn("run_top_wrap_retry=run_top_wrap_retry", main_src)

        sess_src = (
            GRASP_ROOT / "utils" / "side_session.py"
        ).read_text(encoding="utf-8")
        gate_pos = sess_src.find("if run_top_wrap_retry:")
        hook_pos = sess_src.find("def pre_close_check")
        self.assertGreater(gate_pos, 0)
        self.assertGreater(
            hook_pos, gate_pos,
            "def pre_close_check must live under 'if run_top_wrap_retry:'",
        )
        retry_gate = sess_src.find("run_top_wrap_retry and retry_cfg.enabled")
        retry_pos = sess_src.find("def _run_retry")
        self.assertGreater(retry_gate, 0)
        self.assertGreater(
            retry_pos, retry_gate,
            "retry mount must require run_top_wrap_retry",
        )

    def test_default_yaml_carries_oneshot(self):
        from utils.camera_utils import load_config
        cfg = load_config(GRASP_ROOT / "config" / "default.yaml")
        vs = parse_servo_config(
            cfg["grasp_pipeline"]["grasp"].get("visual_servo"))
        self.assertEqual(vs.mode, "oneshot")
        self.assertAlmostEqual(vs.oneshot_limit_m, 0.018)
        self.assertAlmostEqual(vs.oneshot_settle_s, 0.08)
        self.assertEqual(vs.oneshot_confirm_mode, "split_only")
        self.assertEqual(vs.oneshot_drain_frames, 1)
        self.assertAlmostEqual(vs.move_duration_s, 0.25)
        self.assertTrue(vs.oneshot_non_top)
        # 2026-11-22 --side S6 task book T3: explicit pregrasp align on +
        # the two-step cumulative budget widened to 30 mm.
        self.assertTrue(vs.oneshot_align_move)
        self.assertAlmostEqual(vs.cumulative_limit_m, 0.030)
        self.assertIsNotNone(vs.finger_gap_px)


class PregraspPtpDataIsolationTests(unittest.TestCase):
    """T4-5: the straightness FK sampling in _pregrasp_ptp must run on a
    local pinocchio.Data — never controller._data (500 Hz race) — and only
    falls back to it when the model has no createData."""

    def _stub_env(self, ctrl):
        """Patch the heavy collaborators so _pregrasp_ptp reaches the FK
        line check and beyond, fully offline."""
        pts = np.linspace(np.zeros(6), np.zeros(6), 20)
        planner = types.SimpleNamespace(
            lim=types.SimpleNamespace(exec_joint_vel=np.full(6, 0.9),
                                      exec_joint_acc=np.full(6, 4.0)),
            joint_segment=lambda qa, qb, vel, acc, T_s: pts,
        )
        fk_calls: list = []

        def _fk(model, data, q):
            fk_calls.append(data)

        stack = [
            mock.patch.object(grasp_flow, "make_controller_ik_check",
                              return_value=lambda T, q: np.zeros(6)),
            mock.patch.object(grasp_flow, "_exit_clearance_planner",
                              return_value=planner),
            mock.patch.object(grasp_flow, "_home_leg_clearance", return_value=None),
            mock.patch.object(grasp_flow, "_run_path", return_value=None),
            mock.patch("pinocchio.framesForwardKinematics", side_effect=_fk),
            mock.patch("utils.estop.verify_traj", return_value=(True, "", None)),
        ]
        return fk_calls, stack

    def _fake_ctrl(self, model, n: int = 6):
        ctrl = types.SimpleNamespace(
            _model=model, _n=n, _running=True,
            _end_frame_id=0,
            _q_target=np.zeros(n),
            _data=mock.Mock(name="controller._data"),
            _smooth_stream=None,
            rebotarm=mock.Mock(),
        )
        ctrl.rebotarm.get_state.side_effect = (
            lambda request_feedback=False: (np.zeros(n), np.zeros(n), np.zeros(n)))
        return ctrl

    def test_line_check_uses_local_data(self):
        from reBotArm_control_py.kinematics.robot_model import (
            get_end_effector_frame, load_robot_model)

        model = load_robot_model()
        ctrl = self._fake_ctrl(model)
        ctrl._end_frame_id = model.getFrameId(get_end_effector_frame())
        drv = types.SimpleNamespace(_arm_group=None, _teach_lock=None)
        fk_calls, stack = self._stub_env(ctrl)
        for p in stack:
            p.start()
        try:
            ok = grasp_flow._pregrasp_ptp(
                ctrl, drv, pose6d_to_mat4(0.30, 0.0, 0.10, 0.0, 0.7, 0.0),
                nominal_s=0.5, max_joint_vel=np.full(6, 0.9),
                max_line_dev_m=0.003)
        finally:
            for p in reversed(stack):
                p.stop()
        self.assertTrue(ok, "reachable goal + passing guards must run the PTP")
        self.assertGreaterEqual(len(fk_calls), 15,
                                "line check samples >=15 waypoints through FK")
        for d in fk_calls:
            self.assertIsNot(d, ctrl._data,
                             "FK line check must not touch controller._data")
        self.assertIs(type(fk_calls[0]), type(model.createData()))

    def test_line_check_falls_back_without_createData(self):
        n = 6
        model = types.SimpleNamespace(
            nq=n,
            lowerPositionLimit=np.full(n, -3.0),
            upperPositionLimit=np.full(n, 3.0),
        )  # no createData
        ctrl = self._fake_ctrl(model, n=n)
        data_stub = types.SimpleNamespace(
            oMf={0: types.SimpleNamespace(translation=np.zeros(3))})
        ctrl._data = data_stub
        drv = types.SimpleNamespace(_arm_group=None, _teach_lock=None)
        fk_calls, stack = self._stub_env(ctrl)
        for p in stack:
            p.start()
        try:
            grasp_flow._pregrasp_ptp(
                ctrl, drv, pose6d_to_mat4(0.30, 0.0, 0.10, 0.0, 0.7, 0.0),
                nominal_s=0.5, max_joint_vel=np.full(6, 0.9),
                max_line_dev_m=0.003)
        finally:
            for p in reversed(stack):
                p.stop()
        self.assertGreater(len(fk_calls), 0)
        for d in fk_calls:
            self.assertIs(d, data_stub,
                          "model without createData must fall back to controller._data")


# -- S6 oneshot_plane_2d + live-table hard floor (2026-11-22 --side) ---------

SIDE_GRASP6D = (0.30, 0.00, 0.06, 0.0, 0.0, 0.0)   # tool_x=+base_x horizontal
SIDE_PRE6D = (0.30, 0.00, 0.10, 0.0, 0.0, 0.0)
SIDE_INS = 0.026


def _side_target0() -> np.ndarray:
    from utils.visual_servo import object_ref_from_grasp6d
    return object_ref_from_grasp6d(SIDE_GRASP6D, SIDE_INS)


def _palm_drop() -> float:
    from utils.base_frame_grasp import palm_housing_floor_drop_m
    return palm_housing_floor_drop_m(pose6d_to_mat4(0.0, 0.0, 0.0, *SIDE_GRASP6D[3:])[:3, :3])


def _side_cfg(**kw) -> ServoConfig:
    base = dict(
        enabled=True,
        mode="oneshot",
        oneshot_plane_2d=True,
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


def _run_side(world, fm, cfg, *, td, measure_table_z=None, ik_precheck=None,
              grasps_fn=None, frame_fn=None, jaw_is_full_open=True,
              on_annotated_frame=None, allowed_sources=None,
              return_logger=False, wait_still=None,
              grasp6d=SIDE_GRASP6D, pre6d=SIDE_PRE6D, insertion=SIDE_INS,
              fingertip_beyond_tcp_m=0.0, finger_half_thickness_m=0.008,
              detect_fn=None, T_hand_eye=None):
    logger = ServoLogger(Path(td) / "servo")
    get_frame = frame_fn or world.get_frame
    ctx = ServoContext(
        get_frame=get_frame,
        detect=(detect_fn if detect_fn is not None
                else (lambda _img: [object()])),
        cam_to_base=world.cam_to_base,
        measure_table_z_fn=measure_table_z,
        move=fm.move,
        wait_motion=fm.wait_motion,
        feedback_ok=fm.feedback_ok,
        estop_check=lambda: None,
        estop_present=lambda: True,
        sleep=lambda s: fm.sleep(s),
        K=world.K,
        depth_quantile=0.75,
        class_name="block",
        ik_precheck=ik_precheck,
        fingertip_beyond_tcp_m=fingertip_beyond_tcp_m,
        finger_half_thickness_m=finger_half_thickness_m,
        # cam_position is deterministic on the synthetic rig (pick.position
        # straight through cam_to_base); top_surface needs a real depth
        # cloud. The servo math under test is identical either way.
        allowed_sources=(allowed_sources if allowed_sources is not None
                         else ("cam_position",)),
        jaw_is_full_open=jaw_is_full_open,
        on_annotated_frame=on_annotated_frame,
        wait_still=wait_still,
        T_hand_eye=T_hand_eye,
    )
    fn = grasps_fn or (lambda *_a, **_k: _fake_world_grasps(world))
    with mock.patch("utils.visual_servo.estimate_grasps", side_effect=fn):
        res = run_visual_servo(
            ctx, cfg, grasp6d=grasp6d, pre6d=pre6d,
            insertion_depth_m=insertion, logger=logger,
        )
    return (res, logger) if return_logger else res


class OneshotPlane2DAndLiveTableTests(unittest.TestCase):
    """T5: S6 2D plane correction + live-table hard floor for --side non-top
    oneshot. tool_x approach is locked to zero; only tool-y lateral and
    base-z get corrected; the measured-table floor lifts Z on every early
    termination path and is never capped by the up-limit."""

    def test_tool_x_locked_tool_y_and_z_corrected(self):
        """Displacement purely along the approach axis yields no lateral
        correction; a tool-y displacement lands in base-y."""
        zg = SIDE_GRASP6D[2]
        target0 = _side_target0()
        ins = 0.015
        # z_want == zg exactly -> dz_t = 0; tool_x-only raw error.
        obj = target0 + np.array([0.020, 0.0, zg + ins - target0[2]])
        with tempfile.TemporaryDirectory() as td:
            world = FakeWorld(obj, np.array(SIDE_PRE6D[:3]))
            res = _run_side(world, FakeMove(world), _side_cfg(), td=td)
            self.assertEqual(res.reason, Termination.CONVERGED)
            np.testing.assert_allclose(np.asarray(res.offset), np.zeros(3), atol=1e-9)

        # tool-y displacement 12 mm -> (0, +12mm, dz) with tool_y=+base_y.
        obj = target0 + np.array([0.0, 0.012, zg + ins - target0[2]])
        with tempfile.TemporaryDirectory() as td:
            world = FakeWorld(obj, np.array(SIDE_PRE6D[:3]))
            res = _run_side(world, FakeMove(world), _side_cfg(), td=td)
            np.testing.assert_allclose(
                np.asarray(res.offset), np.array([0.0, 0.012, 0.0]), atol=1e-9)

    def test_z_channel_tracks_live_top_surface(self):
        """z_want = z_top_live - insertion: a top 8 mm above the target's z
        produces the corresponding downward dz."""
        zg = SIDE_GRASP6D[2]
        target0 = _side_target0()
        obj = target0 + np.array([0.0, 0.0, zg + 0.015 - 0.008 - target0[2]])
        with tempfile.TemporaryDirectory() as td:
            world = FakeWorld(obj, np.array(SIDE_PRE6D[:3]))
            res = _run_side(world, FakeMove(world), _side_cfg(), td=td)
            np.testing.assert_allclose(
                np.asarray(res.offset), np.array([0.0, 0.0, -0.008]), atol=1e-9)

    def test_live_floor_lifts_z_on_normal_path(self):
        """Annulus-measured table + palm proxy + clearance above the
        commanded grasp z forces an upward dz — and the result records the
        measured table height."""
        zg = SIDE_GRASP6D[2]
        target0 = _side_target0()
        obj = target0 + np.array([0.0, 0.012, zg + 0.015 - target0[2]])
        floor_z = zg + 0.010
        tbl = floor_z - _palm_drop() - 0.009
        with tempfile.TemporaryDirectory() as td:
            world = FakeWorld(obj, np.array(SIDE_PRE6D[:3]))
            res = _run_side(world, FakeMove(world), _side_cfg(), td=td,
                            measure_table_z=lambda *_a: tbl)
            self.assertAlmostEqual(res.live_table_z_m, tbl, places=9)
            off = np.asarray(res.offset)
            self.assertAlmostEqual(off[1], 0.012, places=9)
            self.assertAlmostEqual(off[2], 0.010, places=9)

    def test_floor_never_capped_by_z_up_limit(self):
        """dz_floor = 30 mm > oneshot_z_up_limit_m (18 mm) must not be
        truncated — the hard floor is a safety bound, not a correction."""
        zg = SIDE_GRASP6D[2]
        target0 = _side_target0()
        obj = target0 + np.array([0.0, 0.0, zg + 0.015 - target0[2]])
        tbl = (zg + 0.030) - _palm_drop() - 0.009
        with tempfile.TemporaryDirectory() as td:
            world = FakeWorld(obj, np.array(SIDE_PRE6D[:3]))
            res = _run_side(world, FakeMove(world), _side_cfg(), td=td,
                            measure_table_z=lambda *_a: tbl)
            self.assertAlmostEqual(float(res.offset[2]), 0.030, places=9)

    def test_target_lost_pure_z_floor_lift(self):
        """Detection lost but depth usable -> pure-Z lift to the hard floor,
        reason=target_lost."""
        zg = SIDE_GRASP6D[2]
        tbl = (zg + 0.020) - _palm_drop() - 0.009
        with tempfile.TemporaryDirectory() as td:
            world = FakeWorld(_side_target0(), np.array(SIDE_PRE6D[:3]))
            fm = FakeMove(world)
            res = _run_side(world, fm, _side_cfg(), td=td,
                            measure_table_z=lambda *_a: tbl,
                            grasps_fn=lambda *_a, **_k: [])
            self.assertEqual(res.reason, Termination.TARGET_LOST)
            np.testing.assert_allclose(
                np.asarray(res.offset), np.array([0.0, 0.0, 0.020]), atol=1e-9)
            self.assertEqual(len(fm.calls), 0)

    def test_frame_failed_pure_z_floor_lift(self):
        """Colour frame lost but depth usable -> pure-Z lift,
        reason=frame_failed; with no table fn the offset stays zero."""
        zg = SIDE_GRASP6D[2]
        tbl = (zg + 0.020) - _palm_drop() - 0.009
        with tempfile.TemporaryDirectory() as td:
            world = FakeWorld(_side_target0(), np.array(SIDE_PRE6D[:3]))
            fm = FakeMove(world)
            res = _run_side(
                world, fm, _side_cfg(), td=td,
                measure_table_z=lambda *_a: tbl,
                frame_fn=lambda: (None, world.depth_mm))
            self.assertEqual(res.reason, Termination.FRAME_FAILED)
            np.testing.assert_allclose(
                np.asarray(res.offset), np.array([0.0, 0.0, 0.020]), atol=1e-9)
            self.assertEqual(len(fm.calls), 0)

        with tempfile.TemporaryDirectory() as td:
            world = FakeWorld(_side_target0(), np.array(SIDE_PRE6D[:3]))
            res = _run_side(
                world, FakeMove(world), _side_cfg(), td=td,
                measure_table_z=None,
                frame_fn=lambda: (None, world.depth_mm))
            self.assertEqual(res.reason, Termination.FRAME_FAILED)
            np.testing.assert_allclose(
                np.asarray(res.offset), np.zeros(3), atol=1e-12)

    def test_ik_ladder_half_then_pure_z(self):
        """Full lateral fails IK -> half lateral keeps the FULL dz; lateral
        still unreachable -> degrade to pure-Z floor lift."""
        zg = SIDE_GRASP6D[2]
        target0 = _side_target0()
        obj = target0 + np.array([0.0, 0.012, zg + 0.015 - target0[2]])
        tbl = (zg + 0.010) - _palm_drop() - 0.009

        # Half-lateral reachable: dz must keep the full floor value.
        def _half_ok(p):
            return abs(p[1] - SIDE_GRASP6D[1]) <= 0.006 + 1e-9
        with tempfile.TemporaryDirectory() as td:
            world = FakeWorld(obj, np.array(SIDE_PRE6D[:3]))
            res = _run_side(world, FakeMove(world), _side_cfg(), td=td,
                            measure_table_z=lambda *_a: tbl,
                            ik_precheck=_half_ok)
            self.assertEqual(res.reason, Termination.CONVERGED)
            np.testing.assert_allclose(
                np.asarray(res.offset), np.array([0.0, 0.006, 0.010]), atol=1e-9)

        # Lateral unreachable at both scales -> pure-Z.
        def _only_z(p):
            return abs(p[1] - SIDE_GRASP6D[1]) < 1e-9
        with tempfile.TemporaryDirectory() as td:
            world = FakeWorld(obj, np.array(SIDE_PRE6D[:3]))
            res = _run_side(world, FakeMove(world), _side_cfg(), td=td,
                            measure_table_z=lambda *_a: tbl,
                            ik_precheck=_only_z)
            self.assertEqual(res.reason, Termination.CONVERGED)
            np.testing.assert_allclose(
                np.asarray(res.offset), np.array([0.0, 0.0, 0.010]), atol=1e-9)

        # Everything unreachable -> ik_failed, applied=False, dz_floor still
        # recorded in the offset tuple for the log.
        with tempfile.TemporaryDirectory() as td:
            world = FakeWorld(obj, np.array(SIDE_PRE6D[:3]))
            res = _run_side(world, FakeMove(world), _side_cfg(), td=td,
                            measure_table_z=lambda *_a: tbl,
                            ik_precheck=lambda _p: False)
            self.assertEqual(res.reason, Termination.IK_FAILED)
            self.assertFalse(res.applied)
            np.testing.assert_allclose(
                np.asarray(res.offset), np.array([0.0, 0.0, 0.010]), atol=1e-9)

    def test_top_oneshot_unchanged(self):
        """plane_2d=False keeps the legacy n_axes offset semantics — the
        flag must not leak into vertical grasps."""
        target0 = _target0()
        with tempfile.TemporaryDirectory() as td:
            world = FakeWorld(target0 + np.array([0.024, 0.0, 0.0]),
                              np.array(PRE6D[:3]))
            cfg = _oneshot_cfg(oneshot_plane_2d=False)
            res = _run_oneshot(world, FakeMove(world), cfg, td=Path(td))
            np.testing.assert_allclose(
                np.asarray(res.offset), np.array([0.018, 0.0]), atol=1e-9)
            self.assertTrue(res.applied)
            self.assertIsNone(res.live_table_z_m)

    def test_parse_servo_config_new_fields(self):
        vs = parse_servo_config({
            "oneshot_plane_2d": True,
            "oneshot_side_insertion_m": 0.020,
            "oneshot_z_down_limit_m": 0.010,
            "oneshot_z_up_limit_m": 0.015,
            "oneshot_live_table_clear_m": 0.012,
        })
        self.assertTrue(vs.oneshot_plane_2d)
        self.assertAlmostEqual(vs.oneshot_side_insertion_m, 0.020)
        self.assertAlmostEqual(vs.oneshot_z_down_limit_m, 0.010)
        self.assertAlmostEqual(vs.oneshot_z_up_limit_m, 0.015)
        self.assertAlmostEqual(vs.oneshot_live_table_clear_m, 0.012)
        with self.assertRaises(Exception):
            parse_servo_config({"oneshot_plane_2d": "yes"})
        with self.assertRaises(Exception):
            parse_servo_config({"oneshot_z_up_limit_m": 0.0})

    def test_parse_servo_config_oneshot_align_move(self):
        """oneshot_align_move defaults False (legacy zero-move contract) and
        only accepts strict bools."""
        self.assertFalse(parse_servo_config({}).oneshot_align_move)
        self.assertTrue(
            parse_servo_config({"oneshot_align_move": True}).oneshot_align_move)
        self.assertFalse(
            parse_servo_config({"oneshot_align_move": None}).oneshot_align_move)
        for bad in ("yes", 1, 0.5):
            with self.assertRaises(Exception, msg=f"bad={bad!r}"):
                parse_servo_config({"oneshot_align_move": bad})


class OneshotExplicitAlignAndFingerGapTests(unittest.TestCase):
    """2026-11-22 --side S6 task book T3/T4 contract tests:

    1. finger_gap_px pixel midline measures the lateral error DIRECTLY in
       pixels — the base-frame statics (m.xyz_base == target) can no longer
       cancel it; a non-full-open jaw falls back to the base difference.
    2. A correction inside oneshot_limit_m moves the pregrasp once, then a
       confirm frame re-measures and converges (2 annotated preview frames).
    3. A correction beyond oneshot_limit_m moves HALF first, re-shoots the
       confirm frame, then tops up the residual — every single move stays
       <= oneshot_limit_m, the total inside cumulative_limit_m.
    4. _execute_grasp + descend_joint_ptp: pregrasp_moved_fn()==True shifts
       BOTH pre6d and grasp6d (pure tool_x push-in); False shifts grasp6d
       only (the arm genuinely still sits at the original pregrasp).
    5. servo_log.json carries applied / pre_moved / live_table_z_m.
    """

    def _y_cam_world(self, obj_base) -> FakeWorld:
        """Side rig whose camera +x axis maps to +base_y so a horizontal
        pixel offset lands on the lateral measure (u_lat = tool_y = base_y
        for SIDE_* rpy=(0,0,0))."""
        world = FakeWorld(np.asarray(obj_base, dtype=np.float64),
                          np.array(SIDE_PRE6D[:3]))
        world.R_cb = np.array(
            [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]],
            dtype=np.float64)
        world.T_tcp2cam[:3, :3] = world.R_cb
        return world

    def test_finger_gap_midline_defeats_base_statics(self):
        zg = SIDE_GRASP6D[2]
        target0 = _side_target0()
        # xyz_base == target shifted only in z so dz_reg = 0 — the classic
        # base difference sees ZERO lateral error while the pixel midline
        # sees +35 px (finger_gap mid 673 -> block centre 708).
        obj = target0 + np.array([0.0, 0.0, zg + 0.015 - target0[2]])
        cfg = _side_cfg(finger_gap_px=((505.0, 525.0), (841.0, 532.0)))
        p_cam = np.array([0.0, -0.026, 0.225], dtype=np.float64)
        obj_from_cam = (np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]],
                                dtype=np.float64) @ p_cam
                        + np.array([0.3, 0.0, 0.3]))
        np.testing.assert_allclose(obj_from_cam, obj, atol=1e-9)
        grasps_fn = lambda *_a, **_k: [_make_grasp(
            center_px=(708.0, 360.0), position=p_cam)]

        with tempfile.TemporaryDirectory() as td:
            res = _run_side(self._y_cam_world(obj), FakeMove(), cfg,
                            grasps_fn=grasps_fn, jaw_is_full_open=True, td=td)
            self.assertEqual(res.reason, Termination.CONVERGED)
            self.assertFalse(res.pre_moved)
            # 35 px * z_cam 0.225 m / fx 600 -> +13.125 mm lateral.
            np.testing.assert_allclose(
                np.asarray(res.offset),
                np.array([0.0, 0.013125, 0.0]), atol=1e-6)

        # Non-full-open jaw -> calibrated pixel anchor unsafe -> falls back
        # to the base difference (which is exactly zero here).
        with tempfile.TemporaryDirectory() as td:
            res = _run_side(self._y_cam_world(obj), FakeMove(), cfg,
                            grasps_fn=grasps_fn, jaw_is_full_open=False, td=td)
            self.assertEqual(res.reason, Termination.CONVERGED)
            np.testing.assert_allclose(
                np.asarray(res.offset), np.zeros(3), atol=1e-9)

    def test_within_limit_single_move_then_confirm_converges(self):
        """11 mm <= 18 mm: one ctx.move, confirm frame -> converged,
        pre_moved=True, 2 preview frames, offset == 11 mm."""
        zg = SIDE_GRASP6D[2]
        target0 = _side_target0()
        obj = target0 + np.array([0.0, 0.011, zg + 0.015 - target0[2]])
        shown: list = []
        with tempfile.TemporaryDirectory() as td:
            world = FakeWorld(obj, np.array(SIDE_PRE6D[:3]))
            fm = FakeMove(world)
            res = _run_side(
                world, fm, _side_cfg(oneshot_align_move=True),
                on_annotated_frame=lambda vis, tag: shown.append(tag), td=td)
            self.assertEqual(res.reason, Termination.CONVERGED)
            self.assertTrue(res.pre_moved)
            self.assertEqual(res.iterations, 2)
            self.assertEqual(len(fm.calls), 1)
            pose6d, _dur = fm.calls[0]
            np.testing.assert_allclose(
                np.asarray(pose6d[:3]),
                np.array(SIDE_PRE6D[:3]) + np.array([0.0, 0.011, 0.0]),
                atol=1e-9)
            np.testing.assert_allclose(
                np.asarray(res.offset), np.array([0.0, 0.011, 0.0]), atol=1e-9)
            self.assertEqual(shown, ["SERVO: ALIGN", "SERVO: CENTERED"])

    def test_over_limit_half_step_reconfirm_then_top_up(self):
        """24 mm > 18 mm: first move is the HALF step (12 mm), the confirm
        frame re-measures the 12 mm residual, the second move tops it up —
        each move <= 18 mm, total 24 mm <= cumulative_limit_m."""
        zg = SIDE_GRASP6D[2]
        target0 = _side_target0()
        obj = target0 + np.array([0.0, 0.024, zg + 0.015 - target0[2]])
        shown: list = []
        with tempfile.TemporaryDirectory() as td:
            world = FakeWorld(obj, np.array(SIDE_PRE6D[:3]))
            fm = FakeMove(world)
            res = _run_side(
                world, fm,
                _side_cfg(oneshot_align_move=True, cumulative_limit_m=0.030),
                on_annotated_frame=lambda vis, tag: shown.append(tag), td=td)
            self.assertEqual(res.reason, Termination.CONVERGED)
            self.assertTrue(res.pre_moved)
            self.assertEqual(res.iterations, 3)
            self.assertEqual(len(fm.calls), 2)
            p1 = np.asarray(fm.calls[0][0][:3])
            p2 = np.asarray(fm.calls[1][0][:3])
            np.testing.assert_allclose(
                p1, np.array(SIDE_PRE6D[:3]) + np.array([0.0, 0.012, 0.0]),
                atol=1e-9)
            np.testing.assert_allclose(
                p2, np.array(SIDE_PRE6D[:3]) + np.array([0.0, 0.024, 0.0]),
                atol=1e-9)
            for a, b in ((np.array(SIDE_PRE6D[:3]), p1), (p1, p2)):
                self.assertLessEqual(
                    float(np.linalg.norm(b - a)), 0.018 + 1e-9,
                    "every single confirm move stays <= oneshot_limit_m")
            np.testing.assert_allclose(
                np.asarray(res.offset), np.array([0.0, 0.024, 0.0]), atol=1e-9)
            self.assertLessEqual(
                float(np.linalg.norm(res.offset)), 0.030 + 1e-9)
            self.assertEqual(
                shown, ["SERVO: ALIGN", "SERVO: CONFIRM", "SERVO: CENTERED"])

    def test_execute_grasp_pre_moved_shifts_both_poses(self):
        """descend_joint_ptp contract: pre_moved=True shifts pre6d AND
        grasp6d by d so the push-in vector stays pure; False keeps pre6d
        where the arm actually is."""
        import json as _json  # noqa: F401

        class _Ctrl:
            def __init__(self) -> None:
                self.moves: list = []

            def move_to_traj(self, *pose6d, duration=1.5, **kw):
                if not pose6d and "x" in kw:
                    pose6d = tuple(kw[k] for k in
                                   ("x", "y", "z", "roll", "pitch", "yaw"))
                self.moves.append(tuple(float(v) for v in pose6d))
                return True

        class _Drv:
            def open_gripper(self):
                pass

            def grasp(self) -> bool:
                return True

            def rest_gripper(self):
                pass

        ready_cfg = {"x": 0.25, "y": 0.0, "z": 0.35,
                     "roll": 0.0, "pitch": 0.7, "yaw": 0.0}
        d = (0.010, -0.020, 0.005)
        with mock.patch.object(grasp_flow, "_wait_motion", lambda *_a, **_k: None):
            for moved in (True, False):
                rep: dict = {}
                ok = grasp_flow._execute_grasp(
                    _Ctrl(), _Drv(), SIDE_GRASP6D, SIDE_PRE6D, ready_cfg,
                    dry_run=False, descend_joint_ptp=True,
                    pregrasp_adjust_hook=lambda *_a, **_k: d,
                    pregrasp_moved_fn=(lambda: moved), exec_report=rep)
                self.assertTrue(ok)
                np.testing.assert_allclose(
                    np.asarray(rep["final_grasp6d"][:3]),
                    np.array(SIDE_GRASP6D[:3]) + np.asarray(d), atol=1e-9)
                want_pre = (np.array(SIDE_PRE6D[:3]) + np.asarray(d)
                            if moved else np.array(SIDE_PRE6D[:3]))
                np.testing.assert_allclose(
                    np.asarray(rep["final_pregrasp6d"][:3]), want_pre, atol=1e-9,
                    err_msg=f"pre_moved={moved}")
                # The push-in vector grasp-pre stays identical iff the
                # pregrasp shifted with the endpoint.
                if moved:
                    np.testing.assert_allclose(
                        np.asarray(rep["final_grasp6d"][:3])
                        - np.asarray(rep["final_pregrasp6d"][:3]),
                        np.array(SIDE_GRASP6D[:3]) - np.array(SIDE_PRE6D[:3]),
                        atol=1e-9)

    def test_summary_dict_records_new_fields(self):
        """servo_log.json must carry applied / pre_moved / live_table_z_m
        for post-mortems (2026-11-22 task book P4)."""
        import json as _json

        zg = SIDE_GRASP6D[2]
        target0 = _side_target0()
        obj = target0 + np.array([0.0, 0.011, zg + 0.015 - target0[2]])
        with tempfile.TemporaryDirectory() as td:
            world = FakeWorld(obj, np.array(SIDE_PRE6D[:3]))
            fm = FakeMove(world)
            res = _run_side(world, fm, _side_cfg(oneshot_align_move=True), td=td)
            logger = ServoLogger(Path(td) / "servo2")
            logger.set_config(_side_cfg())
            logger.write_summary(res)
            payload = _json.loads(
                (Path(td) / "servo2" / "servo_log.json").read_text(
                    encoding="utf-8"))
            for key in ("applied", "pre_moved", "live_table_z_m"):
                self.assertIn(key, payload, f"missing {key} in servo_log.json")
            self.assertTrue(payload["applied"])
            self.assertTrue(payload["pre_moved"])


# -- 2026-11-22-06 Phase 1: z_top contract / frame drain / stillness gate /
#    confirm deadband / jerk floor (T1-T4, T6; T5 lives in
#    scripts/checks/friction_ff_offline_check.py) ---------------------------------


class SceneWorld(FakeWorld):
    """FakeWorld whose get_frame pops scripted measurement scenes.

    Each scene is a base-frame object point; the patched estimate_grasps
    encodes the CURRENT scene into pick.position/center_px so the
    cam_position source measures exactly that point. Used to model stale
    driver-cached camera frames (T2) and scripted confirm residuals (T4).
    """

    def __init__(self, scenes, pre_xyz):
        first = np.asarray(scenes[0], dtype=np.float64).reshape(3)
        super().__init__(first, np.asarray(pre_xyz, dtype=np.float64).reshape(3))
        self._scenes = [
            np.asarray(s, dtype=np.float64).reshape(3) for s in scenes
        ]
        self._i = 0
        self.last_scene = self._scenes[0]

    def get_frame(self):
        self.last_scene = self._scenes[min(self._i, len(self._scenes) - 1)]
        self._i += 1
        return self.color, self.depth_mm


def _scene_grasps(world: SceneWorld) -> list:
    B = world.last_scene
    T = world.cam_to_base()
    p_cam = np.linalg.inv(T[:3, :3]) @ (B - T[:3, 3])
    px = predict_pixel(B, T, world.K) or (640.0, 360.0)
    return [_make_grasp(class_name="block", center_px=px, position=p_cam,
                        valid=True)]


class Phase1TopSurfaceZTests(unittest.TestCase):
    """T1: measure_object_base must consume measure_top_surface_base's real
    "z_top" key, and the confirm frame must re-anchor XY only — cum[2] must
    not be added to the target Z nor cancel against zg+cum[2]. A +4 mm Z
    correction measured on frame 0 must read dz_2 == 0 on the confirm
    frame, never repeat +4 mm (which used to double the Z move to +8 mm).
    """

    def _top_world(self):
        import cv2  # noqa: F401  (fixture builds a mask rectangle)

        zg = SIDE_GRASP6D[2]
        target0 = _side_target0()
        # Object top 24 mm off in tool-y (triggers the split path -> two
        # physical moves) and 4 mm above z_want -> dz_1 = +4 mm.
        B = np.array([target0[0], target0[1] + 0.024, zg + 0.019])
        world = FakeWorld(B, np.array(SIDE_PRE6D[:3]))
        T = world.cam_to_base()
        z_cam = float(T[2, 3] - B[2])           # R_cb=diag(1,-1,-1)
        self.assertGreater(z_cam, 0.0)
        depth = np.full((720, 1280), 400, dtype=np.uint16)
        mask = np.zeros((720, 1280), dtype=np.uint8)
        px = predict_pixel(B, T, world.K)
        self.assertIsNotNone(px)
        cx, cy = int(round(px[0])), int(round(px[1]))
        cv2.rectangle(mask, (cx - 45, cy - 28), (cx + 45, cy + 28),
                      1, thickness=-1)
        depth[mask > 0] = int(round(z_cam * 1000.0))
        world.depth_mm = depth
        self._mask = mask
        self._px = px
        self._B = B
        return world, B, target0

    def test_confirm_frame_z_top_does_not_repeat(self):
        world, B, _t0 = self._top_world()
        T = world.cam_to_base()
        p_cam = np.linalg.inv(T[:3, :3]) @ (B - T[:3, 3])
        grasps_fn = lambda *_a, **_k: [_make_grasp(
            class_name="block", center_px=self._px, position=p_cam,
            valid=True, mask=self._mask)]
        with tempfile.TemporaryDirectory() as td:
            fm = FakeMove(world)
            res, logger = _run_side(
                world, fm,
                _side_cfg(oneshot_align_move=True, oneshot_drain_frames=0),
                td=td, allowed_sources=("top_surface",),
                grasps_fn=grasps_fn, return_logger=True)
            self.assertEqual(res.reason, Termination.CONVERGED)
            self.assertEqual(len(fm.calls), 2,
                             "24 mm lateral -> half step + top-up")
            off = np.asarray(res.offset)
            # The +4 mm Z correction is applied ONCE — never doubled.
            self.assertAlmostEqual(float(off[2]), 0.004, places=6)
            self.assertGreater(abs(float(off[2]) - 0.008), 1e-6,
                               "offset[2] must not be +8 mm")
            logger.set_config(_side_cfg())
            logger.write_summary(res)
            import json as _json
            payload = _json.loads(
                (Path(td) / "servo" / "servo_log.json").read_text(
                    encoding="utf-8"))
            iters = payload["iterations"]
            self.assertGreaterEqual(len(iters), 2)
            raw1 = np.asarray(iters[1]["raw_offset_m"], dtype=np.float64)
            # Confirm frame re-measures the REAL z_top: dz_2 == 0, not the
            # first frame's +4 mm repeated.
            self.assertLess(abs(float(raw1[2])), 1e-6,
                            f"confirm dz must be ~0, got {raw1[2]}")


class Phase1DrainAndConfirmTests(unittest.TestCase):
    """T2 + T4: stale-frame draining before the confirm grab, and the
    wider oneshot_confirm_threshold_m deadband for non-split first steps.
    """

    def test_drain_frames_skip_stale_confirm(self):
        """oneshot_drain_frames=2: after the align move the next two frames
        still report the PRE-move scene; the third reports the centred
        scene. The servo must drain 2, converge on the fresh frame, call
        ctx.move exactly once, and log drained_frames/frame_mono_s."""
        zg = SIDE_GRASP6D[2]
        target0 = _side_target0()
        z_meas = zg + 0.015                     # dz == 0 throughout
        B_true = np.array([target0[0], target0[1] + 0.011, z_meas])
        B_stale = np.array([target0[0], target0[1] + 0.022, z_meas])
        # iter_0 drains scenes 0-1 then grabs scene 2; iter_1 drains 3-4
        # then grabs scene 5 (the fresh, centred measurement).
        scenes = [B_true, B_stale, B_true, B_stale, B_stale, B_true]
        with tempfile.TemporaryDirectory() as td:
            world = SceneWorld(scenes, SIDE_PRE6D[:3])
            fm = FakeMove(world)
            res, logger = _run_side(
                world, fm,
                _side_cfg(oneshot_align_move=True, oneshot_drain_frames=2),
                td=td, grasps_fn=lambda *_a, **_k: _scene_grasps(world),
                return_logger=True)
            self.assertEqual(res.reason, Termination.CONVERGED)
            self.assertEqual(len(fm.calls), 1,
                             "fresh confirm frame must converge — no 2nd move")
            np.testing.assert_allclose(
                np.asarray(res.offset), np.array([0.0, 0.011, 0.0]), atol=1e-9)
            logger.set_config(_side_cfg())
            logger.write_summary(res)
            import json as _json
            payload = _json.loads(
                (Path(td) / "servo" / "servo_log.json").read_text(
                    encoding="utf-8"))
            iters = payload["iterations"]
            self.assertGreaterEqual(len(iters), 2)
            it1 = iters[1]
            self.assertEqual(int(it1["drained_frames"]), 2)
            self.assertIn("frame_mono_s", it1)
            self.assertIsInstance(float(it1["frame_mono_s"]), float)

    def test_confirm_deadband_5mm_no_second_move(self):
        """T4a: full first step (14 mm < 18 mm, split_pending False) leaves
        a 4 mm confirm residual — inside the 5 mm confirm deadband but
        above the 3 mm iteration threshold: converge, one move only."""
        zg = SIDE_GRASP6D[2]
        target0 = _side_target0()
        z_meas = zg + 0.015
        B0 = np.array([target0[0], target0[1] + 0.014, z_meas])
        B1 = np.array([target0[0], target0[1] + 0.018, z_meas])  # 4 mm residual
        with tempfile.TemporaryDirectory() as td:
            world = SceneWorld([B0, B1, B1], SIDE_PRE6D[:3])
            fm = FakeMove(world)
            res = _run_side(
                world, fm, _side_cfg(oneshot_align_move=True),
                td=td, grasps_fn=lambda *_a, **_k: _scene_grasps(world))
            self.assertEqual(res.reason, Termination.CONVERGED)
            self.assertEqual(len(fm.calls), 1,
                             "4 mm confirm residual < 5 mm deadband")
            np.testing.assert_allclose(
                np.asarray(res.offset), np.array([0.0, 0.014, 0.0]), atol=1e-9)

    def test_split_step_keeps_tight_confirm_threshold(self):
        """T4b: a HALVED first step (24 mm -> 12 mm, split_pending True)
        still owes the residual top-up — a 4 mm confirm residual is above
        the tight 3 mm threshold and must trigger the second move."""
        zg = SIDE_GRASP6D[2]
        target0 = _side_target0()
        z_meas = zg + 0.015
        B0 = np.array([target0[0], target0[1] + 0.024, z_meas])
        B1 = np.array([target0[0], target0[1] + 0.016, z_meas])  # 4 mm residual
        with tempfile.TemporaryDirectory() as td:
            world = SceneWorld([B0, B1, B1], SIDE_PRE6D[:3])
            fm = FakeMove(world)
            res = _run_side(
                world, fm,
                _side_cfg(oneshot_align_move=True, cumulative_limit_m=0.030),
                td=td, grasps_fn=lambda *_a, **_k: _scene_grasps(world))
            self.assertEqual(res.reason, Termination.CONVERGED)
            self.assertEqual(len(fm.calls), 2,
                             "split_pending keeps the 3 mm threshold")
            np.testing.assert_allclose(
                np.asarray(res.offset), np.array([0.0, 0.016, 0.0]), atol=1e-9)


class Phase3BServoLogDiagTests(unittest.TestCase):
    """Phase-3B T2: every measured plane2d iteration in servo_log.json
    carries the same-frame diagnostics the offline gate audit needs —
    xyz_base_m (base-frame object point), T_cam2base (4x4 camera pose)
    and plane2d_diag (pixel anchors + dy/dz/dx_tool_x residuals). Legacy
    callers that omit the new kwargs keep the old entry shape."""

    P2D_DIAG_KEYS = ("u_obj_px", "u_ref_px", "z_cam_m", "dy_raw_m",
                     "dz_reg_m", "dz_floor_m", "dx_tool_x_m")

    def test_plane2d_iters_carry_xyz_tcam_diag(self):
        """24 mm lateral split -> iter_0 (half step) + iter_1 (confirm).
        Both measured frames must log all three fields; the +4 mm pure
        tool_x residual reads dx_tool_x_m == 4 mm on both frames."""
        import json as _json

        zg = SIDE_GRASP6D[2]
        target0 = _side_target0()
        z_meas = zg + 0.015
        B0 = np.array([target0[0] + 0.004, target0[1] + 0.024, z_meas])
        B1 = np.array([target0[0] + 0.004, target0[1] + 0.016, z_meas])
        with tempfile.TemporaryDirectory() as td:
            world = SceneWorld([B0, B1, B1], SIDE_PRE6D[:3])
            fm = FakeMove(world)
            res, logger = _run_side(
                world, fm,
                _side_cfg(oneshot_align_move=True, oneshot_drain_frames=0,
                          cumulative_limit_m=0.030),
                td=td, grasps_fn=lambda *_a, **_k: _scene_grasps(world),
                return_logger=True)
            self.assertEqual(res.reason, Termination.CONVERGED)
            self.assertEqual(len(fm.calls), 2)
            logger.set_config(_side_cfg())
            logger.write_summary(res)
            payload = _json.loads(
                (Path(td) / "servo" / "servo_log.json").read_text(
                    encoding="utf-8"))
            iters = payload["iterations"]
            self.assertGreaterEqual(len(iters), 2)
            T_want = world.cam_to_base()
            scenes = {0: B0, 1: B1, 2: B1}
            # iter_0: full 24 mm lateral error; iter_1: the 4 mm residual
            # left after the halved first step; iter_2: zero residual.
            want_dy = {0: 0.024, 1: 0.004, 2: 0.0}
            for it in iters:
                k = int(it["iter"])
                if it.get("source") is None:
                    continue  # frame/target-lost rows keep the old shape
                self.assertIn("xyz_base_m", it,
                              f"iter {k}: missing xyz_base_m")
                self.assertIn("T_cam2base", it,
                              f"iter {k}: missing T_cam2base")
                self.assertIn("plane2d_diag", it,
                              f"iter {k}: missing plane2d_diag")
                np.testing.assert_allclose(
                    np.asarray(it["xyz_base_m"], dtype=np.float64),
                    scenes[k], atol=1e-9,
                    err_msg=f"iter {k}: xyz_base_m must be the same-frame "
                            f"base-frame object point")
                np.testing.assert_allclose(
                    np.asarray(it["T_cam2base"], dtype=np.float64),
                    T_want, atol=1e-9,
                    err_msg=f"iter {k}: T_cam2base must be the same-frame "
                            f"camera pose")
                diag = it["plane2d_diag"]
                for key in self.P2D_DIAG_KEYS:
                    self.assertIn(key, diag,
                                  f"iter {k}: plane2d_diag missing {key}")
                # Same-frame independent tool-x read: +4 mm on all frames.
                self.assertAlmostEqual(
                    float(diag["dx_tool_x_m"]), 0.004, places=9,
                    msg=f"iter {k}: dx_tool_x_m")
                self.assertAlmostEqual(
                    float(diag["dy_raw_m"]), want_dy[k], places=9,
                    msg=f"iter {k}: dy_raw_m")

    def test_record_iter_legacy_kwargs_omit_new_fields(self):
        """record_iter without the T2 kwargs must NOT write the keys —
        old call sites and non-plane paths stay bit-identical."""
        import json as _json

        with tempfile.TemporaryDirectory() as td:
            logger = ServoLogger(Path(td) / "servo")
            logger.record_iter(
                0, np.array([0.01]), np.array([0.01]), 0.05, "cam_position",
                status="ok")
            logger.record_iter(
                1, np.array([0.01]), np.array([0.005]), 0.05, "cam_position",
                status="ok",
                xyz_base_m=np.array([0.3, -0.1, 0.045]),
                T_cam2base=np.eye(4),
                plane2d_diag={"dx_tool_x_m": 0.004})
            fake_res = types.SimpleNamespace(
                cum_norm_m=0.0, converged=True, iterations=2,
                reason=Termination.CONVERGED,
                final_grasp6d=SIDE_GRASP6D,
                applied=True, pre_moved=True, live_table_z_m=None)
            logger.write_summary(fake_res)
            payload = _json.loads(
                (Path(td) / "servo" / "servo_log.json").read_text(
                    encoding="utf-8"))
            iters = payload["iterations"]
            for key in ("xyz_base_m", "T_cam2base", "plane2d_diag"):
                self.assertNotIn(key, iters[0])
            self.assertEqual(iters[1]["xyz_base_m"], [0.3, -0.1, 0.045])
            self.assertEqual(iters[1]["T_cam2base"],
                             np.eye(4).tolist())
            self.assertEqual(iters[1]["plane2d_diag"]["dx_tool_x_m"],
                             0.004)


class ArmStillGateTests(unittest.TestCase):
    """T3: _wait_arm_still judges stillness by the sliding-window position
    peak-to-peak (max(q)-min(q) over 80 ms) — never |q_meas-q_cmd| or raw
    |v_meas|. J1 swings 0.45 deg for 0.28 s behind a 0.5 deg static-friction
    bias, then settles inside +/-0.022 deg: the gate must NOT release at
    0.15 s, must release around 0.36 s, and must cap at max_wait_s=0.60 s
    (settled=False) when the arm never stops swinging."""

    @staticmethod
    def _driver(j1_fn):
        jcfgs = [types.SimpleNamespace(name=f"joint{i + 1}")
                 for i in range(6)]

        def _motor(fn):
            m = types.SimpleNamespace()
            m.get_state = lambda fn=fn: types.SimpleNamespace(
                pos=float(fn()), vel=0.0, status_code=0)
            return m

        grp = types.SimpleNamespace(_jcfgs=jcfgs, _mm={})
        for i, jc in enumerate(jcfgs):
            grp._mm[jc.name] = _motor(j1_fn if i == 0 else (lambda: 0.3))
        return types.SimpleNamespace(_arm_group=grp)

    @staticmethod
    def _j1_swing(t_end: float):
        t0 = time.monotonic()
        off = math.radians(0.5)          # static-friction bias (constant)
        amp = math.radians(0.45)
        small = math.radians(0.022)

        def fn():
            t = time.monotonic() - t0
            if t < t_end:
                # Triangle wave: constant |slope| so the 80 ms windowed
                # position ptp stays ~0.43 deg even near turning points —
                # a pure sine would false-release at its flat peaks.
                phase = (3.0 * t) % 1.0
                tri = 4.0 * abs(phase - 0.5) - 1.0
                return off + amp * tri
            return off + small * math.sin(2.0 * math.pi * 3.0 * t)

        return fn

    def test_releases_after_measured_still_window(self):
        drv = self._driver(self._j1_swing(0.28))
        res = grasp_flow._wait_arm_still(drv, 0.15, max_wait_s=0.60)
        self.assertTrue(res["settled"])
        self.assertGreater(res["elapsed_s"], 0.25,
                           "must not release during the 0.28 s swing")
        self.assertLess(res["elapsed_s"], 0.50)
        self.assertIsNotNone(res["ptp_deg"])
        self.assertLessEqual(res["ptp_deg"], 0.12)

    def test_never_settles_caps_at_max_wait(self):
        drv = self._driver(self._j1_swing(float("inf")))
        res = grasp_flow._wait_arm_still(drv, 0.15, max_wait_s=0.60)
        self.assertFalse(res["settled"])
        self.assertGreaterEqual(res["elapsed_s"], 0.58)
        self.assertLess(res["elapsed_s"], 0.80)
        self.assertGreater(res["ptp_deg"], 0.12)

    def test_fallback_and_zero_dwell(self):
        res = grasp_flow._wait_arm_still(None, 0.05)
        self.assertTrue(res["settled"])
        self.assertAlmostEqual(res["elapsed_s"], 0.05)
        self.assertIsNone(res["ptp_deg"])
        drv = self._driver(lambda: 0.3)
        res = grasp_flow._wait_arm_still(drv, 0.0, max_wait_s=0.0)
        self.assertEqual(res["elapsed_s"], 0.0)
        self.assertTrue(res["settled"])


class ServoAlignJerkFloorTests(unittest.TestCase):
    """T6: _pregrasp_ptp honours an optional per-joint jerk floor that only
    ever LENGTHENS dur (quintic boundary jerk peak 60*|dq|/T^3). Absent ->
    nominal duration bit-identical; present -> a 2.51 deg J1 micro-adjust
    stretches 0.45 s -> ~0.777 s under the measured P75 caps."""

    def _run_ptp(self, max_joint_jerk):
        n = 6
        qa = np.zeros(n)
        qb = np.zeros(n)
        qb[0] = math.radians(2.51)
        captured: list = []

        def _joint_segment(a, b, vel, acc, T_s):
            captured.append(float(T_s))
            m = max(2, int(round(float(T_s) / 0.01)) + 1)
            return np.linspace(np.asarray(a), np.asarray(b), m)

        planner = types.SimpleNamespace(
            lim=types.SimpleNamespace(exec_joint_vel=np.full(6, 0.9),
                                      exec_joint_acc=np.full(6, 4.0)),
            joint_segment=_joint_segment,
        )
        model = types.SimpleNamespace(
            nq=n,
            lowerPositionLimit=np.full(n, -3.0),
            upperPositionLimit=np.full(n, 3.0),
        )
        ctrl = types.SimpleNamespace(
            _model=model, _n=n, _running=True, _end_frame_id=0,
            _q_target=qa.copy(), _data=mock.Mock(), _smooth_stream=None,
            rebotarm=mock.Mock(),
        )
        ctrl.rebotarm.get_state.side_effect = (
            lambda request_feedback=False: (qa.copy(), np.zeros(n),
                                            np.zeros(n)))
        drv = types.SimpleNamespace(_arm_group=None, _teach_lock=None)
        stack = [
            mock.patch.object(grasp_flow, "make_controller_ik_check",
                              return_value=lambda T, q: qb.copy()),
            mock.patch.object(grasp_flow, "_exit_clearance_planner",
                              return_value=planner),
            mock.patch.object(grasp_flow, "_home_leg_clearance",
                              return_value=None),
            mock.patch.object(grasp_flow, "_run_path", return_value=None),
            mock.patch("utils.estop.verify_traj",
                       return_value=(True, "", None)),
        ]
        for p in stack:
            p.start()
        try:
            ok = grasp_flow._pregrasp_ptp(
                ctrl, drv, pose6d_to_mat4(0.30, 0.0, 0.10, 0.0, 0.7, 0.0),
                nominal_s=0.45, max_joint_vel=np.full(6, 0.9),
                max_joint_jerk=max_joint_jerk)
        finally:
            for p in reversed(stack):
                p.stop()
        self.assertTrue(ok)
        self.assertEqual(len(captured), 1)
        return captured[0]

    def test_nominal_duration_unchanged_without_jerk(self):
        dur = self._run_ptp(None)
        self.assertAlmostEqual(dur, 0.45, places=9)

    def test_jerk_floor_stretches_micro_adjust(self):
        dur = self._run_ptp([5.6, 12.1, 7.4, 7.5, 12.2, 9.2])
        dq = math.radians(2.51)
        self.assertGreater(dur, 0.45)
        self.assertAlmostEqual(dur, 0.777, delta=0.01)
        self.assertLessEqual(60.0 * dq / (dur ** 3), 5.6 + 1e-9)


class Tilt55FingertipFloorTests(unittest.TestCase):
    """2026-11-23 Phase-2 T1: at tilt=55 deg the palm rear corner lifts
    (palm_drop -> 0) while the fingertip still dips ~9.42 mm below TCP —
    the live floor must switch to the fingertip envelope
    (tbl + tip_drop + clearance + 1mm) or the PTP fingertip-clearance
    gate refuses the joint leg and the push-in falls back to an
    unchecked Cartesian dive (110758/110819)."""

    # RotY(+35 deg): tool_x[2] = -sin(35) = -0.574 (approach 55 deg below
    # horizontal), tool_z[2] = cos(35) = 0.819 — the tilt=55 deg family.
    G6_55 = (0.30, 0.00, 0.01422, 0.0, math.radians(35.0), 0.0)
    P6_55 = (0.30, 0.00, 0.10, 0.0, math.radians(35.0), 0.0)
    BEYOND = 0.005
    THICK = 0.008
    CLEAR = 0.005

    def _tip_drop(self) -> float:
        from utils.base_frame_grasp import fingertip_floor_drop_m
        return fingertip_floor_drop_m(
            pose6d_to_mat4(0.0, 0.0, 0.0, *self.G6_55[3:])[:3, :3],
            self.BEYOND, self.THICK)

    def _palm(self) -> float:
        from utils.base_frame_grasp import palm_housing_floor_drop_m
        return palm_housing_floor_drop_m(
            pose6d_to_mat4(0.0, 0.0, 0.0, *self.G6_55[3:])[:3, :3])

    def test_tilt55_floor_uses_fingertip_envelope(self):
        """tip_drop ~9.42 mm > palm_drop 0 -> floor = tbl + 0.01542,
        strictly above the old palm-only tbl + 0.009."""
        tip_drop = self._tip_drop()
        palm_drop = self._palm()
        self.assertAlmostEqual(tip_drop, 0.00942, places=4)
        self.assertAlmostEqual(palm_drop, 0.0, places=9)
        zg = self.G6_55[2]
        # 110819 replay: tbl=0.0034 — the OLD palm floor (0.0124) would
        # leave zg=0.01422 unlifted (fingertip margin only 1.4 mm); the new
        # floor lifts it to tbl + tip_drop + 6 mm.
        tbl = 0.0034
        floor_z = tbl + max(palm_drop + 0.009, tip_drop + self.CLEAR + 0.001)
        with tempfile.TemporaryDirectory() as td:
            obj = np.array([0.30, 0.0, zg + SIDE_INS], dtype=np.float64)
            world = FakeWorld(obj, np.array(self.P6_55[:3]))
            res = _run_side(world, FakeMove(world), _side_cfg(), td=td,
                            measure_table_z=lambda *_a: tbl,
                            grasps_fn=lambda *_a, **_k: [],
                            grasp6d=self.G6_55, pre6d=self.P6_55,
                            fingertip_beyond_tcp_m=self.BEYOND,
                            finger_half_thickness_m=self.THICK)
            self.assertEqual(res.reason, Termination.TARGET_LOST)
            off = np.asarray(res.offset)
            # Pure-Z lift straight to the fingertip floor.
            self.assertAlmostEqual(off[0], 0.0, places=9)
            self.assertAlmostEqual(off[1], 0.0, places=9)
            self.assertAlmostEqual(off[2], floor_z - zg, places=9)
            z_final = zg + float(off[2])
            # ArmPlanner fingertip clearance gate: >= 5 mm above the real
            # table — the run that used to be refused now passes.
            self.assertGreaterEqual(z_final - tip_drop - tbl, 0.005 - 1e-9)
            # and the OLD palm-only bound would have failed this assertion.
            self.assertLess(zg - tip_drop - tbl, 0.005)

    def test_horizontal_pose_floor_unchanged(self):
        """R = I (horizontal 90 deg): palm_need 0.043 > tip_need 0.014 —
        the dual-envelope floor is bit-identical to the palm-only value."""
        zg = SIDE_GRASP6D[2]
        tbl = (zg + 0.010) - _palm_drop() - 0.009
        with tempfile.TemporaryDirectory() as td:
            obj = _side_target0()
            world = FakeWorld(obj, np.array(SIDE_PRE6D[:3]))
            res = _run_side(world, FakeMove(world), _side_cfg(), td=td,
                            measure_table_z=lambda *_a: tbl,
                            grasps_fn=lambda *_a, **_k: [])
            self.assertEqual(res.reason, Termination.TARGET_LOST)
            np.testing.assert_allclose(
                np.asarray(res.offset), np.array([0.0, 0.0, 0.010]), atol=1e-9)


class Phase3ServoTests(unittest.TestCase):
    """2026-11-23-02 Phase-3 T1/T2/T3 contract tests:

    1. jaw_midline_px_at_depth anchors the calibrated u_mid at the
       fingertip depth and only corrects the depth-dependent parallax.
    2. A top_surface measurement derives the lateral error from the 3D
       top-centre re-projection — a biased 2D mask centre_px is ignored.
    3. detect(color)=[] with a 30x30x60mm depth protrusion recovers via
       source="depth_protrusion" (<1.5 mm); the flag off keeps
       target_lost bit-identical.
    4. A confirm frame whose live_table_z rises +3.5 mm while the
       residual sits inside the 5 mm deadband still lands the terminal
       grasp z on the refreshed hard floor (_make_result top-up).
    """

    # TCP->camera transform used by the parallax tests: cam +z tilted so
    # the infeed tool_x projects into camera x AND z (e_tx=(0.5,0,-0.866)).
    @staticmethod
    def _T_hand_eye() -> tuple[np.ndarray, float]:
        beta = math.radians(60.0)
        cb, sb = math.cos(beta), math.sin(beta)
        R_tc = np.array([[cb, 0.0, sb], [0.0, 1.0, 0.0], [-sb, 0.0, cb]],
                        dtype=np.float64)
        beyond = 0.005
        z_tip = 0.1521
        # p_tip = R_tc @ [beyond,0,0] + t == (..., z_tip) -> solve t
        t = np.array([0.010, -0.020, z_tip + sb * beyond], dtype=np.float64)
        T_tcp2cam = np.eye(4)
        T_tcp2cam[:3, :3] = R_tc
        T_tcp2cam[:3, 3] = t
        return np.linalg.inv(T_tcp2cam), z_tip

    def test_jaw_midline_px_at_depth(self):
        from utils.visual_servo import jaw_midline_px_at_depth
        K = np.array([[600.0, 0.0, 640.0], [0.0, 600.0, 360.0],
                      [0.0, 0.0, 1.0]], dtype=np.float64)
        T_he, z_tip = self._T_hand_eye()
        u_mid = 673.50
        # Anchored at the fingertip calibration depth: bit-identical.
        self.assertAlmostEqual(
            jaw_midline_px_at_depth(u_mid, z_tip, K, T_he, 0.005),
            u_mid, places=9)
        # Deeper block face -> differential parallax shift (computed from
        # the same closed form; sign must pull toward/through cx).
        z_cam = 0.1887
        ratio = z_tip / z_cam
        expected = (640.0 + (u_mid - 640.0) * ratio
                    + 600.0 * (0.5 / -0.8660254037844386) * (1.0 - ratio))
        got = jaw_midline_px_at_depth(u_mid, z_cam, K, T_he, 0.005)
        self.assertAlmostEqual(got, expected, places=6)
        self.assertLess(got, u_mid)
        # T_hand_eye=None / degenerate inputs keep the legacy anchor.
        for the in (None, np.eye(4)):  # I: e_tx[2]=0 -> degenerate
            self.assertAlmostEqual(
                jaw_midline_px_at_depth(u_mid, 0.20, K, the, 0.005),
                u_mid, places=9)
        self.assertAlmostEqual(
            jaw_midline_px_at_depth(u_mid, 0.0, K, T_he, 0.005),
            u_mid, places=9)

    def _y_cam_world(self, obj_base) -> FakeWorld:
        world = FakeWorld(np.asarray(obj_base, dtype=np.float64),
                          np.array(SIDE_PRE6D[:3]))
        world.R_cb = np.array(
            [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]],
            dtype=np.float64)
        world.T_tcp2cam[:3, :3] = world.R_cb
        return world

    def _mask_depth_world(self, obj_base, *, y_cam: bool):
        """World whose depth paints a block top at the object's real
        camera depth; returns (world, mask, px) for the top_surface path."""
        import cv2
        world = (self._y_cam_world(obj_base) if y_cam
                 else FakeWorld(obj_base, np.array(SIDE_PRE6D[:3])))
        T = world.cam_to_base()
        p_cam = np.linalg.inv(T[:3, :3]) @ (obj_base - T[:3, 3])
        self.assertGreater(float(p_cam[2]), 0.0)
        depth = np.full((720, 1280), int(round((0.30) * 1000.0)),
                        dtype=np.uint16)
        mask = np.zeros((720, 1280), dtype=np.uint8)
        px = predict_pixel(obj_base, T, world.K)
        self.assertIsNotNone(px)
        cx, cy = int(round(px[0])), int(round(px[1]))
        cv2.rectangle(mask, (cx - 40, cy - 40), (cx + 40, cy + 40), 1, -1)
        depth[mask > 0] = int(round(float(p_cam[2]) * 1000.0))
        world.depth_mm = depth
        return world, mask, px

    def test_top_surface_lateral_uses_3d_projection(self):
        """biased center_px ignored: dy_raw comes from the measured 3D
        top-centre re-projection, not the 2D mask centre pixel."""
        zg = SIDE_GRASP6D[2]
        target0 = _side_target0()
        obj = target0 + np.array([0.0, 0.007, zg + 0.015 - target0[2]])
        world, mask, px = self._mask_depth_world(obj, y_cam=True)
        T = world.cam_to_base()
        p_cam = np.linalg.inv(T[:3, :3]) @ (obj - T[:3, 3])
        z_cam = float(p_cam[2])
        u_obj = float(world.K[0, 0]) * float(p_cam[0]) / z_cam + 640.0
        biased = (u_obj + 40.0, float(px[1]))
        cfg = _side_cfg(finger_gap_px=((505.0, 525.0), (842.0, 532.0)))
        grasps_fn = lambda *_a, **_k: [_make_grasp(
            class_name="block", center_px=biased, position=p_cam,
            valid=True, mask=mask)]
        with tempfile.TemporaryDirectory() as td:
            res = _run_side(world, FakeMove(world), cfg, td=td,
                            allowed_sources=("top_surface",),
                            grasps_fn=grasps_fn, jaw_is_full_open=True)
            self.assertEqual(res.reason, Termination.CONVERGED)
            # u_mid = 673.5; dy = (u_obj - u_mid) * z_cam / fx < 0.
            want = (u_obj - 673.5) * z_cam / 600.0
            old_would = (float(biased[0]) - 673.5) * z_cam / 600.0
            self.assertGreater(old_would, 0.005,
                               "biased pixel would produce a +9 mm error")
            np.testing.assert_allclose(
                np.asarray(res.offset), np.array([0.0, want, 0.0]),
                atol=1e-3)
            self.assertLess(float(res.offset[1]), 0.0)

    def _protrusion_world(self):
        """detect=[] scene: table at base z=0 (300 mm depth), 30x30x60 mm
        block top at the planned target +12 mm tool-y (225 mm depth)."""
        import cv2
        zg = SIDE_GRASP6D[2]
        target0 = _side_target0()
        B = target0 + np.array([0.0, 0.012, zg + 0.015 - target0[2]])
        world = FakeWorld(B, np.array(SIDE_PRE6D[:3]))
        T = world.cam_to_base()
        depth = np.full((720, 1280), 300, dtype=np.uint16)  # table z=0.0
        px = predict_pixel(B, T, world.K)
        self.assertIsNotNone(px)
        cx, cy = int(round(px[0])), int(round(px[1]))
        cv2.rectangle(depth, (cx - 40, cy - 40), (cx + 40, cy + 40),
                      225, thickness=-1)                    # z=0.075 m
        world.depth_mm = depth
        return world, B, target0

    def test_protrusion_measure_precision(self):
        """measure_protrusion_top_base on the synthetic scene: x/y/z_top
        recovered within <1.5 mm of the placed block."""
        from utils.base_frame_grasp import measure_protrusion_top_base
        world, B, target0 = self._protrusion_world()
        meas = measure_protrusion_top_base(
            world.depth_mm, world.K, world.cam_to_base(),
            target_top_xyz=target0)
        self.assertIsNotNone(meas)
        self.assertAlmostEqual(float(meas["x"]), float(B[0]), delta=1.5e-3)
        self.assertAlmostEqual(float(meas["y"]), float(B[1]), delta=1.5e-3)
        self.assertAlmostEqual(float(meas["z_top"]), float(B[2]),
                               delta=1.5e-3)

    def test_depth_protrusion_fallback_recovers_and_off_keeps_lost(self):
        import json as _json
        cfg_on = _side_cfg(oneshot_depth_fallback=True)
        cfg_off = _side_cfg(oneshot_depth_fallback=False)
        # Fallback ON: RGB empty -> depth protrusion -> +12 mm lateral.
        with tempfile.TemporaryDirectory() as td:
            world, B, _t0 = self._protrusion_world()
            res, logger = _run_side(
                world, FakeMove(world), cfg_on, td=td,
                detect_fn=lambda _img: [],
                grasps_fn=lambda *_a, **_k: [], return_logger=True)
            self.assertEqual(res.reason, Termination.CONVERGED)
            np.testing.assert_allclose(
                np.asarray(res.offset), np.array([0.0, 0.012, 0.0]),
                atol=1.5e-3)
            logger.set_config(cfg_on)
            logger.write_summary(res)
            payload = _json.loads(
                (Path(td) / "servo" / "servo_log.json").read_text(
                    encoding="utf-8"))
            self.assertEqual(payload["iterations"][0]["source"],
                             "depth_protrusion")
        # Fallback OFF: legacy target_lost, zero correction.
        with tempfile.TemporaryDirectory() as td:
            world, _B, _t0 = self._protrusion_world()
            res = _run_side(world, FakeMove(world), cfg_off, td=td,
                            detect_fn=lambda _img: [],
                            grasps_fn=lambda *_a, **_k: [])
            self.assertEqual(res.reason, Termination.TARGET_LOST)

    def test_confirm_frame_floor_top_up(self):
        """confirm live_table_z +3.5 mm, residual in the 5 mm deadband ->
        _make_result still lifts the terminal z to the refreshed floor."""
        zg = SIDE_GRASP6D[2]
        target0 = _side_target0()
        palm = _palm_drop()
        tbl0, tbl1 = 0.027, 0.0305          # +3.5 mm on the confirm frame
        floor0 = tbl0 + max(palm + 0.009, 0.008 + 0.005 + 0.001)
        floor1 = tbl1 + max(palm + 0.009, 0.008 + 0.005 + 0.001)
        self.assertAlmostEqual(floor0 - zg, 0.010, places=9)
        z_meas = zg + 0.015                 # dz_reg = 0 on both frames
        B0 = np.array([target0[0], target0[1] + 0.011, z_meas])
        B1 = np.array([B0[0], B0[1], z_meas])          # dy_rem == 0
        tbls = iter([tbl0, tbl1, tbl1, tbl1])
        with tempfile.TemporaryDirectory() as td:
            world = SceneWorld([B0, B1, B1], SIDE_PRE6D[:3])
            fm = FakeMove(world)
            res = _run_side(
                world, fm,
                _side_cfg(oneshot_align_move=True,
                          oneshot_drain_frames=0),
                td=td,
                measure_table_z=lambda *_a: next(tbls),
                grasps_fn=lambda *_a, **_k: _scene_grasps(world))
            self.assertEqual(res.reason, Termination.CONVERGED)
            self.assertEqual(len(fm.calls), 1,
                             "residual inside deadband -> no second move")
            # The OLD bug left cum[2]=+10 mm against floor1=+13.5 mm.
            self.assertGreaterEqual(
                float(res.final_grasp6d[2]), floor1 - 1e-9)
            self.assertAlmostEqual(float(res.offset[2]), floor1 - zg,
                                   places=9)

    def test_parse_oneshot_depth_fallback(self):
        self.assertFalse(parse_servo_config({}).oneshot_depth_fallback)
        self.assertTrue(
            parse_servo_config(
                {"oneshot_depth_fallback": True}).oneshot_depth_fallback)
        self.assertFalse(
            parse_servo_config(
                {"oneshot_depth_fallback": None}).oneshot_depth_fallback)
        for bad in ("yes", 1, 0.5):
            with self.assertRaises(Exception, msg=f"bad={bad!r}"):
                parse_servo_config({"oneshot_depth_fallback": bad})

    def test_log_scan_dy_comparison(self):
        """Replay stored 2026112* 62 mm servo frames: old (center_px)
        vs new (3D re-projected top centre + anchored midline) dy_raw —
        prints the comparison stats; skips where no Log/ exists."""
        import json as _json
        import cv2

        from utils.visual_servo import jaw_midline_px_at_depth
        log_root = GRASP_ROOT / "Log" / "stop"
        logs = sorted(log_root.glob("2026112*/servo/servo_log.json"))
        if not logs:
            self.skipTest("no Log/stop/2026112* servo frames")
        rows = []
        for lp in logs:
            stop_dir = lp.parent.parent
            try:
                info = _json.loads(
                    (stop_dir / "info.json").read_text(encoding="utf-8"))
                K = np.asarray(info["K"], dtype=np.float64)
                T_cb = np.asarray(info["T_cam2base"], dtype=np.float64)
                T_he = np.asarray(info["T_hand_eye"], dtype=np.float64)
                g6d = info.get("final_grasp6d")
                R_g = pose6d_to_mat4(0.0, 0.0, 0.0,
                                     *g6d[3:])[:3, :3] if g6d else None
            except Exception:
                continue
            u_lat = np.array([0.0, 1.0, 0.0])
            if R_g is not None:
                _ty = R_g[:, 1]
                _n = float(math.hypot(float(_ty[0]), float(_ty[1])))
                if _n > 1e-9:
                    u_lat = np.array(
                        [float(_ty[0]) / _n, float(_ty[1]) / _n, 0.0])
            cfg_d = _json.loads(lp.read_text(encoding="utf-8"))
            fgp = cfg_d.get("config", {}).get("finger_gap_px")
            u_mid = (0.5 * (float(fgp[0][0]) + float(fgp[1][0]))
                     if fgp else 673.5)
            for it in cfg_d.get("iterations", []):
                if it.get("source") != "top_surface":
                    continue
                raw = it.get("raw_offset_m")
                cpx = it.get("center_px")
                dp = lp.parent / f"iter_{it['iter']}_depth.png"
                if (not raw or cpx is None or len(raw) < 1
                        or not dp.exists()):
                    continue
                depth = cv2.imread(str(dp), cv2.IMREAD_UNCHANGED)
                if depth is None:
                    continue
                zc = None
                # Re-derive the object's camera z from the depth under
                # the recorded mask centre; fall back to the recorded
                # frame's protrusion measurement when needed.
                try:
                    from utils.base_frame_grasp import (
                        measure_protrusion_top_base)
                    tgt = centroid_to_base_xy(
                        cpx, float(g6d[2]) if g6d else 0.05, T_cb, K)
                    tgt3 = np.array(
                        [tgt[0], tgt[1],
                         float(g6d[2]) if g6d else 0.05])
                    meas = measure_protrusion_top_base(
                        depth, K, T_cb, target_top_xyz=tgt3)
                except Exception:
                    meas = None
                if meas is None:
                    continue
                p_cam = (np.linalg.inv(T_cb[:3, :3])
                         @ (np.array([meas["x"], meas["y"], meas["z_top"]])
                            - T_cb[:3, 3]))
                if float(p_cam[2]) <= 0.0:
                    continue
                zc = float(p_cam[2])
                u_obj = K[0, 0] * float(p_cam[0]) / zc + K[0, 2]
                u_ref = jaw_midline_px_at_depth(
                    u_mid, zc, K, T_he, 0.005)
                dy_new = float(np.dot(
                    T_cb[:3, :3]
                    @ np.array([(u_obj - u_ref) * zc / K[0, 0], 0.0, 0.0]),
                    u_lat))
                rows.append((stop_dir.name, int(it["iter"]),
                             float(raw[0]), dy_new, float(cpx[0]),
                             float(u_obj)))
        if not rows:
            self.skipTest("no usable stored servo frames")
        diffs = np.array([r[3] - r[2] for r in rows], dtype=np.float64)
        print(f"\n[log-scan] {len(rows)} frames over "
              f"{len({r[0] for r in rows})} sessions")
        print(f"  dy_new-dy_old mm: mean={diffs.mean() * 1000:+.2f} "
              f"median={np.median(diffs) * 1000:+.2f} "
              f"p10/p90=({np.quantile(diffs, 0.1) * 1000:+.2f},"
              f"{np.quantile(diffs, 0.9) * 1000:+.2f})")
        for r in rows[:8]:
            print(f"  {r[0]} it{r[1]}: old={r[2] * 1000:+.2f}mm "
                  f"new={r[3] * 1000:+.2f}mm "
                  f"u_cpx={r[4]:.1f} u_obj={r[5]:.1f}")


class OneshotConfirmModeTests(unittest.TestCase):
    """2026-11-26 S6 smooth align: oneshot_confirm_mode='split_only' skips the
    redundant confirm frame + post-move settle on single-step alignments
    (|dy|<=oneshot_limit_m), while split >18mm alignments still run iter_1 +
    step_2 and skip only the diagnostic iter_2 confirm."""

    def test_parse_oneshot_confirm_mode(self):
        self.assertEqual(parse_servo_config({}).oneshot_confirm_mode, "always")
        self.assertEqual(
            parse_servo_config({"oneshot_confirm_mode": None}).oneshot_confirm_mode,
            "always",
        )
        self.assertEqual(
            parse_servo_config({"oneshot_confirm_mode": "split_only"}).oneshot_confirm_mode,
            "split_only",
        )
        for bad in ("never", 1, True):
            with self.assertRaises(ServoConfigError, msg=f"bad={bad!r}"):
                parse_servo_config({"oneshot_confirm_mode": bad})

    def test_split_only_non_split_skips_confirm_frame(self):
        zg = SIDE_GRASP6D[2]
        target0 = _side_target0()
        z_meas = zg + 0.015
        B = np.array([target0[0], target0[1] + 0.011, z_meas])
        still_calls: list[float] = []
        with tempfile.TemporaryDirectory() as td:
            world = SceneWorld([B, B], SIDE_PRE6D[:3])
            fm = FakeMove(world)
            res = _run_side(
                world,
                fm,
                _side_cfg(
                    oneshot_align_move=True,
                    oneshot_drain_frames=0,
                    oneshot_settle_s=0.08,
                    oneshot_confirm_mode="split_only",
                ),
                td=td,
                wait_still=lambda s: still_calls.append(float(s)) or {"elapsed_s": s, "ptp_deg": 0.01, "settled": True},
                grasps_fn=lambda *_a, **_k: _scene_grasps(world),
            )
            self.assertEqual(res.reason, Termination.CONVERGED)
            self.assertTrue(res.pre_moved)
            self.assertEqual(len(fm.calls), 1)
            self.assertEqual(res.iterations, 1)
            self.assertEqual(len(still_calls), 1, "pre-frame settle runs once; post-move confirm settle skipped")
            np.testing.assert_allclose(np.asarray(res.offset), np.array([0.0, 0.011, 0.0]), atol=1e-9)

    def test_split_only_split_runs_step2_and_skips_final_confirm(self):
        zg = SIDE_GRASP6D[2]
        target0 = _side_target0()
        z_meas = zg + 0.015
        B = np.array([target0[0], target0[1] + 0.024, z_meas])
        still_calls: list[float] = []
        with tempfile.TemporaryDirectory() as td:
            world = SceneWorld([B, B, B, B], SIDE_PRE6D[:3])
            fm = FakeMove(world)
            res = _run_side(
                world,
                fm,
                _side_cfg(
                    oneshot_align_move=True,
                    oneshot_drain_frames=0,
                    oneshot_settle_s=0.08,
                    cumulative_limit_m=0.030,
                    oneshot_confirm_mode="split_only",
                ),
                td=td,
                wait_still=lambda s: still_calls.append(float(s)) or {"elapsed_s": s, "ptp_deg": 0.01, "settled": True},
                grasps_fn=lambda *_a, **_k: _scene_grasps(world),
            )
            self.assertEqual(res.reason, Termination.CONVERGED)
            self.assertTrue(res.pre_moved)
            self.assertEqual(len(fm.calls), 2, "24 mm split still executes step_1 + step_2")
            self.assertEqual(res.iterations, 2, "diagnostic iter_2 confirm frame skipped")
            self.assertEqual(len(still_calls), 2, "dwell0 + dwell1 before confirm; dwell2 skipped")
            np.testing.assert_allclose(np.asarray(res.offset), np.array([0.0, 0.024, 0.0]), atol=1e-9)

    def test_parse_fwd_bwd_limit_defaults_and_bounds(self):
        cfg0 = parse_servo_config({"enabled": True})
        self.assertEqual(cfg0.oneshot_fwd_limit_m, 0.0)
        self.assertIsNone(cfg0.oneshot_bwd_limit_m)
        cfg1 = parse_servo_config({
            "enabled": True,
            "oneshot_fwd_limit_m": 0.020,
            "oneshot_bwd_limit_m": 0.022,
        })
        self.assertAlmostEqual(cfg1.oneshot_fwd_limit_m, 0.020)
        self.assertAlmostEqual(cfg1.oneshot_bwd_limit_m, 0.022)
        for bad in (-0.001, 0.041, True, "bad", float("nan")):
            with self.assertRaises(Exception):
                parse_servo_config({"oneshot_fwd_limit_m": bad})
            with self.assertRaises(Exception):
                parse_servo_config({"oneshot_bwd_limit_m": bad})

    def test_plane2d_bounded_horizontal_fwd_bwd_and_z_down_22mm(self):
        # Tilted 55 deg pose (pitch=35 deg): tool_x has nonzero Z component, yet
        # u_fwd correction MUST stay purely horizontal (zero Z crosstalk).
        from utils.visual_servo import object_ref_from_grasp6d
        g6 = (0.30, 0.00, 0.045, 0.0, math.radians(35.0), 0.0)
        p6 = (0.24, 0.00, 0.080, 0.0, math.radians(35.0), 0.0)
        zg = g6[2]
        target0 = object_ref_from_grasp6d(g6, SIDE_INS)
        # 1. Pure forward +30 mm -> clamped to +20 mm along base X, Z unchanged.
        obj_fwd = np.array([target0[0] + 0.030, 0.00, zg + 0.015], dtype=np.float64)
        with tempfile.TemporaryDirectory() as td:
            world = FakeWorld(obj_fwd, np.array(p6[:3]))
            res = _run_side(
                world, FakeMove(world),
                _side_cfg(
                    oneshot_limit_m=0.025,
                    oneshot_fwd_limit_m=0.020,
                    oneshot_bwd_limit_m=0.022,
                    oneshot_z_down_limit_m=0.022,
                ),
                td=td, grasp6d=g6, pre6d=p6,
            )
            np.testing.assert_allclose(np.asarray(res.offset), np.array([0.020, 0.0, 0.0]), atol=1e-9)

        # 2. Pure backward -35 mm + high-altitude outlier Z (-20 mm vs target zg):
        # backward clamped to -22 mm along u_fwd, Z drops -20 mm (< old 12 mm cap).
        obj_bwd = np.array([target0[0] - 0.035, 0.00, zg + 0.015 - 0.020], dtype=np.float64)
        with tempfile.TemporaryDirectory() as td:
            world = FakeWorld(obj_bwd, np.array(p6[:3]))
            res = _run_side(
                world, FakeMove(world),
                _side_cfg(
                    oneshot_limit_m=0.025,
                    oneshot_fwd_limit_m=0.020,
                    oneshot_bwd_limit_m=0.022,
                    oneshot_z_down_limit_m=0.022,
                ),
                td=td, grasp6d=g6, pre6d=p6,
            )
            np.testing.assert_allclose(np.asarray(res.offset), np.array([-0.022, 0.0, -0.020]), atol=1e-9)


if __name__ == "__main__":
    unittest.main()
