"""Offline property-based and integration checks for grasp-retry."""

from __future__ import annotations

import contextlib
import io
import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional
from unittest.mock import patch

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
SDK_ROOT = ROOT.parent / "reBotArm_control_py"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if SDK_ROOT.is_dir() and str(SDK_ROOT) not in sys.path:
    sys.path.insert(0, str(SDK_ROOT))

try:
    from hypothesis import assume, given, settings, strategies as st
except ImportError:
    print("[ERROR] 未安装 hypothesis，请先运行: pip install hypothesis", file=sys.stderr)
    sys.exit(2)

from drivers.robot.grasp_driver import GRIPPER_MAX_DISTANCE_M, GraspDriver
from scripts import main as main_mod
from utils import grasp_flow as grasp_flow_mod
from utils.estop import EStopAbort
from utils.grasp_retry import (
    FULL_OPEN_M,
    RetryConfig,
    RetryState,
    cap_retry_offset,
    next_action,
    parse_retry_config,
    plan_jaw_opening,
    tilt_raise_m,
)
from utils.ordinary_grasp import GraspPose
from utils.transforms import pose6d_to_mat4
from utils.visual_servo import ServoConfig, ServoContext, ServoResult, Termination, object_ref_from_grasp6d


# ---------------------------------------------------------------------------
# Property tests P1 - P8 (hypothesis, max_examples >= 100)
# ---------------------------------------------------------------------------


@settings(max_examples=120)
@given(
    retry_enabled=st.booleans(),
    servo_enabled=st.booleans(),
    max_retries=st.integers(min_value=-2, max_value=7),
    jaw_margin=st.one_of(st.none(), st.floats(min_value=0.0, max_value=0.04, allow_nan=False)),
    min_open=st.one_of(st.none(), st.floats(min_value=0.005, max_value=0.08, allow_nan=False)),
    cap_override=st.one_of(st.none(), st.floats(min_value=0.001, max_value=0.10, allow_nan=False)),
    servo_cap=st.floats(min_value=0.002, max_value=0.08, allow_nan=False),
)
def prop_retry_config_gating_and_cap(
    retry_enabled: bool,
    servo_enabled: bool,
    max_retries: int,
    jaw_margin: Optional[float],
    min_open: Optional[float],
    cap_override: Optional[float],
    servo_cap: float,
) -> None:
    """P1: retry disabled when visual_servo disabled; max_retries in [0,3]; cap fallback."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        cfg = parse_retry_config(
            {
                "enabled": retry_enabled,
                "max_retries": max_retries,
                "jaw_margin_m": jaw_margin,
                "min_open_m": min_open,
                "total_correction_cap_m": cap_override,
            },
            {"enabled": servo_enabled, "cumulative_limit_m": servo_cap},
        )
    if not servo_enabled:
        assert cfg.enabled is False
        if retry_enabled:
            assert "WARNING" in buf.getvalue().upper() or "WARN" in buf.getvalue().upper()
    else:
        assert cfg.enabled is bool(retry_enabled)
    assert 0 <= cfg.max_retries <= 3
    if cap_override is not None:
        assert math.isclose(cfg.total_correction_cap_m, cap_override, rel_tol=1e-9)
        assert cfg.cap_source == "retry.total_correction_cap_m"
    else:
        assert math.isclose(cfg.total_correction_cap_m, servo_cap, rel_tol=1e-9)
        assert cfg.cap_source == "visual_servo.cumulative_limit_m"


@settings(max_examples=120)
@given(
    enabled=st.booleans(),
    max_retries=st.integers(min_value=0, max_value=3),
    attempt=st.integers(min_value=1, max_value=5),
    closes=st.integers(min_value=0, max_value=5),
    phase=st.sampled_from(
        ["closed_low", "at_pregrasp_unopened", "open_full", "servoed", "jaw_set", "awaiting_confirm", "holding"]
    ),
    trigger=st.sampled_from([None, "empty_grasp", "wrap_check_fail", "holding"]),
    confirmed=st.booleans(),
    abort_reason=st.sampled_from([None, "operator_abort", "cap_reached"]),
)
def prop_state_machine_and_close_cap(
    enabled: bool,
    max_retries: int,
    attempt: int,
    closes: int,
    phase: str,
    trigger: Optional[str],
    confirmed: bool,
    abort_reason: Optional[str],
) -> None:
    """P2: next_action respects enable/abort/max_retries/closes bounds."""
    cfg = RetryConfig(enabled=enabled, max_retries=max_retries)
    st_obj = RetryState(
        attempt=attempt,
        phase=phase,
        trigger=trigger,
        closes=closes,
        used_norm_m=0.0,
        confirmed=confirmed,
        abort_reason=abort_reason,
    )
    act = next_action(st_obj, cfg)
    assert act in {
        "return_ready",
        "retreat_keep_gripper",
        "open_full",
        "re_servo",
        "open_target_width",
        "wait_confirm",
        "descend_and_close",
    }
    if not enabled or abort_reason is not None:
        assert act == "return_ready"
    elif phase == "closed_low":
        eligible = (
            trigger in ("empty_grasp", "wrap_check_fail")
            and attempt <= max_retries
            and closes < (1 + max_retries)
        )
        assert act == ("retreat_keep_gripper" if eligible else "return_ready")
    elif phase == "awaiting_confirm":
        assert act == ("descend_and_close" if confirmed else "return_ready")


@settings(max_examples=120)
@given(
    width=st.one_of(st.none(), st.floats(min_value=-0.05, max_value=0.15, allow_nan=False)),
    margin=st.one_of(st.none(), st.floats(min_value=0.0, max_value=0.05, allow_nan=False)),
    min_open=st.one_of(st.none(), st.floats(min_value=0.005, max_value=0.085, allow_nan=False)),
)
def prop_plan_jaw_opening(
    width: Optional[float],
    margin: Optional[float],
    min_open: Optional[float],
) -> None:
    """P3: uncalibrated or bad width -> full open & wrap_informative=False; calibrated clamps cleanly."""
    opening, reason, wrap_info = plan_jaw_opening(width, margin, min_open, FULL_OPEN_M)
    if margin is None or min_open is None or width is None or width <= 0.0:
        assert math.isclose(opening, FULL_OPEN_M, abs_tol=1e-12)
        assert wrap_info is False
        assert "full_open" in reason
    else:
        expected = float(np.clip(width + margin, min_open, FULL_OPEN_M))
        assert math.isclose(opening, expected, abs_tol=1e-12)
        assert min_open - 1e-12 <= opening <= FULL_OPEN_M + 1e-12
        assert wrap_info is (expected < FULL_OPEN_M - 1e-9)


@settings(max_examples=120)
@given(
    half_span=st.floats(min_value=-0.02, max_value=0.10, allow_nan=False),
    rxg=st.floats(min_value=-math.pi, max_value=math.pi, allow_nan=False),
    ryg=st.floats(min_value=0.0, max_value=1.5, allow_nan=False),
    rzg=st.floats(min_value=-math.pi, max_value=math.pi, allow_nan=False),
)
def prop_tilt_raise_parity(half_span: float, rxg: float, ryg: float, rzg: float) -> None:
    """P4: tilt_raise_m matches pose6d_to_mat4 tool_y z-projection math."""
    y_axis = pose6d_to_mat4(0.0, 0.0, 0.0, rxg, ryg, rzg)[:3, 1]
    dz = tilt_raise_m(half_span, float(y_axis[2]))
    expected = max(0.0, half_span) * abs(float(y_axis[2]))
    assert dz >= 0.0
    assert math.isclose(dz, expected, abs_tol=1e-12)


@settings(max_examples=120)
@given(
    dx1=st.floats(min_value=-0.05, max_value=0.05, allow_nan=False),
    dy1=st.floats(min_value=-0.05, max_value=0.05, allow_nan=False),
    dx2=st.floats(min_value=-0.05, max_value=0.05, allow_nan=False),
    dy2=st.floats(min_value=-0.05, max_value=0.05, allow_nan=False),
    cap=st.floats(min_value=0.001, max_value=0.06, allow_nan=False),
)
def prop_cap_retry_offset_budget(dx1: float, dy1: float, dx2: float, dy2: float, cap: float) -> None:
    """P5: sequential cap_retry_offset calls stay within cap and preserve direction."""
    off1 = np.array([dx1, dy1, 0.0], dtype=np.float64)
    c1, used1, _ = cap_retry_offset(off1, 0.0, cap)
    off2 = np.array([dx2, dy2, 0.0], dtype=np.float64)
    c2, used2, capped2 = cap_retry_offset(off2, used1, cap)

    assert used1 <= cap + 1e-12
    assert used2 <= cap + 1e-12
    assert used2 >= used1 - 1e-12
    assert np.linalg.norm(c1) + np.linalg.norm(c2) <= cap + 1e-9
    if np.linalg.norm(c1) > 1e-9 and np.linalg.norm(off1) > 1e-9:
        cos1 = float(np.dot(c1, off1) / (np.linalg.norm(c1) * np.linalg.norm(off1)))
        assert cos1 > 0.999999
    if np.linalg.norm(off2) > (cap - used1) + 1e-9:
        assert capped2 is True


def _make_stub_driver(angle_open: float = -5.0) -> GraspDriver:
    drv = GraspDriver.__new__(GraspDriver)
    drv._angle_open = float(angle_open)
    soft = 0.98 * drv._angle_open
    drv._open_lo = min(soft, 0.0)
    drv._open_hi = max(soft, 0.0)
    drv._targets = []
    drv._grasps = []
    drv._ensure_running = lambda: None
    drv._estop_check = lambda: None
    drv._set_position_target = lambda t: drv._targets.append(float(t))
    drv._wait_until = lambda *_a, **_k: True
    return drv


@settings(max_examples=120)
@given(
    dist=st.floats(min_value=-0.02, max_value=0.14, allow_nan=False),
    angle_open=st.sampled_from([-5.0, 5.0]),
)
def prop_opening_to_angle_parity(dist: float, angle_open: float) -> None:
    """P6: opening_to_angle matches linear open_gripper scaling and sign soft limits."""
    drv = _make_stub_driver(angle_open=angle_open)
    ang = drv.opening_to_angle(dist)
    raw = (float(np.clip(dist, 0.0, GRIPPER_MAX_DISTANCE_M)) / GRIPPER_MAX_DISTANCE_M) * angle_open
    expected = float(np.clip(raw, drv._open_lo, drv._open_hi))
    assert math.isclose(ang, expected, abs_tol=1e-12)
    assert drv._open_lo - 1e-12 <= ang <= drv._open_hi + 1e-12

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        drv.open_gripper(distance_m=dist)
    assert drv._targets[-1] == ang
    assert "commanded_angle=" in buf.getvalue()


@settings(max_examples=100)
@given(
    noise_keys=st.lists(st.sampled_from([-1, 0, ord("a"), ord(" "), ord("q"), ord("r")]), min_size=0, max_size=5),
    final_key=st.sampled_from([13, 10, ord("g"), ord("G"), ord("c"), ord("C"), 27]),
)
def prop_wait_retry_confirm_keys(noise_keys: list[int], final_key: int) -> None:
    """P7: _wait_retry_confirm ignores noise keys, resolves Enter/G -> confirm and C/Esc -> abort."""
    seq = iter(noise_keys + [final_key])
    res = main_mod._wait_retry_confirm(key_poll=lambda: next(seq), estop_check=lambda: None)
    if final_key in (13, 10, ord("g"), ord("G")):
        assert res == "confirm"
    else:
        assert res == "abort"


# ---------------------------------------------------------------------------
# Fake robot/camera harness & integration tests (P8 + end-to-end scenarios)
# ---------------------------------------------------------------------------


class _FakeArmGroup:
    def __init__(self, robot: "_FakeRobot") -> None:
        self._robot = robot

    def disable_all(self) -> None:
        self._robot.events.append("disable_all")
        self._robot.disabled_calls += 1

    def enable_all(self) -> None:
        self._robot.events.append("enable_all")
        self._robot.enabled_calls += 1


class _FakeArm:
    def __init__(self, robot: "_FakeRobot") -> None:
        self.groups = {"arm": _FakeArmGroup(robot)}
        self._robot = robot

    def get_state(self, request_feedback: bool = False):
        return (self._robot.q_deg.copy(), np.zeros(6), np.zeros(6))


class _FakeRobot:
    """Simulated RebotArmEndPose + GraspDriver recording motion, gripper, and safety traces."""

    def __init__(self, *, grasp_outcomes: list[bool], jaw_angle_open: float = -5.0) -> None:
        self._n = 6
        self._running = True
        self.rebotarm = _FakeArm(self)
        self._arm = self.rebotarm
        self.events: list[tuple[Any, ...]] = []
        self.poses: list[tuple[float, ...]] = []
        self.open_distances: list[float] = []
        self.grasp_calls = 0
        self.ready_calls = 0
        self.disabled_calls = 0
        self.enabled_calls = 0
        self.q_deg = np.array([10.0, 20.0, 30.0, -40.0, 5.0, 0.0], dtype=np.float64)
        self.kp_joints = [20.0, 20.0, 20.0, 15.0, 10.0, 5.0]
        self._grasp_outcomes = list(grasp_outcomes)
        self.gripper_open_state_m = FULL_OPEN_M
        self.MAX_DISTANCE_M = GRIPPER_MAX_DISTANCE_M
        self._angle_open = jaw_angle_open
        soft = 0.98 * jaw_angle_open
        self._open_lo = min(soft, 0.0)
        self._open_hi = max(soft, 0.0)
        self.current_pose = (0.27, -0.12, 0.30, 0.0, 0.7, -0.4)
        self.ik_fail_on_calls: set[int] = set()
        self.move_count = 0

    def move_to_traj(self, x: float, y: float, z: float, rx: float, ry: float, rz: float, duration: float = 1.5) -> bool:
        self.move_count += 1
        pose = (float(x), float(y), float(z), float(rx), float(ry), float(rz))
        # Safety invariant check (AGENTS.md §4): never send all-zero 6D pose.
        assert not all(abs(v) < 1e-9 for v in pose), f"Zero pose commanded: {pose}"
        # Safety invariant: gravity joints (2,3,5 -> indices 1,2,4) always keep kp > 0.
        assert self.kp_joints[1] > 0 and self.kp_joints[2] > 0 and self.kp_joints[4] > 0
        if self.move_count in self.ik_fail_on_calls:
            self.events.append(("move_fail", pose))
            return False
        self.current_pose = pose
        self.poses.append(pose)
        self.events.append(("move", pose))
        return True

    def get_tcp_pose(self) -> np.ndarray:
        return pose6d_to_mat4(*self.current_pose)

    def open_gripper(self, distance_m: float = FULL_OPEN_M, timeout: float = 3.0) -> None:
        d = float(np.clip(distance_m, 0.0, self.MAX_DISTANCE_M))
        self.gripper_open_state_m = d
        self.open_distances.append(d)
        self.events.append(("open", round(d, 5)))

    def grasp(self, force: Optional[float] = None, timeout: float = 5.0) -> bool:
        self.grasp_calls += 1
        res = self._grasp_outcomes.pop(0) if self._grasp_outcomes else False
        self.gripper_open_state_m = 0.03 if res else 0.0
        self.events.append(("grasp", res))
        return res

    def rest_gripper(self) -> None:
        self.events.append(("rest_gripper",))

    def _ready_hook(self, ready_cfg: dict[str, Any]) -> None:
        self.ready_calls += 1
        self.events.append(("ready",))


def _make_fake_servo_ctx(robot: _FakeRobot) -> ServoContext:
    return ServoContext(
        get_frame=lambda: (np.zeros((480, 640, 3), dtype=np.uint8), np.full((480, 640), 250, dtype=np.uint16)),
        detect=lambda _img: [],
        cam_to_base=lambda: np.eye(4, dtype=np.float64),
        move=lambda p6d, dur: robot.move_to_traj(*p6d, duration=dur),
        wait_motion=lambda _dur: None,
        feedback_ok=lambda: True,
        estop_check=lambda: None,
        estop_present=lambda: True,
        sleep=lambda _s: None,
        K=np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64),
        depth_quantile=0.75,
        class_name="red rectangular block",
        get_tcp_pose=robot.get_tcp_pose,
        finger_half_span_m=0.045,
        table_z_m=0.04,
    )


def test_integration_scenarios() -> None:
    ready_cfg = {"x": 0.27, "y": -0.12, "z": 0.30, "roll": 0.0, "pitch": 0.7, "yaw": -0.4, "duration": 2.0}
    grasp6d = (0.35, -0.05, 0.04, 0.25, 0.85, -0.20)
    pre6d = (0.31, -0.04, 0.12, 0.25, 0.85, -0.20)

    # Case 0: EStopAbort propagates immediately out of _wait_retry_confirm
    raised = False
    try:
        main_mod._wait_retry_confirm(
            key_poll=lambda: 13,
            estop_check=lambda: (_ for _ in ()).throw(EStopAbort("e-stop active")),
        )
    except EStopAbort:
        raised = True
    assert raised, "EStopAbort must propagate from _wait_retry_confirm"

    # Case 1: Disabled parity (retry_runner=None) executes 0 retries
    robot_dis = _FakeRobot(grasp_outcomes=[False])
    with patch.object(main_mod, "_wait_motion", lambda *_a, **_k: None), patch.object(
        grasp_flow_mod, "_move_ready", side_effect=lambda _c, rc: robot_dis._ready_hook(rc)
    ):
        ok_dis = main_mod._execute_grasp(
            robot_dis, robot_dis, grasp6d, pre6d, ready_cfg, dry_run=False, finger_half_span_m=0.045
        )
    assert ok_dis is False
    assert robot_dis.grasp_calls == 1
    assert robot_dis.ready_calls == 1
    assert robot_dis.disabled_calls == 0 and robot_dis.enabled_calls == 0

    # Case 2: empty_grasp -> retreat keeping gripper closed -> full open -> re_servo -> narrow open -> confirm -> descend -> holding
    with tempfile.TemporaryDirectory() as td:
        session_dir = Path(td)
        robot = _FakeRobot(grasp_outcomes=[False, True])
        ctx = _make_fake_servo_ctx(robot)
        retry_cfg = RetryConfig(
            enabled=True,
            max_retries=1,
            jaw_margin_m=0.015,
            min_open_m=0.030,
            total_correction_cap_m=0.025,
        )
        vs_cfg = ServoConfig(enabled=True, settle_time_s=0.0, finger_gap_px=[[500, 520], [840, 520]])

        def _fake_servo(*args, logger, z_lift_m=0.0, **kwargs):
            logger.write_summary(
                ServoResult((0.0, 0.0), Termination.CONVERGED, True, 1, 0.0, grasp6d),
            )
            return ServoResult(
                offset=(0.006, -0.004),
                reason=Termination.CONVERGED,
                converged=True,
                iterations=1,
                cum_norm_m=math.hypot(0.006, 0.004),
                final_grasp6d=grasp6d,
                last_jaw_width_m=0.036,
                last_pick_conf=0.92,
            )

        wrap_calls: list[dict[str, Any]] = []

        def _fake_wrap_check(ctx_w, cfg_w, **kw):
            wrap_calls.append({"half_span": ctx_w.finger_half_span_m, "z_lift": kw["z_lift_m"], "info": kw.get("pixel_wrap_informative_only")})
            return {"pass": True, "status": "ok"}

        def _runner_wrap(**kw):
            return main_mod._retry_grasp(
                controller=robot,
                grasp_driver=robot,
                ready_cfg=ready_cfg,
                retry_cfg=retry_cfg,
                servo_ctx=ctx,
                vs_cfg=vs_cfg,
                insertion_depth_m=0.026,
                session_dir=session_dir,
                obj_top_xyz=np.array([0.36, -0.05, 0.05]),
                key_poll=lambda: ord("g"),
                estop_check=lambda: None,
                **kw,
            )

        with patch.object(main_mod, "_wait_motion", lambda *_a, **_k: None), patch.object(
            grasp_flow_mod, "_move_ready", side_effect=lambda _c, rc: robot._ready_hook(rc)
        ), patch.object(grasp_flow_mod, "run_visual_servo", side_effect=_fake_servo), patch.object(
            grasp_flow_mod, "wrap_check", side_effect=_fake_wrap_check
        ):
            ok = main_mod._execute_grasp(
                robot,
                robot,
                grasp6d,
                pre6d,
                ready_cfg,
                dry_run=False,
                finger_half_span_m=0.045,
                retry_runner=_runner_wrap,
            )

        assert ok is True
        # Event order: open(0.09) -> move(pre1) -> move(grasp1) -> grasp(False) -> move(pre1) -> open(0.09) -> open(0.051) -> move(grasp2) -> grasp(True) -> ready
        kinds = [e[0] for e in robot.events]
        assert kinds == ["open", "move", "move", "grasp", "move", "open", "open", "move", "grasp", "ready"], kinds
        assert math.isclose(robot.open_distances[-1], 0.051, abs_tol=1e-6)
        assert robot.events[4][1][:3] == (robot.events[1][1][:3]), "Retreat before full open must return to pre1"
        assert wrap_calls and wrap_calls[0]["info"] is True
        assert math.isclose(wrap_calls[0]["half_span"], 0.051 / 2.0, abs_tol=1e-6)
        assert (session_dir / "attempt_2" / "servo" / "servo_log.json").is_file()
        rlog = json.loads((session_dir / "retry_log.json").read_text(encoding="utf-8"))
        assert rlog["final_status"] == "holding"
        assert len(rlog["attempts"]) == 2
        assert rlog["attempts"][1]["opening_m"] == 0.051
        assert robot.disabled_calls == 0 and robot.enabled_calls == 0

    # Case 3: Attempt 1 wrap_check_fail -> retries WITHOUT first grasp(), narrows, passes pixel-informative depth check -> holding
    with tempfile.TemporaryDirectory() as td:
        session_dir = Path(td)
        robot3 = _FakeRobot(grasp_outcomes=[True])
        ctx3 = _make_fake_servo_ctx(robot3)
        retry_cfg3 = RetryConfig(enabled=True, max_retries=1, jaw_margin_m=0.015, min_open_m=0.030, total_correction_cap_m=0.025)
        vs_cfg3 = ServoConfig(enabled=True, settle_time_s=0.0, finger_gap_px=[[500, 520], [840, 520]])
        wrap_seq = iter(
            [
                {"pass": False, "status": "ok"},
                {"pass": True, "pixel_wrap": {"pass": False, "slack_px": -3.0}, "pixel_wrap_informative_only": True, "status": "ok"},
            ]
        )

        def _runner3(**kw):
            return main_mod._retry_grasp(
                controller=robot3,
                grasp_driver=robot3,
                ready_cfg=ready_cfg,
                retry_cfg=retry_cfg3,
                servo_ctx=ctx3,
                vs_cfg=vs_cfg3,
                insertion_depth_m=0.026,
                session_dir=session_dir,
                key_poll=lambda: 13,
                estop_check=lambda: None,
                **kw,
            )

        with patch.object(main_mod, "_wait_motion", lambda *_a, **_k: None), patch.object(
            grasp_flow_mod, "_move_ready", side_effect=lambda _c, rc: robot3._ready_hook(rc)
        ), patch.object(
            grasp_flow_mod,
            "run_visual_servo",
            return_value=ServoResult((0.004, 0.0), Termination.CONVERGED, True, 1, 0.004, grasp6d, 0.035, 0.90),
        ), patch.object(grasp_flow_mod, "wrap_check", side_effect=lambda *a, **k: next(wrap_seq)):
            ok3 = main_mod._execute_grasp(
                robot3,
                robot3,
                grasp6d,
                pre6d,
                ready_cfg,
                dry_run=False,
                pre_close_check=lambda g6d: next(wrap_seq),
                retry_runner=_runner3,
            )
        assert ok3 is True
        assert robot3.grasp_calls == 1
        rlog3 = json.loads((session_dir / "retry_log.json").read_text(encoding="utf-8"))
        assert rlog3["trigger"] == "wrap_check_fail"
        assert rlog3["final_status"] == "holding"

    # Case 4: operator abort (C/Esc) -> does NOT close second time, returns False & ready
    with tempfile.TemporaryDirectory() as td:
        session_dir = Path(td)
        robot4 = _FakeRobot(grasp_outcomes=[False, True])
        ctx4 = _make_fake_servo_ctx(robot4)
        retry_cfg4 = RetryConfig(enabled=True, max_retries=1, total_correction_cap_m=0.025)
        vs_cfg4 = ServoConfig(enabled=True, settle_time_s=0.0)

        def _runner4(**kw):
            return main_mod._retry_grasp(
                controller=robot4,
                grasp_driver=robot4,
                ready_cfg=ready_cfg,
                retry_cfg=retry_cfg4,
                servo_ctx=ctx4,
                vs_cfg=vs_cfg4,
                insertion_depth_m=0.026,
                session_dir=session_dir,
                key_poll=lambda: ord("c"),
                estop_check=lambda: None,
                **kw,
            )

        with patch.object(main_mod, "_wait_motion", lambda *_a, **_k: None), patch.object(
            grasp_flow_mod, "_move_ready", side_effect=lambda _c, rc: robot4._ready_hook(rc)
        ), patch.object(
            grasp_flow_mod,
            "run_visual_servo",
            return_value=ServoResult((0.003, 0.0), Termination.CONVERGED, True, 1, 0.003, grasp6d, 0.036, 0.88),
        ):
            ok4 = main_mod._execute_grasp(
                robot4, robot4, grasp6d, pre6d, ready_cfg, dry_run=False, retry_runner=_runner4
            )
        assert ok4 is False
        assert robot4.grasp_calls == 1
        assert robot4.ready_calls == 1
        rlog4 = json.loads((session_dir / "retry_log.json").read_text(encoding="utf-8"))
        assert rlog4["final_status"] == "operator_abort"

    # Case 5: target_lost during re_servo -> aborts cleanly to ready; FEEDBACK_LOST holds in place (no ready move)
    for term_reason, expect_ready, expected_status in (
        (Termination.TARGET_LOST, 1, "servo_target_lost"),
        (Termination.FEEDBACK_LOST, 0, "feedback_lost"),
    ):
        with tempfile.TemporaryDirectory() as td:
            session_dir = Path(td)
            robot5 = _FakeRobot(grasp_outcomes=[False])
            ctx5 = _make_fake_servo_ctx(robot5)
            retry_cfg5 = RetryConfig(enabled=True, max_retries=1, total_correction_cap_m=0.025)
            vs_cfg5 = ServoConfig(enabled=True, settle_time_s=0.0)

            def _runner5(**kw):
                return main_mod._retry_grasp(
                    controller=robot5,
                    grasp_driver=robot5,
                    ready_cfg=ready_cfg,
                    retry_cfg=retry_cfg5,
                    servo_ctx=ctx5,
                    vs_cfg=vs_cfg5,
                    insertion_depth_m=0.026,
                    session_dir=session_dir,
                    key_poll=lambda: ord("g"),
                    estop_check=lambda: None,
                    **kw,
                )

            with patch.object(main_mod, "_wait_motion", lambda *_a, **_k: None), patch.object(
                grasp_flow_mod, "_move_ready", side_effect=lambda _c, rc: robot5._ready_hook(rc)
            ), patch.object(
                grasp_flow_mod,
                "run_visual_servo",
                return_value=ServoResult((0.0, 0.0), term_reason, False, 1, 0.0, grasp6d, None, None),
            ):
                ok5 = main_mod._execute_grasp(
                    robot5, robot5, grasp6d, pre6d, ready_cfg, dry_run=False, retry_runner=_runner5
                )
            assert ok5 is False
            assert robot5.ready_calls == expect_ready
            assert robot5.disabled_calls == 0 and robot5.enabled_calls == 0
            rlog5 = json.loads((session_dir / "retry_log.json").read_text(encoding="utf-8"))
            assert rlog5["final_status"] == expected_status

    # Case 6: EStopAbort mid-retry still persists retry_log.json with estop status and propagates EStopAbort
    with tempfile.TemporaryDirectory() as td:
        session_dir = Path(td)
        robot6 = _FakeRobot(grasp_outcomes=[False])
        ctx6 = _make_fake_servo_ctx(robot6)
        retry_cfg6 = RetryConfig(enabled=True, max_retries=1, total_correction_cap_m=0.025)
        vs_cfg6 = ServoConfig(enabled=True, settle_time_s=0.0)

        def _runner6(**kw):
            return main_mod._retry_grasp(
                controller=robot6,
                grasp_driver=robot6,
                ready_cfg=ready_cfg,
                retry_cfg=retry_cfg6,
                servo_ctx=ctx6,
                vs_cfg=vs_cfg6,
                insertion_depth_m=0.026,
                session_dir=session_dir,
                key_poll=lambda: ord("g"),
                estop_check=lambda: (_ for _ in ()).throw(EStopAbort("mid-retry estop")),
                **kw,
            )

        estop_propagated = False
        with patch.object(main_mod, "_wait_motion", lambda *_a, **_k: None), patch.object(
            grasp_flow_mod, "_move_ready", side_effect=lambda _c, rc: robot6._ready_hook(rc)
        ), patch.object(
            grasp_flow_mod,
            "run_visual_servo",
            return_value=ServoResult((0.0, 0.0), Termination.CONVERGED, True, 1, 0.0, grasp6d, 0.036, 0.9),
        ):
            try:
                main_mod._execute_grasp(
                    robot6, robot6, grasp6d, pre6d, ready_cfg, dry_run=False, retry_runner=_runner6
                )
            except EStopAbort:
                estop_propagated = True
        assert estop_propagated
        rlog6 = json.loads((session_dir / "retry_log.json").read_text(encoding="utf-8"))
        assert rlog6["final_status"] == "estop"

    # Case 7: cap_reached on Attempt 3 when max_retries=2 and Attempt 2 already consumed cap
    with tempfile.TemporaryDirectory() as td:
        session_dir = Path(td)
        robot7 = _FakeRobot(grasp_outcomes=[False, False, True])
        ctx7 = _make_fake_servo_ctx(robot7)
        retry_cfg7 = RetryConfig(enabled=True, max_retries=2, total_correction_cap_m=0.015)
        vs_cfg7 = ServoConfig(enabled=True, settle_time_s=0.0, cumulative_limit_m=0.025)

        def _runner7(**kw):
            return main_mod._retry_grasp(
                controller=robot7,
                grasp_driver=robot7,
                ready_cfg=ready_cfg,
                retry_cfg=retry_cfg7,
                servo_ctx=ctx7,
                vs_cfg=vs_cfg7,
                insertion_depth_m=0.026,
                session_dir=session_dir,
                key_poll=lambda: ord("g"),
                estop_check=lambda: None,
                **kw,
            )

        with patch.object(main_mod, "_wait_motion", lambda *_a, **_k: None), patch.object(
            grasp_flow_mod, "_move_ready", side_effect=lambda _c, rc: robot7._ready_hook(rc)
        ), patch.object(
            grasp_flow_mod,
            "run_visual_servo",
            return_value=ServoResult((0.015, 0.0), Termination.CUMULATIVE_LIMIT, False, 1, 0.015, grasp6d, 0.04, 0.9),
        ), patch.object(grasp_flow_mod, "wrap_check", return_value={"pass": True, "status": "ok"}):
            ok7 = main_mod._execute_grasp(
                robot7, robot7, grasp6d, pre6d, ready_cfg, dry_run=False, retry_runner=_runner7
            )
        assert ok7 is False
        assert robot7.grasp_calls == 2
        assert robot7.ready_calls == 1
        rlog7 = json.loads((session_dir / "retry_log.json").read_text(encoding="utf-8"))
        assert rlog7["final_status"] == "cap_reached"


def test_held_low_retreat_failure() -> None:
    """B4: retreat IK + straight-up lift both infeasible -> _retreat_to_ready
    returns False, callers record it in held_out (main then sets
    need_ready -> no J1-free compliance at the low pose)."""
    import builtins

    ready_cfg = {"x": 0.27, "y": -0.12, "z": 0.30, "roll": 0.0, "pitch": 0.7, "yaw": -0.4, "duration": 2.0}
    grasp6d = (0.35, -0.05, 0.04, 0.25, 0.85, -0.20)
    pre6d = (0.31, -0.04, 0.12, 0.25, 0.85, -0.20)

    # unit: retreat move fails; no _model -> _lift_ik_check None -> the
    # straight-up fallback is unavailable -> hold + False.
    robot = _FakeRobot(grasp_outcomes=[True])
    robot.ik_fail_on_calls = {1}
    old_in = builtins.input
    builtins.input = lambda prompt="": (_ for _ in ()).throw(EOFError)
    try:
        ok = main_mod._retreat_to_ready(robot, robot, ready_cfg, grasp6d, pre6d, None, 0.08)
    finally:
        builtins.input = old_in
    assert ok is False, "retreat must report failure when both options infeasible"
    assert robot.ready_calls == 0, "_move_ready must NOT run after a failed retreat"
    assert ("rest_gripper",) in robot.events

    # integration: wrap_check_fail with no retry_runner -> retreat fails ->
    # held_out records the low-pose hold.
    robot2 = _FakeRobot(grasp_outcomes=[True])
    # moves: #1 pregrasp, #2 grasp (wrap fails there), #3 retreat -> fail
    robot2.ik_fail_on_calls = {3}
    held: list = []
    old_in = builtins.input
    builtins.input = lambda prompt="": (_ for _ in ()).throw(EOFError)
    try:
        with patch.object(main_mod, "_wait_motion", lambda *_a, **_k: None), patch.object(
            grasp_flow_mod, "_move_ready", side_effect=lambda _c, rc: robot2._ready_hook(rc)
        ), patch.object(
            grasp_flow_mod, "wrap_check", return_value={"pass": False, "status": "fail"}
        ):
            ok2 = main_mod._execute_grasp(
                robot2, robot2, grasp6d, pre6d, ready_cfg, dry_run=False,
                pre_close_check=lambda *_a, **_k: {"pass": False},
                held_out=held,
            )
    finally:
        builtins.input = old_in
    assert ok2 is False
    assert held == [True], f"held_out must record the low-pose hold, got {held}"
    assert robot2.ready_calls == 0, "no ready return after failed retreat"


def test_default_yaml_retry_defaults() -> None:
    cfg_raw = yaml.safe_load((ROOT / "config" / "default.yaml").read_text(encoding="utf-8"))
    g_cfg = cfg_raw["grasp_pipeline"]["grasp"]
    r_cfg = parse_retry_config(g_cfg.get("retry"), g_cfg.get("visual_servo"))
    assert r_cfg.enabled is False
    assert r_cfg.max_retries == 1
    assert r_cfg.jaw_margin_m is None
    assert r_cfg.min_open_m is None
    assert math.isclose(r_cfg.total_correction_cap_m, float(g_cfg["visual_servo"]["cumulative_limit_m"]), abs_tol=1e-9)


def main() -> int:
    tests = [
        prop_retry_config_gating_and_cap,
        prop_state_machine_and_close_cap,
        prop_plan_jaw_opening,
        prop_tilt_raise_parity,
        prop_cap_retry_offset_budget,
        prop_opening_to_angle_parity,
        prop_wait_retry_confirm_keys,
        test_integration_scenarios,
        test_held_low_retreat_failure,
        test_default_yaml_retry_defaults,
    ]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"[PASS] {fn.__name__}")
        except Exception as exc:
            failed += 1
            print(f"[FAIL] {fn.__name__}: {exc}", file=sys.stderr)
    if failed:
        print(f"FAILED: {failed}/{len(tests)}", file=sys.stderr)
        return 1
    print(f"ALL {len(tests)} GRASP RETRY OFFLINE CHECKS PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
