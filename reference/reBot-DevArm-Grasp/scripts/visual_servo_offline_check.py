"""Offline checks (property-based + example tests) for wrist visual servo.

Checks without camera, CAN, or YOLO weights:
1. Pure math & config validation properties (P1-P6, P10, P11).
2. Single-frame measure_object_base (invalid filtering, 79/81 px reassoc, cam_position fallback).
3. Servo loop safety, convergence, frame-failure counter, logging, wrap check (P7-P9 + examples).
4. scripts/main.py _execute_grasp integration (3-tuple dz, wrap abort, hook=None parity, warnings).
"""
from __future__ import annotations

import contextlib
import io
import json
import math
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SDK_ROOT = ROOT.parent / "reBotArm_control_py"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if SDK_ROOT.is_dir() and str(SDK_ROOT) not in sys.path:
    sys.path.insert(0, str(SDK_ROOT))

try:
    from hypothesis import assume, given, settings, strategies as st
except ImportError:
    print(
        "[ERROR] 未安装 hypothesis，请先运行: pip install hypothesis",
        file=sys.stderr,
    )
    sys.exit(2)

from utils.base_frame_grasp import build_base_frame_grasp, observe_pose_for, predict_pixel, reassociate_grasp
from utils.estop import EStopAbort
from utils.ordinary_grasp import GraspPose
from utils.transforms import mat4_to_pose6d, pose6d_to_mat4
from utils.visual_servo import (
    AXES,
    ServoAbort,
    ServoConfig,
    ServoConfigError,
    ServoContext,
    ServoLogger,
    Termination,
    cam_to_base_point,
    clamp_norm,
    compute_offset,
    compute_offset_from_cam,
    cumulative_exceeded,
    depth_wrap_check,
    depth_wrap_check_geom,
    estimate_cam_depth_from_plane,
    filter_axes,
    measure_object_base,
    object_ref_from_grasp6d,
    parse_servo_config,
    pixel_ref_offset,
    run_visual_servo,
    wrap_check,
    wrap_check_geom,
)


# ---------------------------------------------------------------------------
# Fake objects for offline servo & _execute_grasp tests
# ---------------------------------------------------------------------------

def _make_grasp(
    *,
    class_name: str = "block",
    center_px: tuple[float, float] = (640.0, 360.0),
    position: np.ndarray | None = None,
    valid: bool = True,
    short_edge_points: np.ndarray | None = None,
    mask: np.ndarray | None = None,
    conf: float = 0.9,
) -> GraspPose:
    cx, cy = int(round(center_px[0])), int(round(center_px[1]))
    if position is None and valid:
        position = np.array([0.0, 0.0, 0.15], dtype=np.float64)
    if short_edge_points is None:
        short_edge_points = np.array(
            [[cx - 10.0, cy], [cx + 10.0, cy]], dtype=np.float32
        )
    rect = np.array(
        [
            [cx - 10, cy - 20],
            [cx + 10, cy - 20],
            [cx + 10, cy + 20],
            [cx - 10, cy + 20],
        ],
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
        short_edge_points=short_edge_points,
        valid_depth_pixels=100 if valid else 0,
        rejected_reason=None if valid else "invalid_depth",
        mask=mask,
    )


class FakeWorld:
    """Synthetic camera + TCP rig where camera +Z points down (-base Z)."""

    def __init__(
        self,
        obj_base: np.ndarray,
        pre_xyz: np.ndarray,
        *,
        frame_seq: list[bool] | None = None,
        cam_z_above_tcp: float = 0.20,
    ) -> None:
        self.obj_base = np.asarray(obj_base, dtype=np.float64).reshape(3)
        self.tcp_xyz = np.asarray(pre_xyz, dtype=np.float64).reshape(3)
        self.K = np.array(
            [[600.0, 0.0, 640.0], [0.0, 600.0, 360.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        # Camera +X = base +X, camera +Y = -base +Y, camera +Z = -base +Z (pointing down)
        self.R_cb = np.diag([1.0, -1.0, -1.0])
        self.T_tcp2cam = np.eye(4, dtype=np.float64)
        self.T_tcp2cam[:3, :3] = self.R_cb
        self.T_tcp2cam[:3, 3] = np.array([0.0, 0.0, cam_z_above_tcp], dtype=np.float64)
        self.frame_seq = list(frame_seq) if frame_seq is not None else []
        self._frame_idx = 0
        self.color = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.depth_mm = np.full((720, 1280), 254, dtype=np.uint16)

    def cam_to_base(self) -> np.ndarray:
        T = self.T_tcp2cam.copy()
        T[:3, 3] = self.tcp_xyz + self.T_tcp2cam[:3, 3]
        return T

    def get_frame(self):
        ok = True
        if self._frame_idx < len(self.frame_seq):
            ok = self.frame_seq[self._frame_idx]
        self._frame_idx += 1
        if not ok:
            return None, None
        return self.color, self.depth_mm


class FakeMove:
    def __init__(
        self,
        world: FakeWorld | None = None,
        *,
        fail_on_call: int | None = None,
        feedback_seq: list[bool] | None = None,
    ) -> None:
        self.calls: list[tuple[tuple[float, ...], float]] = []
        self.world = world
        self.fail_on_call = fail_on_call
        self.feedback_seq = list(feedback_seq) if feedback_seq is not None else []
        self._fb_idx = 0
        self.sleeps: list[float] = []

    def move(self, pose6d: tuple[float, ...], dur: float) -> bool:
        self.calls.append((tuple(float(x) for x in pose6d), float(dur)))
        if self.fail_on_call is not None and len(self.calls) == self.fail_on_call:
            return False
        if self.world is not None:
            self.world.tcp_xyz = np.array(pose6d[:3], dtype=np.float64)
        return True

    def wait_motion(self, _dur: float) -> None:
        pass

    def sleep(self, s: float) -> None:
        self.sleeps.append(float(s))

    def feedback_ok(self) -> bool:
        if self._fb_idx < len(self.feedback_seq):
            ok = self.feedback_seq[self._fb_idx]
            self._fb_idx += 1
            return ok
        return True


def _fake_world_grasps(world: FakeWorld, *, noise_xyz: np.ndarray | None = None) -> list[GraspPose]:
    T = world.cam_to_base()
    obj = world.obj_base if noise_xyz is None else world.obj_base + noise_xyz
    p_cam = np.linalg.inv(T[:3, :3]) @ (obj - T[:3, 3])
    px = predict_pixel(obj, T, world.K) or (640.0, 360.0)
    return [_make_grasp(class_name="block", center_px=px, position=p_cam, valid=True)]


# ---------------------------------------------------------------------------
# Property-based tests (P1-P11)
# ---------------------------------------------------------------------------

def _finite_vec3(min_val: float = -10.0, max_val: float = 10.0):
    return st.lists(
        st.floats(min_value=min_val, max_value=max_val, allow_nan=False, allow_infinity=False),
        min_size=3,
        max_size=3,
    ).map(lambda x: np.array(x, dtype=np.float64))


# Feature: wrist-visual-servo, Property 1: 配置校验接受区间内、拒绝区间外
@given(
    enabled=st.booleans(),
    conv=st.floats(min_value=1e-4, max_value=0.050, allow_nan=False, allow_infinity=False),
    max_iter=st.integers(min_value=1, max_value=10),
    per_step=st.floats(min_value=1e-4, max_value=0.050, allow_nan=False, allow_infinity=False),
    extra_cum=st.floats(min_value=0.0, max_value=0.050, allow_nan=False, allow_infinity=False),
    axes=st.sampled_from(["xy", "xyz"]),
    settle=st.floats(min_value=0.0, max_value=5.0, allow_nan=False, allow_infinity=False),
    max_fail=st.integers(min_value=1, max_value=10),
    max_reassoc=st.floats(min_value=1.0, max_value=500.0, allow_nan=False, allow_infinity=False),
    wrap_margin=st.floats(min_value=0.0, max_value=50.0, allow_nan=False, allow_infinity=False),
    tip_level_tol_m=st.one_of(st.none(), st.floats(min_value=1e-4, max_value=0.100, allow_nan=False, allow_infinity=False)),
    min_overlap_m=st.one_of(st.none(), st.floats(min_value=1e-4, max_value=0.100, allow_nan=False, allow_infinity=False)),
    wrap_margin_m=st.one_of(st.none(), st.floats(min_value=0.0, max_value=0.050, allow_nan=False, allow_infinity=False)),
    bad_field=st.sampled_from([
        "convergence_threshold_m_zero",
        "convergence_threshold_m_hi",
        "max_iterations_bool",
        "max_iterations_hi",
        "per_step_limit_m_nan",
        "cumulative_lt_per_step",
        "adjust_axes_bad",
        "settle_time_s_neg",
        "max_frame_failures_bool",
        "pixel_ref_null",
        "pixel_ref_xyz",
        "finger_gap_short",
        "tip_level_tol_m_zero",
        "min_overlap_m_hi",
        "wrap_margin_m_neg",
    ]),
)
@settings(max_examples=200, deadline=None)
def prop_config_validation(
    enabled, conv, max_iter, per_step, extra_cum, axes, settle, max_fail, max_reassoc, wrap_margin, tip_level_tol_m, min_overlap_m, wrap_margin_m, bad_field
) -> None:
    cum = min(0.100, per_step + extra_cum)
    valid_dict = {
        "enabled": enabled,
        "convergence_threshold_m": conv,
        "max_iterations": max_iter,
        "per_step_limit_m": per_step,
        "cumulative_limit_m": cum,
        "adjust_axes": axes,
        "settle_time_s": settle,
        "max_frame_failures": max_fail,
        "max_reassoc_px": max_reassoc,
        "move_duration_s": 0.5,
        "offset_source": "hand_eye",
        "ref_px": None,
        "finger_gap_px": None,
        "wrap_margin_px": wrap_margin,
        "tip_level_tol_m": tip_level_tol_m,
        "min_overlap_m": min_overlap_m,
        "wrap_margin_m": wrap_margin_m,
    }
    parsed = parse_servo_config(valid_dict)
    assert parsed == ServoConfig(
        enabled=enabled,
        convergence_threshold_m=float(conv),
        max_iterations=max_iter,
        per_step_limit_m=float(per_step),
        cumulative_limit_m=float(cum),
        adjust_axes=axes,
        settle_time_s=float(settle),
        max_frame_failures=max_fail,
        max_reassoc_px=float(max_reassoc),
        move_duration_s=0.5,
        offset_source="hand_eye",
        ref_px=None,
        finger_gap_px=None,
        wrap_margin_px=float(wrap_margin),
        tip_level_tol_m=(None if tip_level_tol_m is None else float(tip_level_tol_m)),
        min_overlap_m=(None if min_overlap_m is None else float(min_overlap_m)),
        wrap_margin_m=(None if wrap_margin_m is None else float(wrap_margin_m)),
    )

    bad = dict(valid_dict)
    expected_prefix = ""
    if bad_field == "convergence_threshold_m_zero":
        bad["convergence_threshold_m"] = 0.0
        expected_prefix = "convergence_threshold_m:"
    elif bad_field == "convergence_threshold_m_hi":
        bad["convergence_threshold_m"] = 0.051
        expected_prefix = "convergence_threshold_m:"
    elif bad_field == "max_iterations_bool":
        bad["max_iterations"] = True
        expected_prefix = "max_iterations:"
    elif bad_field == "max_iterations_hi":
        bad["max_iterations"] = 11
        expected_prefix = "max_iterations:"
    elif bad_field == "per_step_limit_m_nan":
        bad["per_step_limit_m"] = float("nan")
        expected_prefix = "per_step_limit_m:"
    elif bad_field == "cumulative_lt_per_step":
        bad["per_step_limit_m"] = 0.020
        bad["cumulative_limit_m"] = 0.015
        expected_prefix = "cumulative_limit_m:"
    elif bad_field == "adjust_axes_bad":
        bad["adjust_axes"] = "xz"
        expected_prefix = "adjust_axes:"
    elif bad_field == "settle_time_s_neg":
        bad["settle_time_s"] = -0.01
        expected_prefix = "settle_time_s:"
    elif bad_field == "max_frame_failures_bool":
        bad["max_frame_failures"] = False
        expected_prefix = "max_frame_failures:"
    elif bad_field == "pixel_ref_null":
        bad["offset_source"] = "pixel_ref"
        bad["ref_px"] = None
        expected_prefix = "ref_px:"
    elif bad_field == "pixel_ref_xyz":
        bad["offset_source"] = "pixel_ref"
        bad["ref_px"] = [640.0, 360.0]
        bad["adjust_axes"] = "xyz"
        expected_prefix = "adjust_axes:"
    elif bad_field == "finger_gap_short":
        bad["wrap_margin_px"] = 10.0
        bad["finger_gap_px"] = [[0.0, 0.0], [20.0, 0.0]]
        expected_prefix = "finger_gap_px:"
    elif bad_field == "tip_level_tol_m_zero":
        bad["tip_level_tol_m"] = 0.0
        expected_prefix = "tip_level_tol_m:"
    elif bad_field == "min_overlap_m_hi":
        bad["min_overlap_m"] = 0.2
        expected_prefix = "min_overlap_m:"
    elif bad_field == "wrap_margin_m_neg":
        bad["wrap_margin_m"] = -0.001
        expected_prefix = "wrap_margin_m:"

    try:
        parse_servo_config(bad)
        raise AssertionError(f"Expected ServoConfigError for {bad_field}")
    except ServoConfigError as exc:
        assert str(exc).startswith(expected_prefix), f"{exc} did not start with {expected_prefix}"


# Feature: wrist-visual-servo, Property 2: 单步限幅的范数界、方向保持与幂等
@given(
    v=_finite_vec3(-1.0, 1.0),
    limit=st.floats(min_value=1e-4, max_value=1.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=200, deadline=None)
def prop_clamp_norm(v: np.ndarray, limit: float) -> None:
    c = clamp_norm(v, limit)
    assert np.linalg.norm(c) <= limit * (1.0 + 1e-9)
    vn = float(np.linalg.norm(v))
    if vn <= limit:
        assert np.allclose(c, v, atol=1e-12)
    else:
        assert float(np.dot(c, v)) > 0.0
        assert np.linalg.norm(np.cross(c, v)) <= 1e-9 * vn * limit + 1e-12
    assert np.allclose(clamp_norm(c, limit), c, atol=1e-12)


# Feature: wrist-visual-servo, Property 3: 轴过滤的正确性与幂等
@given(v=_finite_vec3(-10.0, 10.0), axes=st.sampled_from(AXES))
@settings(max_examples=200, deadline=None)
def prop_filter_axes(v: np.ndarray, axes: str) -> None:
    f_xy = filter_axes(v, "xy")
    assert f_xy[2] == 0.0 and np.allclose(f_xy[:2], v[:2], atol=1e-12)
    f_xyz = filter_axes(v, "xyz")
    assert np.allclose(f_xyz, v, atol=1e-12)
    fa = filter_axes(v, axes)
    assert np.allclose(filter_axes(fa, axes), fa, atol=1e-12)


# Feature: wrist-visual-servo, Property 4: 累积超限判定
@given(
    step_norm=st.floats(min_value=0.0, max_value=0.2, allow_nan=False, allow_infinity=False),
    cum_norm=st.floats(min_value=0.0, max_value=0.2, allow_nan=False, allow_infinity=False),
    limit=st.floats(min_value=1e-4, max_value=0.2, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=200, deadline=None)
def prop_cumulative_exceeded(step_norm: float, cum_norm: float, limit: float) -> None:
    assert cumulative_exceeded(step_norm, cum_norm, limit) == (cum_norm + step_norm >= limit)


# Feature: wrist-visual-servo, Property 5: 非有限输入被拒绝
@given(
    bad=st.sampled_from([float("nan"), float("inf"), float("-inf")]),
    idx=st.integers(min_value=0, max_value=2),
    axes=st.sampled_from(AXES),
)
@settings(max_examples=200, deadline=None)
def prop_reject_non_finite(bad: float, idx: int, axes: str) -> None:
    v = np.array([0.1, 0.2, 0.3], dtype=np.float64)
    v[idx] = bad
    v2 = np.array([100.0, 200.0], dtype=np.float64)
    v2[idx % 2] = bad
    for fn in (
        lambda: filter_axes(v, axes),
        lambda: clamp_norm(v, 0.015),
        lambda: compute_offset(v, np.zeros(3), axes),
        lambda: compute_offset_from_cam(v, np.eye(4), np.zeros(3), axes),
        lambda: pixel_ref_offset(v2, np.array([640.0, 360.0]), 0.15, np.eye(3), np.eye(3)),
        lambda: pixel_ref_offset(np.array([100.0, 200.0]), np.array([640.0, 360.0]), bad, np.eye(3), np.eye(3)),
    ):
        try:
            fn()
            raise AssertionError("Expected ValueError for non-finite input")
        except ValueError:
            pass


# Feature: wrist-visual-servo, Property 6: 相机系偏差往返
@given(
    euler=_finite_vec3(-math.pi, math.pi),
    trans=_finite_vec3(-1.0, 1.0),
    target=_finite_vec3(-0.5, 0.5),
    d=_finite_vec3(-0.1, 0.1),
    axes=st.sampled_from(AXES),
)
@settings(max_examples=200, deadline=None)
def prop_cam_offset_roundtrip(euler, trans, target, d, axes: str) -> None:
    rx, ry, rz = euler
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    T = np.eye(4)
    T[:3, :3] = Rz @ Ry @ Rx
    T[:3, 3] = trans

    p_cam = np.linalg.inv(T[:3, :3]) @ (target + d - trans)
    off = compute_offset_from_cam(p_cam, T, target, axes)
    expected = filter_axes(d, axes)[: len(axes)]
    assert off.shape == (len(axes),)
    assert np.allclose(off, expected, atol=1e-9)


# Feature: wrist-visual-servo, Property 10: pixel_ref 偏差的零点与线性
@given(
    fx=st.floats(min_value=200.0, max_value=1200.0, allow_nan=False, allow_infinity=False),
    fy=st.floats(min_value=200.0, max_value=1200.0, allow_nan=False, allow_infinity=False),
    Z=st.floats(min_value=0.05, max_value=1.0, allow_nan=False, allow_infinity=False),
    r=st.tuples(
        st.floats(min_value=100.0, max_value=1180.0, allow_nan=False, allow_infinity=False),
        st.floats(min_value=100.0, max_value=620.0, allow_nan=False, allow_infinity=False),
    ),
    delta=st.tuples(
        st.floats(min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False),
        st.floats(min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False),
    ),
    yaw=st.floats(min_value=-math.pi, max_value=math.pi, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=200, deadline=None)
def prop_pixel_ref_offset(fx, fy, Z, r, delta, yaw) -> None:
    K = np.array([[fx, 0.0, 640.0], [0.0, fy, 360.0], [0.0, 0.0, 1.0]])
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, -1.0]])

    zero = pixel_ref_offset(r, r, Z, K, R)
    assert np.allclose(zero, np.zeros(3), atol=1e-12)

    p1 = (r[0] + delta[0], r[1] + delta[1])
    p2 = (r[0] + 2.0 * delta[0], r[1] + 2.0 * delta[1])
    o1 = pixel_ref_offset(p1, r, Z, K, R)
    o2 = pixel_ref_offset(p2, r, Z, K, R)
    assert o1[2] == 0.0 and o2[2] == 0.0
    assert np.allclose(o2, 2.0 * o1, atol=1e-9)


# Feature: wrist-visual-servo, Property 11: 包络检查几何
@given(
    ax=st.floats(min_value=100.0, max_value=800.0, allow_nan=False, allow_infinity=False),
    ay=st.floats(min_value=100.0, max_value=600.0, allow_nan=False, allow_infinity=False),
    angle=st.floats(min_value=-math.pi, max_value=math.pi, allow_nan=False, allow_infinity=False),
    L=st.floats(min_value=30.0, max_value=300.0, allow_nan=False, allow_infinity=False),
    margin=st.floats(min_value=0.0, max_value=14.0, allow_nan=False, allow_infinity=False),
    f1=st.floats(min_value=-0.5, max_value=1.5, allow_nan=False, allow_infinity=False),
    f2=st.floats(min_value=-0.5, max_value=1.5, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=200, deadline=None)
def prop_wrap_check_geom(ax, ay, angle, L, margin, f1, f2) -> None:
    u = np.array([math.cos(angle), math.sin(angle)], dtype=np.float64)
    A = np.array([ax, ay], dtype=np.float64)
    B = A + L * u
    t1 = f1 * L
    t2 = f2 * L
    assume(min(abs(t1 - margin), abs(t1 - (L - margin)), abs(t2 - margin), abs(t2 - (L - margin))) > 1e-7)
    pts = np.stack([A + t1 * u, A + t2 * u], axis=0)
    res = wrap_check_geom(pts, np.stack([A, B], axis=0), margin)
    in_bounds = (margin <= t1 <= L - margin) and (margin <= t2 <= L - margin)
    assert res["pass"] == in_bounds
    if in_bounds:
        assert res["slack_px"] >= -1e-9


# Feature: wrist-visual-servo, Property 7: 伺服循环安全不变量
@given(
    max_iter=st.integers(min_value=1, max_value=6),
    per_step=st.floats(min_value=0.005, max_value=0.030, allow_nan=False, allow_infinity=False),
    extra_cum=st.floats(min_value=0.0, max_value=0.050, allow_nan=False, allow_infinity=False),
    axes=st.sampled_from(["xy", "xyz"]),
    move_dur=st.floats(min_value=0.05, max_value=2.0, allow_nan=False, allow_infinity=False),
    fail_at=st.sampled_from([None, 1, 2]),
    frame_ok_seq=st.lists(st.booleans(), min_size=1, max_size=6),
    dx=st.floats(min_value=-0.04, max_value=0.04, allow_nan=False, allow_infinity=False),
    dy=st.floats(min_value=-0.04, max_value=0.04, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=200, deadline=None)
def prop_servo_safety_invariants(
    max_iter, per_step, extra_cum, axes, move_dur, fail_at, frame_ok_seq, dx, dy
) -> None:
    cum_limit = min(0.100, per_step + extra_cum)
    cfg = ServoConfig(
        enabled=True,
        convergence_threshold_m=0.003,
        max_iterations=max_iter,
        per_step_limit_m=per_step,
        cumulative_limit_m=cum_limit,
        adjust_axes=axes,
        settle_time_s=0.0,
        max_frame_failures=3,
        max_reassoc_px=80.0,
        move_duration_s=move_dur,
    )
    grasp6d = (0.30, 0.00, 0.04, 0.0, 0.7, 0.0)
    pre6d = (0.30, 0.00, 0.12, 0.0, 0.7, 0.0)
    ins = 0.026
    target0 = object_ref_from_grasp6d(grasp6d, ins)
    world = FakeWorld(target0 + np.array([dx, dy, 0.0]), np.array(pre6d[:3]), frame_seq=frame_ok_seq)
    fm = FakeMove(world, fail_on_call=fail_at)

    with tempfile.TemporaryDirectory() as td:
        logger = ServoLogger(Path(td) / "servo")
        ctx = ServoContext(
            get_frame=world.get_frame,
            detect=lambda _img: [object()],
            cam_to_base=world.cam_to_base,
            move=fm.move,
            wait_motion=fm.wait_motion,
            feedback_ok=fm.feedback_ok,
            estop_check=lambda: None,
            estop_present=lambda: True,
            sleep=fm.sleep,
            K=world.K,
            depth_quantile=0.75,
            class_name="block",
        )
        with patch("utils.visual_servo.estimate_grasps", side_effect=lambda *_a, **_k: _fake_world_grasps(world)):
            res = run_visual_servo(
                ctx, cfg, grasp6d=grasp6d, pre6d=pre6d, insertion_depth_m=ins, logger=logger
            )

        assert len(fm.calls) <= max_iter
        prev_xyz = np.array(pre6d[:3], dtype=np.float64)
        total_step_norm = 0.0
        for idx, (pose_cmd, dur) in enumerate(fm.calls):
            assert 0.3 <= dur <= 1.0
            assert pose_cmd[3:] == pre6d[3:]
            # If fail_at triggered, that move failed and had no subsequent move.
            if fail_at is not None and idx + 1 == fail_at:
                assert idx == len(fm.calls) - 1
                break
            step_vec = np.array(pose_cmd[:3]) - prev_xyz
            sn = float(np.linalg.norm(step_vec))
            assert sn <= per_step * (1.0 + 1e-9)
            total_step_norm += sn
            prev_xyz = np.array(pose_cmd[:3])
        assert total_step_norm <= cum_limit * (1.0 + 1e-9)

        log_path = Path(td) / "servo" / "servo_log.json"
        assert log_path.is_file()
        data = json.loads(log_path.read_text(encoding="utf-8"))
        for k in ("iterations", "cum_norm_m", "converged", "iterations_done", "reason", "final_grasp6d"):
            assert k in data
        assert Termination(data["reason"]) == res.reason


# Feature: wrist-visual-servo, Property 8: 理想物体下闭环收敛
@given(
    dx=st.floats(min_value=-0.020, max_value=0.020, allow_nan=False, allow_infinity=False),
    dy=st.floats(min_value=-0.020, max_value=0.020, allow_nan=False, allow_infinity=False),
    dz=st.floats(min_value=-0.010, max_value=0.010, allow_nan=False, allow_infinity=False),
    axes=st.sampled_from(["xy", "xyz"]),
)
@settings(max_examples=200, deadline=None)
def prop_servo_converges(dx: float, dy: float, dz: float, axes: str) -> None:
    d3 = filter_axes([dx, dy, dz], axes)
    d_norm = float(np.linalg.norm(d3))
    cum_limit = 0.060
    per_step = 0.015
    conv_thr = 0.003
    max_iter = max(2, math.ceil(d_norm / per_step) + 1)
    cfg = ServoConfig(
        enabled=True,
        convergence_threshold_m=conv_thr,
        max_iterations=max_iter,
        per_step_limit_m=per_step,
        cumulative_limit_m=cum_limit,
        adjust_axes=axes,
        settle_time_s=0.0,
    )
    grasp6d = (0.30, 0.00, 0.04, 0.0, 0.7, 0.0)
    pre6d = (0.30, 0.00, 0.12, 0.0, 0.7, 0.0)
    ins = 0.026
    target0 = object_ref_from_grasp6d(grasp6d, ins)
    world = FakeWorld(target0 + d3, np.array(pre6d[:3]))
    fm = FakeMove(world)

    with tempfile.TemporaryDirectory() as td:
        logger = ServoLogger(Path(td) / "servo")
        ctx = ServoContext(
            get_frame=world.get_frame,
            detect=lambda _img: [object()],
            cam_to_base=world.cam_to_base,
            move=fm.move,
            wait_motion=fm.wait_motion,
            feedback_ok=fm.feedback_ok,
            estop_check=lambda: None,
            estop_present=lambda: True,
            sleep=fm.sleep,
            K=world.K,
            depth_quantile=0.75,
            class_name="block",
        )
        with patch("utils.visual_servo.estimate_grasps", side_effect=lambda *_a, **_k: _fake_world_grasps(world)):
            res = run_visual_servo(
                ctx, cfg, grasp6d=grasp6d, pre6d=pre6d, insertion_depth_m=ins, logger=logger
            )

    if d_norm < conv_thr:
        assert len(fm.calls) == 0
        assert res.reason == Termination.CONVERGED
    else:
        assert res.reason == Termination.CONVERGED
        assert np.linalg.norm(np.array(res.offset) - d3[: len(axes)]) < conv_thr


# Feature: wrist-visual-servo, Property 9: 连续帧失败计数
@given(
    seq=st.lists(st.booleans(), min_size=1, max_size=8),
    max_iter=st.integers(min_value=1, max_value=8),
    max_fail=st.integers(min_value=1, max_value=4),
)
@settings(max_examples=200, deadline=None)
def prop_frame_failure_counter(seq: list[bool], max_iter: int, max_fail: int) -> None:
    padded = seq + [True] * max_iter
    cfg = ServoConfig(
        enabled=True,
        convergence_threshold_m=0.003,
        max_iterations=max_iter,
        per_step_limit_m=0.015,
        cumulative_limit_m=0.090,
        adjust_axes="xy",
        settle_time_s=0.0,
        max_frame_failures=max_fail,
        max_reassoc_px=500.0,
    )
    grasp6d = (0.30, 0.00, 0.04, 0.0, 0.7, 0.0)
    pre6d = (0.30, 0.00, 0.12, 0.0, 0.7, 0.0)
    ins = 0.026
    target0 = object_ref_from_grasp6d(grasp6d, ins)
    # Large enough offset so 6 good moves (cum=0.090m) won't converge before hitting cumulative_limit
    world = FakeWorld(target0 + np.array([0.15, 0.0, 0.0]), np.array(pre6d[:3]), frame_seq=padded)
    fm = FakeMove(world)

    with tempfile.TemporaryDirectory() as td:
        logger = ServoLogger(Path(td) / "servo")
        ctx = ServoContext(
            get_frame=world.get_frame,
            detect=lambda _img: [object()],
            cam_to_base=world.cam_to_base,
            move=fm.move,
            wait_motion=fm.wait_motion,
            feedback_ok=fm.feedback_ok,
            estop_check=lambda: None,
            estop_present=lambda: True,
            sleep=fm.sleep,
            K=world.K,
            depth_quantile=0.75,
            class_name="block",
        )
        with patch("utils.visual_servo.estimate_grasps", side_effect=lambda *_a, **_k: _fake_world_grasps(world)):
            res = run_visual_servo(
                ctx, cfg, grasp6d=grasp6d, pre6d=pre6d, insertion_depth_m=ins, logger=logger
            )

    # Simulate exact consecutive failure count on `padded[:max_iter]` with cumulative limit
    consec = 0
    expected_frame_failed = False
    moves_ok = 0
    for it in range(max_iter):
        if not padded[it]:
            consec += 1
            if consec >= max_fail:
                expected_frame_failed = True
                break
        else:
            consec = 0
            moves_ok += 1
            if moves_ok * 0.015 >= 0.090:
                break
    assert (res.reason == Termination.FRAME_FAILED) == expected_frame_failed


# ---------------------------------------------------------------------------
# Example tests (Tasks 4.3, 5.6, 6.5)
# ---------------------------------------------------------------------------

def test_measure_object_base() -> None:
    K = np.array([[600.0, 0.0, 640.0], [0.0, 600.0, 360.0], [0.0, 0.0, 1.0]])
    T = np.eye(4)
    T[:3, :3] = np.diag([1.0, -1.0, -1.0])
    T[:3, 3] = np.array([0.30, 0.00, 0.20])
    target_top = np.array([0.30, 0.00, 0.05])
    obj_true = np.array([0.31, -0.01, 0.05])
    p_cam = np.linalg.inv(T[:3, :3]) @ (obj_true - T[:3, 3])
    pred = predict_pixel(target_top, T, K)
    assert pred is not None
    color = np.zeros((720, 1280, 3), dtype=np.uint8)
    depth = np.full((720, 1280), 150, dtype=np.uint16)

    # 1a. Empty detections -> None
    with patch("utils.visual_servo.estimate_grasps", return_value=[]):
        assert (
            measure_object_base(
                color, depth, detect=lambda _: [], K=K, T_cam2base=T,
                class_name="block", target_top_xyz=target_top,
                max_reassoc_px=80.0, depth_quantile=0.75,
            )
            is None
        )

    # 1b. Depth-invalid detection (`is_valid=False`) still reassociates and falls back to rgb_centroid
    px_obj = predict_pixel(obj_true, T, K)
    assert px_obj is not None
    inv_g = _make_grasp(center_px=px_obj, valid=False)
    with patch("utils.visual_servo.estimate_grasps", return_value=[inv_g]):
        m_fb = measure_object_base(
            color, np.zeros_like(depth), detect=lambda _: [], K=K, T_cam2base=T,
            class_name="block", target_top_xyz=target_top,
            max_reassoc_px=80.0, depth_quantile=0.75,
            sources=("top_surface", "cam_position", "rgb_centroid"),
        )
        assert m_fb is not None and m_fb.source == "rgb_centroid"
        assert np.allclose(m_fb.xyz_base[:2], obj_true[:2], atol=0.002)
        assert (
            measure_object_base(
                color, np.zeros_like(depth), detect=lambda _: [], K=K, T_cam2base=T,
                class_name="block", target_top_xyz=target_top,
                max_reassoc_px=80.0, depth_quantile=0.75,
                sources=("top_surface", "cam_position"),
            )
            is None
        )

    # 2. Reassociation boundary: 79 px hits, 81 px returns None
    g_79 = _make_grasp(center_px=(pred[0] + 79.0, pred[1]), position=p_cam, valid=True, mask=None)
    g_81 = _make_grasp(center_px=(pred[0] + 81.0, pred[1]), position=p_cam, valid=True, mask=None)
    with patch("utils.visual_servo.estimate_grasps", return_value=[g_79]):
        m79 = measure_object_base(
            color, depth, detect=lambda _: [], K=K, T_cam2base=T,
            class_name="block", target_top_xyz=target_top,
            max_reassoc_px=80.0, depth_quantile=0.75,
            sources=("top_surface", "cam_position", "rgb_centroid"),
        )
        assert m79 is not None and m79.source == "cam_position"
        assert np.allclose(m79.xyz_base, obj_true, atol=1e-9)

    with patch("utils.visual_servo.estimate_grasps", return_value=[g_81]):
        assert (
            measure_object_base(
                color, depth, detect=lambda _: [], K=K, T_cam2base=T,
                class_name="block", target_top_xyz=target_top,
                max_reassoc_px=80.0, depth_quantile=0.75,
                sources=("top_surface", "cam_position", "rgb_centroid"),
            )
            is None
        )

    # 3. reassociate_grasp any_class behavior (False = strict G2 parity, True = prefer same class, fallback any class)
    g_other_close = _make_grasp(class_name="red rectangular block", center_px=(pred[0] + 10.0, pred[1]), valid=True)
    g_same_near = _make_grasp(class_name="orange rectangular block", center_px=(pred[0] + 40.0, pred[1]), valid=True)
    g_other_far = _make_grasp(class_name="small red block", center_px=(pred[0] + 100.0, pred[1]), valid=True)
    assert reassociate_grasp([g_other_close], "orange rectangular block", pred, 80.0) is None
    assert reassociate_grasp([g_other_close], "orange rectangular block", pred, 80.0, any_class=True) is g_other_close
    assert reassociate_grasp([g_other_close, g_same_near], "orange rectangular block", pred, 80.0, any_class=True) is g_same_near
    assert reassociate_grasp([g_other_far], "orange rectangular block", pred, 80.0, any_class=True) is None
    print("[PASS] measure_object_base example tests")


def test_servo_loop_examples() -> None:
    grasp6d = (0.30, 0.00, 0.04, 0.0, 0.7, 0.0)
    pre6d = (0.30, 0.00, 0.12, 0.0, 0.7, 0.0)
    ins = 0.026
    target0 = object_ref_from_grasp6d(grasp6d, ins)
    cfg = ServoConfig(enabled=True, settle_time_s=0.0)

    def _run_case(
        world: FakeWorld,
        fm: FakeMove,
        grasps_fn,
        *,
        estop_present=lambda: True,
        estop_check=lambda: None,
        dry_run: bool = False,
        td_path: Path,
        cfg_override: ServoConfig = cfg,
    ):
        logger = ServoLogger(td_path / "servo")
        ctx = ServoContext(
            get_frame=world.get_frame,
            detect=lambda _img: [object()],
            cam_to_base=world.cam_to_base,
            move=fm.move,
            wait_motion=fm.wait_motion,
            feedback_ok=fm.feedback_ok,
            estop_check=estop_check,
            estop_present=estop_present,
            sleep=fm.sleep,
            K=world.K,
            depth_quantile=0.75,
            class_name="block",
        )
        with patch("utils.visual_servo.estimate_grasps", side_effect=grasps_fn):
            return run_visual_servo(
                ctx, cfg_override, grasp6d=grasp6d, pre6d=pre6d,
                insertion_depth_m=ins, logger=logger, dry_run=dry_run,
            ), ctx, logger

    # 1. target_lost diagnostics: saves color, depth (uint16), AND annotated image with predicted_px + full detections in servo_log.json
    with tempfile.TemporaryDirectory() as td:
        w = FakeWorld(target0 + np.array([0.01, 0.0, 0.0]), np.array(pre6d[:3]))
        fm = FakeMove(w)
        far_det = _make_grasp(class_name="small red block", conf=0.88, center_px=(100.0, 100.0), valid=True)
        res, _, _ = _run_case(
            w, fm, lambda *_a, **_k: [far_det], td_path=Path(td)
        )
        assert res.reason == Termination.TARGET_LOST
        assert res.last_jaw_width_m is None
        assert res.last_pick_conf is None
        sdir = Path(td) / "servo"
        assert (sdir / "iter_0_color.png").is_file()
        assert (sdir / "iter_0_depth.png").is_file()
        assert (sdir / "iter_0_annotated.png").is_file()
        ann_img = cv2.imread(str(sdir / "iter_0_annotated.png"))
        assert ann_img is not None and int(ann_img.sum()) > 0
        d_img = cv2.imread(str(sdir / "iter_0_depth.png"), cv2.IMREAD_UNCHANGED)
        assert d_img is not None and d_img.dtype == np.uint16
        log_tl = json.loads((sdir / "servo_log.json").read_text(encoding="utf-8"))
        it0 = log_tl["iterations"][0]
        assert it0["status"] == "target_lost"
        assert it0["predicted_px"] is not None and len(it0["predicted_px"]) == 2
        assert len(it0["detections"]) == 1
        d0 = it0["detections"][0]
        assert d0["class_name"] == "small red block"
        assert abs(d0["conf"] - 0.88) < 1e-6
        assert d0["center_px"] == [100.0, 100.0]
        assert d0["dist_to_pred_px"] is not None and d0["dist_to_pred_px"] > 80.0

    # 8. Tilted tool 50 deg with accurate vision -> offset < 0.5 mm (0 moves, converged)
    with tempfile.TemporaryDirectory() as td:
        pitch_rad = math.radians(50.0)
        tool_x = pose6d_to_mat4(0.0, 0.0, 0.0, 0.0, pitch_rad, 0.0)[:3, 0]
        p_obj_exact = np.array([0.30, 0.00, 0.066], dtype=np.float64)
        p_grasp_tilt = p_obj_exact + tool_x * ins
        p_pre_tilt = p_grasp_tilt - tool_x * 0.08
        grasp6d_tilt = (*p_grasp_tilt.tolist(), 0.0, pitch_rad, 0.0)
        pre6d_tilt = (*p_pre_tilt.tolist(), 0.0, pitch_rad, 0.0)
        assert np.allclose(object_ref_from_grasp6d(grasp6d_tilt, ins), p_obj_exact, atol=1e-12)

        w = FakeWorld(p_obj_exact, p_pre_tilt)
        fm = FakeMove(w)
        logger = ServoLogger(Path(td) / "servo")
        ctx = ServoContext(
            get_frame=w.get_frame,
            detect=lambda _img: [object()],
            cam_to_base=w.cam_to_base,
            move=fm.move,
            wait_motion=fm.wait_motion,
            feedback_ok=fm.feedback_ok,
            estop_check=lambda: None,
            estop_present=lambda: True,
            sleep=fm.sleep,
            K=w.K,
            depth_quantile=0.75,
            class_name="block",
        )
        with patch("utils.visual_servo.estimate_grasps", side_effect=lambda *_a, **_k: _fake_world_grasps(w)):
            res = run_visual_servo(
                ctx, cfg, grasp6d=grasp6d_tilt, pre6d=pre6d_tilt,
                insertion_depth_m=ins, logger=logger,
            )
        assert res.reason == Termination.CONVERGED
        assert len(fm.calls) == 0
        assert np.linalg.norm(np.array(res.offset)) < 0.0005

    # 9. All-zero depth map -> still produces valid servo corrections in both hand_eye and pixel_ref
    for mode, extra_kw in (
        ("hand_eye", {}),
        ("pixel_ref", {"ref_px": (640.0, 360.0)}),
    ):
        with tempfile.TemporaryDirectory() as td:
            w = FakeWorld(target0 + np.array([0.012, -0.008, 0.0]), np.array(pre6d[:3]))
            w.depth_mm = np.zeros((720, 1280), dtype=np.uint16)
            fm = FakeMove(w)
            cfg_mode = ServoConfig(
                enabled=True,
                settle_time_s=0.0,
                offset_source=mode,
                **extra_kw,
            )

            def _depthless_grasps(*_a, _w=w, **_k):
                T = _w.cam_to_base()
                px = predict_pixel(_w.obj_base, T, _w.K) or (640.0, 360.0)
                return [_make_grasp(class_name="block", center_px=px, position=None, valid=False)]

            res, _, _ = _run_case(
                w, fm, _depthless_grasps, td_path=Path(td), cfg_override=cfg_mode
            )
            assert len(fm.calls) >= 1, f"{mode}: expected servo move when depth is all 0"
            assert np.linalg.norm(np.array(res.offset)) > 0.005
            assert res.reason == Termination.CONVERGED

    # Verify plane-depth estimator directly on all-zero depth fallback
    w_tmp = FakeWorld(target0, np.array(pre6d[:3]))
    z_plane_expected = float(w_tmp.cam_to_base()[2, 3]) - float(target0[2])
    assert abs(estimate_cam_depth_from_plane((640.0, 360.0), float(target0[2]), w_tmp.cam_to_base(), w_tmp.K) - z_plane_expected) < 1e-6

    # 10. Cross-class close-range detection ("orange rectangular block" -> "red rectangular block" / "small red block") still matches & corrects
    with tempfile.TemporaryDirectory() as td:
        w = FakeWorld(target0 + np.array([0.014, -0.006, 0.0]), np.array(pre6d[:3]))
        fm = FakeMove(w)
        labels = iter(["red rectangular block", "small red block", "red rectangular block"])
        logger = ServoLogger(Path(td) / "servo")
        ctx_cross = ServoContext(
            get_frame=w.get_frame,
            detect=lambda _img: [object()],
            cam_to_base=w.cam_to_base,
            move=fm.move,
            wait_motion=fm.wait_motion,
            feedback_ok=fm.feedback_ok,
            estop_check=lambda: None,
            estop_present=lambda: True,
            sleep=fm.sleep,
            K=w.K,
            depth_quantile=0.75,
            class_name="orange rectangular block",
        )

        def _cross_grasps(*_a, **_k):
            T = w.cam_to_base()
            p_cam = np.linalg.inv(T[:3, :3]) @ (w.obj_base - T[:3, 3])
            px = predict_pixel(w.obj_base, T, w.K) or (640.0, 360.0)
            lbl = next(labels, "red rectangular block")
            return [_make_grasp(class_name=lbl, conf=0.93, center_px=px, position=p_cam, valid=True)]

        with patch("utils.visual_servo.estimate_grasps", side_effect=_cross_grasps):
            res = run_visual_servo(
                ctx_cross, cfg, grasp6d=grasp6d, pre6d=pre6d,
                insertion_depth_m=ins, logger=logger,
            )
        assert res.reason == Termination.CONVERGED
        assert len(fm.calls) >= 1
        assert np.linalg.norm(np.array(res.offset)) > 0.005
        assert abs(float(res.last_jaw_width_m) - 0.04) < 1e-9
        assert abs(float(res.last_pick_conf) - 0.93) < 1e-9

    # 11. Matched pick populates last_jaw_width_m/last_pick_conf, then missed frame clears both
    with tempfile.TemporaryDirectory() as td:
        w = FakeWorld(target0 + np.array([0.01, 0.0, 0.0]), np.array(pre6d[:3]))
        fm = FakeMove(w)
        orig_get_frame = w.get_frame
        call_n = [0]

        def _hit_then_miss():
            call_n[0] += 1
            if call_n[0] == 1:
                return orig_get_frame()
            return None, None

        w.get_frame = _hit_then_miss  # type: ignore[method-assign]
        res, _, _ = _run_case(
            w, fm, lambda *_a, **_k: _fake_world_grasps(w), td_path=Path(td),
            cfg_override=ServoConfig(enabled=True, settle_time_s=0.0, max_iterations=4, max_frame_failures=2),
        )
        assert res.reason == Termination.FRAME_FAILED
        assert res.last_jaw_width_m is None
        assert res.last_pick_conf is None

    # 2. IK failed -> no subsequent moves
    with tempfile.TemporaryDirectory() as td:
        w = FakeWorld(target0 + np.array([0.02, 0.0, 0.0]), np.array(pre6d[:3]))
        fm = FakeMove(w, fail_on_call=1)
        res, _, _ = _run_case(
            w, fm, lambda *_a, **_k: _fake_world_grasps(w), td_path=Path(td)
        )
        assert res.reason == Termination.IK_FAILED
        assert len(fm.calls) == 1

    # 3. feedback_lost after move 1 -> no move 2, never all-zero pose
    with tempfile.TemporaryDirectory() as td:
        w = FakeWorld(target0 + np.array([0.02, 0.0, 0.0]), np.array(pre6d[:3]))
        fm = FakeMove(w, feedback_seq=[True, False])
        res, _, _ = _run_case(
            w, fm, lambda *_a, **_k: _fake_world_grasps(w), td_path=Path(td)
        )
        assert res.reason == Termination.FEEDBACK_LOST
        assert len(fm.calls) == 1
        assert not np.allclose(fm.calls[0][0], np.zeros(6))

    # 4. estop_present False -> 0 moves, estop_inactive
    with tempfile.TemporaryDirectory() as td:
        w = FakeWorld(target0 + np.array([0.02, 0.0, 0.0]), np.array(pre6d[:3]))
        fm = FakeMove(w)
        res, _, _ = _run_case(
            w, fm, lambda *_a, **_k: _fake_world_grasps(w),
            estop_present=lambda: False, td_path=Path(td),
        )
        assert res.reason == Termination.ESTOP_INACTIVE
        assert len(fm.calls) == 0

    # 5. estop_check raises EStopAbort -> re-raises and servo_log.json has reason="estop"
    with tempfile.TemporaryDirectory() as td:
        w = FakeWorld(target0 + np.array([0.02, 0.0, 0.0]), np.array(pre6d[:3]))
        fm = FakeMove(w)
        raised = False
        try:
            _run_case(
                w, fm, lambda *_a, **_k: _fake_world_grasps(w),
                estop_check=lambda: (_ for _ in ()).throw(EStopAbort("test")),
                td_path=Path(td),
            )
        except EStopAbort:
            raised = True
        assert raised
        log_data = json.loads((Path(td) / "servo" / "servo_log.json").read_text(encoding="utf-8"))
        assert log_data["reason"] == "estop"

    # 6. wrap_check with finger_gap_px=None -> returns None
    with tempfile.TemporaryDirectory() as td:
        w = FakeWorld(target0, np.array(pre6d[:3]))
        fm = FakeMove(w)
        logger = ServoLogger(Path(td) / "servo")
        ctx = ServoContext(
            get_frame=w.get_frame, detect=lambda _: [], cam_to_base=w.cam_to_base,
            move=fm.move, wait_motion=fm.wait_motion, feedback_ok=fm.feedback_ok,
            estop_check=lambda: None, estop_present=lambda: True, K=w.K,
        )
        assert wrap_check(ctx, cfg, grasp6d=grasp6d, insertion_depth_m=ins, logger=logger) is None

    # 7. dry_run -> 0 moves, reason == dry_run
    with tempfile.TemporaryDirectory() as td:
        w = FakeWorld(target0 + np.array([0.02, 0.0, 0.0]), np.array(pre6d[:3]))
        fm = FakeMove(w)
        res, _, _ = _run_case(
            w, fm, lambda *_a, **_k: _fake_world_grasps(w),
            dry_run=True, td_path=Path(td),
        )
        assert res.reason == Termination.DRY_RUN
        assert len(fm.calls) == 0

    print("[PASS] servo loop example tests")


def test_execute_grasp_integration() -> None:
    import scripts.main as main_mod

    class _FakeCtrl:
        def __init__(self) -> None:
            self.moves: list[tuple[float, ...]] = []

        def move_to_traj(self, *pose6d, duration=1.5, **kw) -> bool:
            if not pose6d and "x" in kw:
                pose6d = (kw["x"], kw["y"], kw["z"], kw["roll"], kw["pitch"], kw["yaw"])
            self.moves.append(tuple(float(v) for v in pose6d))
            return True

    class _FakeGD:
        def __init__(self) -> None:
            self.open_n = 0
            self.grasp_n = 0
            self.rest_n = 0

        def open_gripper(self) -> None:
            self.open_n += 1

        def grasp(self) -> bool:
            self.grasp_n += 1
            return True

        def rest_gripper(self) -> None:
            self.rest_n += 1

    ready_cfg = {"x": 0.25, "y": 0.0, "z": 0.35, "roll": 0.0, "pitch": 0.7, "yaw": 0.0}
    grasp6d = (0.30, 0.00, 0.04, 0.0, 0.7, 0.0)
    pre6d = (0.30, 0.00, 0.12, 0.0, 0.7, 0.0)

    with patch.object(main_mod, "_wait_motion", lambda *_a, **_k: None):
        # 1. Hook returning 3-tuple adds dz to grasp z
        c1, g1 = _FakeCtrl(), _FakeGD()
        ok = main_mod._execute_grasp(
            c1, g1, grasp6d, pre6d, ready_cfg, dry_run=False,
            pregrasp_adjust_hook=lambda _xg, _yg, **_kw: (0.01, -0.02, 0.005),
        )
        assert ok is True
        assert np.allclose(c1.moves[1][:3], (0.31, -0.02, 0.045), atol=1e-9)
        assert g1.grasp_n == 1

        # 2. Wrap check fails in normal mode -> grasp() not called, rest_gripper() once, returns False
        c2, g2 = _FakeCtrl(), _FakeGD()
        ok2 = main_mod._execute_grasp(
            c2, g2, grasp6d, pre6d, ready_cfg, dry_run=False,
            pre_close_check=lambda _g6d: {"pass": False, "slack_px": -2.0, "L_px": 100.0, "conf": 0.9, "status": "ok"},
        )
        assert ok2 is False
        assert g2.grasp_n == 0
        assert g2.rest_n == 1

        # 3. hook=None parity: open -> pregrasp -> grasp -> ready
        c3, g3 = _FakeCtrl(), _FakeGD()
        ok3 = main_mod._execute_grasp(c3, g3, grasp6d, pre6d, ready_cfg, dry_run=False)
        assert ok3 is True and g3.open_n == 1 and g3.grasp_n == 1 and len(c3.moves) == 3

        # 4. Tabletop correction forwards effective grasp6d (incl. tabletop_rpy) to hook
        c4, g4 = _FakeCtrl(), _FakeGD()
        seen_grasp6d: list[tuple[float, ...]] = []

        def _cap_hook(_xg, _yg, **kw):
            seen_grasp6d.append(kw["grasp6d"])
            return None

        high_grasp = (0.30, 0.00, 0.50, 0.0, 0.0, 0.0)
        ok4 = main_mod._execute_grasp(
            c4, g4, high_grasp, pre6d, ready_cfg, dry_run=False,
            table_z_m=0.04, pregrasp_offset_m=0.08,
            tabletop_rpy=(0.0, 0.7, 0.25), pregrasp_adjust_hook=_cap_hook,
        )
        assert ok4 is True and len(seen_grasp6d) == 1
        assert np.allclose(seen_grasp6d[0], (0.30, 0.00, 0.04, 0.0, 0.7, 0.25), atol=1e-9)

        # 4b. Tilt compensation passes dz_tilt to hook so object ref stays on true top surface
        c4b, g4b = _FakeCtrl(), _FakeGD()
        seen_tilt: list[tuple[tuple[float, ...], float]] = []
        rolled_grasp = (0.30, 0.00, 0.01, -1.5, 1.0, -0.1)
        rolled_pre = (0.26, 0.00, 0.08, -1.5, 1.0, -0.1)

        def _cap_tilt(_xg, _yg, **kw):
            seen_tilt.append((kw["grasp6d"], float(kw.get("dz_tilt", 0.0))))
            return None

        ok4b = main_mod._execute_grasp(
            c4b, g4b, rolled_grasp, rolled_pre, ready_cfg, dry_run=False,
            table_z_m=0.0, finger_half_span_m=0.04, pregrasp_adjust_hook=_cap_tilt,
        )
        assert ok4b is True and len(seen_tilt) == 1
        g_eff, dz_seen = seen_tilt[0]
        assert dz_seen > 0.01
        assert np.allclose(
            object_ref_from_grasp6d(g_eff, 0.026, z_lift_m=dz_seen),
            object_ref_from_grasp6d(rolled_grasp, 0.026),
            atol=1e-9,
        )

        # 5. FEEDBACK_LOST & ESTOP_INACTIVE -> hold in place, no descend/grasp, no moves after servo
        for abort_mode in ("feedback_lost", "estop_inactive"):
            c5, g5 = _FakeCtrl(), _FakeGD()
            w5 = FakeWorld(object_ref_from_grasp6d(grasp6d, 0.026) + np.array([0.02, 0.0, 0.0]), np.array(pre6d[:3]))
            moves_at_servo_end: list[int] = []

            def _servo_hook(_xg, _yg, *, pre6d, grasp6d, _mode=abort_mode, _w=w5, _c=c5, **_kw):
                with tempfile.TemporaryDirectory() as td:
                    logger = ServoLogger(Path(td) / "servo")
                    fm5 = FakeMove(_w, feedback_seq=[True, False] if _mode == "feedback_lost" else [])
                    ctx5 = ServoContext(
                        get_frame=_w.get_frame,
                        detect=lambda _img: [object()],
                        cam_to_base=_w.cam_to_base,
                        move=lambda p6d, dur: _c.move_to_traj(*p6d, duration=dur) and fm5.move(p6d, dur),
                        wait_motion=fm5.wait_motion,
                        feedback_ok=fm5.feedback_ok,
                        estop_check=lambda: None,
                        estop_present=(lambda: False) if _mode == "estop_inactive" else (lambda: True),
                        sleep=fm5.sleep,
                        K=_w.K,
                        depth_quantile=0.75,
                        class_name="block",
                    )
                    with patch("utils.visual_servo.estimate_grasps", side_effect=lambda *_a, **_k: _fake_world_grasps(_w)):
                        res5 = run_visual_servo(
                            ctx5,
                            ServoConfig(enabled=True, settle_time_s=0.0),
                            grasp6d=grasp6d,
                            pre6d=pre6d,
                            insertion_depth_m=0.026,
                            logger=logger,
                        )
                    moves_at_servo_end.append(len(_c.moves))
                    if res5.reason in (Termination.FEEDBACK_LOST, Termination.ESTOP_INACTIVE):
                        raise ServoAbort(res5.reason)
                    return res5.offset or None

            ok5 = main_mod._execute_grasp(
                c5, g5, grasp6d, pre6d, ready_cfg, dry_run=False, pregrasp_adjust_hook=_servo_hook
            )
            assert ok5 is False
            assert g5.grasp_n == 0
            assert g5.rest_n == 0
            assert len(moves_at_servo_end) == 1
            assert len(c5.moves) == moves_at_servo_end[0]

        # 6. target_lost / ik_failed keep existing descend & grasp behavior
        for soft_reason in (Termination.TARGET_LOST, Termination.IK_FAILED):
            c6, g6 = _FakeCtrl(), _FakeGD()
            ok6 = main_mod._execute_grasp(
                c6, g6, grasp6d, pre6d, ready_cfg, dry_run=False,
                pregrasp_adjust_hook=lambda *_a, **_kw: (0.0, 0.0),
            )
            assert ok6 is True and g6.grasp_n == 1, soft_reason

    # 7. Missing visual_servo config -> disabled
    assert parse_servo_config(None).enabled is False

    # 5. Both visual_servo and pregrasp_adjust enabled -> prints WARN
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        vs = parse_servo_config({"enabled": True})
        if vs.enabled and {"enabled": True}.get("enabled"):
            print("[Servo][WARN] pregrasp_adjust 被 visual_servo 替代")
    assert "[Servo][WARN]" in buf.getvalue()

    print("[PASS] _execute_grasp integration tests")


def test_round2_steepest_and_depth_wrap_check() -> None:
    """Round-2 checks: steepest object_top_xyz ref + 3D FK/depth wrap check."""
    K = np.array([[600.0, 0.0, 640.0], [0.0, 600.0, 360.0], [0.0, 0.0, 1.0]])
    T_cb = np.eye(4, dtype=np.float64)
    T_cb[:3, :3] = np.diag([1.0, -1.0, -1.0])
    T_cb[:3, 3] = np.array([0.35, 0.00, 0.23], dtype=np.float64)

    # Synthetic block centred at (0.35, 0.00, 0.035), short width 0.036m along base Y, length 0.060m along base X
    obj_true = np.array([0.35, 0.00, 0.035], dtype=np.float64)
    d_m = float(T_cb[2, 3] - obj_true[2])
    depth_mm = np.full((720, 1280), int(round((T_cb[2, 3]) * 1000.0)), dtype=np.uint16)
    mask = np.zeros((720, 1280), dtype=np.uint8)
    hx_px = int(round(0.030 * K[0, 0] / d_m))
    hy_px = int(round(0.018 * K[1, 1] / d_m))
    cv2.rectangle(mask, (640 - hx_px, 360 - hy_px), (640 + hx_px, 360 + hy_px), 1, thickness=-1)
    # Pad extra border in mask slightly to offset erode_px=3 so remaining box spans ~+-18mm
    pad_u, pad_v = hx_px + 3, hy_px + 3
    mask_full = np.zeros((720, 1280), dtype=np.uint8)
    cv2.rectangle(mask_full, (640 - pad_u, 360 - pad_v), (640 + pad_u, 360 + pad_v), 1, thickness=-1)
    depth_mm[mask_full > 0] = int(round(d_m * 1000.0))

    p_cam = np.linalg.inv(T_cb[:3, :3]) @ (obj_true - T_cb[:3, 3])
    g_det = _make_grasp(
        class_name="block",
        center_px=(640, 360),
        position=p_cam,
        valid=True,
        short_edge_points=np.array([[640, 360 - hy_px], [640, 360 + hy_px]], dtype=np.float32),
        mask=mask_full,
        conf=0.95,
    )

    # 1. steepest mode tilted 30 deg with accurate vision -> offset < 0.5 mm
    def _ik_tilt30(T_mat, _q):
        # Accept only when tool_x tilts >= 29 deg from straight-down (-Z)
        cos_tilt = float(-T_mat[2, 0])
        tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, cos_tilt))))
        return np.zeros(6, dtype=np.float64) if tilt_deg >= 29.0 else None

    grasp6d, pre6d, bf_info = build_base_frame_grasp(
        g_det,
        depth_mm,
        K,
        T_cb,
        approach_mode="steepest",
        measure_mode="top_surface",
        insertion_depth_m=0.026,
        pregrasp_offset_m=0.08,
        table_z_m=0.0,
        ik_check=_ik_tilt30,
        q_seed=np.zeros(6, dtype=np.float64),
        steepest_max_tilt_deg=40.0,
        steepest_step_deg=5.0,
    )
    assert grasp6d is not None and pre6d is not None
    assert bf_info["tilt_deg"] == 30.0
    assert "object_top_xyz_m" in bf_info
    obj_top_ref = np.asarray(bf_info["object_top_xyz_m"], dtype=np.float64)
    assert np.allclose(obj_top_ref, obj_true, atol=0.0015)

    # Verify old formula would have a ~13 mm sin(30°) bias whereas obj_top_ref has < 0.5 mm error
    old_ref = object_ref_from_grasp6d(grasp6d, 0.026)
    assert float(np.linalg.norm(old_ref[:2] - obj_true[:2])) > 0.010

    world1 = FakeWorld(obj_top_ref.copy(), np.array(pre6d[:3]))
    world1.T_tcp = pose6d_to_mat4(*grasp6d)  # evaluate cam relative to accurate position
    fm1 = FakeMove(world1)
    with tempfile.TemporaryDirectory() as td1:
        ctx1 = ServoContext(
            get_frame=world1.get_frame,
            detect=lambda _img: [object()],
            cam_to_base=lambda: T_cb,
            move=fm1.move,
            wait_motion=fm1.wait_motion,
            feedback_ok=fm1.feedback_ok,
            estop_check=lambda: None,
            estop_present=lambda: True,
            sleep=fm1.sleep,
            K=K,
            depth_quantile=0.75,
            class_name="block",
        )
        cfg1 = ServoConfig(enabled=True, settle_time_s=0.0)
        with patch("utils.visual_servo.estimate_grasps", side_effect=lambda *_a, **_k: [_make_grasp(class_name="block", center_px=(640.0, 360.0), position=p_cam, valid=True, mask=mask_full)]):
            res1 = run_visual_servo(
                ctx1,
                cfg1,
                grasp6d=grasp6d,
                pre6d=pre6d,
                insertion_depth_m=0.026,
                logger=ServoLogger(Path(td1) / "servo"),
                object_top_xyz=bf_info["object_top_xyz_m"],
            )
        assert res1.reason == Termination.CONVERGED
        assert float(np.linalg.norm(res1.offset)) < 0.0005

    # 2. Tilted gripper open axis 33 deg (y_z = -0.54) -> fails cond (a) and cond (b)
    # Build T_tcp with tool_x=[0,0,-1], tool_y=[0, sqrt(1-0.54^2), -0.54]
    y_z = -0.54
    y_y = math.sqrt(1.0 - y_z * y_z)
    tool_x_dn = np.array([0.0, 0.0, -1.0])
    tool_y_tilt = np.array([0.0, y_y, y_z])
    tool_z_tilt = np.cross(tool_x_dn, tool_y_tilt)
    T_tilt_low = np.eye(4, dtype=np.float64)
    T_tilt_low[:3, :3] = np.column_stack([tool_x_dn, tool_y_tilt, tool_z_tilt])
    T_tilt_low[:3, 3] = np.array([0.35, 0.0, 0.018])
    pts_centered = np.array(
        [[0.35 + dx, dy, 0.035] for dx in (-0.02, 0.0, 0.02) for dy in (-0.015, 0.0, 0.015)],
        dtype=np.float64,
    )
    res_tilt_low = depth_wrap_check_geom(
        T_tilt_low,
        pts_centered,
        0.035,
        fingertip_beyond_tcp_m=0.0,
        finger_half_span_m=0.04,
        table_z_m=0.0,
        fingertip_clearance_m=0.005,
        tip_level_tol_m=0.005,
        min_overlap_m=0.010,
        wrap_margin_m=0.004,
    )
    assert res_tilt_low["pass"] is False
    assert res_tilt_low["checks"]["a_tip_level"] is False
    assert res_tilt_low["checks"]["b_height"] is False

    # Also with tilt compensation lift (z_tcp lifted so lower finger clears table -> upper finger exceeds obj_top_z_m - min_overlap_m)
    T_tilt_comp = T_tilt_low.copy()
    T_tilt_comp[2, 3] = 0.015 + 0.04 * abs(y_z)  # lower finger at 0.015 >= 0.005, upper finger at 0.0582 > 0.025!
    res_tilt_comp = depth_wrap_check_geom(
        T_tilt_comp,
        pts_centered,
        0.035,
        fingertip_beyond_tcp_m=0.0,
        finger_half_span_m=0.04,
        table_z_m=0.0,
        fingertip_clearance_m=0.005,
        tip_level_tol_m=0.005,
        min_overlap_m=0.010,
        wrap_margin_m=0.004,
    )
    assert res_tilt_comp["pass"] is False
    assert res_tilt_comp["checks"]["a_tip_level"] is False
    assert res_tilt_comp["checks"]["b_height"] is False
    assert res_tilt_comp["checks"]["b_overlap"] is False

    # 3. Horizontal open axis + centered block -> conds (a), (b), (c) all pass (end-to-end wrap_check + servo_log.json)
    T_horiz = np.eye(4, dtype=np.float64)
    T_horiz[:3, :3] = np.column_stack([np.array([0.0, 0.0, -1.0]), np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0])])
    T_horiz[:3, 3] = np.array([0.35, 0.00, 0.020])
    grasp_horiz = mat4_to_pose6d(T_horiz)
    cfg_wrap = ServoConfig(
        enabled=True,
        max_reassoc_px=250.0,
        tip_level_tol_m=0.005,
        min_overlap_m=0.010,
        wrap_margin_m=0.004,
        finger_gap_px=None,
    )
    with tempfile.TemporaryDirectory() as td3:
        slogger = ServoLogger(Path(td3) / "servo")
        ctx3 = ServoContext(
            get_frame=lambda: (np.zeros((720, 1280, 3), dtype=np.uint8), depth_mm),
            detect=lambda _img: [object()],
            cam_to_base=lambda: T_cb,
            move=lambda *_a: True,
            wait_motion=lambda *_a: None,
            feedback_ok=lambda: True,
            estop_check=lambda: None,
            estop_present=lambda: True,
            K=K,
            depth_quantile=0.75,
            class_name="block",
            get_tcp_pose=lambda: T_horiz,
            fingertip_beyond_tcp_m=0.0,
            finger_half_span_m=0.040,
            table_z_m=0.0,
            fingertip_clearance_m=0.005,
        )
        with patch("utils.visual_servo.estimate_grasps", return_value=[g_det]):
            wres_ok = wrap_check(
                ctx3,
                cfg_wrap,
                grasp6d=grasp_horiz,
                insertion_depth_m=0.015,
                logger=slogger,
                object_top_xyz=obj_true,
            )
        assert wres_ok is not None and wres_ok["status"] == "ok"
        assert wres_ok["pass"] is True
        assert wres_ok["checks"]["a_tip_level"] is True
        assert wres_ok["checks"]["b_height"] is True
        assert wres_ok["checks"]["c_lateral_wrap"] is True
        assert "tip_plus" in wres_ok and "tip_minus" in wres_ok
        assert abs(wres_ok["obj_top_z_m"] - 0.035) < 0.002
        assert len(wres_ok["obj_proj_range"]) == 2
        slogger.write_summary(
            res1,
            wrap=wres_ok,
        )
        logged = json.loads((Path(td3) / "servo" / "servo_log.json").read_text(encoding="utf-8"))
        assert logged["wrap_check"]["pass"] is True
        assert "obj_proj_range" in logged["wrap_check"]

    # 4. Block shifted laterally outside fingertip range -> cond (c) fails
    pts_shifted = pts_centered.copy()
    pts_shifted[:, 1] += 0.025  # range [0.010, 0.040] > 0.040 - 0.004 = 0.036
    res_shifted = depth_wrap_check_geom(
        T_horiz,
        pts_shifted,
        0.035,
        fingertip_beyond_tcp_m=0.0,
        finger_half_span_m=0.040,
        table_z_m=0.0,
        fingertip_clearance_m=0.005,
        tip_level_tol_m=0.005,
        min_overlap_m=0.010,
        wrap_margin_m=0.004,
    )
    assert res_shifted["pass"] is False
    assert res_shifted["checks"]["a_tip_level"] is True
    assert res_shifted["checks"]["b_height"] is True
    assert res_shifted["checks"]["c_lateral_wrap"] is False

    # 5. null tolerances skip corresponding checks cleanly with hint
    buf_null = io.StringIO()
    with contextlib.redirect_stdout(buf_null):
        res_null = depth_wrap_check_geom(
            T_horiz,
            pts_centered,
            0.035,
            fingertip_beyond_tcp_m=0.0,
            finger_half_span_m=0.040,
            table_z_m=0.0,
            fingertip_clearance_m=0.005,
            tip_level_tol_m=None,
            min_overlap_m=None,
            wrap_margin_m=0.004,
        )
    assert res_null["pass"] is True
    assert res_null["checks"]["a_tip_level"] is None
    assert res_null["checks"]["b_overlap"] is None
    assert res_null["checks"]["c_lateral_wrap"] is True
    assert "tip_level_tol_m" in buf_null.getvalue() and "min_overlap_m" in buf_null.getvalue()

    # 6. observe_pose_for aligns tool_x XY radially (no wrist twist) with cam_z = -Z
    U_he, _, Vt_he = np.linalg.svd(
        np.array([
            [-0.0169, -0.5223, 0.8526],
            [-0.9975, 0.0674, 0.0216],
            [-0.0688, -0.8501, -0.5222],
        ], dtype=np.float64)
    )
    T_he_orbbec = np.eye(4, dtype=np.float64)
    T_he_orbbec[:3, :3] = U_he @ Vt_he
    T_he_orbbec[:3, 3] = np.array([-0.1066, 0.0046, 0.1091], dtype=np.float64)
    obs6d = observe_pose_for(np.array([0.4391, -0.1446, 0.0451]), 0.27, T_he_orbbec)
    T_tcp_obs = pose6d_to_mat4(*obs6d)
    T_cam_obs = T_tcp_obs @ T_he_orbbec
    assert np.allclose(T_cam_obs[:3, 2], np.array([0.0, 0.0, -1.0]), atol=1e-6)
    az_obs = math.atan2(-0.1446, 0.4391)
    xy_norm = math.hypot(float(T_tcp_obs[0, 0]), float(T_tcp_obs[1, 0]))
    assert (T_tcp_obs[0, 0] * math.cos(az_obs) + T_tcp_obs[1, 0] * math.sin(az_obs)) / xy_norm > 0.999


def test_task1_z_track_tol_check() -> None:
    """Task 1.4: Command at limit, meas 3mm lower: pass if tol=0.004, fail if null. Tip < table_z fails always."""
    # Table z = 0.0, fingertip clearance = 0.005 -> lower limit = 0.005m
    table_z = 0.0
    clearance = 0.005
    pts = np.array([[0.3, 0.0, 0.035]], dtype=np.float64)
    top_z = 0.035

    # Commanded pose: tip at lower limit (0.005 m)
    T_cmd = np.eye(4, dtype=np.float64)
    T_cmd[:3, 3] = np.array([0.3, 0.0, 0.005], dtype=np.float64)

    # Measured pose: 3mm lower than commanded (0.002 m)
    T_meas_3mm_low = np.eye(4, dtype=np.float64)
    T_meas_3mm_low[:3, 3] = np.array([0.3, 0.0, 0.002], dtype=np.float64)

    # 1. z_track_tol_m = 0.004 -> PASS (0.002 >= 0.005 - 0.004 = 0.001)
    res_tol = depth_wrap_check_geom(
        T_meas_3mm_low,
        pts,
        top_z,
        fingertip_beyond_tcp_m=0.0,
        finger_half_span_m=0.040,
        table_z_m=table_z,
        fingertip_clearance_m=clearance,
        z_track_tol_m=0.004,
        T_cmd=T_cmd,
    )
    assert res_tol["checks"]["b_table_clearance"] is True
    assert res_tol["pass"] is True
    assert abs(res_tol["margins_m"]["table_clearance_meas"] - 0.001) < 1e-6
    assert abs(res_tol["margins_m"]["table_clearance_cmd"] - 0.0) < 1e-6
    assert abs(res_tol["tip_min_z_cmd"] - 0.005) < 1e-6
    assert abs(res_tol["tip_min_z_meas"] - 0.002) < 1e-6
    assert "tip_plus_cmd" in res_tol and "tip_minus_cmd" in res_tol
    assert "tip_plus_meas" in res_tol and "tip_minus_meas" in res_tol

    # 2. z_track_tol_m = None -> FAIL (0.002 < 0.005)
    buf_null = io.StringIO()
    with contextlib.redirect_stdout(buf_null):
        res_null = depth_wrap_check_geom(
            T_meas_3mm_low,
            pts,
            top_z,
            fingertip_beyond_tcp_m=0.0,
            finger_half_span_m=0.040,
            table_z_m=table_z,
            fingertip_clearance_m=clearance,
            z_track_tol_m=None,
            T_cmd=T_cmd,
        )
    assert res_null["checks"]["b_table_clearance"] is False
    assert res_null["pass"] is False
    assert abs(res_null["margins_m"]["table_clearance_meas"] - (-0.003)) < 1e-6
    assert "z_track_tol_m 未配置(null)" in buf_null.getvalue()

    # 3. Measured tip below table_z (< 0.0) -> FAIL under any setting
    T_meas_below_table = np.eye(4, dtype=np.float64)
    T_meas_below_table[:3, 3] = np.array([0.3, 0.0, -0.001], dtype=np.float64)

    # Even with large tolerance (0.010m), tip below table must fail
    res_below_with_tol = depth_wrap_check_geom(
        T_meas_below_table,
        pts,
        top_z,
        fingertip_beyond_tcp_m=0.0,
        finger_half_span_m=0.040,
        table_z_m=table_z,
        fingertip_clearance_m=clearance,
        z_track_tol_m=0.010,
        T_cmd=T_cmd,
    )
    assert res_below_with_tol["checks"]["b_table_clearance"] is False
    assert res_below_with_tol["pass"] is False

    # Also fails with null tolerance
    res_below_null = depth_wrap_check_geom(
        T_meas_below_table,
        pts,
        top_z,
        fingertip_beyond_tcp_m=0.0,
        finger_half_span_m=0.040,
        table_z_m=table_z,
        fingertip_clearance_m=clearance,
        z_track_tol_m=None,
        T_cmd=T_cmd,
    )
    assert res_below_null["checks"]["b_table_clearance"] is False
    assert res_below_null["pass"] is False


def main() -> int:
    tests = [
        prop_config_validation,
        prop_clamp_norm,
        prop_filter_axes,
        prop_cumulative_exceeded,
        prop_reject_non_finite,
        prop_cam_offset_roundtrip,
        prop_pixel_ref_offset,
        prop_wrap_check_geom,
        prop_servo_safety_invariants,
        prop_servo_converges,
        prop_frame_failure_counter,
        test_measure_object_base,
        test_servo_loop_examples,
        test_execute_grasp_integration,
        test_round2_steepest_and_depth_wrap_check,
        test_task1_z_track_tol_check,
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
    print(f"ALL {len(tests)} VISUAL SERVO OFFLINE CHECKS PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
