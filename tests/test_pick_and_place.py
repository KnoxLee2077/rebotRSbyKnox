"""Offline regression tests for Pick-and-Place (Task book 20261127-05 T1-T5).

Covers all 6 offline gates without CAN / motors / cameras:
1. TestPlaceConfigAndZones: YAML defaults (enabled=false), schema guards, P-key JSON round-trip
2. TestPlaceGeometryAndGuards: keyword routing, 2x2 slot spiral, floor & tray-wall clearance + RS IK
3. TestDropZoneExclusion: wrist/global exclude_zones & tray class filtering, overlay drawing
4. TestTier1PlaceFlow: direct blended carry, fallback carry, zero gripper release on failures, startup gates
5. TestTier2DynamicTray: global/wrist tray detection, >60mm drift slot reset, static fallback & YOLO vocab isolation
6. TestTier3AutoClearLoop: multi-item auto-clear, desk-empty exit, consecutive failures, Esc cancel, place abort
"""

from __future__ import annotations

import copy
import importlib.util
import io
import json
import math
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
GRASP_ROOT = REPO_ROOT / "reference" / "reBot-DevArm-Grasp"
SDK_ROOT = REPO_ROOT / "reference" / "reBotArm_control_py"
sys.path.insert(0, str(GRASP_ROOT))
sys.path.insert(0, str(SDK_ROOT))

from reBotArm_control_py.kinematics import (  # noqa: E402
    get_end_effector_frame_id,
    load_robot_model,
    pad_q_for_model,
    pos_rot_to_se3,
)
from reBotArm_control_py.kinematics.inverse_kinematics import (  # noqa: E402
    IKParams as TrajIKParams,
    solve_ik,
)
from utils import base_frame_grasp as bfg  # noqa: E402
from utils import cpp_backend as cppb  # noqa: E402
from utils import global_cam_bridge as gcb  # noqa: E402
from utils import live_ui  # noqa: E402
from utils import yolo_utils  # noqa: E402
from utils.estop import EStopAbort  # noqa: E402
from utils.ordinary_grasp import GraspPose  # noqa: E402
from utils.place_flow import (  # noqa: E402
    PlaceSessionState,
    execute_place_sequence,
    refresh_dynamic_drop_zones,
    run_auto_clear_loop,
    teach_drop_zone_key_p,
)
from utils import grasp_flow as gflow  # noqa: E402
from utils.place_plan import (  # noqa: E402
    DEFAULT_TRAY_CLASSES,
    DropZone,
    PlaceGraspContext,
    PlaceSurfaceCandidate,
    PlaceSurfaceDecision,
    analyze_place_depth,
    analyze_place_depth_multi_yaw,
    build_place_poses,
    compute_slot_xy,
    detect_dynamic_trays_from_global,
    detect_dynamic_trays_from_wrist,
    extract_object_in_tcp_rotation,
    grasp_tilt_from_pose6d,
    is_excluded_class,
    load_taught_zones,
    parse_place_config,
    point_in_exclude_zones,
    route_drop_zone,
    save_taught_zone,
    retargeted_open_xy_from_pose6d,
    select_best_place_plan,
    solve_place_observe_candidates,
)
from utils.transforms import mat4_to_pose6d, pose6d_to_mat4  # noqa: E402


def _load_main_mod():
    import scripts.main as main_mod
    return main_mod


def _load_default_cfg() -> dict:
    with (GRASP_ROOT / "config" / "default.yaml").open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _grasp_pose(
    class_name: str,
    pos_cam: tuple[float, float, float],
    conf: float = 0.90,
    bbox: tuple[int, int, int, int] = (100, 100, 200, 200),
) -> GraspPose:
    cx = int(round(0.5 * (bbox[0] + bbox[2])))
    cy = int(round(0.5 * (bbox[1] + bbox[3])))
    return GraspPose(
        class_name=class_name,
        conf=conf,
        bbox_xyxy=bbox,
        center_px=(cx, cy),
        position=np.asarray(pos_cam, dtype=np.float64),
        rotation=np.eye(3, dtype=np.float64),
        tcp_rotation=None,
        jaw_width_m=0.03,
        object_length_m=0.06,
        angle_deg=0.0,
        rect_points=np.zeros((4, 2), dtype=np.float32),
        short_edge_points=np.zeros((2, 2), dtype=np.float32),
        valid_depth_pixels=100,
    )


class _TensorWrap:
    def __init__(self, arr) -> None:
        self._a = np.asarray(arr, dtype=np.float32)

    def cpu(self):
        return self

    def numpy(self):
        return self._a


class _FakeBox:
    def __init__(self, xyxy: tuple[int, int, int, int], cls_id: int, conf: float) -> None:
        self.xyxy = [_TensorWrap(xyxy)]
        self.cls = [cls_id]
        self.conf = [conf]


class _FakeBoxes(list):
    pass


def _make_global_yolo_result(
    dets: list[tuple[tuple[int, int, int, int], int, float]],
    names: dict[int, str],
    shape: tuple[int, int] = (1080, 1920),
) -> SimpleNamespace:
    rows = [_FakeBox(xyxy, cid, conf) for xyxy, cid, conf in dets]
    return SimpleNamespace(
        masks=None,
        boxes=_FakeBoxes(rows),
        obb=None,
        names=names,
        orig_shape=(shape[0], shape[1], 3),
    )


def _k_hfov(w: int, h: int, hfov_deg: float) -> np.ndarray:
    fx = (w / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    return np.array([[fx, 0.0, w / 2.0], [0.0, fx, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _look_at(cam_pos: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
    z = np.asarray(target, dtype=np.float64) - np.asarray(cam_pos, dtype=np.float64)
    z /= np.linalg.norm(z)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.column_stack([x, y, z])
    T[:3, 3] = cam_pos
    return T


def _project_pinhole(T_g2b: np.ndarray, K: np.ndarray, xyz: tuple[float, float, float]) -> tuple[float, float]:
    T_inv = np.linalg.inv(T_g2b)
    pc = T_inv[:3, :3] @ np.asarray(xyz, dtype=np.float64) + T_inv[:3, 3]
    pts = cv2.projectPoints(pc.reshape(1, 3), np.zeros(3), np.zeros(3), K, np.zeros(5))[0].reshape(-1, 2)
    return float(pts[0, 0]), float(pts[0, 1])


class _FakeArmController:
    """Minimal RS URDF controller double for offline geometry & place-flow tests."""

    def __init__(self, *, running: bool = True, init_q: Sequence[float] = (0.0, -0.3, 0.5, 0.0, 0.8, 0.0)) -> None:
        self._model = load_robot_model()
        self._data = self._model.createData()
        self._end_frame_id = get_end_effector_frame_id(self._model)
        self._n = 6
        self._ik_solver_params = TrajIKParams(max_iter=200, tolerance=1e-4, step_size=0.5, damping=1e-6)
        self._running = running
        self._q_target = np.asarray(init_q, dtype=np.float64).copy()
        self._q_full = pad_q_for_model(self._model, self._q_target, self._n)
        self.move_calls: list[tuple] = []
        self.move_traj_ok: bool = True

    def move_to_traj(self, x, y, z, roll=0.0, pitch=0.0, yaw=0.0, duration=2.0) -> bool:
        self.move_calls.append((float(x), float(y), float(z), float(roll), float(pitch), float(yaw), float(duration)))
        if not self.move_traj_ok:
            return False
        q_start = pad_q_for_model(self._model, self._q_full, self._n)
        T_goal = pos_rot_to_se3(np.array([x, y, z]), roll=roll, pitch=pitch, yaw=yaw)
        ik = solve_ik(
            self._model, self._data, self._end_frame_id, T_goal, q_start,
            self._ik_solver_params, controlled_joints=self._n,
        )
        if ik.success:
            self._q_target = np.asarray(ik.q[:self._n], dtype=np.float64).copy()
            self._q_full[:self._n] = self._q_target
        return True


class _FakeDriver:
    def __init__(self) -> None:
        self.events: list[tuple] = []
        self.open_count: int = 0
        self.tcp_pose = pose6d_to_mat4(0.28, -0.18, 0.04, 0.0, 1.2, -0.5)
        self._teach_lock = None
        self._arm_group = None

    def open_gripper(self) -> None:
        self.open_count += 1
        self.events.append(("open_gripper",))

    def get_tcp_pose(self) -> np.ndarray:
        return self.tcp_pose.copy()


def _orthographic_wrist_cam_pose(center_xy: tuple[float, float], surface_z: float, cam_h: float = 0.42) -> np.ndarray:
    """Synthetic camera directly above the mat, looking straight down."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.array([
        [1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, -1.0],
    ])
    T[:3, 3] = [float(center_xy[0]), float(center_xy[1]), float(surface_z + cam_h)]
    return T


def _scaled_gemini_K(scale: float = 0.5) -> np.ndarray:
    K = np.array([
        [691.65454102, 0.0, 639.18127441],
        [0.0, 691.59686279, 359.49066162],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    K[:2, :] *= float(scale)
    return K


def _render_depth_scene(
    T_cam2base: np.ndarray,
    K: np.ndarray,
    shape: tuple[int, int],
    center_xy: tuple[float, float],
    surface_z: float,
    *,
    roi_radius: float = 0.11,
    obstacles: tuple[tuple[float, float, float, float], ...] = (),
    self_occlusion_patch: bool = False,
) -> np.ndarray:
    """Z-buffer a synthetic flat mat plus rectangular obstacle tops.

    obstacles are ``(x, y, half_xy, z_top)`` in base coordinates.  The dense
    point sampling intentionally includes small pinholes so the production
    height-map hole-fill logic is exercised without hiding large dropouts.
    """
    h, w = int(shape[0]), int(shape[1])
    buf = np.full((h, w), np.inf, dtype=np.float64)

    def _emit_rect(cx: float, cy: float, half_xy: float, z_top: float, step: float = 0.0008) -> None:
        xs = np.arange(cx - half_xy, cx + half_xy + 1e-9, step)
        ys = np.arange(cy - half_xy, cy + half_xy + 1e-9, step)
        X, Y = np.meshgrid(xs, ys)
        P = np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, float(z_top))])
        pc = (P - T_cam2base[:3, 3]) @ T_cam2base[:3, :3]
        zc = pc[:, 2]
        valid = zc > 1e-6
        u = K[0, 0] * pc[:, 0] / zc + K[0, 2]
        v = K[1, 1] * pc[:, 1] / zc + K[1, 2]
        keep = valid & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        if not np.any(keep):
            return
        ii = v[keep].astype(int) * w + u[keep].astype(int)
        np.minimum.at(buf.reshape(-1), ii, zc[keep] * 1000.0)

    _emit_rect(float(center_xy[0]), float(center_xy[1]), float(roi_radius), float(surface_z))
    for ox, oy, oh, oz in obstacles:
        _emit_rect(float(ox), float(oy), float(oh), float(oz), step=0.0005)

    depth = np.where(np.isfinite(buf), buf, 0.0).astype(np.uint16)
    if self_occlusion_patch:
        sx = float(w) / 1280.0
        sy = float(h) / 720.0
        cu = int(round(687.0 * sx))
        cv = int(round(532.0 * sy))
        hu = int(round(105.0 * sx))
        hv = int(round(80.0 * sy))
        depth[max(0, cv - hv):min(h, cv + hv + 1), max(0, cu - hu):min(w, cu + hu + 1)] = 150
        # A 280-mm inner lobe exercises the fixed held-object mask itself;
        # the 150-mm outer lobe exercises the hard near-depth rejection.
        hu2 = int(round(65.0 * sx))
        hv2 = int(round(45.0 * sy))
        depth[max(0, cv - hv2):min(h, cv + hv2 + 1), max(0, cu - hu2):min(w, cu + hu2 + 1)] = 280
    return depth


def _wallfree_cfg_state(center_xy: tuple[float, float] = (0.43, 0.0)):
    cfg = _load_default_cfg()
    # Synthetic projection is exact; do not apply the real hand-eye residual
    # compensation as an artificial vertical bias in these geometry tests.
    cfg["calibration"]["hand_eye_compensation_m"] = {"x": 0.0, "y": 0.0, "z": 0.0}
    cfg["pick_and_place"]["enabled"] = True
    cfg["pick_and_place"]["zones"] = {
        "mouse_mat": {
            "xy_base_m": [float(center_xy[0]), float(center_xy[1])],
            "tray_wall_m": 0.0,
            "tray_bottom_m": 0.0,
            "exclude_radius_m": 0.11,
            "grid_shape": [2, 2],
            "slot_spacing_m": 0.055,
            "yaw_rad": 0.0,
            "match_keywords": [],
        }
    }
    cfg["pick_and_place"]["default_zone"] = "mouse_mat"
    pcfg = parse_place_config(cfg)
    return cfg, copy.deepcopy(cfg["robot"]["ready_pose"]), PlaceSessionState(pcfg)


class TestPlaceConfigAndZones(unittest.TestCase):
    def test_default_yaml_disabled_and_valid(self) -> None:
        cfg = _load_default_cfg()
        with tempfile.TemporaryDirectory() as tmp:
            pcfg = parse_place_config(cfg, project_root=Path(tmp))
        self.assertFalse(pcfg.enabled)
        self.assertEqual(pcfg.mode, "static")
        self.assertEqual(pcfg.default_zone, "right_tray")
        self.assertIn("left_tray", pcfg.zones)
        self.assertIn("right_tray", pcfg.zones)
        self.assertEqual(pcfg.zones["left_tray"].grid_shape, (2, 2))
        self.assertEqual(pcfg.auto_clear.max_cycles, 12)
        self.assertTrue(pcfg.closed_loop.enabled)
        self.assertAlmostEqual(pcfg.closed_loop.descend_max_line_dev_m, 0.012, places=6)
        self.assertAlmostEqual(pcfg.closed_loop.cartesian_min_lin_vel_m_s, 0.10, places=6)
        self.assertAlmostEqual(pcfg.closed_loop.transfer_min_duration_s, 0.50, places=6)
        self.assertAlmostEqual(pcfg.closed_loop.surface_hint_max_dev_m, 0.025, places=6)
        self.assertAlmostEqual(pcfg.closed_loop.place_tilt_backtrack_deg, 10.0, places=6)

    def test_empty_cfg_falls_back_cleanly_and_invalid_values_raise(self) -> None:
        pcfg = parse_place_config({})
        self.assertFalse(pcfg.enabled)
        self.assertIn("left_tray", pcfg.zones)

        with self.assertRaises(ValueError):
            parse_place_config({"pick_and_place": {"mode": "invalid_mode"}})
        with self.assertRaises(ValueError):
            parse_place_config({"pick_and_place": {"slot_overflow_policy": "explode"}})
        with self.assertRaises(ValueError):
            parse_place_config({"pick_and_place": {"zones": {"t1": {"xy_base_m": [0.3, 0.1], "grid_shape": [0, 2]}}}})
        with self.assertRaises(ValueError):
            parse_place_config({"pick_and_place": {"dynamic_vision": {"min_reach_m": 0.5, "max_reach_m": 0.4}}})
        with self.assertRaises(ValueError):
            parse_place_config({"pick_and_place": {"closed_loop": {"descend_max_line_dev_m": 0.004}}})
        with self.assertRaises(ValueError):
            parse_place_config({"pick_and_place": {"closed_loop": {"descend_max_line_dev_m": 0.013}}})
        with self.assertRaises(ValueError):
            parse_place_config({"pick_and_place": {"closed_loop": {"cartesian_min_lin_vel_m_s": 0.06}}})
        with self.assertRaises(ValueError):
            parse_place_config({"pick_and_place": {"closed_loop": {"observe_backoff_range_m": [0.18, 0.14]}}})

    def test_taught_zones_json_roundtrip_and_priority_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = _load_default_cfg()
            taught_file = tmp_path / "config" / "place_zones.json"
            dz = DropZone(
                name="left_tray",
                xy_base_m=(0.34, 0.25),
                tray_wall_m=0.04,
                tray_bottom_m=0.008,
                exclude_radius_m=0.14,
                grid_shape=(2, 2),
                slot_spacing_m=0.055,
                yaw_rad=0.1,
                match_keywords=(),
                source="taught",
                surface_z_m=0.018,
            )
            save_taught_zone(taught_file, dz)
            loaded = load_taught_zones(taught_file)
            self.assertIn("left_tray", loaded)
            self.assertEqual(loaded["left_tray"].xy_base_m, (0.34, 0.25))
            self.assertAlmostEqual(loaded["left_tray"].surface_z_m, 0.018, places=6)

            pcfg = parse_place_config(cfg, project_root=tmp_path)
            self.assertEqual(pcfg.zones["left_tray"].xy_base_m, (0.34, 0.25))
            self.assertAlmostEqual(pcfg.zones["left_tray"].surface_z_m, 0.018, places=6)
            self.assertEqual(pcfg.zones["left_tray"].source, "taught")
            self.assertEqual(pcfg.zones["left_tray"].match_keywords, ("red", "orange"))


class TestPlaceGeometryAndGuards(unittest.TestCase):
    def test_routing_and_2x2_slot_layout(self) -> None:
        pcfg = parse_place_config({})
        self.assertEqual(route_drop_zone("red block", pcfg.zones, pcfg.default_zone).name, "left_tray")
        self.assertEqual(route_drop_zone("green block", pcfg.zones, pcfg.default_zone).name, "right_tray")
        self.assertEqual(
            route_drop_zone("red block", pcfg.zones, pcfg.default_zone, forced_zone="right_tray").name,
            "right_tray",
        )

        z = DropZone(name="test", xy_base_m=(0.30, -0.20), grid_shape=(2, 2), slot_spacing_m=0.06, yaw_rad=0.0)
        pts = [compute_slot_xy(z, idx) for idx in range(4)]
        self.assertEqual(len({(round(x, 4), round(y, 4)) for x, y in pts}), 4)
        self.assertEqual(compute_slot_xy(z, 4), pts[0])
        self.assertAlmostEqual(sum(x for x, _ in pts) / 4.0, 0.30, places=6)
        self.assertAlmostEqual(sum(y for _, y in pts) / 4.0, -0.20, places=6)

        z_rot = DropZone(name="rot", xy_base_m=(0.30, 0.20), grid_shape=(2, 2), slot_spacing_m=0.06, yaw_rad=math.pi / 2.0)
        p0_rot = compute_slot_xy(z_rot, 0)
        self.assertAlmostEqual(math.hypot(p0_rot[0] - 0.30, p0_rot[1] - 0.20), math.hypot(0.03, 0.03), places=6)

    def test_grasp_open_axis_retargets_by_pure_base_z_rotation(self) -> None:
        open0 = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        R = bfg._tilted_rotation(open0, math.radians(65.0), 0.0)
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = R
        T[:3, 3] = [0.30, 0.0, 0.04]
        pose6d = mat4_to_pose6d(T)
        out = retargeted_open_xy_from_pose6d(pose6d, (0.0, 0.30))
        self.assertIsNotNone(out)
        self.assertAlmostEqual(float(out[0]), -1.0, places=5)
        self.assertAlmostEqual(float(out[1]), 0.0, places=5)

    def test_build_place_poses_clearance_and_real_urdf_ik(self) -> None:
        cfg = _load_default_cfg()
        grasp_cfg = cfg["grasp_pipeline"]["grasp"]
        pcfg = parse_place_config(cfg)
        table_z = 0.02
        ctrl = _FakeArmController()
        ik_chk = bfg.make_controller_ik_check(ctrl)

        for zname in ("left_tray", "right_tray"):
            zone = pcfg.zones[zname]
            for slot_idx in range(4):
                plan = build_place_poses(
                    zone, slot_idx, table_z_m=table_z,
                    place_cfg=pcfg, grasp_cfg=grasp_cfg, ik_check=ik_chk,
                )
                self.assertTrue(plan.ok, f"{zname}#{slot_idx} failed: {plan.reason}")
                self.assertIsNotNone(plan.q_pre_seed)
                self.assertIsNotNone(plan.q_place)
                self.assertIsNotNone(plan.q_exit)
                self.assertGreaterEqual(
                    float(plan.T_place[2, 3]),
                    table_z + zone.tray_bottom_m + pcfg.release_height_m - 1e-6,
                )
                self.assertGreaterEqual(
                    float(plan.T_place[2, 3]),
                    plan.z_floor_guard_m - 1e-6,
                )
                self.assertGreaterEqual(
                    float(plan.T_pre_place[2, 3]),
                    table_z + zone.tray_wall_m + pcfg.object_height_m + pcfg.pre_clear_m - 1e-6,
                )
                self.assertGreaterEqual(
                    float(plan.T_exit[2, 3]),
                    table_z + zone.tray_wall_m + pcfg.exit_clear_m - 1e-6,
                )

        far_zone = DropZone(name="far", xy_base_m=(1.50, 0.0))
        bad_plan = build_place_poses(
            far_zone, 0, table_z_m=table_z,
            place_cfg=pcfg, grasp_cfg=grasp_cfg, ik_check=ik_chk,
        )
        self.assertFalse(bad_plan.ok)
        self.assertIn("ik_unreachable", bad_plan.reason)


class TestDropZoneExclusion(unittest.TestCase):
    def test_wrist_selection_excludes_tray_zone_and_tray_class(self) -> None:
        left_tray = DropZone(name="left_tray", xy_base_m=(0.30, 0.22), exclude_radius_m=0.13)
        self.assertIsNotNone(point_in_exclude_zones((0.32, 0.20), [left_tray]))
        self.assertIsNone(point_in_exclude_zones((0.32, -0.05), [left_tray]))
        self.assertTrue(is_excluded_class("blue tray", DEFAULT_TRAY_CLASSES))
        self.assertFalse(is_excluded_class("green block", DEFAULT_TRAY_CLASSES))

        T_c2b = np.eye(4, dtype=np.float64)
        g_in_zone = _grasp_pose("red block", (0.31, 0.21, 0.02), conf=0.95)
        g_tray = _grasp_pose("tray", (0.35, 0.0, 0.02), conf=0.98)
        g_table = _grasp_pose("green block", (0.35, -0.02, 0.02), conf=0.82)

        best, reach, dropped = bfg.select_grasp_within_reach(
            [g_in_zone, g_tray, g_table], T_c2b, max_reach_m=0.65,
            j1_limits=(-2.8, 2.8), j1_margin_rad=0.14,
            exclude_zones=[left_tray], exclude_classes=("tray",),
        )
        self.assertIsNotNone(best)
        self.assertEqual(best.class_name, "green block")
        self.assertEqual(dropped, 2)
        self.assertAlmostEqual(reach, math.hypot(0.35, -0.02), places=5)

    def test_global_eval_exclusion_and_overlay_render(self) -> None:
        w, h = 1920, 1080
        K = _k_hfov(w, h, 86.0)
        intr = gcb.GlobalIntrinsics(K=K, D=np.zeros((1, 5)), model="pinhole", width=w, height=h, source="test")
        T_g2b = _look_at((0.05, -0.55, 0.70), (0.32, 0.0, 0.0))
        z_plane = 0.02
        p_in_tray = _project_pinhole(T_g2b, K, (0.30, 0.22, z_plane))
        p_tray_cls = _project_pinhole(T_g2b, K, (0.30, -0.22, z_plane))
        p_table = _project_pinhole(T_g2b, K, (0.36, -0.04, z_plane))

        dets = [
            ((int(p_in_tray[0] - 25), int(p_in_tray[1] - 25), int(p_in_tray[0] + 25), int(p_in_tray[1] + 25)), 0, 0.96),
            ((int(p_tray_cls[0] - 80), int(p_tray_cls[1] - 60), int(p_tray_cls[0] + 80), int(p_tray_cls[1] + 60)), 1, 0.94),
            ((int(p_table[0] - 25), int(p_table[1] - 25), int(p_table[0] + 25), int(p_table[1] + 25)), 2, 0.85),
        ]
        res = _make_global_yolo_result(dets, {0: "red block", 1: "gray tray", 2: "blue block"}, (h, w))
        zones = [
            DropZone(name="left_tray", xy_base_m=(0.30, 0.22), exclude_radius_m=0.13),
            DropZone(name="right_tray", xy_base_m=(0.30, -0.22), exclude_radius_m=0.13),
        ]

        tgt, stats, evals = gcb.evaluate_global_detections(
            [res], intr, T_g2b, z_plane_m=z_plane, max_reach_m=0.65,
            j1_limits=(-2.8, 2.8), j1_margin_rad=0.14,
            exclude_zones=zones, exclude_classes=("gray tray",),
        )
        self.assertIsNotNone(tgt)
        self.assertEqual(tgt.class_name, "blue block")
        self.assertEqual(stats["dropped_zone"], 1)
        self.assertEqual(stats["dropped_tray"], 1)
        self.assertEqual([e.status for e in evals], ["drop_zone", "tray", "ok"])

        bridge = gcb.BridgeExtrinsics(
            T_global2base=T_g2b, marker_z_base_m=0.0,
            n_samples=1, spread_m=0.001,
        )
        canvas = np.zeros((h, w, 3), dtype=np.uint8)
        rendered = gcb.render_global_overlay(
            canvas, intr, bridge, evals, z_plane_m=z_plane, max_reach_m=0.65,
            drop_zones=zones, zone_counts={"left_tray": 1, "right_tray": 2},
        )
        self.assertEqual(rendered.shape, canvas.shape)
        self.assertGreater(int(rendered.sum()), 0)


class TestWristClosedLoopPlacement(unittest.TestCase):
    def _vision_case(self, *, surface_z: float = 0.018, obstacles=(), self_patch: bool = False):
        cfg, _ready_cfg, state = _wallfree_cfg_state()
        zone = state.place_cfg.zones["mouse_mat"]
        shape = (360, 640)
        K = _scaled_gemini_K(0.5)
        T_cam = _orthographic_wrist_cam_pose(zone.xy_base_m, surface_z)
        depth = _render_depth_scene(
            T_cam, K, shape, zone.xy_base_m, surface_z,
            roi_radius=zone.exclude_radius_m, obstacles=tuple(obstacles),
            self_occlusion_patch=self_patch,
        )
        return cfg, state, zone, K, T_cam, depth

    def test_self_occlusion_removed_and_raised_surface_measured(self) -> None:
        _cfg, state, zone, K, T_cam, depth = self._vision_case(self_patch=True)
        pref = compute_slot_xy(zone, 0)
        dec = analyze_place_depth(
            depth, K, T_cam, zone, place_cfg=state.place_cfg,
            preferred_xy_m=pref, surface_hint_z_m=None, grasp_tilt_deg=65.0,
            jaw_width_m=0.03, object_length_m=0.04,
        )
        self.assertTrue(dec.ok, dec.reason)
        self.assertAlmostEqual(dec.z_surface_m, 0.018, delta=0.0025)
        self.assertLess(dec.occupied_frac, 0.03)
        self.assertGreater(len(dec.candidates), 0)

    def test_surface_height_extracted_without_dead_table_zero(self) -> None:
        _cfg, state, zone, K, T_cam, depth = self._vision_case(surface_z=0.024)
        dec = analyze_place_depth(
            depth, K, T_cam, zone, place_cfg=state.place_cfg,
            preferred_xy_m=compute_slot_xy(zone, 0), surface_hint_z_m=0.0,
            grasp_tilt_deg=65.0,
        )
        self.assertTrue(dec.ok, dec.reason)
        self.assertAlmostEqual(dec.z_surface_m, 0.024, delta=0.0025)

    def test_occupied_default_slot_moves_to_real_empty_space(self) -> None:
        _cfg, state, zone, K, T_cam, _ = self._vision_case()
        pref = np.asarray(compute_slot_xy(zone, 0), dtype=np.float64)
        obstacle = (float(pref[0]), float(pref[1]), 0.018, 0.048)
        depth = _render_depth_scene(
            T_cam, K, (360, 640), zone.xy_base_m, 0.018,
            roi_radius=zone.exclude_radius_m, obstacles=(obstacle,),
        )
        dec = analyze_place_depth(
            depth, K, T_cam, zone, place_cfg=state.place_cfg,
            preferred_xy_m=tuple(pref), surface_hint_z_m=0.018,
            grasp_tilt_deg=65.0, jaw_width_m=0.03, object_length_m=0.04,
        )
        self.assertTrue(dec.ok, dec.reason)
        best = np.asarray(dec.candidates[0].xy_m, dtype=np.float64)
        self.assertGreater(float(np.linalg.norm(best - pref)), 0.035)

    def test_open_side_clearance_changes_candidate(self) -> None:
        _cfg, state, zone, K, T_cam, _ = self._vision_case()
        # Rectangular mouse-pad semantics avoid circular-boundary erosion; the
        # x-axis centre keeps the pad axes aligned with the gripper/open axes.
        zone.exclude_half_xy_m = (0.11, 0.11)
        pref = np.asarray(compute_slot_xy(zone, 0), dtype=np.float64)
        depth0 = _render_depth_scene(
            T_cam, K, (360, 640), zone.xy_base_m, 0.018,
            roi_radius=0.11,
        )
        base = analyze_place_depth(
            depth0, K, T_cam, zone, place_cfg=state.place_cfg,
            preferred_xy_m=tuple(pref), surface_hint_z_m=0.018,
            grasp_tilt_deg=65.0, jaw_width_m=0.03, object_length_m=0.04,
        )
        self.assertTrue(base.ok, base.reason)
        base_xy = np.asarray(base.candidates[0].xy_m, dtype=np.float64)
        self.assertLess(float(np.linalg.norm(base_xy - pref)), 0.006)

        az = math.atan2(zone.xy_base_m[1], zone.xy_base_m[0])
        open_xy = np.array([math.cos(az + math.pi / 2.0), math.sin(az + math.pi / 2.0)])
        side_pos = pref + open_xy * 0.048
        # Obstacle nearest edge is 36 mm from the centre: clear of the basic
        # 31 mm jaw+finger+margin half-width, but inside the additional 12 mm
        # opening-side safety envelope (43 mm total).
        self.assertGreater(0.048 - 0.012, 0.031)
        self.assertLess(0.048 - 0.012, 0.031 + state.place_cfg.closed_loop.open_side_clearance_m)
        depth1 = _render_depth_scene(
            T_cam, K, (360, 640), zone.xy_base_m, 0.018,
            roi_radius=0.11,
            obstacles=((float(side_pos[0]), float(side_pos[1]), 0.012, 0.048),),
        )
        dec = analyze_place_depth(
            depth1, K, T_cam, zone, place_cfg=state.place_cfg,
            preferred_xy_m=tuple(pref), surface_hint_z_m=0.018,
            grasp_tilt_deg=65.0, jaw_width_m=0.03, object_length_m=0.04,
        )
        self.assertTrue(dec.ok, dec.reason)
        best = np.asarray(dec.candidates[0].xy_m, dtype=np.float64)
        self.assertGreater(float(np.linalg.norm(best - pref)), 0.008)
        open_sep = abs(float((best - side_pos) @ open_xy))
        required = 0.031 + state.place_cfg.closed_loop.open_side_clearance_m + 0.012
        self.assertGreaterEqual(open_sep, required - 0.006)

    def test_retract_corridor_is_directional_not_symmetric_overblock(self) -> None:
        _cfg, state, zone, K, T_cam, _ = self._vision_case()
        zone.exclude_half_xy_m = (0.11, 0.11)
        pref = np.asarray(compute_slot_xy(zone, 0), dtype=np.float64)

        def _decision(offset_xy: np.ndarray):
            pos = pref + offset_xy
            obstacles = tuple(
                (float(pos[0]), float(pos[1] + dy), 0.018, 0.048)
                for dy in (-0.045, 0.0, 0.045)
            )
            depth = _render_depth_scene(
                T_cam, K, (360, 640), zone.xy_base_m, 0.018,
                roi_radius=0.11,
                obstacles=obstacles,
            )
            return analyze_place_depth(
                depth, K, T_cam, zone, place_cfg=state.place_cfg,
                preferred_xy_m=tuple(pref), surface_hint_z_m=0.018,
                grasp_tilt_deg=65.0, jaw_width_m=0.03, object_length_m=0.04,
            )

        inward = _decision(np.array([-0.045, 0.0]))
        self.assertTrue(inward.ok, inward.reason)
        inward_xy = np.asarray(inward.candidates[0].xy_m, dtype=np.float64)
        self.assertGreater(float((inward_xy - pref)[0]), 0.025)

        outward = _decision(np.array([0.045, 0.0]))
        self.assertTrue(outward.ok, outward.reason)
        outward_xy = np.asarray(outward.candidates[0].xy_m, dtype=np.float64)
        self.assertLess(float(np.linalg.norm(outward_xy - pref)), 0.006)

    def test_palm_housing_retract_volume_blocks_rear_obstacle(self) -> None:
        _cfg, state, zone, K, T_cam, _ = self._vision_case()
        zone.exclude_half_xy_m = (0.11, 0.11)
        pref = np.asarray(zone.xy_base_m, dtype=np.float64)

        def _decision(offset_xy: np.ndarray):
            pos = pref + offset_xy
            depth = _render_depth_scene(
                T_cam, K, (360, 640), zone.xy_base_m, 0.018,
                roi_radius=0.11,
                obstacles=((float(pos[0]), float(pos[1]), 0.010, 0.048),),
            )
            return analyze_place_depth(
                depth, K, T_cam, zone, place_cfg=state.place_cfg,
                preferred_xy_m=tuple(pref), surface_hint_z_m=0.018,
                grasp_tilt_deg=65.0, jaw_width_m=0.03, object_length_m=0.04,
            )

        rear = _decision(np.array([-0.090, 0.0]))
        self.assertTrue(rear.ok, rear.reason)
        rear_xy = np.asarray(rear.candidates[0].xy_m, dtype=np.float64)
        self.assertGreater(float(np.linalg.norm(rear_xy - pref)), 0.020)

        lateral = _decision(np.array([-0.090, 0.040]))
        self.assertTrue(lateral.ok, lateral.reason)
        lateral_xy = np.asarray(lateral.candidates[0].xy_m, dtype=np.float64)
        self.assertLess(float(np.linalg.norm(lateral_xy - pref)), 0.006)

    def test_invalid_depth_refuses_and_never_opens_gripper(self) -> None:
        cfg, ready_cfg, state = _wallfree_cfg_state()
        grasp_cfg = cfg["grasp_pipeline"]["grasp"]
        ctrl = _FakeArmController(running=True)
        drv = _FakeDriver()
        calls: list[tuple] = []

        def _blended(_c, d, T_goal, **kw):
            calls.append(("blended", kw.get("trace_tag")))
            d.tcp_pose = np.asarray(T_goal, dtype=np.float64).copy()
            return 0.08

        def _ptp(_c, d, T_goal, **kw):
            calls.append(("ptp", kw.get("label")))
            d.tcp_pose = np.asarray(T_goal, dtype=np.float64).copy()
            return True

        ops = SimpleNamespace(
            estop_ctx=lambda _s: None,
            blended_lift_to_pose=_blended,
            pregrasp_ptp=_ptp,
            move_ready_g=lambda *_a, **_k: calls.append(("move_ready_g",)) or True,
            rotate_j1_to_rad=lambda *_a, **_k: True,
            wait_motion=lambda *_a, **_k: None,
            wait_settle=lambda *_a, **_k: None,
            wait_arm_still=lambda *_a, **_k: None,
            read_arm_joint_positions=lambda _c: np.zeros(6, dtype=np.float64),
            ik_check=lambda _T, _s: np.zeros(6, dtype=np.float64),
            lift_ik_check=lambda _c: None,
        )
        cam = SimpleNamespace(get_latest_frame=lambda: (np.zeros((360, 640, 3), dtype=np.uint8), np.zeros((360, 640), dtype=np.uint16)))
        T_he = np.load(GRASP_ROOT / "config" / "calibration" / "orbbec_gemini2" / "hand_eye.npz")["T_result"].astype(np.float64)
        K = _scaled_gemini_K(0.5)
        ctx = PlaceGraspContext(
            grasp_tilt_deg=65.0, grasp_z_m=0.031, live_table_z_m=0.0,
            jaw_width_m=0.03, object_length_m=0.04,
        )
        res = execute_place_sequence(
            ctrl, drv, ready_cfg, cfg, grasp_cfg, state, "green block",
            holding_at_grasp=True, table_z_m=0.0, ops=ops,
            wrist_cam=cam, K=K, T_hand_eye=T_he, wrist_image_shape=(360, 640),
            grasp_context=ctx, log=lambda _s: None,
        )
        self.assertFalse(res["ok"])
        self.assertEqual(res["reason"], "observe_depth_invalid")
        self.assertTrue(res["returned_ready"])
        self.assertEqual(drv.open_count, 0)
        self.assertTrue(any(c[0] == "move_ready_g" for c in calls))
        self.assertFalse(any(c[:2] == ("blended", "place_abort_return_blended") for c in calls))

    def test_full_area_refuses_and_returns_holding_without_opening(self) -> None:
        cfg, ready_cfg, state = _wallfree_cfg_state()
        zone = state.place_cfg.zones["mouse_mat"]
        shape = (360, 640)
        K = _scaled_gemini_K(0.5)
        T_he = np.load(GRASP_ROOT / "config" / "calibration" / "orbbec_gemini2" / "hand_eye.npz")["T_result"].astype(np.float64)
        cx, cy = zone.xy_base_m
        obstacles = tuple(
            (cx + dx, cy + dy, 0.023, 0.055)
            for dx in (-0.075, -0.025, 0.025, 0.075)
            for dy in (-0.075, -0.025, 0.025, 0.075)
        )
        ctrl = _FakeArmController(running=True)
        drv = _FakeDriver()
        calls: list[tuple] = []

        class _FullCam:
            def get_latest_frame(self):
                T_cam = drv.get_tcp_pose() @ T_he
                return (
                    np.zeros((shape[0], shape[1], 3), dtype=np.uint8),
                    _render_depth_scene(
                        T_cam, K, shape, zone.xy_base_m, 0.018,
                        roi_radius=zone.exclude_radius_m, obstacles=obstacles,
                    ),
                )

        def _blended(_c, d, T_goal, **kw):
            calls.append(("blended", kw.get("trace_tag")))
            d.tcp_pose = np.asarray(T_goal, dtype=np.float64).copy()
            return 0.08

        def _ptp(_c, d, T_goal, **kw):
            calls.append(("ptp", kw.get("label")))
            d.tcp_pose = np.asarray(T_goal, dtype=np.float64).copy()
            return True

        ops = SimpleNamespace(
            estop_ctx=lambda _s: None,
            blended_lift_to_pose=_blended,
            pregrasp_ptp=_ptp,
            move_ready_g=lambda *_a, **_k: calls.append(("move_ready_g",)) or True,
            rotate_j1_to_rad=lambda *_a, **_k: True,
            wait_motion=lambda *_a, **_k: None,
            wait_settle=lambda *_a, **_k: None,
            wait_arm_still=lambda *_a, **_k: None,
            read_arm_joint_positions=lambda _c: np.zeros(6, dtype=np.float64),
            ik_check=lambda _T, _s: np.zeros(6, dtype=np.float64),
            lift_ik_check=lambda _c: None,
        )
        ctx = PlaceGraspContext(
            grasp_tilt_deg=65.0, grasp_z_m=0.031, live_table_z_m=0.0,
            jaw_width_m=0.03, object_length_m=0.04,
        )
        res = execute_place_sequence(
            ctrl, drv, ready_cfg, cfg, cfg["grasp_pipeline"]["grasp"], state, "green block",
            holding_at_grasp=True, table_z_m=0.0, ops=ops,
            wrist_cam=_FullCam(), K=K, T_hand_eye=T_he, wrist_image_shape=shape,
            grasp_context=ctx, log=lambda _s: None,
        )
        self.assertFalse(res["ok"])
        self.assertIn(res["reason"], {"observe_depth_invalid", "placement_area_full", "no_free_slot"})
        self.assertTrue(res["returned_ready"])
        self.assertEqual(drv.open_count, 0)
        self.assertFalse(any(c[0] == "ptp" and str(c[1]).startswith("place-transfer") for c in calls))
        self.assertTrue(any(c[0] == "move_ready_g" for c in calls))
        self.assertFalse(any(c[:2] == ("blended", "place_abort_return_blended") for c in calls))

    def test_tilt65_follows_grasp_and_compact_wallfree_heights(self) -> None:
        _cfg, _ready_cfg, state = _wallfree_cfg_state()
        zone = state.place_cfg.zones["mouse_mat"]
        plan = build_place_poses(
            zone, 0, table_z_m=0.0, place_cfg=state.place_cfg,
            grasp_cfg={"fingertip_beyond_tcp_m": 0.005, "fingertip_clearance_m": 0.005},
            ik_check=None, surface_z_m=0.018, grasp_tilt_deg=65.0,
            grasp_z_m=0.031, grasp_live_table_z_m=0.0,
        )
        self.assertTrue(plan.ok)
        self.assertAlmostEqual(plan.tilt_deg, 65.0, places=5)
        self.assertNotAlmostEqual(plan.tilt_deg, 15.0, places=3)
        self.assertIsNotNone(plan.T_retract)
        self.assertAlmostEqual(plan.z_rel_m, 0.031, places=5)
        self.assertAlmostEqual(plan.T_place[2, 3], 0.018 + 0.031 + 0.0035, places=5)
        self.assertAlmostEqual(plan.T_pre_place[2, 3] - plan.T_place[2, 3], 0.060, places=5)

    def test_tilt_backoff_is_bounded_and_never_legacy_upright(self) -> None:
        _cfg, _ready_cfg, state = _wallfree_cfg_state()
        zone = state.place_cfg.zones["mouse_mat"]

        def _tilt_of(T: np.ndarray) -> float:
            return math.degrees(math.acos(max(-1.0, min(1.0, -float(T[2, 0])))))

        def _ik_exact65_fails(T: np.ndarray, _seed: np.ndarray):
            tilt = _tilt_of(np.asarray(T, dtype=np.float64))
            return np.zeros(6, dtype=np.float64) if abs(tilt - 63.0) < 0.2 else None

        plan = build_place_poses(
            zone, 0, table_z_m=0.0, place_cfg=state.place_cfg,
            grasp_cfg={"fingertip_beyond_tcp_m": 0.005, "fingertip_clearance_m": 0.005},
            ik_check=_ik_exact65_fails, q_seed_base=np.zeros(6, dtype=np.float64),
            surface_z_m=0.018, grasp_tilt_deg=65.0,
            grasp_z_m=0.031, grasp_live_table_z_m=0.0,
        )
        self.assertTrue(plan.ok, plan.reason)
        self.assertAlmostEqual(plan.tilt_deg, 63.0, places=4)
        self.assertLessEqual(abs(plan.tilt_deg - 65.0), 8.0)
        self.assertNotAlmostEqual(plan.tilt_deg, 15.0, places=3)

        plan_none = build_place_poses(
            zone, 0, table_z_m=0.0, place_cfg=state.place_cfg,
            grasp_cfg={"fingertip_beyond_tcp_m": 0.005, "fingertip_clearance_m": 0.005},
            ik_check=lambda _T, _s: None, q_seed_base=np.zeros(6, dtype=np.float64),
            surface_z_m=0.018, grasp_tilt_deg=65.0,
            grasp_z_m=0.031, grasp_live_table_z_m=0.0,
        )
        self.assertFalse(plan_none.ok)
        self.assertNotEqual(plan_none.tilt_deg, 15.0)

    def test_observe_pose_geometry_and_closed_loop_motion_redlines(self) -> None:
        cfg, ready_cfg, state = _wallfree_cfg_state()
        zone = state.place_cfg.zones["mouse_mat"]
        T_he = np.load(GRASP_ROOT / "config" / "calibration" / "orbbec_gemini2" / "hand_eye.npz")["T_result"].astype(np.float64)
        shape = (360, 640)
        K = _scaled_gemini_K(0.5)
        obs = solve_place_observe_candidates(
            zone, surface_z_m=0.018, grasp_tilt_deg=65.0,
            T_hand_eye=T_he, K=K, image_shape=shape, place_cfg=state.place_cfg,
        )
        self.assertTrue(obs)
        self.assertEqual(obs[0].tilt_deg, 65.0)
        self.assertGreaterEqual(obs[0].center_px[1], 300.0 * shape[0] / 720.0)
        self.assertLessEqual(obs[0].center_px[1], 400.0 * shape[0] / 720.0)
        self.assertGreaterEqual(obs[0].center_distance_m, 0.38 * 0.82)
        self.assertLessEqual(obs[0].center_distance_m, 0.45 * 1.18)
        self.assertGreaterEqual(obs[0].roi_visible_frac, 0.80)

        grasp_cfg = cfg["grasp_pipeline"]["grasp"]
        ctrl = _FakeArmController(running=True)
        drv = _FakeDriver()
        calls: list[tuple] = []

        class _SynthCam:
            def get_latest_frame(self):
                T_cam = drv.get_tcp_pose() @ T_he
                return (
                    np.zeros((shape[0], shape[1], 3), dtype=np.uint8),
                    _render_depth_scene(
                        T_cam, K, shape, zone.xy_base_m, 0.018,
                        roi_radius=zone.exclude_radius_m,
                    ),
                )

        def _blended(_c, d, T_goal, **kw):
            calls.append(("blended", kw.get("trace_tag")))
            d.tcp_pose = np.asarray(T_goal, dtype=np.float64).copy()
            return 0.08

        def _ptp(_c, d, T_goal, **kw):
            label = str(kw.get("label", ""))
            calls.append(("ptp", label, kw.get("max_line_dev_m"), float(kw.get("nominal_s", 0.0))))
            if label.startswith("place-descend"):
                return False
            d.tcp_pose = np.asarray(T_goal, dtype=np.float64).copy()
            return True

        ops = SimpleNamespace(
            estop_ctx=lambda _s: None,
            blended_lift_to_pose=_blended,
            pregrasp_ptp=_ptp,
            move_ready_g=lambda *_a, **_k: True,
            rotate_j1_to_rad=lambda *_a, **_k: True,
            wait_motion=lambda *_a, **_k: None,
            wait_settle=lambda *_a, **_k: None,
            wait_arm_still=lambda *_a, **_k: None,
            read_arm_joint_positions=lambda _c: np.zeros(6, dtype=np.float64),
            ik_check=lambda _T, _s: np.zeros(6, dtype=np.float64),
            lift_ik_check=lambda _c: None,
        )
        ctx = PlaceGraspContext(
            grasp_tilt_deg=65.0, grasp_z_m=0.031, live_table_z_m=0.0,
            jaw_width_m=0.03, object_length_m=0.04,
        )
        res = execute_place_sequence(
            ctrl, drv, ready_cfg, cfg, grasp_cfg, state, "green block",
            holding_at_grasp=True, table_z_m=0.0, ops=ops,
            wrist_cam=_SynthCam(), K=K, T_hand_eye=T_he, wrist_image_shape=shape,
            grasp_context=ctx, log=lambda _s: None,
        )
        self.assertTrue(res["ok"], res)
        self.assertEqual(drv.open_count, 1)
        self.assertAlmostEqual(res["tilt_deg"], 65.0, places=4)
        self.assertAlmostEqual(res["z_surface_m"], 0.018, delta=0.0025)
        desc = [c for c in calls if c[0] == "ptp" and str(c[1]).startswith("place-descend")]
        self.assertEqual(len(desc), 1)
        self.assertAlmostEqual(desc[0][2], 0.012, places=5)
        self.assertGreaterEqual(desc[0][3], 0.45)
        self.assertLess(desc[0][3], 1.20)
        self.assertTrue(ctrl.move_calls)
        desc_move = ctrl.move_calls[0]
        self.assertGreaterEqual(0.060 / float(desc_move[-1]), 0.10)
        self.assertLess(float(desc_move[-1]), 1.20)

    def test_observe_pose_supports_topdown_and_oblique_grasps(self) -> None:
        _cfg, _ready_cfg, state = _wallfree_cfg_state()
        zone = state.place_cfg.zones["mouse_mat"]
        T_he = np.load(GRASP_ROOT / "config" / "calibration" / "orbbec_gemini2" / "hand_eye.npz")["T_result"].astype(np.float64)
        shape = (360, 640)
        K = _scaled_gemini_K(0.5)
        sy = float(shape[0]) / 720.0
        held_v = state.place_cfg.closed_loop.self_occlusion_center_px_720[1] * sy
        min_sep = state.place_cfg.closed_loop.min_center_held_v_sep_px * sy

        for tilt in (0.0, 15.0, 35.0, 55.0, 65.0):
            cands = solve_place_observe_candidates(
                zone, surface_z_m=0.018, grasp_tilt_deg=tilt,
                T_hand_eye=T_he, K=K, image_shape=shape, place_cfg=state.place_cfg,
            )
            self.assertTrue(cands, f"expected valid observe candidates for tilt={tilt}")
            best = cands[0]
            self.assertGreaterEqual(abs(best.center_px[1] - held_v), min_sep - 1e-6)
            self.assertGreaterEqual(best.roi_visible_frac, 0.60)
            if tilt >= 55.0:
                self.assertAlmostEqual(best.tilt_deg, tilt, places=4)

    def test_surface_hint_anchors_on_live_table_z_for_raised_mouse_pad(self) -> None:
        cfg, ready_cfg, state = _wallfree_cfg_state()
        zone = state.place_cfg.zones["mouse_mat"]
        self.assertIsNone(zone.surface_z_m)
        T_he = np.load(GRASP_ROOT / "config" / "calibration" / "orbbec_gemini2" / "hand_eye.npz")["T_result"].astype(np.float64)
        shape = (360, 640)
        K = _scaled_gemini_K(0.5)
        grasp_cfg = cfg["grasp_pipeline"]["grasp"]
        ctrl = _FakeArmController(running=True)
        drv = _FakeDriver()

        class _RaisedPadCam:
            def get_latest_frame(self):
                T_cam = drv.get_tcp_pose() @ T_he
                return (
                    np.zeros((shape[0], shape[1], 3), dtype=np.uint8),
                    _render_depth_scene(
                        T_cam, K, shape, zone.xy_base_m, 0.032,
                        roi_radius=zone.exclude_radius_m,
                    ),
                )

        def _blended(_c, d, T_goal, **kw):
            d.tcp_pose = np.asarray(T_goal, dtype=np.float64).copy()
            return 0.08

        def _ptp(_c, d, T_goal, **kw):
            d.tcp_pose = np.asarray(T_goal, dtype=np.float64).copy()
            return True

        ops = SimpleNamespace(
            estop_ctx=lambda _s: None,
            blended_lift_to_pose=_blended,
            pregrasp_ptp=_ptp,
            move_ready_g=lambda *_a, **_k: True,
            rotate_j1_to_rad=lambda *_a, **_k: True,
            wait_motion=lambda *_a, **_k: None,
            wait_settle=lambda *_a, **_k: None,
            wait_arm_still=lambda *_a, **_k: None,
            read_arm_joint_positions=lambda _c: np.zeros(6, dtype=np.float64),
            ik_check=lambda _T, _s: np.zeros(6, dtype=np.float64),
            lift_ik_check=lambda _c: None,
        )
        # Dead table_z_m=0.0 is 32 mm below pad (exceeds 25 mm tolerance), whereas
        # real live_table_z_m=0.018 is only 14 mm below the raised pad surface.
        ctx = PlaceGraspContext(
            grasp_tilt_deg=65.0, grasp_z_m=0.049, live_table_z_m=0.018,
            jaw_width_m=0.03, object_length_m=0.04,
        )
        res = execute_place_sequence(
            ctrl, drv, ready_cfg, cfg, grasp_cfg, state, "green block",
            holding_at_grasp=True, table_z_m=0.0, ops=ops,
            wrist_cam=_RaisedPadCam(), K=K, T_hand_eye=T_he, wrist_image_shape=shape,
            grasp_context=ctx, log=lambda _s: None,
        )
        self.assertTrue(res["ok"], res)
        self.assertAlmostEqual(res["z_surface_m"], 0.032, delta=0.0025)
        self.assertEqual(drv.open_count, 1)

    def test_observe_carry_fallback_retreats_to_ready_before_ptp_when_holding_low(self) -> None:
        cfg, ready_cfg, state = _wallfree_cfg_state()
        zone = state.place_cfg.zones["mouse_mat"]
        T_he = np.load(GRASP_ROOT / "config" / "calibration" / "orbbec_gemini2" / "hand_eye.npz")["T_result"].astype(np.float64)
        shape = (360, 640)
        K = _scaled_gemini_K(0.5)
        grasp_cfg = cfg["grasp_pipeline"]["grasp"]
        ctx = PlaceGraspContext(
            grasp_tilt_deg=65.0, grasp_z_m=0.031, live_table_z_m=0.0,
            jaw_width_m=0.03, object_length_m=0.04,
        )

        # Case 1: blended carry fails -> must retreat via move_ready_g BEFORE ptp(place-observe)
        ctrl1 = _FakeArmController(running=True)
        drv1 = _FakeDriver()
        events1: list[tuple] = []

        class _Cam1:
            def get_latest_frame(self):
                T_cam = drv1.get_tcp_pose() @ T_he
                return (
                    np.zeros((shape[0], shape[1], 3), dtype=np.uint8),
                    _render_depth_scene(T_cam, K, shape, zone.xy_base_m, 0.018, roi_radius=zone.exclude_radius_m),
                )

        def _blended1(_c, d, T_goal, **kw):
            tag = kw.get("trace_tag")
            events1.append(("blended", tag))
            if tag in ("place_observe_carry_blended", "place_abort_return_blended"):
                return None
            d.tcp_pose = np.asarray(T_goal, dtype=np.float64).copy()
            return 0.08

        def _ptp1(_c, d, T_goal, **kw):
            events1.append(("ptp", kw.get("label")))
            d.tcp_pose = np.asarray(T_goal, dtype=np.float64).copy()
            return True

        ops1 = SimpleNamespace(
            estop_ctx=lambda _s: None,
            blended_lift_to_pose=_blended1,
            pregrasp_ptp=_ptp1,
            move_ready_g=lambda *_a, **_k: events1.append(("move_ready_g",)) or True,
            rotate_j1_to_rad=lambda *_a, **_k: True,
            wait_motion=lambda *_a, **_k: None,
            wait_settle=lambda *_a, **_k: None,
            wait_arm_still=lambda *_a, **_k: None,
            read_arm_joint_positions=lambda _c: np.zeros(6, dtype=np.float64),
            ik_check=lambda _T, _s: np.zeros(6, dtype=np.float64),
            lift_ik_check=lambda _c: None,
        )
        res1 = execute_place_sequence(
            ctrl1, drv1, ready_cfg, cfg, grasp_cfg, state, "green block",
            holding_at_grasp=True, table_z_m=0.0, ops=ops1,
            wrist_cam=_Cam1(), K=K, T_hand_eye=T_he, wrist_image_shape=shape,
            grasp_context=ctx, log=lambda _s: None,
        )
        self.assertTrue(res1["ok"], res1)
        idx_retreat = events1.index(("move_ready_g",))
        idx_ptp_obs = next(i for i, e in enumerate(events1) if e[0] == "ptp" and str(e[1]).startswith("place-observe"))
        self.assertLess(idx_retreat, idx_ptp_obs)

        # Case 2: retreat from low grasp also fails -> fail-closed with held_low=True & zero release
        ctrl2 = _FakeArmController(running=True)
        ctrl2.move_traj_ok = False
        drv2 = _FakeDriver()
        events2: list[tuple] = []
        ops2 = SimpleNamespace(
            estop_ctx=lambda _s: None,
            blended_lift_to_pose=lambda *_a, **_k: None,
            pregrasp_ptp=lambda *_a, **kw: events2.append(("ptp", kw.get("label"))) or True,
            move_ready_g=lambda *_a, **_k: True,
            rotate_j1_to_rad=lambda *_a, **_k: True,
            wait_motion=lambda *_a, **_k: None,
            wait_settle=lambda *_a, **_k: None,
            wait_arm_still=lambda *_a, **_k: None,
            read_arm_joint_positions=lambda _c: np.zeros(6, dtype=np.float64),
            ik_check=lambda _T, _s: np.zeros(6, dtype=np.float64),
            lift_ik_check=lambda _c: (np.zeros(6), np.ones(6)),
            feasible_lift6d=lambda *_a: (0.28, -0.18, 0.12, 0.0, 1.2, -0.5),
        )
        res2 = execute_place_sequence(
            ctrl2, drv2, ready_cfg, cfg, grasp_cfg, state, "green block",
            holding_at_grasp=True, table_z_m=0.0, ops=ops2,
            wrist_cam=_Cam1(), K=K, T_hand_eye=T_he, wrist_image_shape=shape,
            grasp_context=ctx, log=lambda _s: None,
        )
        self.assertFalse(res2["ok"])
        self.assertEqual(res2["reason"], "observe_carry_retreat_failed")
        self.assertTrue(res2["held_low"])
        self.assertEqual(drv2.open_count, 0)
        self.assertFalse(any(e[0] == "ptp" for e in events2))

    def test_teach_key_p_toggles_wallfree_and_records_surface_z(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg, ready_cfg, state = _wallfree_cfg_state()
            # Start with a walled zone (35 mm) and verify 'W' toggles it to wall-free (0 mm)
            old_z = state.active_zones["mouse_mat"]
            old_z.tray_wall_m = 0.035
            T_he = np.load(GRASP_ROOT / "config" / "calibration" / "orbbec_gemini2" / "hand_eye.npz")["T_result"].astype(np.float64)
            shape = (360, 640)
            K = _scaled_gemini_K(0.5)
            grasp_cfg = cfg["grasp_pipeline"]["grasp"]

            ctrl = _FakeArmController(running=True)
            drv = _FakeDriver()
            drv.attach_teach_lock = lambda _s: None
            R_tilt = bfg._tilted_rotation(np.array([0.0, 1.0, 0.0]), math.radians(15.0), 0.0)
            T_teach = np.eye(4, dtype=np.float64)
            T_teach[:3, :3] = R_tilt
            T_teach[:3, 3] = [0.43, 0.0, 0.25]
            drv.tcp_pose = T_teach

            class _TeachCam:
                def get_frame(self):
                    return self.get_latest_frame()

                def get_latest_frame(self):
                    T_cam = drv.get_tcp_pose() @ T_he
                    return (
                        np.zeros((shape[0], shape[1], 3), dtype=np.uint8),
                        _render_depth_scene(
                            T_cam, K, shape, (0.43, 0.0), 0.018, roi_radius=0.11,
                        ),
                    )

            keys = iter([ord("w"), 13])
            fake_cv2 = SimpleNamespace(
                FONT_HERSHEY_SIMPLEX=cv2.FONT_HERSHEY_SIMPLEX,
                INTER_AREA=cv2.INTER_AREA,
                putText=lambda *_a, **_k: None,
                resize=lambda img, *_a, **_k: img,
                imshow=lambda *_a, **_k: None,
                waitKey=lambda _ms: next(keys, 27),
            )
            ops = SimpleNamespace(
                stiffen_j1_and_update_ready=lambda *_a, **_k: (None, False),
                mount_free_j1=lambda *_a, **_k: (None, None, 0.0),
                estop_ctx=lambda _s: None,
                move_ready_g=lambda *_a, **_k: True,
                cv2=fake_cv2,
            )
            res = teach_drop_zone_key_p(
                state,
                wrist_cam=_TeachCam(),
                controller=ctrl,
                grasp_driver=drv,
                cfg=cfg,
                ready_cfg=ready_cfg,
                grasp_cfg=grasp_cfg,
                need_ready=False,
                j1_soft_active=False,
                j1_teach_session=None,
                q_ready_orig=None,
                ready_override_data=None,
                project_root=tmp_path,
                ops=ops,
                K=K,
                T_hand_eye=T_he,
                log=lambda _s: None,
            )
            self.assertTrue(res["saved"])
            self.assertEqual(res["zone"], "mouse_mat")
            saved = load_taught_zones(tmp_path / "config" / "place_zones.json")["mouse_mat"]
            self.assertAlmostEqual(saved.tray_wall_m, 0.0, places=6)
            self.assertIsNotNone(saved.surface_z_m)
            self.assertAlmostEqual(float(saved.surface_z_m), 0.018, delta=0.0025)


class TestTier1PlaceFlow(unittest.TestCase):
    def _cfg_state(self, *, direct: bool = True, overflow: str = "wrap") -> tuple[dict, dict, PlaceSessionState]:
        cfg = _load_default_cfg()
        cfg["pick_and_place"]["enabled"] = True
        cfg["pick_and_place"]["direct_carry_from_grasp"] = direct
        cfg["pick_and_place"]["slot_overflow_policy"] = overflow
        pcfg = parse_place_config(cfg)
        return cfg, copy.deepcopy(cfg["robot"]["ready_pose"]), PlaceSessionState(pcfg)

    def _ops(self, *, blended_ok: bool = True, ptp_ok: bool | dict[str, bool] = True, ik_ok: bool = True):
        calls: list[tuple] = []

        def _blended(ctrl, drv, T_goal, **kw):
            calls.append(("blended", kw.get("trace_tag"), float(T_goal[2, 3]), kw.get("fold_start_frac")))
            return 0.08 if blended_ok else None

        def _ptp(ctrl, drv, T_goal, **kw):
            calls.append(("ptp", kw.get("label"), kw.get("phase_sync"), kw.get("max_line_dev_m")))
            if isinstance(ptp_ok, dict):
                lbl = str(kw.get("label", ""))
                for k, v in ptp_ok.items():
                    if k in lbl:
                        return v
            return bool(ptp_ok)

        def _move_ready_g(ctrl, drv, rcfg, j1l, **kw):
            calls.append(("move_ready_g",))
            return True

        def _rotate_j1(ctrl, drv, q1, j1l, **kw):
            calls.append(("rotate_j1", float(q1)))
            return True

        def _ik_chk(T, seed):
            return np.zeros(6, dtype=np.float64) if ik_ok else None

        ops = SimpleNamespace(
            estop_ctx=lambda _s: None,
            blended_lift_to_pose=_blended,
            pregrasp_ptp=_ptp,
            move_ready_g=_move_ready_g,
            rotate_j1_to_rad=_rotate_j1,
            wait_motion=lambda *_a, **_k: None,
            wait_settle=lambda *_a, **_k: None,
            read_arm_joint_positions=lambda _c: np.zeros(6, dtype=np.float64),
            lift_ik_check=lambda _c: None,
            ik_check=_ik_chk,
        )
        return ops, calls

    def test_direct_carry_release_and_tray_exit(self) -> None:
        cfg, ready_cfg, state = self._cfg_state(direct=True)
        grasp_cfg = cfg["grasp_pipeline"]["grasp"]
        ctrl = _FakeArmController(running=True)
        drv = _FakeDriver()
        ops, calls = self._ops()

        res = execute_place_sequence(
            ctrl, drv, ready_cfg, cfg, grasp_cfg, state, "red block",
            holding_at_grasp=True, table_z_m=0.02, ops=ops, log=lambda _s: None,
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["zone"], "left_tray")
        self.assertEqual(res["slot_index"], 0)
        self.assertEqual(state.slot_counts["left_tray"], 1)
        self.assertEqual(drv.open_count, 1)
        self.assertEqual(calls[0][:2], ("blended", "place_carry_blended"))
        self.assertEqual(calls[1][0], "ptp")
        self.assertEqual(calls[1][2], False)
        self.assertAlmostEqual(calls[1][3], 0.012, places=5)
        self.assertEqual(calls[2][:2], ("blended", "place_exit_blended"))
        self.assertAlmostEqual(calls[2][3], 0.85, places=5)

    def test_fallback_from_ready_when_not_holding_at_grasp(self) -> None:
        cfg, ready_cfg, state = self._cfg_state(direct=True)
        grasp_cfg = cfg["grasp_pipeline"]["grasp"]
        ctrl = _FakeArmController(running=True)
        drv = _FakeDriver()
        ops, calls = self._ops()

        res = execute_place_sequence(
            ctrl, drv, ready_cfg, cfg, grasp_cfg, state, "green block",
            holding_at_grasp=False, table_z_m=0.02, ops=ops, log=lambda _s: None,
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["zone"], "right_tray")
        self.assertEqual(drv.open_count, 1)
        self.assertEqual(calls[0][0], "ptp")
        self.assertTrue(calls[0][2])  # phase_sync=True for ready -> pre_place

    def test_ik_carry_descend_failures_never_open_gripper_and_estop_propagates(self) -> None:
        cfg, ready_cfg, state = self._cfg_state(direct=False)
        grasp_cfg = cfg["grasp_pipeline"]["grasp"]

        # 1. IK failure
        ctrl = _FakeArmController(running=True)
        drv = _FakeDriver()
        ops_no_ik, _ = self._ops(ik_ok=False)
        r_ik = execute_place_sequence(
            ctrl, drv, ready_cfg, cfg, grasp_cfg, state, "red block",
            holding_at_grasp=False, table_z_m=0.02, ops=ops_no_ik, log=lambda _s: None,
        )
        self.assertFalse(r_ik["ok"])
        self.assertEqual(drv.open_count, 0)
        self.assertEqual(state.slot_counts["left_tray"], 0)

        # 2. Carry failure
        ctrl.move_traj_ok = False
        ops_no_carry, calls_nc = self._ops(ptp_ok=False)
        r_carry = execute_place_sequence(
            ctrl, drv, ready_cfg, cfg, grasp_cfg, state, "red block",
            holding_at_grasp=False, table_z_m=0.02, ops=ops_no_carry, log=lambda _s: None,
        )
        self.assertFalse(r_carry["ok"])
        self.assertEqual(r_carry["reason"], "carry_failed")
        self.assertEqual(drv.open_count, 0)
        self.assertTrue(any(c[0] == "move_ready_g" for c in calls_nc))

        # 3. Descend failure: retreats via blended return (preferred) or move_ready_g fallback, never opens gripper
        ctrl2 = _FakeArmController(running=True)
        ctrl2.move_traj_ok = False
        drv2 = _FakeDriver()
        ops_no_desc, calls_nd = self._ops(blended_ok=True, ptp_ok={"place-carry": True, "place-descend": False})
        r_desc = execute_place_sequence(
            ctrl2, drv2, ready_cfg, cfg, grasp_cfg, state, "red block",
            holding_at_grasp=False, table_z_m=0.02, ops=ops_no_desc, log=lambda _s: None,
        )
        self.assertFalse(r_desc["ok"])
        self.assertEqual(r_desc["reason"], "place_descend_failed")
        self.assertTrue(r_desc["returned_ready"])
        self.assertEqual(drv2.open_count, 0)
        self.assertTrue(any(c[:2] == ("blended", "place_abort_return_blended") for c in calls_nd))

        # 3b. Descend failure when blended retreat is unavailable -> falls back to move_ready_g
        ops_fb, calls_fb = self._ops(blended_ok=False, ptp_ok={"place-carry": True, "place-descend": False})
        r_desc_fb = execute_place_sequence(
            ctrl2, drv2, ready_cfg, cfg, grasp_cfg, state, "red block",
            holding_at_grasp=False, table_z_m=0.02, ops=ops_fb, log=lambda _s: None,
        )
        self.assertFalse(r_desc_fb["ok"])
        self.assertEqual(drv2.open_count, 0)
        self.assertTrue(any(c[0] == "move_ready_g" for c in calls_fb))

        # 4. EStopAbort propagates without opening gripper
        def _estop_ptp(*_a, **_k):
            raise EStopAbort("test estop")

        ops_estop, _ = self._ops()
        ops_estop.pregrasp_ptp = _estop_ptp
        drv3 = _FakeDriver()
        with self.assertRaises(EStopAbort):
            execute_place_sequence(
                ctrl, drv3, ready_cfg, cfg, grasp_cfg, state, "red block",
                holding_at_grasp=False, table_z_m=0.02, ops=ops_estop, log=lambda _s: None,
            )
        self.assertEqual(drv3.open_count, 0)

    def test_startup_gates_reject_invalid_cli_combinations_before_camera(self) -> None:
        main_mod = _load_main_mod()
        cfg = _load_default_cfg()

        args_default = main_mod.parse_args([])
        ops_ok = SimpleNamespace(
            project_root=GRASP_ROOT,
            parse_teach_joints=lambda s: [True] * 6,
            load_config=lambda _p: copy.deepcopy(cfg),
            set_cpp_vision_enabled=lambda _v: None,
            vision_cpp=lambda: None,
            parse_j1lead_config=lambda _c: None,
            set_j1lead_config=lambda _c: None,
            parse_side_reobserve_cfg=lambda _r, _m: {"side_mode": "reobserve"},
            ensure_rebot_sdk_in_syspath=lambda _r: None,
            check_workspace_startup=lambda _c: None,
            make_camera=mock.Mock(return_value=mock.Mock()),
        )
        with redirect_stdout(io.StringIO()):
            st0 = live_ui.prepare_live_startup(
                args_default, ops=ops_ok, validate_side_gates_fn=lambda _a, _c: 0,
            )
        self.assertIsNotNone(st0)
        self.assertFalse(st0["place_cfg"].enabled)

        with self.assertRaises(SystemExit) as sx:
            main_mod.parse_args(["--place", "--IK"])
        self.assertEqual(sx.exception.code, 2)

        for bad_argv in (
            ["--place", "--stop"],
            ["--auto-clear", "--teach"],
            ["--place", "--place-zone", "nonexistent_tray"],
        ):
            ops_bad = copy.copy(ops_ok)
            ops_bad.make_camera = mock.Mock()
            args_bad = main_mod.parse_args(bad_argv)
            buf = io.StringIO()
            with redirect_stdout(buf):
                st = live_ui.prepare_live_startup(
                    args_bad, ops=ops_bad, validate_side_gates_fn=lambda _a, _c: 0,
                )
            self.assertIsNone(st, f"{bad_argv} unexpectedly allowed")
            self.assertIn("[Error]", buf.getvalue())
            ops_bad.make_camera.assert_not_called()

        args_ac = main_mod.parse_args(["--auto-clear"])
        ops_ac = copy.copy(ops_ok)
        ops_ac.make_camera = mock.Mock(return_value=mock.Mock())
        with redirect_stdout(io.StringIO()):
            st_ac = live_ui.prepare_live_startup(
                args_ac, ops=ops_ac, validate_side_gates_fn=lambda _a, _c: 0,
            )
        self.assertIsNotNone(st_ac)
        self.assertTrue(st_ac["place_cfg"].enabled)
        self.assertTrue(args_ac.place)


class TestTier2DynamicTray(unittest.TestCase):
    def test_global_and_wrist_tray_detection_area_and_reach_filter(self) -> None:
        cfg = _load_default_cfg()
        cfg["pick_and_place"]["enabled"] = True
        cfg["pick_and_place"]["mode"] = "dynamic"
        pcfg = parse_place_config(cfg)

        w, h = 1920, 1080
        K = _k_hfov(w, h, 86.0)
        intr = gcb.GlobalIntrinsics(K=K, D=np.zeros((1, 5)), model="pinhole", width=w, height=h, source="test")
        T_g2b = _look_at((0.05, -0.55, 0.70), (0.32, 0.0, 0.0))
        z_plane = 0.02

        p_blue = _project_pinhole(T_g2b, K, (0.31, 0.23, z_plane))
        p_gray = _project_pinhole(T_g2b, K, (0.32, -0.21, z_plane))
        p_small = _project_pinhole(T_g2b, K, (0.28, 0.02, z_plane))
        p_far = _project_pinhole(T_g2b, K, (0.85, 0.0, z_plane))

        def _box_wh(pt, bw, bh):
            cx, cy = int(round(pt[0])), int(round(pt[1]))
            return (cx - bw // 2, cy - bh // 2, cx + bw // 2, cy + bh // 2)

        dets = [
            (_box_wh(p_blue, 200, 150), 0, 0.92),
            (_box_wh(p_gray, 200, 150), 1, 0.89),
            (_box_wh(p_small, 40, 40), 2, 0.99),
            (_box_wh(p_far, 200, 150), 2, 0.95),
        ]
        res = _make_global_yolo_result(dets, {0: "blue tray", 1: "gray tray", 2: "plastic tray"}, (h, w))
        zones = detect_dynamic_trays_from_global(
            [res], intr, T_g2b, z_plane_m=z_plane, place_cfg=pcfg,
            j1_limits=(-2.8, 2.8), j1_margin_rad=0.14,
        )
        by_name = {z.name: z for z in zones}
        self.assertEqual(set(by_name), {"left_tray", "right_tray"})
        self.assertAlmostEqual(by_name["left_tray"].xy_base_m[0], 0.31, delta=0.01)
        self.assertAlmostEqual(by_name["left_tray"].xy_base_m[1], 0.23, delta=0.01)
        self.assertAlmostEqual(by_name["right_tray"].xy_base_m[0], 0.32, delta=0.01)
        self.assertAlmostEqual(by_name["right_tray"].xy_base_m[1], -0.21, delta=0.01)

        T_c2b = np.eye(4, dtype=np.float64)
        wrist_trays = [
            _grasp_pose("blue tray", (0.29, 0.20, 0.02), conf=0.90, bbox=(0, 0, 160, 120)),
            _grasp_pose("tray", (0.29, 0.0, 0.02), conf=0.95, bbox=(0, 0, 40, 40)),
        ]
        wz = detect_dynamic_trays_from_wrist(
            wrist_trays, T_c2b, place_cfg=pcfg, j1_limits=(-2.8, 2.8), j1_margin_rad=0.14,
        )
        self.assertEqual(len(wz), 1)
        self.assertEqual(wz[0].name, "left_tray")
        self.assertEqual(wz[0].source, "dynamic_wrist")

    def test_drift_resets_slot_count_and_fallback_policy(self) -> None:
        cfg = _load_default_cfg()
        cfg["pick_and_place"]["enabled"] = True
        cfg["pick_and_place"]["mode"] = "dynamic"
        cfg["pick_and_place"]["dynamic_vision"]["fallback_static"] = True
        pcfg = parse_place_config(cfg)
        state = PlaceSessionState(pcfg)
        state.slot_counts["left_tray"] = 3

        w, h = 1920, 1080
        K = _k_hfov(w, h, 86.0)
        intr = gcb.GlobalIntrinsics(K=K, D=np.zeros((1, 5)), model="pinhole", width=w, height=h, source="test")
        T_g2b = _look_at((0.05, -0.55, 0.70), (0.32, 0.0, 0.0))
        z_plane = 0.02
        p_shifted = _project_pinhole(T_g2b, K, (0.38, 0.28, z_plane))
        cx, cy = int(round(p_shifted[0])), int(round(p_shifted[1]))
        res = _make_global_yolo_result([((cx - 90, cy - 90, cx + 90, cy + 90), 0, 0.91)], {0: "blue tray"}, (h, w))

        bridge = gcb.BridgeExtrinsics(
            T_global2base=T_g2b, marker_z_base_m=0.0,
            n_samples=1, spread_m=0.001,
        )
        gsess = SimpleNamespace(
            cfg={"z_plane_m": z_plane},
            intr=intr,
            bridge=bridge,
            cam=SimpleNamespace(latest=lambda: (np.zeros((h, w, 3), dtype=np.uint8), 1.0, None)),
        )
        with mock.patch("utils.place_flow.predict_global_frame", return_value=[res]):
            dyn = refresh_dynamic_drop_zones(
                state, global_cam_session=gsess, model=object(), yolo_opts={},
                grasp_cfg=cfg["grasp_pipeline"]["grasp"], j1_limits=(-2.8, 2.8),
                j1_margin_rad=0.14, log=lambda _s: None,
            )
        self.assertTrue(dyn["ok"])
        self.assertEqual(state.slot_counts["left_tray"], 0)
        self.assertAlmostEqual(state.active_zones["left_tray"].xy_base_m[0], 0.38, delta=0.01)

        empty_gsess = SimpleNamespace(
            cfg={"z_plane_m": z_plane}, intr=intr,
            bridge=bridge,
            cam=SimpleNamespace(latest=lambda: (None, 0.0, "no frame")),
        )
        fb_ok = refresh_dynamic_drop_zones(
            state, global_cam_session=empty_gsess, model=object(), yolo_opts={},
            grasp_cfg=cfg["grasp_pipeline"]["grasp"], j1_limits=(-2.8, 2.8),
            j1_margin_rad=0.14, log=lambda _s: None,
        )
        self.assertTrue(fb_ok["ok"])
        self.assertEqual(fb_ok["source"], "fallback_static")

        cfg["pick_and_place"]["dynamic_vision"]["fallback_static"] = False
        state_strict = PlaceSessionState(parse_place_config(cfg))
        fb_fail = refresh_dynamic_drop_zones(
            state_strict, global_cam_session=empty_gsess, model=object(), yolo_opts={},
            grasp_cfg=cfg["grasp_pipeline"]["grasp"], j1_limits=(-2.8, 2.8),
            j1_margin_rad=0.14, log=lambda _s: None,
        )
        self.assertFalse(fb_fail["ok"])

    def test_yolo_custom_classes_isolated_to_dynamic_mode(self) -> None:
        cfg = _load_default_cfg()
        seen_classes: list[list[str]] = []

        class _FakeYOLO:
            def __init__(self, _path: str) -> None:
                pass

            def set_classes(self, classes: list[str]) -> None:
                seen_classes.append(list(classes))

        fake_ultralytics = SimpleNamespace(YOLO=_FakeYOLO)
        with mock.patch.dict(sys.modules, {"ultralytics": fake_ultralytics}):
            cfg["pick_and_place"]["enabled"] = False
            _, opts_off = yolo_utils.load_yolo(cfg, project_root=GRASP_ROOT)
            self.assertNotIn("blue tray", opts_off["custom_classes"])
            self.assertNotIn("tray", opts_off["custom_classes"])

            cfg_static = copy.deepcopy(cfg)
            cfg_static["pick_and_place"]["enabled"] = True
            cfg_static["pick_and_place"]["mode"] = "static"
            st_static = PlaceSessionState(parse_place_config(cfg_static))
            self.assertEqual(st_static.active_exclude_classes(), ())

            cfg_dyn = copy.deepcopy(cfg)
            cfg_dyn["pick_and_place"]["enabled"] = True
            cfg_dyn["pick_and_place"]["mode"] = "dynamic"
            st_dyn = PlaceSessionState(parse_place_config(cfg_dyn))
            _, opts_dyn = yolo_utils.load_yolo(
                cfg_dyn, project_root=GRASP_ROOT,
                extra_classes=list(st_dyn.active_exclude_classes()),
            )
            self.assertIn("tray", opts_dyn["custom_classes"])
            self.assertIn("blue tray", opts_dyn["custom_classes"])
            self.assertIn("gray tray", opts_dyn["custom_classes"])


class TestTier3AutoClearLoop(unittest.TestCase):
    def _env(self, *, max_cycles: int = 12, max_fail: int = 2, ptp_ok: bool = True):
        cfg = _load_default_cfg()
        cfg["pick_and_place"]["enabled"] = True
        cfg["pick_and_place"]["auto_clear"]["max_cycles"] = max_cycles
        cfg["pick_and_place"]["auto_clear"]["max_consecutive_failures"] = max_fail
        cfg["pick_and_place"]["auto_clear"]["inter_cycle_settle_s"] = 0.0
        pcfg = parse_place_config(cfg)
        state = PlaceSessionState(pcfg)
        ctrl = _FakeArmController(running=True)
        drv = _FakeDriver()
        ops = SimpleNamespace(
            estop_ctx=lambda _s: None,
            blended_lift_to_pose=lambda *_a, **_k: 0.08,
            pregrasp_ptp=lambda *_a, **_k: ptp_ok,
            move_ready_g=lambda *_a, **_k: True,
            rotate_j1_to_rad=lambda *_a, **_k: True,
            wait_motion=lambda *_a, **_k: None,
            wait_settle=lambda *_a, **_k: None,
            read_arm_joint_positions=lambda _c: np.zeros(6, dtype=np.float64),
            ik_check=lambda _T, _s: np.zeros(6, dtype=np.float64),
            stiffen_j1_and_update_ready=lambda *_a, **_k: (None, False),
            mount_free_j1=lambda *_a, **_k: ("mounted", np.zeros(6), 1.0),
            estop_recover=lambda *_a, **_k: True,
        )
        return cfg, copy.deepcopy(cfg["robot"]["ready_pose"]), state, ctrl, drv, ops

    def test_three_items_cleared_and_log_saved(self) -> None:
        cfg, ready_cfg, state, ctrl, drv, ops = self._env()
        rounds = iter([
            {"status": "ok", "grasp_ok": True, "holding_at_grasp": True, "class_name": "red block", "table_z_m": 0.02},
            {"status": "ok", "grasp_ok": True, "holding_at_grasp": True, "class_name": "green block", "table_z_m": 0.02},
            {"status": "ok", "grasp_ok": True, "holding_at_grasp": True, "class_name": "blue block", "table_z_m": 0.02},
            {"status": "no_target", "grasp_ok": False, "holding_at_grasp": False, "class_name": ""},
        ])
        fake_cv = SimpleNamespace(waitKey=lambda _ms: 255)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            res = run_auto_clear_loop(
                place_state=state,
                run_grasp_round=lambda **_kw: next(rounds),
                controller=ctrl,
                grasp_driver=drv,
                ready_cfg=ready_cfg,
                cfg=cfg,
                grasp_cfg=cfg["grasp_pipeline"]["grasp"],
                args_log=True,
                project_root=tmp_path,
                ops=ops,
                cv2_mod=fake_cv,
                log=lambda _s: None,
            )
            logs = list((tmp_path / "Log" / "place").glob("*_auto_clear.json"))
            self.assertEqual(len(logs), 1)
        self.assertEqual(res["stop_reason"], "desk_cleared")
        self.assertEqual(res["placed"], 3)
        self.assertEqual(res["cycles"], 4)
        self.assertEqual(state.slot_counts["left_tray"], 1)
        self.assertEqual(state.slot_counts["right_tray"], 2)
        self.assertEqual(drv.open_count, 3)
        self.assertTrue(res["j1_soft_active"])

    def test_consecutive_failures_esc_cancel_and_place_failure_stop(self) -> None:
        cfg, ready_cfg, state, ctrl, drv, ops = self._env(max_fail=2)
        fake_cv = SimpleNamespace(waitKey=lambda _ms: 255)
        res_fail = run_auto_clear_loop(
            place_state=state,
            run_grasp_round=lambda **_kw: {"status": "failed", "grasp_ok": False, "class_name": "red block"},
            controller=ctrl, grasp_driver=drv, ready_cfg=ready_cfg,
            cfg=cfg, grasp_cfg=cfg["grasp_pipeline"]["grasp"],
            ops=ops, cv2_mod=fake_cv, log=lambda _s: None,
        )
        self.assertEqual(res_fail["stop_reason"], "max_consecutive_failures")
        self.assertEqual(res_fail["placed"], 0)

        cfg2, ready_cfg2, state2, ctrl2, drv2, ops2 = self._env()
        called = 0

        def _grasp_never(**_kw):
            nonlocal called
            called += 1
            return {"status": "ok", "grasp_ok": True, "class_name": "red block"}

        res_esc = run_auto_clear_loop(
            place_state=state2,
            run_grasp_round=_grasp_never,
            controller=ctrl2, grasp_driver=drv2, ready_cfg=ready_cfg2,
            cfg=cfg2, grasp_cfg=cfg2["grasp_pipeline"]["grasp"],
            ops=ops2, cv2_mod=SimpleNamespace(waitKey=lambda _ms: 27), log=lambda _s: None,
        )
        self.assertEqual(res_esc["stop_reason"], "operator_cancel")
        self.assertEqual(called, 0)

        cfg3, ready_cfg3, state3, ctrl3, drv3, ops3 = self._env(ptp_ok=False)
        ctrl3.move_traj_ok = False
        cnt = 0

        def _one_grasp(**_kw):
            nonlocal cnt
            cnt += 1
            return {"status": "ok", "grasp_ok": True, "holding_at_grasp": False, "class_name": "red block", "table_z_m": 0.02}

        res_pfail = run_auto_clear_loop(
            place_state=state3,
            run_grasp_round=_one_grasp,
            controller=ctrl3, grasp_driver=drv3, ready_cfg=ready_cfg3,
            cfg=cfg3, grasp_cfg=cfg3["grasp_pipeline"]["grasp"],
            ops=ops3, cv2_mod=fake_cv, log=lambda _s: None,
        )
        self.assertTrue(str(res_pfail["stop_reason"]).startswith("place_failed:"))
        self.assertEqual(cnt, 1)
        self.assertEqual(drv3.open_count, 0)


def _render_tilted_noisy_depth(
    T_cam2base: np.ndarray,
    K: np.ndarray,
    shape: tuple[int, int],
    center_xy: tuple[float, float],
    z0: float,
    *,
    slope_x: float = 0.0,
    slope_y: float = 0.0,
    roi_radius: float = 0.14,
    noise_mm: float = 4.0,
    spike_count: int = 35,
    spike_mm: float = 13.0,
    obstacles: tuple[tuple[float, float, float, float, float], ...] = (),
    seed: int = 42,
) -> np.ndarray:
    """Render a synthetic tilted plane + optional rect boxes (cx, cy, hx, hy, z_top) + sensor spikes."""
    h, w = int(shape[0]), int(shape[1])
    buf = np.full((h, w), np.inf, dtype=np.float64)
    cx0, cy0 = float(center_xy[0]), float(center_xy[1])

    def _emit_box(bx: float, by: float, hx: float, hy: float, z_top: float, *, tilted: bool, step: float = 0.001) -> None:
        xs = np.arange(bx - hx, bx + hx + 1e-9, step)
        ys = np.arange(by - hy, by + hy + 1e-9, step)
        X, Y = np.meshgrid(xs, ys)
        if tilted:
            Z = float(z_top) + float(slope_x) * (X - cx0) + float(slope_y) * (Y - cy0)
        else:
            Z = np.full_like(X, float(z_top))
        P = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
        pc = (P - T_cam2base[:3, 3]) @ T_cam2base[:3, :3]
        zc = pc[:, 2]
        valid = zc > 1e-6
        u = K[0, 0] * pc[:, 0] / zc + K[0, 2]
        v = K[1, 1] * pc[:, 1] / zc + K[1, 2]
        keep = valid & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        if np.any(keep):
            ii = v[keep].astype(int) * w + u[keep].astype(int)
            np.minimum.at(buf.reshape(-1), ii, zc[keep] * 1000.0)

    _emit_box(cx0, cy0, roi_radius, roi_radius, float(z0), tilted=True, step=0.001)
    for bx, by, hx, hy, z_top in obstacles:
        _emit_box(float(bx), float(by), float(hx), float(hy), float(z_top), tilted=False, step=0.0008)

    rng = np.random.default_rng(seed)
    valid = np.isfinite(buf)
    if noise_mm > 0.0 and np.any(valid):
        buf[valid] += rng.uniform(-float(noise_mm), float(noise_mm), size=int(np.count_nonzero(valid)))
    if spike_count > 0:
        vs, us = np.nonzero(valid)
        if len(us) > 0:
            # Isolated 1-pixel toward-camera spikes (+spike_mm height in base Z)
            idx = rng.choice(len(us), size=min(int(spike_count), len(us) // 20 + 1), replace=False)
            buf[vs[idx], us[idx]] = np.maximum(50.0, buf[vs[idx], us[idx]] - float(spike_mm))
    return np.where(np.isfinite(buf), buf, 0.0).astype(np.uint16)


class TestMultiYawAndCppReferee(unittest.TestCase):
    """Task book 20261127-06 T1-T5 offline verification without hardware."""

    def test_tilted_noisy_surface_and_optional_real_log_replay(self) -> None:
        import json

        cfg, _ready, state = _wallfree_cfg_state((0.43, 0.0))
        zone = state.place_cfg.zones["mouse_mat"]
        K = _scaled_gemini_K(0.5)
        shape = (360, 640)
        T_cam = _orthographic_wrist_cam_pose(zone.xy_base_m, 0.018, cam_h=0.40)
        slope_x = math.tan(math.radians(3.0))
        depth = _render_tilted_noisy_depth(
            T_cam, K, shape, zone.xy_base_m, 0.018,
            slope_x=slope_x, slope_y=0.0, roi_radius=0.12,
            noise_mm=4.5, spike_count=40, spike_mm=13.0,
        )
        dec = analyze_place_depth_multi_yaw(
            depth, K, T_cam, zone,
            place_cfg=state.place_cfg,
            grasp_tilt_deg=65.0,
            jaw_width_m=0.0394,
            object_length_m=0.0725,
            surface_hint_z_m=0.018,
        )
        self.assertTrue(dec.ok, dec.reason)
        self.assertGreater(len(dec.candidates), 0)
        self.assertGreaterEqual(dec.plane_tilt_deg, 2.0)
        self.assertLessEqual(dec.plane_tilt_deg, 4.2)
        z_hi = dec.plane_z_at(0.47, 0.0)
        z_lo = dec.plane_z_at(0.39, 0.0)
        self.assertIsNotNone(z_hi)
        self.assertIsNotNone(z_lo)
        self.assertGreater(float(z_hi), float(z_lo) + 0.002)

        log_dir = GRASP_ROOT / "Log" / "stop" / "20261127-195242_orange_rectangular_block"
        if (log_dir / "depth_mm.png").exists() and (log_dir / "info.json").exists():
            real_depth = cv2.imread(str(log_dir / "depth_mm.png"), cv2.IMREAD_UNCHANGED)
            info = json.loads((log_dir / "info.json").read_text(encoding="utf-8"))
            real_K = np.asarray(info["K"], dtype=np.float64)
            real_Tcb = np.asarray(info["T_cam2base"], dtype=np.float64)
            for xy in ((0.45, -0.05), (0.45, 0.00)):
                z_real = DropZone(name="real_mat", xy_base_m=xy, tray_wall_m=0.0, tray_bottom_m=0.0, exclude_radius_m=0.12)
                dec_real = analyze_place_depth_multi_yaw(
                    real_depth, real_K, real_Tcb, z_real,
                    place_cfg=state.place_cfg,
                    grasp_tilt_deg=25.0,
                    jaw_width_m=float(info["jaw_width_m"]),
                    object_length_m=float(info["object_length_m"]),
                    surface_hint_z_m=None,
                )
                self.assertTrue(dec_real.ok, f"{xy}: {dec_real.reason}")
                self.assertGreater(len(dec_real.candidates), 0)

    def test_multi_yaw_alignment_priority_and_obstacle_rotation(self) -> None:
        cfg, _ready, state = _wallfree_cfg_state((0.43, 0.0))
        zone = state.place_cfg.zones["mouse_mat"]
        K = _scaled_gemini_K(0.5)
        shape = (360, 640)
        T_cam = _orthographic_wrist_cam_pose(zone.xy_base_m, 0.018, cam_h=0.40)

        depth_clear = _render_tilted_noisy_depth(
            T_cam, K, shape, zone.xy_base_m, 0.018, roi_radius=0.12, noise_mm=1.0, spike_count=0,
        )
        dec_clear = analyze_place_depth_multi_yaw(
            depth_clear, K, T_cam, zone,
            place_cfg=state.place_cfg,
            preferred_xy_m=zone.xy_base_m,
            grasp_tilt_deg=0.0,
            jaw_width_m=0.030,
            object_length_m=0.080,
            surface_hint_z_m=0.018,
            open_xy_m=(0.0, 1.0),
        )
        self.assertTrue(dec_clear.ok, dec_clear.reason)
        self.assertTrue(dec_clear.candidates[0].aligned_primary)

        # Two long parallel walls leaving a 108 mm Y-corridor (inner edges cy ± 0.054):
        # With open_xy_m=(1, 0), len_0 is along Y so 105 mm object (+margin = 121 mm) cannot fit at yaw=0°,
        # whereas yaw=±90° puts length along open X and 86 mm open+clearance inside the 108 mm Y gap.
        cx, cy = zone.xy_base_m
        walls = (
            (cx, cy - 0.072, 0.11, 0.018, 0.055),
            (cx, cy + 0.072, 0.11, 0.018, 0.055),
        )
        depth_slot = _render_tilted_noisy_depth(
            T_cam, K, shape, zone.xy_base_m, 0.018, roi_radius=0.12,
            noise_mm=1.0, spike_count=0, obstacles=walls,
        )
        dec_0 = analyze_place_depth(
            depth_slot, K, T_cam, zone,
            place_cfg=state.place_cfg,
            preferred_xy_m=zone.xy_base_m,
            grasp_tilt_deg=0.0,
            jaw_width_m=0.030,
            object_length_m=0.105,
            surface_hint_z_m=0.018,
            open_xy_m=(1.0, 0.0),
        )
        self.assertFalse(dec_0.ok)

        dec_multi = analyze_place_depth_multi_yaw(
            depth_slot, K, T_cam, zone,
            place_cfg=state.place_cfg,
            preferred_xy_m=zone.xy_base_m,
            grasp_tilt_deg=0.0,
            jaw_width_m=0.030,
            object_length_m=0.105,
            surface_hint_z_m=0.018,
            open_xy_m=(1.0, 0.0),
        )
        self.assertTrue(dec_multi.ok, dec_multi.reason)
        self.assertTrue(any(abs(c.yaw_rad) > math.radians(20.0) for c in dec_multi.candidates))

    def test_object_tcp_frame_and_real_urdf_cpp_referee(self) -> None:
        self.assertTrue(cppb.is_available(), "C++ IkPlannerCore must be available in rebot env")
        cfg, _ready, state = _wallfree_cfg_state((0.40, -0.10))
        grasp_cfg = cfg["grasp_pipeline"]["grasp"]
        zone = state.place_cfg.zones["mouse_mat"]
        T_he = np.load(GRASP_ROOT / "config" / "calibration" / "orbbec_gemini2" / "hand_eye.npz")["T_result"].astype(np.float64)
        ctrl = _FakeArmController(running=True)
        planner = cppb.build_planner(ctrl, math.radians(8.0))

        grasp6d = (0.45, -0.10, 0.030, 0.0, math.radians(35.0), math.atan2(-0.10, 0.45))
        R_obj_in_tcp = extract_object_in_tcp_rotation(grasp6d)
        self.assertIsNotNone(R_obj_in_tcp)
        self.assertAlmostEqual(float(np.linalg.det(R_obj_in_tcp)), 1.0, places=5)
        self.assertTrue(np.allclose(R_obj_in_tcp.T @ R_obj_in_tcp, np.eye(3), atol=1e-5))

        tilt_3 = math.radians(3.0)
        n_surf = (math.sin(tilt_3), 0.0, math.cos(tilt_3))
        d_plane = -(n_surf[0] * 0.40 + n_surf[1] * (-0.10) + n_surf[2] * 0.018)
        surf_dec = PlaceSurfaceDecision(
            ok=True,
            reason="ok",
            z_surface_m=0.018,
            candidates=[
                PlaceSurfaceCandidate(xy_m=(0.40, -0.10), score=0.05, flatness_range_m=0.004, yaw_rad=0.0, aligned_primary=True, visual_score=0.90, z_surface_local_m=0.018),
                PlaceSurfaceCandidate(xy_m=(0.38, -0.12), score=0.08, flatness_range_m=0.004, yaw_rad=math.pi / 2.0, aligned_primary=True, visual_score=0.82, z_surface_local_m=0.019),
            ],
            coverage=0.9,
            plane_normal=n_surf,
            plane_d=d_plane,
            plane_tilt_deg=3.0,
        )
        ctx = PlaceGraspContext(
            final_grasp6d=grasp6d,
            grasp_tilt_deg=35.0,
            grasp_z_m=0.032,
            live_table_z_m=0.0,
            jaw_width_m=0.035,
            object_length_m=0.070,
        )
        plan, stats = select_best_place_plan(
            zone, 0, surf_dec,
            table_z_m=0.0, place_cfg=state.place_cfg, grasp_cfg=grasp_cfg,
            grasp_context=ctx, q_obs=np.zeros(6, dtype=np.float64),
            cpp_planner=planner, T_hand_eye=T_he, R_obj_in_tcp=R_obj_in_tcp,
        )
        self.assertIsNotNone(plan, stats)
        self.assertTrue(plan.ok)
        self.assertGreater(stats["kept"], 0)
        self.assertGreaterEqual(plan.referee_metrics["margin_deg"], state.place_cfg.closed_loop.referee_min_margin_deg)
        self.assertGreaterEqual(plan.referee_metrics["table_clear_m"], state.place_cfg.closed_loop.referee_min_table_clear_m)
        # Object local Z axis aligns with tilted support normal when tilt_delta == 0
        R_obj_actual = plan.T_place[:3, :3] @ R_obj_in_tcp
        self.assertGreater(float(np.dot(R_obj_actual[:, 2], np.asarray(n_surf))), 0.995)

        # Gate rejection: strict margin & strict table clearance
        cfg_strict = copy.deepcopy(cfg)
        cfg_strict["pick_and_place"]["closed_loop"]["referee_min_margin_deg"] = 44.5
        p_strict_m = parse_place_config(cfg_strict)
        bad_m, stats_m = select_best_place_plan(
            zone, 0, surf_dec, table_z_m=0.0, place_cfg=p_strict_m, grasp_cfg=grasp_cfg,
            grasp_context=ctx, cpp_planner=planner, T_hand_eye=T_he, R_obj_in_tcp=R_obj_in_tcp,
        )
        self.assertIsNone(bad_m)
        self.assertIn("margin_deg", stats_m["reject_reasons"])

        cfg_clr = copy.deepcopy(cfg)
        cfg_clr["pick_and_place"]["closed_loop"]["referee_min_table_clear_m"] = 0.045
        p_strict_c = parse_place_config(cfg_clr)
        bad_c, stats_c = select_best_place_plan(
            zone, 0, surf_dec, table_z_m=0.0, place_cfg=p_strict_c, grasp_cfg=grasp_cfg,
            grasp_context=ctx, cpp_planner=planner, T_hand_eye=T_he, R_obj_in_tcp=R_obj_in_tcp,
        )
        self.assertIsNone(bad_c)
        self.assertIn("table_clearance", stats_c["reject_reasons"])

        # Minimum wrist-twist check on top-down grab: solve q_pi near yaw=pi, then verify referee prefers +pi
        grasp_top = (0.40, -0.10, 0.030, 0.0, 0.0, math.atan2(-0.10, 0.40))
        ctx_top = PlaceGraspContext(
            final_grasp6d=grasp_top, grasp_tilt_deg=0.0, grasp_z_m=0.030,
            live_table_z_m=0.0, jaw_width_m=0.03, object_length_m=0.04,
        )
        surf_top = PlaceSurfaceDecision(
            ok=True, reason="ok", z_surface_m=0.018,
            candidates=[PlaceSurfaceCandidate(xy_m=(0.40, -0.10), score=0.05, flatness_range_m=0.004, yaw_rad=0.0, aligned_primary=True, visual_score=0.95, z_surface_local_m=0.018)],
            coverage=0.9, plane_normal=(0.0, 0.0, 1.0), plane_d=-0.018,
        )
        T_pi = pose6d_to_mat4(0.40, -0.10, 0.10, 0.0, 0.0, math.atan2(-0.10, 0.40) + math.pi)
        q_pi, _ = planner.solve_ik_checked(T_pi, np.array([math.atan2(-0.10, 0.40), -0.4, 0.8, 0.0, 0.8, math.pi / 2.0]), None)
        if q_pi is not None:
            plan_twist, _ = select_best_place_plan(
                zone, 0, surf_top, table_z_m=0.0, place_cfg=state.place_cfg, grasp_cfg=grasp_cfg,
                grasp_context=ctx_top, q_obs=q_pi, cpp_planner=planner, T_hand_eye=T_he,
            )
            self.assertIsNotNone(plan_twist)
            diff_pi = abs(((float(plan_twist.yaw_rad) - math.pi + math.pi) % (2.0 * math.pi)) - math.pi)
            self.assertLess(diff_pi, 0.35)

        # Observe pose optimization with q_grasp + real C++ IkPlannerCore
        K = _scaled_gemini_K(0.5)
        obs_cands = solve_place_observe_candidates(
            zone, surface_z_m=0.018, grasp_tilt_deg=45.0, T_hand_eye=T_he,
            K=K, image_shape=(360, 640), place_cfg=state.place_cfg,
            open_xy_m=retargeted_open_xy_from_pose6d(grasp6d, zone.xy_base_m),
            q_grasp=ctrl._q_target, final_grasp6d=grasp6d, cpp_planner=planner,
        )
        self.assertGreater(len(obs_cands), 0)
        self.assertTrue(any(c.q_ik is not None for c in obs_cands[:5]))

    def test_end_to_end_cpp_referee_and_p_key_foreground_fallback(self) -> None:
        cfg, ready_cfg, state = _wallfree_cfg_state((0.40, -0.10))
        grasp_cfg = cfg["grasp_pipeline"]["grasp"]
        zone = state.place_cfg.zones["mouse_mat"]
        shape = (360, 640)
        K = _scaled_gemini_K(0.5)
        T_he = np.load(GRASP_ROOT / "config" / "calibration" / "orbbec_gemini2" / "hand_eye.npz")["T_result"].astype(np.float64)
        slope_x = math.tan(math.radians(3.0))

        ctrl = _FakeArmController(running=True)
        drv = _FakeDriver()
        logs: list[str] = []

        class _TiltedCam:
            def get_latest_frame(self):
                T_cam = drv.get_tcp_pose() @ T_he
                return (
                    np.zeros((shape[0], shape[1], 3), dtype=np.uint8),
                    _render_tilted_noisy_depth(
                        T_cam, K, shape, zone.xy_base_m, 0.018,
                        slope_x=slope_x, roi_radius=0.12, noise_mm=3.0, spike_count=20,
                    ),
                )

        def _blended(_c, d, T_goal, **_kw):
            d.tcp_pose = np.asarray(T_goal, dtype=np.float64).copy()
            return 0.08

        def _ptp(_c, d, T_goal, **_kw):
            d.tcp_pose = np.asarray(T_goal, dtype=np.float64).copy()
            return True

        # Omit ops.ik_check so _execute_closed_loop_place_sequence builds real C++ IkPlannerCore!
        ops = SimpleNamespace(
            estop_ctx=lambda _s: None,
            blended_lift_to_pose=_blended,
            pregrasp_ptp=_ptp,
            move_ready_g=lambda *_a, **_k: True,
            rotate_j1_to_rad=lambda *_a, **_k: True,
            wait_motion=lambda *_a, **_k: None,
            wait_settle=lambda *_a, **_k: None,
            wait_arm_still=lambda *_a, **_k: None,
            read_arm_joint_positions=lambda c: c._q_target.copy(),
            lift_ik_check=lambda _c: None,
        )
        grasp6d = (0.44, 0.05, 0.032, 0.0, math.radians(45.0), math.atan2(0.05, 0.44))
        ctx = PlaceGraspContext(
            final_grasp6d=grasp6d,
            grasp_tilt_deg=45.0,
            grasp_z_m=0.032,
            live_table_z_m=0.0,
            jaw_width_m=0.035,
            object_length_m=0.068,
            q_grasp=tuple(float(v) for v in ctrl._q_target),
        )
        res = execute_place_sequence(
            ctrl, drv, ready_cfg, cfg, grasp_cfg, state, "orange block",
            holding_at_grasp=True, table_z_m=0.0, ops=ops,
            wrist_cam=_TiltedCam(), K=K, T_hand_eye=T_he, wrist_image_shape=shape,
            grasp_context=ctx, log=logs.append,
        )
        self.assertTrue(res["ok"], f"res={res} logs={logs}")
        self.assertEqual(drv.open_count, 1)
        self.assertGreaterEqual(res["referee_stats"]["kept"], 1)
        self.assertGreater(res["plane_tilt_deg"], 1.5)
        self.assertTrue(any("[Place][Ref]" in s for s in logs))

        # Test P-key foreground plane fallback when ~31 deg cam pitch misses directly overhead zone ROI
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg_p, ready_p, state_p = _wallfree_cfg_state((0.36, 0.0))
            drv_p = _FakeDriver()
            drv_p.attach_teach_lock = lambda _s: None
            R_pitch = bfg._tilted_rotation(np.array([0.0, 1.0, 0.0]), math.radians(31.0), 0.0)
            T_teach = np.eye(4, dtype=np.float64)
            T_teach[:3, :3] = R_pitch
            T_teach[:3, 3] = [0.36, 0.0, 0.24]
            drv_p.tcp_pose = T_teach

            class _FgOnlyCam:
                def get_frame(self):
                    return self.get_latest_frame()

                def get_latest_frame(self):
                    T_cam = drv_p.get_tcp_pose() @ T_he
                    # Render only foreground table patch ahead (+0.20 m from zone center), empty at zone center
                    return (
                        np.zeros((shape[0], shape[1], 3), dtype=np.uint8),
                        _render_tilted_noisy_depth(
                            T_cam, K, shape, (0.55, 0.0), 0.022,
                            roi_radius=0.08, noise_mm=1.0, spike_count=0,
                        ),
                    )

            keys = iter([13])
            fake_cv2 = SimpleNamespace(
                FONT_HERSHEY_SIMPLEX=cv2.FONT_HERSHEY_SIMPLEX,
                INTER_AREA=cv2.INTER_AREA,
                putText=lambda *_a, **_k: None,
                resize=lambda img, *_a, **_k: img,
                imshow=lambda *_a, **_k: None,
                waitKey=lambda _ms: next(keys, 27),
            )
            p_logs: list[str] = []
            ops_p = SimpleNamespace(
                stiffen_j1_and_update_ready=lambda *_a, **_k: (None, False),
                mount_free_j1=lambda *_a, **_k: (None, None, 0.0),
                estop_ctx=lambda _s: None,
                move_ready_g=lambda *_a, **_k: True,
                cv2=fake_cv2,
            )
            res_p = teach_drop_zone_key_p(
                state_p,
                wrist_cam=_FgOnlyCam(),
                controller=ctrl,
                grasp_driver=drv_p,
                cfg=cfg_p,
                ready_cfg=ready_p,
                grasp_cfg=cfg_p["grasp_pipeline"]["grasp"],
                need_ready=False,
                j1_soft_active=False,
                j1_teach_session=None,
                q_ready_orig=None,
                ready_override_data=None,
                project_root=tmp_path,
                ops=ops_p,
                K=K,
                T_hand_eye=T_he,
                log=p_logs.append,
            )
            self.assertTrue(res_p["saved"])
            z_saved = state_p.active_zones["mouse_mat"].surface_z_m
            self.assertIsNotNone(z_saved)
            self.assertAlmostEqual(float(z_saved), 0.022, delta=0.005)
            self.assertTrue(any("前景桌面拟合" in s for s in p_logs))

    def test_fail_closed_on_referee_reject_all_and_invalid_config(self) -> None:
        cfg, ready_cfg, state = _wallfree_cfg_state((0.40, -0.10))
        cfg["pick_and_place"]["closed_loop"]["referee_min_table_clear_m"] = 0.045
        state = PlaceSessionState(parse_place_config(cfg))
        grasp_cfg = cfg["grasp_pipeline"]["grasp"]
        zone = state.place_cfg.zones["mouse_mat"]
        shape = (360, 640)
        K = _scaled_gemini_K(0.5)
        T_he = np.load(GRASP_ROOT / "config" / "calibration" / "orbbec_gemini2" / "hand_eye.npz")["T_result"].astype(np.float64)

        ctrl = _FakeArmController(running=True)
        drv = _FakeDriver()

        class _OkCam:
            def get_latest_frame(self):
                T_cam = drv.get_tcp_pose() @ T_he
                return (
                    np.zeros((shape[0], shape[1], 3), dtype=np.uint8),
                    _render_tilted_noisy_depth(T_cam, K, shape, zone.xy_base_m, 0.018, roi_radius=0.12, noise_mm=1.0, spike_count=0),
                )

        ops = SimpleNamespace(
            estop_ctx=lambda _s: None,
            blended_lift_to_pose=lambda _c, d, T_g, **_kw: (setattr(d, "tcp_pose", np.asarray(T_g).copy()) or 0.08),
            pregrasp_ptp=lambda _c, d, T_g, **_kw: (setattr(d, "tcp_pose", np.asarray(T_g).copy()) or True),
            move_ready_g=lambda *_a, **_k: True,
            rotate_j1_to_rad=lambda *_a, **_k: True,
            wait_motion=lambda *_a, **_k: None,
            wait_settle=lambda *_a, **_k: None,
            wait_arm_still=lambda *_a, **_k: None,
            read_arm_joint_positions=lambda c: c._q_target.copy(),
            lift_ik_check=lambda _c: None,
        )
        ctx = PlaceGraspContext(
            final_grasp6d=(0.44, 0.05, 0.032, 0.0, math.radians(45.0), 0.1),
            grasp_tilt_deg=45.0, grasp_z_m=0.032, live_table_z_m=0.0,
            jaw_width_m=0.03, object_length_m=0.05,
        )
        res = execute_place_sequence(
            ctrl, drv, ready_cfg, cfg, grasp_cfg, state, "red block",
            holding_at_grasp=True, table_z_m=0.0, ops=ops,
            wrist_cam=_OkCam(), K=K, T_hand_eye=T_he, wrist_image_shape=shape,
            grasp_context=ctx, log=lambda _s: None,
        )
        self.assertFalse(res["ok"])
        self.assertEqual(res["reason"], "table_clearance")
        self.assertEqual(drv.open_count, 0)
        self.assertTrue(res["returned_ready"])

        bad_cases = [
            {"cell_height_quantile": 0.05},
            {"fit_local_plane": "yes"},
            {"max_plane_tilt_deg": 40.0},
            {"primary_yaw_offsets_deg": []},
            {"referee_min_margin_deg": 60.0},
            {"referee_min_sv": 0.9},
            {"w_twist": -0.2},
        ]
        base_cfg = _load_default_cfg()
        for ov in bad_cases:
            bad = copy.deepcopy(base_cfg)
            bad["pick_and_place"]["closed_loop"].update(ov)
            with self.assertRaises(ValueError, msg=f"expected ValueError for {ov}"):
                parse_place_config(bad)


class TestClosedLoopPlace(unittest.TestCase):
    """Task book 20261128-01 T1-T4 offline verification (real RS URDF C++ core)."""

    _T_HE_NPZ = GRASP_ROOT / "config" / "calibration" / "orbbec_gemini2" / "hand_eye.npz"

    def _closed_env(self):
        cfg, ready_cfg, state = _wallfree_cfg_state()
        zone = state.place_cfg.zones["mouse_mat"]
        T_he = np.load(self._T_HE_NPZ)["T_result"].astype(np.float64)
        shape = (360, 640)
        K = _scaled_gemini_K(0.5)
        grasp_cfg = cfg["grasp_pipeline"]["grasp"]
        ctx = PlaceGraspContext(
            grasp_tilt_deg=65.0, grasp_z_m=0.031, live_table_z_m=0.0,
            jaw_width_m=0.03, object_length_m=0.04,
        )
        return cfg, ready_cfg, state, zone, T_he, shape, K, grasp_cfg, ctx

    @staticmethod
    def _cam_for(drv, T_he, K, shape, zone, *, zero_depth=False):
        class _Cam:
            def get_latest_frame(self):
                if zero_depth:
                    return (
                        np.zeros((shape[0], shape[1], 3), dtype=np.uint8),
                        np.zeros((shape[0], shape[1]), dtype=np.uint16),
                    )
                T_cam = drv.get_tcp_pose() @ T_he
                return (
                    np.zeros((shape[0], shape[1], 3), dtype=np.uint8),
                    _render_depth_scene(
                        T_cam, K, shape, zone.xy_base_m, 0.018,
                        roi_radius=zone.exclude_radius_m,
                    ),
                )
        return _Cam()

    @staticmethod
    def _ops(events, blended_fn, ptp_fn):
        return SimpleNamespace(
            estop_ctx=lambda _s: None,
            blended_lift_to_pose=blended_fn,
            pregrasp_ptp=ptp_fn,
            move_ready_g=lambda *_a, **_k: events.append(("move_ready_g",)) or True,
            rotate_j1_to_rad=lambda *_a, **_k: True,
            wait_motion=lambda *_a, **_k: None,
            wait_settle=lambda *_a, **_k: None,
            wait_arm_still=lambda *_a, **_k: None,
            read_arm_joint_positions=lambda _c: np.zeros(6, dtype=np.float64),
            ik_check=lambda _T, _s: np.zeros(6, dtype=np.float64),
            lift_ik_check=lambda _c: None,
        )

    def test_152727_margin_alignment_and_blended_observe_carry(self) -> None:
        self.assertTrue(cppb.is_available(), "C++ IkPlannerCore must be available in rebot env")
        cfg, _ready, state = _wallfree_cfg_state()
        zone = DropZone(
            name="right_tray", xy_base_m=(0.265, -0.303),
            tray_wall_m=0.035, tray_bottom_m=0.005, exclude_radius_m=0.13,
            grid_shape=(2, 2), slot_spacing_m=0.055, yaw_rad=0.0,
            source="static", surface_z_m=-0.008,
        )
        grasp6d = (
            0.649364929778927, -0.21771566160285177, 0.03385916232215955,
            -6.852781088917027e-17, 0.4363323129985825, 0.12537758752122552,
        )
        q_grasp = tuple(math.radians(v) for v in (
            26.923553163287632, 152.73795860873483, 112.39616536436843,
            10.954739373905847, 30.54452858593154, 15.971621625302536,
        ))
        K = np.array([
            [407.8253479003906, 0.0, 424.1702880859375],
            [0.0, 408.0997314453125, 239.77317810058594],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        T_he = np.array([
            [-0.016887837090889368, -0.5223324039617205, 0.8525747244259365, -0.10663402770836916],
            [-0.9974902275461996, 0.06744187575834126, 0.02156013320986566, 0.004580626320459197],
            [-0.06876079484868008, -0.8500708518504598, -0.522160415893441, 0.10913601837754922],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=np.float64)
        ctrl = _FakeArmController(running=True)
        planner = cppb.build_planner(ctrl, math.radians(10.0))
        tilt = grasp_tilt_from_pose6d(grasp6d)
        self.assertIsNotNone(tilt)
        open_xy = retargeted_open_xy_from_pose6d(grasp6d, zone.xy_base_m, yaw_offset_rad=zone.yaw_rad)
        obs = solve_place_observe_candidates(
            zone, surface_z_m=-0.008, grasp_tilt_deg=float(tilt),
            T_hand_eye=T_he, K=K, image_shape=(360, 640), place_cfg=state.place_cfg,
            open_xy_m=open_xy, q_grasp=q_grasp, final_grasp6d=grasp6d,
            cpp_planner=planner,
        )
        self.assertTrue(obs)
        top = obs[0]
        self.assertIsNotNone(top.q_ik, "unified 10 deg ruler must keep a feasible observe candidate on top")
        q_obs = np.asarray(top.q_ik, dtype=np.float64)
        lo = np.asarray(ctrl._model.lowerPositionLimit[:6], dtype=np.float64)
        hi = np.asarray(ctrl._model.upperPositionLimit[:6], dtype=np.float64)
        j2_margin_deg = math.degrees(min(float(q_obs[1] - lo[1]), float(hi[1] - q_obs[1])))
        self.assertGreaterEqual(j2_margin_deg, 10.0 - 1e-6)
        self.assertGreaterEqual(float(planner.margin_deg(q_obs)), 10.0 - 1e-6)

        bun = gflow._controller_cpp_planner_bundle(ctrl, cfg, table_z_m=0.0)
        self.assertIsNotNone(bun)
        from utils.smooth_motion import _as_joint_vel_limits

        mcfg = (((cfg.get("grasp_pipeline") or {}).get("grasp") or {}).get("ik_candidates") or {}).get("motion") or {}
        caps = _as_joint_vel_limits(gflow.get_max_joint_vel(cfg), 6) * float(state.place_cfg.carry_vel_scale)
        max_step = math.radians(float(mcfg.get("max_joint_step_deg", 1.0)))
        lcfg = gflow._cpp_traj_cfg(
            bun,
            pregrasp_offset_m=max(0.055, float(zone.tray_wall_m) + 0.030),
            max_vel=caps, max_acc=float(mcfg.get("max_joint_acc", 4.0)),
            max_step_rad=max(max_step, float(np.max(caps)) * 0.01 * 1.05),
        )
        lcfg["min_lift_m"] = max(0.050, float(zone.tray_wall_m) + 0.025)
        res = bun["core"].plan_blended_lift_return(
            np.asarray(top.T_tcp, dtype=np.float64),
            np.asarray(q_grasp, dtype=np.float64),
            q_obs, lcfg,
        )
        self.assertTrue(res.get("ok"), res.get("reason"))
        self.assertGreater(float(res.get("dz_lift_m", 0.0)), 0.0)

    def test_observe_carry_tries_next_candidate_and_move_to_traj_fallback(self) -> None:
        cfg, ready_cfg, state0, zone, T_he, shape, K, grasp_cfg, ctx = self._closed_env()

        def _run(ctrl, drv, events, blended_fn, ptp_fn, cam=None):
            return execute_place_sequence(
                ctrl, drv, ready_cfg, cfg, grasp_cfg, PlaceSessionState(state0.place_cfg),
                "green block", holding_at_grasp=True, table_z_m=0.0,
                ops=self._ops(events, blended_fn, ptp_fn),
                wrist_cam=cam or self._cam_for(drv, T_he, K, shape, zone),
                K=K, T_hand_eye=T_he, wrist_image_shape=shape,
                grasp_context=ctx, log=lambda _s: None,
            )

        # Case A: blended direct carry misses candidate #1, hits #2 — no retreat, no PTP.
        ctrl_a, drv_a = _FakeArmController(running=True), _FakeDriver()
        events_a: list[tuple] = []
        obs_blend_a = {"n": 0}

        def _blended_a(_c, d, T_goal, **kw):
            tag = kw.get("trace_tag")
            events_a.append(("blended", tag))
            if tag == "place_observe_carry_blended":
                obs_blend_a["n"] += 1
                if obs_blend_a["n"] == 1:
                    return None
            d.tcp_pose = np.asarray(T_goal, dtype=np.float64).copy()
            return 0.08

        def _ptp_a(_c, d, T_goal, **kw):
            events_a.append(("ptp", str(kw.get("label", ""))))
            d.tcp_pose = np.asarray(T_goal, dtype=np.float64).copy()
            return True

        res_a = _run(ctrl_a, drv_a, events_a, _blended_a, _ptp_a)
        self.assertTrue(res_a["ok"], res_a)
        self.assertEqual(obs_blend_a["n"], 2)
        self.assertFalse(any(e[0] == "ptp" and str(e[1]).startswith("place-observe") for e in events_a))
        self.assertFalse(any(e[0] == "move_ready_g" for e in events_a))
        self.assertEqual(drv_a.open_count, 1)

        # Case B: every blended observe fails -> retreat to ready -> PTP hits candidate #2.
        ctrl_b, drv_b = _FakeArmController(running=True), _FakeDriver()
        events_b: list[tuple] = []
        obs_blend_b = {"n": 0}
        ptp_obs_b = {"n": 0}

        def _blended_b(_c, d, T_goal, **kw):
            tag = kw.get("trace_tag")
            events_b.append(("blended", tag))
            if tag == "place_observe_carry_blended":
                obs_blend_b["n"] += 1
                return None
            if tag == "place_abort_return_blended":
                return None
            d.tcp_pose = np.asarray(T_goal, dtype=np.float64).copy()
            return 0.08

        def _ptp_b(_c, d, T_goal, **kw):
            label = str(kw.get("label", ""))
            events_b.append(("ptp", label))
            if label.startswith("place-observe"):
                ptp_obs_b["n"] += 1
                if ptp_obs_b["n"] == 1:
                    return False
            d.tcp_pose = np.asarray(T_goal, dtype=np.float64).copy()
            return True

        res_b = _run(ctrl_b, drv_b, events_b, _blended_b, _ptp_b)
        self.assertTrue(res_b["ok"], res_b)
        self.assertGreaterEqual(obs_blend_b["n"], 2)
        self.assertEqual(ptp_obs_b["n"], 2)
        idx_mrg = events_b.index(("move_ready_g",))
        idx_ptp_obs = next(i for i, e in enumerate(events_b) if e[0] == "ptp" and str(e[1]).startswith("place-observe"))
        self.assertLess(idx_mrg, idx_ptp_obs)
        self.assertEqual(drv_b.open_count, 1)

        # Case C: every PTP observe fails -> Cartesian move_to_traj fallback completes the carry.
        ctrl_c, drv_c = _FakeArmController(running=True), _FakeDriver()
        events_c: list[tuple] = []
        obs_blend_c = {"n": 0}
        ptp_obs_c = {"n": 0}
        orig_move = ctrl_c.move_to_traj

        def _move_traj_c(x, y, z, roll=0.0, pitch=0.0, yaw=0.0, duration=2.0):
            ok = orig_move(x, y, z, roll=roll, pitch=pitch, yaw=yaw, duration=duration)
            events_c.append(("move_traj", float(x), float(y), float(z)))
            if ok:
                drv_c.tcp_pose = pose6d_to_mat4(float(x), float(y), float(z), float(roll), float(pitch), float(yaw))
            return ok

        ctrl_c.move_to_traj = _move_traj_c

        def _blended_c(_c, d, T_goal, **kw):
            tag = kw.get("trace_tag")
            events_c.append(("blended", tag))
            if tag == "place_observe_carry_blended":
                obs_blend_c["n"] += 1
                return None
            if tag == "place_abort_return_blended":
                return None
            d.tcp_pose = np.asarray(T_goal, dtype=np.float64).copy()
            return 0.08

        def _ptp_c(_c, d, T_goal, **kw):
            label = str(kw.get("label", ""))
            events_c.append(("ptp", label))
            if label.startswith("place-observe"):
                ptp_obs_c["n"] += 1
                return False
            d.tcp_pose = np.asarray(T_goal, dtype=np.float64).copy()
            return True

        res_c = _run(ctrl_c, drv_c, events_c, _blended_c, _ptp_c)
        self.assertTrue(res_c["ok"], res_c)
        self.assertEqual(ptp_obs_c["n"], obs_blend_c["n"])
        self.assertGreaterEqual(ptp_obs_c["n"], 2)
        self.assertTrue(any(e[0] == "move_traj" for e in events_c))
        self.assertEqual(drv_c.open_count, 1)

    def test_abort_state_machine_no_duplicate_return_from_ready_and_smooth_from_observe(self) -> None:
        cfg, ready_cfg, state0, zone, T_he, shape, K, grasp_cfg, ctx = self._closed_env()

        def _run(ctrl, drv, events, blended_fn, ptp_fn, cam, hold, ctx_in):
            return execute_place_sequence(
                ctrl, drv, ready_cfg, cfg, grasp_cfg, PlaceSessionState(state0.place_cfg),
                "green block", holding_at_grasp=hold, table_z_m=0.0,
                ops=self._ops(events, blended_fn, ptp_fn),
                wrist_cam=cam, K=K, T_hand_eye=T_he, wrist_image_shape=shape,
                grasp_context=ctx_in, log=lambda _s: None,
            )

        def _ok_blended(events):
            def _fn(_c, d, T_goal, **kw):
                events.append(("blended", kw.get("trace_tag")))
                d.tcp_pose = np.asarray(T_goal, dtype=np.float64).copy()
                return 0.08
            return _fn

        def _ok_ptp(events):
            def _fn(_c, d, T_goal, **kw):
                events.append(("ptp", str(kw.get("label", ""))))
                d.tcp_pose = np.asarray(T_goal, dtype=np.float64).copy()
                return True
            return _fn

        # Case 1: abort while already at ready (nothing held) -> zero return motion, no duplicate lift.
        ctrl1, drv1 = _FakeArmController(running=True), _FakeDriver()
        events1: list[tuple] = []
        ctx_missing = PlaceGraspContext(
            grasp_tilt_deg=65.0, grasp_z_m=None, live_table_z_m=None,
            jaw_width_m=0.03, object_length_m=0.04,
        )
        res1 = _run(
            ctrl1, drv1, events1, _ok_blended(events1), _ok_ptp(events1),
            self._cam_for(drv1, T_he, K, shape, zone), False, ctx_missing,
        )
        self.assertFalse(res1["ok"])
        self.assertEqual(res1["reason"], "missing_grasp_height")
        self.assertTrue(res1["returned_ready"])
        self.assertFalse(res1["held_low"])
        self.assertEqual(drv1.open_count, 0)
        self.assertFalse(any(e[0] in ("blended", "ptp", "move_ready_g") for e in events1))

        # Case 2: abort at observe_high -> smooth move_ready_g, never the 80 mm lift-and-blend.
        ctrl2, drv2 = _FakeArmController(running=True), _FakeDriver()
        events2: list[tuple] = []
        res2 = _run(
            ctrl2, drv2, events2, _ok_blended(events2), _ok_ptp(events2),
            self._cam_for(drv2, T_he, K, shape, zone, zero_depth=True), True, ctx,
        )
        self.assertFalse(res2["ok"])
        self.assertEqual(res2["reason"], "observe_depth_invalid")
        self.assertTrue(res2["returned_ready"])
        self.assertFalse(res2["held_low"])
        self.assertEqual(drv2.open_count, 0)
        self.assertTrue(any(e[0] == "move_ready_g" for e in events2))
        self.assertFalse(any(e[:2] == ("blended", "place_abort_return_blended") for e in events2))

        # Case 3: abort at grasp_low -> safe lift-and-blend return to ready, gripper stays closed.
        ctrl3, drv3 = _FakeArmController(running=True), _FakeDriver()
        events3: list[tuple] = []
        res3 = _run(
            ctrl3, drv3, events3, _ok_blended(events3), _ok_ptp(events3),
            self._cam_for(drv3, T_he, K, shape, zone), True, ctx_missing,
        )
        self.assertFalse(res3["ok"])
        self.assertEqual(res3["reason"], "missing_grasp_height")
        self.assertTrue(res3["returned_ready"])
        self.assertFalse(res3["held_low"])
        self.assertEqual(drv3.open_count, 0)
        self.assertTrue(any(e[:2] == ("blended", "place_abort_return_blended") for e in events3))
        self.assertFalse(any(e[0] == "move_ready_g" for e in events3))

    def test_multi_yaw_outward_branch_priority_without_blind_flip(self) -> None:
        from utils import place_plan as place_plan_mod

        cfg, _ready, state = _wallfree_cfg_state((0.43, 0.0))
        zone = state.place_cfg.zones["mouse_mat"]
        K = _scaled_gemini_K(0.5)
        shape = (360, 640)
        T_cam = _orthographic_wrist_cam_pose(zone.xy_base_m, 0.018, cam_h=0.40)
        depth = _render_tilted_noisy_depth(
            T_cam, K, shape, zone.xy_base_m, 0.018,
            roi_radius=0.12, noise_mm=1.0, spike_count=0,
        )
        open_xy = (0.0, 1.0)
        dec = analyze_place_depth_multi_yaw(
            depth, K, T_cam, zone,
            place_cfg=state.place_cfg,
            preferred_xy_m=zone.xy_base_m,
            grasp_tilt_deg=65.0,
            jaw_width_m=0.03, object_length_m=0.04,
            surface_hint_z_m=0.018,
            open_xy_m=open_xy,
            max_candidates=24,
        )
        self.assertTrue(dec.ok, dec.reason)
        self.assertGreaterEqual(len(dec.candidates), 4)

        center_xy = np.asarray(zone.xy_base_m, dtype=np.float64)
        radial_ret, _az, len_0, _op = place_plan_mod._resolve_ref_axes(center_xy, zone, open_xy)

        def _dot(yaw_rad: float) -> float:
            r = float(yaw_rad)
            lx = math.cos(r) * float(len_0[0]) - math.sin(r) * float(len_0[1])
            ly = math.sin(r) * float(len_0[0]) + math.cos(r) * float(len_0[1])
            return float(lx * radial_ret[0] + ly * radial_ret[1])

        dots = [_dot(float(c.yaw_rad)) for c in dec.candidates]
        self.assertTrue(any(d >= -0.25 for d in dots), "outward branches must survive truncation")
        self.assertTrue(any(d < -0.25 for d in dots), "inward branches must remain evaluated")
        seen_inward = False
        for d in dots:
            if d < -0.25:
                seen_inward = True
            elif seen_inward:
                self.fail("an inward no_ik-prone branch outranked an outward branch")

        grasp6d = (0.40, 0.0, 0.033, 0.0, math.radians(25.0), 0.0)
        ctx = PlaceGraspContext(
            final_grasp6d=grasp6d, grasp_tilt_deg=65.0, grasp_z_m=0.033,
            live_table_z_m=0.0, jaw_width_m=0.03, object_length_m=0.04,
        )
        plan, stats = select_best_place_plan(
            zone, 0, dec,
            table_z_m=0.0, place_cfg=state.place_cfg,
            grasp_cfg=cfg["grasp_pipeline"]["grasp"],
            grasp_context=ctx, q_obs=np.zeros(6, dtype=np.float64),
            cpp_planner=None, ik_check=lambda _T, _s: np.zeros(6, dtype=np.float64),
            T_hand_eye=None, R_obj_in_tcp=np.eye(3, dtype=np.float64),
            open_xy_0=open_xy,
        )
        self.assertIsNotNone(plan, stats)
        self.assertTrue(plan.ok)
        # retract_asym=True -> exactly one yaw test per surface candidate: no blind +180 deg flip.
        self.assertEqual(int(stats["checked"]), len(dec.candidates))
        self.assertTrue(any(
            abs(((float(plan.yaw_rad) - float(c.yaw_rad) + math.pi) % (2.0 * math.pi)) - math.pi) < 1e-6
            for c in dec.candidates
        ))
        self.assertIsNotNone(plan.T_retract)


class TestPlaceRunRecord(unittest.TestCase):
    """Task book 20261201-01 Phase 0 (T0.1/T0.2/T0.4) — trace marks & Log/place."""

    @staticmethod
    def _attach_trace(drv: _FakeDriver, *, enabled: bool = True) -> list[tuple[str, dict]]:
        marks: list[tuple[str, dict]] = []
        drv._trace = SimpleNamespace(
            enabled=enabled,
            mark=lambda seg, **meta: marks.append((str(seg), dict(meta))),
        )
        return marks

    @staticmethod
    def _ok_blended(events: list[tuple]):
        def _fn(_c, d, T_goal, **kw):
            events.append(("blended", kw.get("trace_tag")))
            d.tcp_pose = np.asarray(T_goal, dtype=np.float64).copy()
            return 0.08
        return _fn

    @staticmethod
    def _ok_ptp(events: list[tuple]):
        def _fn(_c, d, T_goal, **kw):
            events.append(("ptp", str(kw.get("label", ""))))
            d.tcp_pose = np.asarray(T_goal, dtype=np.float64).copy()
            return True
        return _fn

    @staticmethod
    def _run_dirs(root: Path) -> list[Path]:
        place_root = root / "Log" / "place"
        if not place_root.is_dir():
            return []
        return sorted(p for p in place_root.iterdir() if p.is_dir())

    def test_zero_depth_and_none_depth_record_stages_and_images(self) -> None:
        env = TestClosedLoopPlace()
        cfg, ready_cfg, state0, zone, T_he, shape, K, grasp_cfg, ctx = env._closed_env()

        # 1a: zero_depth=True -> observe_decision + observe_depth_invalid + observe_depth_mm.png exists
        with tempfile.TemporaryDirectory() as tmp1:
            tmp_path1 = Path(tmp1)
            ctrl1, drv1 = _FakeArmController(running=True), _FakeDriver()
            marks1 = self._attach_trace(drv1, enabled=True)
            events1: list[tuple] = []
            ops1 = env._ops(events1, self._ok_blended(events1), self._ok_ptp(events1))
            ops1.project_root = tmp_path1
            res1 = execute_place_sequence(
                ctrl1, drv1, ready_cfg, cfg, grasp_cfg, PlaceSessionState(state0.place_cfg),
                "green block", holding_at_grasp=True, table_z_m=0.0, ops=ops1,
                wrist_cam=env._cam_for(drv1, T_he, K, shape, zone, zero_depth=True),
                K=K, T_hand_eye=T_he, wrist_image_shape=shape,
                grasp_context=ctx, log=lambda _s: None,
            )
            self.assertFalse(res1["ok"])
            self.assertEqual(res1["reason"], "observe_depth_invalid")
            self.assertEqual(res1["stage"], "observe_decision")
            self.assertEqual(drv1.open_count, 0)
            aborts1 = [m for seg, m in marks1 if seg == "place_abort"]
            self.assertEqual(len(aborts1), 1)
            self.assertEqual(aborts1[0]["reason"], "observe_depth_invalid")
            self.assertEqual(aborts1[0]["stage"], "observe_decision")
            self.assertEqual(aborts1[0]["arm_state"], "observe_high")
            dirs1 = self._run_dirs(tmp_path1)
            self.assertEqual(len(dirs1), 1)
            info1 = json.loads((dirs1[0] / "info.json").read_text(encoding="utf-8"))
            self.assertEqual(info1["result"]["stage"], "observe_decision")
            self.assertEqual(info1["result"]["reason"], "observe_depth_invalid")
            self.assertTrue((dirs1[0] / "observe_depth_mm.png").is_file())

        # 1b: depth=None -> observe_capture + observe_depth_mm.png does NOT exist
        with tempfile.TemporaryDirectory() as tmp2:
            tmp_path2 = Path(tmp2)
            ctrl2, drv2 = _FakeArmController(running=True), _FakeDriver()
            marks2 = self._attach_trace(drv2, enabled=True)
            events2: list[tuple] = []
            ops2 = env._ops(events2, self._ok_blended(events2), self._ok_ptp(events2))
            ops2.project_root = tmp_path2
            cam_none = SimpleNamespace(
                get_latest_frame=lambda: (np.zeros((shape[0], shape[1], 3), dtype=np.uint8), None),
            )
            res2 = execute_place_sequence(
                ctrl2, drv2, ready_cfg, cfg, grasp_cfg, PlaceSessionState(state0.place_cfg),
                "green block", holding_at_grasp=True, table_z_m=0.0, ops=ops2,
                wrist_cam=cam_none, K=K, T_hand_eye=T_he, wrist_image_shape=shape,
                grasp_context=ctx, log=lambda _s: None,
            )
            self.assertFalse(res2["ok"])
            self.assertEqual(res2["reason"], "observe_depth_invalid")
            self.assertEqual(res2["stage"], "observe_capture")
            self.assertEqual(drv2.open_count, 0)
            dirs2 = self._run_dirs(tmp_path2)
            self.assertEqual(len(dirs2), 1)
            info2 = json.loads((dirs2[0] / "info.json").read_text(encoding="utf-8"))
            self.assertEqual(info2["result"]["stage"], "observe_capture")
            self.assertFalse((dirs2[0] / "observe_depth_mm.png").exists())
            self.assertTrue(any(seg == "place_abort" and m["stage"] == "observe_capture" for seg, m in marks2))

    def test_success_records_all_stages_referee_and_marks(self) -> None:
        env = TestClosedLoopPlace()
        cfg, ready_cfg, state0, zone, T_he, shape, K, grasp_cfg, ctx = env._closed_env()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ctrl, drv = _FakeArmController(running=True), _FakeDriver()
            marks = self._attach_trace(drv, enabled=True)
            events: list[tuple] = []
            ops = env._ops(events, self._ok_blended(events), self._ok_ptp(events))
            ops.project_root = tmp_path
            res = execute_place_sequence(
                ctrl, drv, ready_cfg, cfg, grasp_cfg, PlaceSessionState(state0.place_cfg),
                "green block", holding_at_grasp=True, table_z_m=0.0, ops=ops,
                wrist_cam=env._cam_for(drv, T_he, K, shape, zone, zero_depth=False),
                K=K, T_hand_eye=T_he, wrist_image_shape=shape,
                grasp_context=ctx, log=lambda _s: None,
            )
            self.assertTrue(res["ok"], res)
            self.assertEqual(drv.open_count, 1)
            dirs = self._run_dirs(tmp_path)
            self.assertEqual(len(dirs), 1)
            info = json.loads((dirs[0] / "info.json").read_text(encoding="utf-8"))
            stages = [s["stage"] for s in info["stages"]]
            expected_prefix = [
                "context", "observe_plan", "observe_carry", "observe_capture",
                "observe_decision", "place_plan", "transfer", "descend", "release",
            ]
            for st in expected_prefix:
                self.assertIn(st, stages)
            self.assertEqual(stages[-1], "exit")
            self.assertEqual(stages.index("observe_plan"), 1)
            self.assertIsNotNone(info["referee"]["win"])
            self.assertTrue(info["result"]["ok"])
            self.assertEqual([seg for seg, _ in marks].count("place_observe_decision"), 1)
            self.assertEqual([seg for seg, _ in marks].count("place_referee"), 1)
            self.assertTrue((dirs[0] / "observe_color.png").is_file())
            self.assertTrue((dirs[0] / "observe_depth_mm.png").is_file())

    def test_direct_abort_returns_include_stage_and_place_abort_mark(self) -> None:
        env = TestClosedLoopPlace()
        cfg, ready_cfg, state0, zone, T_he, shape, K, grasp_cfg, ctx = env._closed_env()

        # observe_carry_retreat_failed
        with tempfile.TemporaryDirectory() as tmp1:
            tmp_path1 = Path(tmp1)
            ctrl1 = _FakeArmController(running=True)
            ctrl1.move_traj_ok = False
            drv1 = _FakeDriver()
            marks1 = self._attach_trace(drv1, enabled=True)
            events1: list[tuple] = []
            ops1 = env._ops(events1, lambda *_a, **_k: None, self._ok_ptp(events1))
            ops1.lift_ik_check = lambda _c: (np.zeros(6), np.ones(6))
            ops1.feasible_lift6d = lambda *_a: (0.28, -0.18, 0.12, 0.0, 1.2, -0.5)
            ops1.project_root = tmp_path1
            res1 = execute_place_sequence(
                ctrl1, drv1, ready_cfg, cfg, grasp_cfg, PlaceSessionState(state0.place_cfg),
                "green block", holding_at_grasp=True, table_z_m=0.0, ops=ops1,
                wrist_cam=env._cam_for(drv1, T_he, K, shape, zone),
                K=K, T_hand_eye=T_he, wrist_image_shape=shape,
                grasp_context=ctx, log=lambda _s: None,
            )
            self.assertFalse(res1["ok"])
            self.assertEqual(res1["reason"], "observe_carry_retreat_failed")
            self.assertEqual(res1["stage"], "observe_carry")
            ab1 = [m for seg, m in marks1 if seg == "place_abort"]
            self.assertEqual(len(ab1), 1)
            self.assertEqual(ab1[0]["stage"], "observe_carry")
            self.assertEqual(ab1[0]["reason"], "observe_carry_retreat_failed")

        # place_exit_failed
        with tempfile.TemporaryDirectory() as tmp2:
            tmp_path2 = Path(tmp2)
            ctrl2 = _FakeArmController(running=True)
            ctrl2.move_traj_ok = False
            drv2 = _FakeDriver()
            marks2 = self._attach_trace(drv2, enabled=True)
            events2: list[tuple] = []

            def _blended_no_exit(_c, d, T_goal, **kw):
                tag = kw.get("trace_tag")
                events2.append(("blended", tag))
                if tag == "place_exit_blended":
                    return None
                d.tcp_pose = np.asarray(T_goal, dtype=np.float64).copy()
                return 0.08

            ops2 = env._ops(events2, _blended_no_exit, self._ok_ptp(events2))
            ops2.project_root = tmp_path2
            res2 = execute_place_sequence(
                ctrl2, drv2, ready_cfg, cfg, grasp_cfg, PlaceSessionState(state0.place_cfg),
                "green block", holding_at_grasp=True, table_z_m=0.0, ops=ops2,
                wrist_cam=env._cam_for(drv2, T_he, K, shape, zone),
                K=K, T_hand_eye=T_he, wrist_image_shape=shape,
                grasp_context=ctx, log=lambda _s: None,
            )
            self.assertFalse(res2["ok"])
            self.assertEqual(res2["reason"], "place_exit_failed")
            self.assertEqual(res2["stage"], "exit")
            ab2 = [m for seg, m in marks2 if seg == "place_abort"]
            self.assertEqual(len(ab2), 1)
            self.assertEqual(ab2[0]["stage"], "exit")
            self.assertEqual(ab2[0]["reason"], "place_exit_failed")

    def test_trace_disabled_gate_creates_no_log_dir_or_marks(self) -> None:
        env = TestClosedLoopPlace()
        cfg, ready_cfg, state0, zone, T_he, shape, K, grasp_cfg, ctx = env._closed_env()
        cfg["robot"]["motion_trace"]["enabled"] = True

        for attach_disabled in (False, True):
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                ctrl, drv = _FakeArmController(running=True), _FakeDriver()
                marks: list = []
                if attach_disabled:
                    marks = self._attach_trace(drv, enabled=False)
                events: list[tuple] = []
                ops = env._ops(events, self._ok_blended(events), self._ok_ptp(events))
                ops.project_root = tmp_path
                res = execute_place_sequence(
                    ctrl, drv, ready_cfg, cfg, grasp_cfg, PlaceSessionState(state0.place_cfg),
                    "green block", holding_at_grasp=True, table_z_m=0.0, ops=ops,
                    wrist_cam=env._cam_for(drv, T_he, K, shape, zone),
                    K=K, T_hand_eye=T_he, wrist_image_shape=shape,
                    grasp_context=ctx, log=lambda _s: None,
                )
                self.assertTrue(res["ok"])
                self.assertFalse((tmp_path / "Log" / "place").exists())
                self.assertEqual(marks, [])

    def test_recorder_io_failure_never_breaks_place_result(self) -> None:
        env = TestClosedLoopPlace()
        cfg, ready_cfg, state0, zone, T_he, shape, K, grasp_cfg, ctx = env._closed_env()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            place_root = tmp_path / "Log" / "place"
            place_root.mkdir(parents=True)
            os.chmod(place_root, 0o555)
            try:
                ctrl, drv = _FakeArmController(running=True), _FakeDriver()
                self._attach_trace(drv, enabled=True)
                events: list[tuple] = []
                ops = env._ops(events, self._ok_blended(events), self._ok_ptp(events))
                ops.project_root = tmp_path
                logs: list[str] = []
                res = execute_place_sequence(
                    ctrl, drv, ready_cfg, cfg, grasp_cfg, PlaceSessionState(state0.place_cfg),
                    "green block", holding_at_grasp=True, table_z_m=0.0, ops=ops,
                    wrist_cam=env._cam_for(drv, T_he, K, shape, zone),
                    K=K, T_hand_eye=T_he, wrist_image_shape=shape,
                    grasp_context=ctx, log=logs.append,
                )
                self.assertTrue(res["ok"])
                self.assertEqual(drv.open_count, 1)
                self.assertTrue(any("[Place][WARN]" in s for s in logs))
            finally:
                os.chmod(place_root, 0o755)


if __name__ == "__main__":
    unittest.main()
