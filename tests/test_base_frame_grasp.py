"""Offline tests for reBot-DevArm-Grasp utils/base_frame_grasp.py (T1/T2).

Synthetic ray-box depth renders of a known box on the table, using the REAL
hand_eye.npz + intrinsics.npz + ready pose — no hardware needed.

Run: python -m unittest tests/test_base_frame_grasp.py
"""

import importlib.util
import math
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
GRASP_ROOT = REPO_ROOT / "reference" / "reBot-DevArm-Grasp"
sys.path.insert(0, str(GRASP_ROOT))

from utils.base_frame_grasp import (  # noqa: E402
    build_base_frame_grasp,
    measure_top_surface_base,
)
from utils.ordinary_grasp import estimate_grasps, select_best_grasp  # noqa: E402
from utils.transforms import (  # noqa: E402
    pose6d_to_mat4,
    rotation_matrix_to_euler_zyx,
    transform_grasp_pose_to_base,
)

spec = importlib.util.spec_from_file_location("grasp_main_bf", GRASP_ROOT / "scripts" / "main.py")
grasp_main = importlib.util.module_from_spec(spec)
spec.loader.exec_module(grasp_main)

# --- real calibration assets -------------------------------------------------
CAL_DIR = GRASP_ROOT / "config" / "calibration" / "orbbec_gemini2"
K = np.load(str(CAL_DIR / "intrinsics.npz"))["camera_matrix"].astype(np.float64)
T_HAND_EYE = np.load(str(CAL_DIR / "hand_eye.npz"))["T_result"].astype(np.float64)
READY = {"x": 0.212132, "y": -0.212132, "z": 0.3, "roll": 0.0, "pitch": 0.7, "yaw": -0.7853981634}
_COMP = np.eye(4)
_COMP[2, 3] = -0.01  # hand_eye_compensation_m.z from default.yaml
T_CAM2BASE = _COMP @ pose6d_to_mat4(READY["x"], READY["y"], READY["z"], READY["roll"], READY["pitch"], READY["yaw"]) @ T_HAND_EYE

INS, PRE = 0.026, 0.08
AZ = math.radians(-45.0)  # reach direction of the ready pose
BOX = (0.08, 0.04, 0.03)  # 80 x 40 x 30 mm, long axis = local x
BOX_YAW = math.radians(30.0)


# --- synthetic depth render ---------------------------------------------------
def render_box(K_, T_c2b, center, size, yaw, shape=(720, 1280)):
    """Ray-box intersection per pixel -> (depth uint16 mm, mask uint8)."""
    h, w = shape
    fx, fy, cx, cy = K_[0, 0], K_[1, 1], K_[0, 2], K_[1, 2]
    u = np.arange(w, dtype=np.float64)
    v = np.arange(h, dtype=np.float64)
    dx = (u[None, :] - cx) / fx
    dy = (v[:, None] - cy) / fy
    d_cam = np.stack([np.broadcast_to(dx, (h, w)),
                      np.broadcast_to(dy, (h, w)),
                      np.ones((h, w))], -1)
    R = T_c2b[:3, :3]
    o = T_c2b[:3, 3]
    d_b = d_cam @ R.T
    cyw, syw = math.cos(-yaw), math.sin(-yaw)
    Rz = np.array([[cyw, -syw], [syw, cyw]])
    d_l = np.concatenate([d_b[..., :2] @ Rz.T, d_b[..., 2:3]], -1)
    o_l2 = Rz @ (o[:2] - center[:2])
    o_l = np.array([o_l2[0], o_l2[1], o[2] - center[2]])
    half = np.asarray(size) / 2.0
    with np.errstate(divide="ignore"):
        t1 = (-half - o_l) / d_l
        t2 = (half - o_l) / d_l
    tlo = np.minimum(t1, t2)
    thi = np.maximum(t1, t2)
    for a in range(3):
        dz = np.abs(d_l[..., a]) < 1e-12
        out = dz & ((o_l[a] < -half[a]) | (o_l[a] > half[a]))
        tlo[..., a] = np.where(out, np.inf, np.where(dz, -np.inf, tlo[..., a]))
        thi[..., a] = np.where(out, -np.inf, np.where(dz, np.inf, thi[..., a]))
    tn = tlo.max(-1)
    tf = thi.min(-1)
    hit = (tf >= tn) & (tf > 0)
    t = np.where(tn > 0, tn, tf)
    return np.where(hit, t * 1000.0, 0.0).astype(np.uint16), hit.astype(np.uint8)


class _T:
    """Tensor shim (cpu().numpy() chain used by ordinary_grasp helpers)."""

    def __init__(self, a):
        self.a = np.asarray(a)

    def cpu(self):
        return self

    def numpy(self):
        return self.a

    def detach(self):
        return self


class FakeResult:
    """Minimal ultralytics Result stand-in: masks + boxes only."""

    def __init__(self, mask):
        self.names = {0: "red cube"}
        self.obb = None
        self.orig_shape = mask.shape
        self.boxes = [type("B", (), {
            "xyxy": [_T([0, 0, mask.shape[1], mask.shape[0]])],
            "cls": [0],
            "conf": [0.9],
        })()]
        self.masks = type("M", (), {"data": [_T(mask.astype(np.float32))]})()


def box_at(reach_m, z_top=0.03):
    return np.array([reach_m * math.cos(AZ), reach_m * math.sin(AZ), z_top - BOX[2] / 2.0])


def estimate_best(depth, mask):
    grasps = estimate_grasps([FakeResult(mask)], depth, K.astype(np.float32), depth_quantile=0.5)
    return select_best_grasp(grasps)


def run_new_path(depth, mask, approach_mode, measure_mode="top_surface", **kw):
    best = estimate_best(depth, mask)
    assert best is not None and best.is_valid
    opts = dict(
        approach_mode=approach_mode,
        measure_mode=measure_mode,
        ready_pitch_rad=READY["pitch"],
        pregrasp_offset_m=PRE,
        insertion_depth_m=INS,
        table_z_m=0.0,
        min_base_z_m=-0.01,
        fingertip_clearance_m=0.005,
    )
    opts.update(kw)
    return build_base_frame_grasp(best, depth, K, T_CAM2BASE, **opts), best


def run_legacy(depth, mask):
    best = estimate_best(depth, mask)
    return transform_grasp_pose_to_base(best.position, best.tcp_rotation, T_CAM2BASE, PRE, insertion_depth_m=INS)


def xy_err_mm(pose6d, center):
    return np.linalg.norm(np.asarray(pose6d[:2]) - center[:2]) * 1000.0


class AcceptanceTests(unittest.TestCase):
    """T1 acceptance: synthetic box at near/mid/far, new path <=3mm and
    distance-independent; legacy path reproduces the growing bias."""

    REACHES = (0.30, 0.45, 0.60)

    def setUp(self):
        self.renders = {}
        for r in self.REACHES:
            c = box_at(r)
            self.renders[r] = (c,) + render_box(K, T_CAM2BASE, c, BOX, BOX_YAW)

    def test_top_down_xy_error_le_3mm_all_distances(self):
        for r, (c, depth, mask) in self.renders.items():
            (g6, p6, info), _ = run_new_path(depth, mask, "top_down")
            err = xy_err_mm(g6, c)
            self.assertLessEqual(err, 3.0, f"reach={r}: {err:.1f} mm")
            self.assertEqual(info["measure"]["source"], "top_surface")
            # distance-independence: worst-case already covered by the bound
            self.assertLessEqual(abs(g6[2] - (0.03 - INS)), 0.004)

    def test_fixed_pitch_xy_error_le_3mm_all_distances(self):
        for r, (c, depth, mask) in self.renders.items():
            (g6, p6, info), _ = run_new_path(depth, mask, "fixed_pitch")
            self.assertLessEqual(xy_err_mm(g6, c), 3.0, f"reach={r}")
            # tool-x pitched at ready pitch (0.7 rad = 40 deg below horizontal)
            elev = rotation_matrix_to_euler_zyx(pose6d_to_mat4(*g6)[:3, :3])[1]
            self.assertAlmostEqual(elev, READY["pitch"], places=2)
            # lean outward: tool-x azimuth within 90 deg of the radial direction
            tx = pose6d_to_mat4(*g6)[:3, 0]
            tilt_az = math.atan2(tx[1], tx[0])
            j1_az = math.atan2(c[1], c[0])
            d = (tilt_az - j1_az + math.pi) % (2 * math.pi) - math.pi
            self.assertLess(abs(d), math.pi / 2, f"reach={r}: lean az {math.degrees(tilt_az):.0f} vs j1 {math.degrees(j1_az):.0f}")

    def test_legacy_camera_ray_reproduces_far_bias(self):
        """Regression baseline: the upstream path keeps the growing outward
        shift the new path removes."""
        errs = {}
        for r, (c, depth, mask) in self.renders.items():
            g6, _ = run_legacy(depth, mask)
            errs[r] = xy_err_mm(g6, c)
        self.assertLessEqual(errs[0.30], 2.5)
        self.assertGreater(errs[0.60], 5.0)
        self.assertGreater(errs[0.60], errs[0.30] + 4.0)

    def test_builder_camera_ray_matches_legacy(self):
        """camera_ray + center_pixel through the builder == upstream transform."""
        for r, (c, depth, mask) in self.renders.items():
            (g6, p6, _), _ = run_new_path(depth, mask, "camera_ray", measure_mode="center_pixel")
            lg6, lp6 = run_legacy(depth, mask)
            np.testing.assert_allclose(g6, lg6, atol=1e-9, err_msg=f"reach={r}")
            np.testing.assert_allclose(p6, lp6, atol=1e-9, err_msg=f"reach={r}")

    def test_top_down_orientation_is_vertical(self):
        c, depth, mask = self.renders[0.45]
        (g6, _, _), _ = run_new_path(depth, mask, "top_down")
        rpy = rotation_matrix_to_euler_zyx(pose6d_to_mat4(*g6)[:3, :3])
        self.assertAlmostEqual(abs(rpy[1]), math.pi / 2, places=3)  # pitch = 90 deg
        self.assertAlmostEqual(rpy[2], 0.0, places=3)

    def test_yaw_follows_short_axis(self):
        """tcp-y (gripper opening) must track the mask's short axis, not a
        fixed ready yaw."""
        c, depth, mask = self.renders[0.30]
        (g6, _, _), _ = run_new_path(depth, mask, "top_down")
        ty = pose6d_to_mat4(*g6)[:3, 1]
        az_ty = math.degrees(math.atan2(ty[1], ty[0])) % 180.0
        expected = (math.degrees(BOX_YAW) + 90.0) % 180.0  # short axis perp to long
        d = abs(az_ty - expected)
        d = min(d, 180.0 - d)
        self.assertLess(d, 25.0, f"open axis az={az_ty:.0f} vs short axis {expected:.0f}")


class MeasureTests(unittest.TestCase):
    def test_top_surface_recovers_center(self):
        c = box_at(0.45)
        depth, mask = render_box(K, T_CAM2BASE, c, BOX, BOX_YAW)
        m = measure_top_surface_base(depth, mask, K, T_CAM2BASE)
        self.assertIsNotNone(m)
        self.assertAlmostEqual(m["x"], c[0], delta=0.003)
        self.assertAlmostEqual(m["y"], c[1], delta=0.003)
        self.assertAlmostEqual(m["z_top"], 0.03, delta=0.004)

    def test_insufficient_mask_returns_none(self):
        depth = np.zeros((720, 1280), np.uint16)
        tiny = np.zeros((720, 1280), np.uint8)
        tiny[100:104, 100:104] = 1  # erode_px=3 empties it
        self.assertIsNone(measure_top_surface_base(depth, tiny, K, T_CAM2BASE))

    def test_outliers_trimmed_by_mad(self):
        c = box_at(0.45)
        depth, mask = render_box(K, T_CAM2BASE, c, BOX, BOX_YAW)
        rng = np.random.default_rng(7)
        noisy = depth.copy()
        ys, xs = np.nonzero(mask)
        pick = rng.choice(len(xs), size=len(xs) // 20, replace=False)
        noisy[ys[pick], xs[pick]] = (noisy[ys[pick], xs[pick]] // 2)  # 5% flying
        m = measure_top_surface_base(noisy, mask, K, T_CAM2BASE)
        self.assertIsNotNone(m)
        self.assertAlmostEqual(m["x"], c[0], delta=0.005)
        self.assertAlmostEqual(m["y"], c[1], delta=0.005)

    def test_bimodal_table_and_block_top_not_trimmed_by_mad(self):
        # Far-reach oblique mask: contiguous ~65% table-level points, ~30% block top (0.030 m), ~5% contiguous spike patch
        c = box_at(0.60)
        depth, mask = render_box(K, T_CAM2BASE, c, BOX, BOX_YAW)
        ys, xs = np.nonzero(mask)
        # Split spatially by image x-quantile so the table region is contiguous (not flying-pixel killed)
        x_cut = float(np.quantile(xs, 0.30))
        tbl_idx = np.nonzero(xs > x_cut)[0]
        # Put 5% flying spikes in one contiguous corner of tbl_idx so 5x5 flying_pixels doesn't wipe out the table
        spk_idx = tbl_idx[-max(5, len(xs) // 20):]
        fx, fy = float(K[0, 0]), float(K[1, 1])
        cx, cy = float(K[0, 2]), float(K[1, 2])
        R_cb = T_CAM2BASE[:3, :3]
        t_cb = T_CAM2BASE[:3, 3]
        ray_c = np.stack([(xs - cx) / fx, (ys - cy) / fy, np.ones(len(xs))], axis=1)
        ray_b = ray_c @ R_cb.T
        bimodal = depth.copy()
        for idx in tbl_idx:
            t_hit = (0.005 - t_cb[2]) / ray_b[idx, 2]
            bimodal[ys[idx], xs[idx]] = int(round(t_hit * 1000.0))
        for idx in spk_idx:
            t_hit = (0.25 - t_cb[2]) / ray_b[idx, 2]
            bimodal[ys[idx], xs[idx]] = int(round(t_hit * 1000.0))
        # Narrow trim_min_width=0.02 trims the 30mm block top down to table; default 0.065 preserves it
        m_old = measure_top_surface_base(bimodal, mask, K, T_CAM2BASE, trim_min_width=0.02)
        self.assertIsNotNone(m_old)
        self.assertLess(m_old["z_top"], 0.020)
        m = measure_top_surface_base(bimodal, mask, K, T_CAM2BASE)
        self.assertIsNotNone(m)
        self.assertAlmostEqual(m["z_top"], 0.030, delta=0.005)

    def test_fallback_when_measure_fails(self):
        c = box_at(0.45)
        depth, mask = render_box(K, T_CAM2BASE, c, BOX, BOX_YAW)
        (g6, _, info), best = run_new_path(depth, np.zeros_like(mask), "top_down")
        self.assertEqual(info["measure"]["source"], "center_pixel")
        self.assertIn("fallback", info["measure"])


class TabletopCorrectionTests(unittest.TestCase):
    """_execute_grasp tabletop correction must keep the base-frame yaw."""

    def test_correction_uses_tabletop_rpy(self):
        seen = []
        ctrl_calls = []

        class Ctrl:
            _send_thread = None
            def move_to_traj(self, x, y, z, roll=0.0, pitch=0.0, yaw=0.0, duration=2.0):
                ctrl_calls.append((x, y, z, roll, pitch, yaw))
                return True

        class Drv:
            def open_gripper(self):
                pass
            def grasp(self):
                return True
            def rest_gripper(self):
                pass
            def get_tcp_pose(self):
                return np.eye(4)

        high = (0.30, -0.20, 0.50, 0.1, 1.5, -0.6)   # z above table -> correction fires
        new_rpy = (0.05, math.pi / 2, -1.1)
        with mock.patch.object(grasp_main, "_wait_motion"):
            grasp_main._execute_grasp(
                Ctrl(), Drv(), high, high, READY,
                dry_run=False, table_z_m=0.0, pregrasp_offset_m=PRE,
                tabletop_rpy=new_rpy, stop_hook=lambda g, p: seen.append(g),
            )
        g = seen[0] if seen else ctrl_calls[-1]
        self.assertAlmostEqual(g[2], 0.0)
        for got, want in zip(g[3:], new_rpy):
            self.assertAlmostEqual(got, want)

    def test_correction_legacy_ready_rpy_when_unset(self):
        ctrl_calls = []

        class Ctrl:
            _send_thread = None
            def move_to_traj(self, x, y, z, roll=0.0, pitch=0.0, yaw=0.0, duration=2.0):
                ctrl_calls.append((x, y, z, roll, pitch, yaw))
                return True

        class Drv:
            def open_gripper(self):
                pass
            def grasp(self):
                return True
            def rest_gripper(self):
                pass
            def get_tcp_pose(self):
                return np.eye(4)

        high = (0.30, -0.20, 0.50, 0.1, 1.5, -0.6)
        seen = []
        with mock.patch.object(grasp_main, "_wait_motion"):
            grasp_main._execute_grasp(
                Ctrl(), Drv(), high, high, READY,
                dry_run=False, table_z_m=0.0, pregrasp_offset_m=PRE,
                stop_hook=lambda g, p: seen.append(g),
            )
        g = seen[0] if seen else ctrl_calls[-1]
        self.assertEqual(tuple(g[3:]), (READY["roll"], READY["pitch"], READY["yaw"]))


class ReplayTests(unittest.TestCase):
    """Replay Log/stop/* captures through the new path when they exist."""

    def _captures(self):
        logdir = GRASP_ROOT / "Log" / "stop"
        if not logdir.is_dir():
            return []
        out = []
        for d in sorted(logdir.iterdir()):
            if (d / "info.json").is_file() and (d / "depth_mm.png").is_file() and (d / "mask.png").is_file():
                out.append(d)
        return out

    def test_replay_stop_captures(self):
        import json
        import cv2
        caps = self._captures()
        if not caps:
            self.skipTest("no Log/stop captures with mask.png yet")
        for d in caps:
            info = json.loads((d / "info.json").read_text())
            if "tracking" not in info:
                # --side captures store a different info shape (no ordinary-G
                # tracking block); the replay below is a top-down assertion.
                continue
            depth = cv2.imread(str(d / "depth_mm.png"), cv2.IMREAD_UNCHANGED)
            mask = (cv2.imread(str(d / "mask.png"), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
            T_c2b = np.asarray(info["T_cam2base"], dtype=np.float64)
            Kcap = np.asarray(info["K"], dtype=np.float64)
            g = type("G", (), {
                "position": np.asarray(info["position_cam_m"], dtype=np.float64),
                "rotation": np.asarray(info["rotation_cam"], dtype=np.float64),
                "tcp_rotation": np.asarray(info["tcp_rotation_cam"], dtype=np.float64),
                "mask": mask,
            })()
            old = np.asarray(info["raw_grasp6d"][:2])
            g6, p6, bi = build_base_frame_grasp(
                g, depth, Kcap, T_c2b,
                approach_mode="top_down", measure_mode="top_surface",
                ready_pitch_rad=READY["pitch"],
                pregrasp_offset_m=PRE, insertion_depth_m=INS,
                table_z_m=0.0, min_base_z_m=-0.01, fingertip_clearance_m=0.005,
            )
            diff_mm = float(np.linalg.norm(np.asarray(g6[:2]) - old) * 1000.0)
            print(f"[replay] {d.name}: old-vs-new xy diff = {diff_mm:.1f} mm "
                  f"(measure={bi['measure']['source']}, reach={info['tracking']['reach_xy_m']:.3f} m)")


if __name__ == "__main__":
    unittest.main()
