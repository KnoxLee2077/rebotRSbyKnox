"""Offline gates & hardware-mocked closed-loop tests for 20261202-03 hand visual servo."""
from __future__ import annotations

import ast
import dataclasses
import http.client
import json
import math
from pathlib import Path
import subprocess
import sys
import threading
import time
import unittest

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT / "reference" / "reBot-DevArm-Grasp"
if str(DEV) not in sys.path:
    sys.path.insert(0, str(DEV))
if str(DEV / "utils") not in sys.path:
    sys.path.insert(0, str(DEV / "utils"))

from utils.camera_utils import compose_cam_to_base_transform  # noqa: E402
from utils.hand_servo_core import (  # noqa: E402
    HAND_GRIPPER_MAX_OPEN_M,
    EyeInHandTargetMapper,
    LoopbackHandDetector,
    OneEuroFilter,
    SingleHandLock,
    SyntheticHandDetector,
    apply_j1_deadzone,
    estimate_cam_exposure_mono,
    extract_hand_3d_features,
    parse_hand_servo_config,
    plan_hand_servo_quintic_chunk,
)
from utils.hand_servo_flow import (  # noqa: E402
    HandServoRuntime,
    LiveHandServoRunner,
    _SMOOTH_JOINT_ACC,
    _RobotIkSafetyChecker,
    load_hand_eye,
    resolve_sim_cam_q,
)
from utils.hand_servo_ui import HandServoUIServer  # noqa: E402
from utils.rs_kinematics.model import TCP_FRAME, get_shared_robot_model  # noqa: E402
from utils.scene_3d_ref import Scene3DConfig, build_robot_visual_state  # noqa: E402
from utils.urdf_mesh_assets import UrdfMeshAssets  # noqa: E402


class ConfigAndToolsGate(unittest.TestCase):
    def test_default_disabled_and_cli_fail_closed(self):
        cfg = yaml.safe_load((DEV / "config" / "default.yaml").read_text(encoding="utf-8"))
        self.assertIs(cfg["hand_servo"]["enabled"], False)
        hs = parse_hand_servo_config(cfg["hand_servo"])
        self.assertFalse(hs.enabled)
        self.assertAlmostEqual(hs.look_pitch_deg, 38.0)
        py = "/home/knox/miniforge3/envs/rebot/bin/python"
        r = subprocess.run(
            [py, str(ROOT / "tools" / "hand_servo_live.py"), "--live", "--no-estop"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=15,
        )
        self.assertEqual(r.returncode, 2)
        r = subprocess.run(
            [py, str(ROOT / "tools" / "hand_servo_live.py"), "--sim-only", "--live"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=15,
        )
        self.assertEqual(r.returncode, 2)
        # Missing landmark microservice with --no-auto-landmark must fail closed BEFORE powered live loop.
        r = subprocess.run(
            [py, str(ROOT / "tools" / "hand_servo_live.py"), "--live", "--no-auto-landmark", "--landmark-url", "http://127.0.0.1:59999"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=15,
        )
        self.assertEqual(r.returncode, 2)
        r = subprocess.run(
            [py, str(ROOT / "tools" / "hand_servo_live.py"), "--sim-only", "--no-auto-landmark", "--landmark-url", "http://127.0.0.1:59999"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=15,
        )
        self.assertEqual(r.returncode, 2)
        for bad_key, bad_val in (
            ("cam_keep_distance_m", 0.1),
            ("vel_scale", float("nan")),
            ("look_pitch_deg", 5.0),
            ("max_tcp_vel_m_s", 0.6),
            ("ui_port", True),
        ):
            bad = dict(cfg["hand_servo"])
            bad[bad_key] = bad_val
            with self.assertRaises(ValueError):
                parse_hand_servo_config(bad)

    def test_tools_ast_import_gate(self):
        live = ast.parse((ROOT / "tools" / "hand_servo_live.py").read_text(encoding="utf-8"))
        server = ast.parse((ROOT / "tools" / "hand_landmark_server.py").read_text(encoding="utf-8"))

        def imports(tree):
            out = set()
            for n in ast.walk(tree):
                if isinstance(n, ast.Import):
                    out.update(a.name.split(".")[0] for a in n.names)
                elif isinstance(n, ast.ImportFrom) and n.module:
                    out.add(n.module.split(".")[0])
            return out

        live_imports = imports(live)
        self.assertNotIn("mediapipe", live_imports)
        self.assertNotIn("sounddevice", live_imports)
        self.assertIn("utils", live_imports)
        server_src = (ROOT / "tools" / "hand_landmark_server.py").read_text(encoding="utf-8")
        server_imports = imports(server)
        self.assertIn("mediapipe", server_imports)
        self.assertNotIn("utils", server_imports)
        self.assertNotIn("solutions", server_src)

    def test_frontend_js_clean_of_leaks_and_undefined_vao(self):
        app_js = (DEV / "utils" / "web_assets" / "hand_servo" / "app.js").read_text(encoding="utf-8")
        self.assertNotIn("drawLinesRaw", app_js)
        self.assertNotIn("gl.drawArrays(type,0,v.n)", app_js)
        self.assertIn("drawDynLines", app_js)
        self.assertIn("dynVao", app_js)


class GeometryAndSafetyTests(unittest.TestCase):
    def setUp(self):
        self.cfg = yaml.safe_load((DEV / "config" / "default.yaml").read_text(encoding="utf-8"))
        self.hcfg = parse_hand_servo_config(self.cfg["hand_servo"])
        self.T_he = load_hand_eye()

    def test_hardware_timestamp_and_hand_3d_features(self):
        off = 12.0
        self.assertAlmostEqual(estimate_cam_exposure_mono({"color_global_ts_us": 2_000_000}, off), 14.0)
        self.assertAlmostEqual(estimate_cam_exposure_mono({"color_sys_ts_us": 2_000_000}, off), 14.0 - 0.0135)
        self.assertIsNone(estimate_cam_exposure_mono({}, off))
        self.assertIsNone(estimate_cam_exposure_mono({"color_global_ts_us": 0}, off))

        K = np.array([[570.0, 0.0, 424.0], [0.0, 570.0, 240.0], [0.0, 0.0, 1.0]])
        T_cb = np.eye(4)
        det = SyntheticHandDetector(open_ratio=0.8).detect(np.zeros((480, 848, 3), dtype=np.uint8))
        depth_near = np.full((480, 848), 400, dtype=np.uint16)
        depth_far = np.full((480, 848), 800, dtype=np.uint16)
        # Inject flying-pixel outlier at center.
        depth_near[240, 424] = 1750
        f_near = extract_hand_3d_features(det, depth_near, K, T_cb, t_mono=1.0)
        f_far = extract_hand_3d_features(det, depth_far, K, T_cb, t_mono=2.0)
        self.assertIsNotNone(f_near)
        self.assertIsNotNone(f_far)
        self.assertAlmostEqual(f_near["depth_m"], 0.400, delta=0.002)
        self.assertAlmostEqual(f_near["open_ratio"], f_far["open_ratio"], delta=1e-6)
        self.assertTrue(math.isfinite(f_near["palm_roll_rad"]))

        # Background bleed on 2 outer palm landmarks must NOT pull palm depth backward!
        depth_bleed = depth_near.copy()
        depth_bleed[180:230, 380:470] = 850
        f_bleed = extract_hand_3d_features(det, depth_bleed, K, T_cb, t_mono=3.0)
        self.assertIsNotNone(f_bleed)
        self.assertAlmostEqual(f_bleed["depth_m"], 0.400, delta=0.025)

        # Pinching OR making a fist closes gripper cleanly to 0.0 (3D).
        from utils.hand_servo_core import hand_open_ratio_from_landmarks
        det_pinch = SyntheticHandDetector(open_ratio=0.0).detect(np.zeros((480, 848, 3), dtype=np.uint8))
        self.assertAlmostEqual(hand_open_ratio_from_landmarks(det_pinch["landmarks_norm"]), 0.0, delta=1e-6)
        lm_fist = np.asarray(det["landmarks_norm"], dtype=np.float64).copy()
        for tip, mcp in ((8, 5), (12, 9), (16, 13), (20, 17)):
            lm_fist[tip] = lm_fist[mcp]
        self.assertAlmostEqual(hand_open_ratio_from_landmarks(lm_fist), 0.0, delta=1e-6)

    def test_one_euro_meter_beta_and_innovation_gate(self):
        pf = OneEuroFilter(min_cutoff=1.8, beta=10.0, max_innovation_m=0.08)
        p0 = np.array([0.45, 0.0, 0.25])
        x0 = pf.filter(p0, 1.00)
        np.testing.assert_allclose(x0, p0, atol=1e-9)
        # Single-frame 30 cm depth outlier must NOT corrupt x or inject dx spike.
        x_spike = pf.filter(p0 + np.array([0.0, 0.0, 0.30]), 1.03)
        np.testing.assert_allclose(x_spike, p0, atol=1e-9)
        np.testing.assert_allclose(pf.dx, np.zeros(3), atol=1e-9)
        # Normal smooth step recovers cleanly.
        x1 = pf.filter(p0 + np.array([0.0, 0.01, 0.0]), 1.06)
        self.assertGreater(float(x1[1]), 0.0)
        # Adaptive cutoff responds rapidly at 0.30 m/s (beta * |dx| >= 2.5 Hz).
        p_fast = p0 + np.array([0.0, 0.01, 0.0])
        for k in range(1, 12):
            p_fast = p_fast + np.array([0.0, 0.30 * 0.03, 0.0])
            pf.filter(p_fast, 1.06 + k * 0.03)
        self.assertGreaterEqual(float(pf.beta * abs(float(pf.dx[1]))), 2.5)
        # Two consecutive agreeing frames at a shifted location snap cleanly with zero dx spike.
        p_new = np.array([0.30, -0.25, 0.40])
        t_cur = 1.45
        x_before = pf.x.copy()
        np.testing.assert_allclose(pf.filter(p_new, t_cur), x_before, atol=1e-9)
        x_snap = pf.filter(p_new + np.array([0.005, 0.0, 0.0]), t_cur + 0.03)
        np.testing.assert_allclose(x_snap, p_new + np.array([0.005, 0.0, 0.0]), atol=1e-9)
        np.testing.assert_allclose(pf.dx, np.zeros(3), atol=1e-9)

    def test_16_9_aspect_rotation_invariance_and_deadband(self):
        from utils.hand_servo_core import hand_open_ratio_from_landmarks
        aspect = 480.0 / 848.0

        def _make_16_9_hand(open_amt: float, rot_90: bool = False) -> np.ndarray:
            # Build hand in isotropic metric image-fraction coords (width units), then convert to 16:9 norm (x, y).
            s = 0.08
            pts = np.array([
                [0.0, 1.15 * s, 0.0], [-0.45 * s, 0.65 * s, 0.0], [-0.75 * s, 0.25 * s, 0.0],
                [-0.95 * s, -0.05 * s, 0.0], [-1.05 * s, -0.30 * s, 0.0],
                [-0.45 * s, 0.05 * s, 0.0], [-0.55 * s, -0.45 * s, 0.0], [-0.58 * s, -0.75 * s, 0.0], [-0.60 * s, -0.95 * s, 0.0],
                [0.0, 0.0, 0.0], [0.0, -0.55 * s, 0.0], [0.0, -0.90 * s, 0.0], [0.0, -1.10 * s, 0.0],
                [0.45 * s, 0.05 * s, 0.0], [0.55 * s, -0.45 * s, 0.0], [0.58 * s, -0.75 * s, 0.0], [0.60 * s, -0.95 * s, 0.0],
                [0.82 * s, 0.16 * s, 0.0], [0.92 * s, -0.20 * s, 0.0], [0.96 * s, -0.48 * s, 0.0], [0.98 * s, -0.70 * s, 0.0],
            ], dtype=np.float64)
            pinch = 0.28 + 0.72 * open_amt
            pts[4, 0] = pts[8, 0] - pinch * s
            pts[4, 1] = pts[8, 1] + 0.05 * s
            if rot_90:
                xr = -pts[:, 1].copy()
                yr = pts[:, 0].copy()
                pts[:, 0], pts[:, 1] = xr, yr
            out = pts.copy()
            out[:, 0] = 0.5 + pts[:, 0]
            out[:, 1] = 0.5 + pts[:, 1] / aspect
            return out

        for amt in (0.0, 0.55, 1.0):
            r0 = hand_open_ratio_from_landmarks(_make_16_9_hand(amt, rot_90=False), aspect_h_over_w=aspect)
            r90 = hand_open_ratio_from_landmarks(_make_16_9_hand(amt, rot_90=True), aspect_h_over_w=aspect)
            self.assertAlmostEqual(r0, r90, delta=1e-6)
        self.assertAlmostEqual(hand_open_ratio_from_landmarks(_make_16_9_hand(0.0, False), aspect_h_over_w=aspect), 0.0, delta=1e-6)
        self.assertAlmostEqual(hand_open_ratio_from_landmarks(_make_16_9_hand(1.0, False), aspect_h_over_w=aspect), 1.0, delta=1e-6)

    def test_optical_axis_and_workspace_ik_reachability(self):
        rm = get_shared_robot_model()
        checker = _RobotIkSafetyChecker(rm, self.cfg, self.hcfg, self.T_he)
        mapper = EyeInHandTargetMapper(self.hcfg, self.T_he, self.cfg)
        mapper.resume()
        seed = resolve_sim_cam_q("ready", cfg=self.cfg, robot=rm)

        test_hands = [
            np.array([0.52, 0.00, 0.25]),
            np.array([0.48, -0.20, 0.25]),
            np.array([0.48, 0.20, 0.25]),
            np.array([0.50, 0.00, 0.38]),
            np.array([0.50, 0.00, 0.14]),
            np.array([0.42, 0.00, 0.20]),
            np.array([0.58, 0.00, 0.22]),
        ]
        ok_count = 0
        for idx, p in enumerate(test_hands):
            mapper.state = "TRACKING"
            mapper.last_target_p = None
            target = mapper.update(now=1.0 + idx * 0.1, detected=True, p_hand_base=p, grip_open_m=0.05)
            self.assertEqual(target.state, "TRACKING")
            T_cam_raw, T_tcp_raw, _ = mapper._features_to_pose(p, 0.0)
            is_unprojected = float(np.linalg.norm(target.T_tcp_goal[:3, 3] - T_tcp_raw[:3, 3])) < 1e-6
            T_cam_actual = compose_cam_to_base_transform(target.T_tcp_goal, self.T_he, self.cfg)
            v = p - T_cam_actual[:3, 3]
            cos_v = max(-1.0, min(1.0, float(np.dot(v / np.linalg.norm(v), T_cam_actual[:3, 2]))))
            ang = math.degrees(math.acos(cos_v))
            self.assertLessEqual(ang, 0.5 if is_unprojected else 2.5)
            self.assertGreaterEqual(float(np.linalg.norm(target.T_tcp_goal[:3, 3] - p)), self.hcfg.min_tip_hand_dist_m - 1e-9)
            q, _ms, reason = checker.solve_safe_q(mapper, target, seed, require_native=True)
            if q is not None:
                ok_count += 1
                seed = q
            else:
                self.fail(f"hand {p.tolist()} failed IK/clearance: {reason}")
        self.assertEqual(ok_count, len(test_hands))

    def test_quintic_no_j1_overspeed_and_tcp_limit(self):
        # Regression test for Bug A: small J1 delta + large J2/J3 delta MUST NOT shrink dur!
        vmax = [0.9, 0.9, 0.9, 1.5, 1.5, 1.5]
        vscale = 0.45
        ch = plan_hand_servo_quintic_chunk(
            [0.0] * 6, [0.0] * 6, [0.0] * 6,
            [0.05, 0.50, 0.50, 0.0, 0.0, 0.0],
            dt=0.01, max_joint_vel=vmax, max_joint_acc=4.0,
            vel_scale=vscale, j1_min_active_vel_rad_s=0.45, min_duration_s=0.12,
        )
        self.assertTrue(ch["ok"])
        vpeak = np.max(np.abs(ch["V"]), axis=0)
        for j in range(6):
            self.assertLessEqual(float(vpeak[j]), vmax[j] * vscale * 1.02 + 1e-6)
        self.assertGreater(float(vpeak[0]), 0.30)
        np.testing.assert_allclose(ch["Q"][-1], [0.05, 0.50, 0.50, 0.0, 0.0, 0.0], atol=1e-9)

        # Out-of-limits check sets ok=False cleanly.
        bad = plan_hand_servo_quintic_chunk(
            [0.0] * 6, [0.0] * 6, [0.0] * 6, [0.5, 0, 0, 0, 0, 0],
            joint_lo=[-0.1] * 6, joint_hi=[0.1] * 6,
        )
        self.assertFalse(bad["ok"])

        fk = lambda q: np.array([[1, 0, 0, 0.3 + q[1] * 0.1], [0, 1, 0, q[0]], [0, 0, 1, 0.2], [0, 0, 0, 1]], float)
        ch2 = plan_hand_servo_quintic_chunk(
            np.zeros(6), np.zeros(6), np.zeros(6), np.array([0.1, 0.3, 0, 0, 0, 0]),
            fk_fn=fk, max_tcp_vel_m_s=0.10, max_joint_vel=[1] * 6, min_duration_s=0.01,
        )
        self.assertGreaterEqual(ch2["duration_s"], 1.875 * 0.03 / 0.10 - 1e-9)

    def test_reacquire_ramp_j1_deadzone_deadzone_pos_and_clamped(self):
        cfg_m = dataclasses.replace(self.hcfg, max_target_jump_m=0.25, reacquire_ramp_s=0.50, deadzone_pos_m=0.004)
        mapper = EyeInHandTargetMapper(cfg_m, self.T_he, self.cfg)
        mapper.resume()
        p = np.array([0.45, 0.0, 0.22])
        need = int(cfg_m.reacquire_frames)
        for i in range(need - 1):
            s = mapper.update(now=i * 0.04, detected=True, p_hand_base=p, grip_open_m=0.0)
            self.assertEqual(s.state, "LOST")
        t5 = mapper.update(now=0.16, detected=True, p_hand_base=p, grip_open_m=0.0)
        self.assertEqual(t5.state, "TRACKING")
        self.assertTrue(t5.reacquiring)
        # Reacquire soft-start remains active within reacquire_ramp_s even on small jitter.
        t6 = mapper.update(now=0.30, detected=True, p_hand_base=p + np.array([0.001, 0.0, 0.0]), grip_open_m=0.02)
        self.assertTrue(t6.reacquiring)
        self.assertEqual(t6.reason, "deadzone")
        np.testing.assert_allclose(t6.T_tcp_goal, t5.T_tcp_goal, atol=1e-12)

        qg = np.array([math.radians(1.0), 0.2, 0.0, 0.0, 0.0, 0.0])
        self.assertEqual(apply_j1_deadzone(qg, np.zeros(6), self.hcfg)[0], 0.0)

        # Inside base column still freezes in CLAMPED; slight boundary high projects softly & stays TRACKING!
        proj = mapper.update(now=0.35, detected=True, p_hand_base=np.array([0.45, 0.0, 0.42]), grip_open_m=0.0)
        self.assertEqual(proj.state, "TRACKING")
        # Single-frame outlier spike does NOT drop into LOST; keeps tracking cleanly.
        glitch = mapper.update(now=0.38, detected=True, p_hand_base=np.array([0.85, 0.35, 0.52]), grip_open_m=0.0)
        self.assertEqual(glitch.state, "TRACKING")
        self.assertEqual(glitch.reason, "jump_glitch")
        # Persistent 2-frame move into base column freezes in CLAMPED at last safe pose.
        mapper.update(now=0.40, detected=True, p_hand_base=np.array([0.03, 0.0, 0.18]), grip_open_m=0.0)
        cl = mapper.update(now=0.43, detected=True, p_hand_base=np.array([0.03, 0.0, 0.18]), grip_open_m=0.0)
        self.assertEqual(cl.state, "CLAMPED")
        np.testing.assert_allclose(cl.T_tcp_goal, proj.T_tcp_goal, atol=1e-12)

    def test_sim_zero_positive_feedback_and_urdf_state(self):
        rt = HandServoRuntime(
            self.cfg, self.hcfg, self.T_he, sim_only=True,
            detector=type("D", (), {"detect": lambda self, c, m: {"detected": False}})(),
        )
        q = rt.q_cam.copy()
        rm = get_shared_robot_model()
        old = build_robot_visual_state(
            q6=q, T_hand_eye=self.T_he, T_cam2base_corr=np.eye(4),
            K_full=None, image_shape=None, cfg=Scene3DConfig(), robot_model=rm,
        )
        self.assertEqual(set(old), {"links", "fingers", "camera_box", "frustum"})
        new = build_robot_visual_state(
            q6=q, T_hand_eye=self.T_he, T_cam2base_corr=np.eye(4),
            K_full=None, image_shape=None, cfg=Scene3DConfig(), robot_model=rm,
            include_link_poses=True, gripper_open_m=0.04,
        )
        self.assertEqual(len(new["link_poses"]), 10)
        for pose in new["link_poses"].values():
            self.assertEqual(len(pose), 7)
            self.assertTrue(np.all(np.isfinite(pose)))
        before = rt.T_cam_fixed.copy()
        for _ in range(20):
            rt.sim.q_sim += np.array([0.002, -0.001, 0.001, 0, 0, 0])
        np.testing.assert_allclose(rt.T_cam_fixed, before, atol=0.0)


class GripperUiAndLiveMockTests(unittest.TestCase):
    def test_holding_rejects_continuous_write_atomic_and_ui_http(self):
        from drivers.robot.grasp_driver import GraspDriver
        gd = object.__new__(GraspDriver)
        gd._state_lock = threading.Lock()
        gd._state = GraspDriver._STATE_HOLDING
        gd._open_lo = 0.0
        gd._open_hi = 5.4
        gd._target_pos = 1.2
        gd._position_reached = True
        gd._grip_cmd_pos = 1.2
        gd._grasp_result = True
        gd._ensure_running = lambda: None
        gd._estop_check = lambda: None
        gd._gripper_ready_check = lambda: None
        gd.opening_to_angle = lambda x: float(x) * 50.0
        self.assertIsNone(GraspDriver.set_gripper_opening_async(gd, 0.04))
        self.assertEqual(gd._state, GraspDriver._STATE_HOLDING)
        gd._state = GraspDriver._STATE_POSITION
        ang = GraspDriver.set_gripper_opening_async(gd, 0.04)
        self.assertAlmostEqual(ang, 2.0)
        self.assertAlmostEqual(gd._target_pos, 2.0)

        cfg = yaml.safe_load((DEV / "config" / "default.yaml").read_text(encoding="utf-8"))
        hs = parse_hand_servo_config(cfg["hand_servo"])
        rt = HandServoRuntime(
            cfg, hs, load_hand_eye(), sim_only=True,
            detector=type("D", (), {"detect": lambda self, c, m: {"detected": False}})(),
        )
        assets = UrdfMeshAssets()
        with HandServoUIServer(
            host="127.0.0.1", port=0, state_provider=rt.state,
            control_handler=rt.control, camera_jpeg_provider=rt.camera_jpeg, urdf_assets=assets,
        ) as srv:
            conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=5)
            conn.request("GET", "/api/urdf_manifest")
            r = conn.getresponse()
            self.assertEqual(r.status, 200)
            m = json.loads(r.read().decode("utf-8"))
            self.assertEqual((m["link_count"], m["visual_count"], m["mesh_count"]), (10, 25, 25))
            conn.request("GET", "/api/stl/base_link")
            rs = conn.getresponse()
            self.assertEqual(rs.status, 200)
            self.assertIn("max-age=", rs.getheader("Cache-Control", ""))
            self.assertGreater(len(rs.read()), 84)
            conn.request("GET", "/api/stl/..%2F..%2Fsecrets")
            r404 = conn.getresponse()
            r404.read()
            self.assertEqual(r404.status, 404)
            # Bad token -> 403
            conn.request(
                "POST", "/api/control", body=json.dumps({"action": "pause"}),
                headers={"Content-Type": "application/json", "Origin": f"http://127.0.0.1:{srv.port}", "X-Token": "wrong"},
            )
            r403 = conn.getresponse()
            r403.read()
            self.assertEqual(r403.status, 403)
            # Valid token HOLDING -> 409
            rt._state["gripper"] = {"state": "HOLDING"}
            conn.request(
                "POST", "/api/control", body=json.dumps({"action": "gripper_continuous"}),
                headers={"Content-Type": "application/json", "Origin": f"http://127.0.0.1:{srv.port}", "X-Token": srv.token},
            )
            r409 = conn.getresponse()
            r409.read()
            self.assertEqual(r409.status, 409)
            # Valid set_params -> 200
            conn.request(
                "POST", "/api/control", body=json.dumps({"action": "set_params", "cam_keep_distance_m": 0.42}),
                headers={"Content-Type": "application/json", "Origin": f"http://127.0.0.1:{srv.port}", "X-Token": srv.token},
            )
            r200 = conn.getresponse()
            r200.read()
            self.assertEqual(r200.status, 200)
            self.assertAlmostEqual(rt.hcfg.cam_keep_distance_m, 0.42)
            conn.close()

    def test_live_runner_closed_loop_with_hardware_mocks(self):
        cfg = yaml.safe_load((DEV / "config" / "default.yaml").read_text(encoding="utf-8"))
        hs = parse_hand_servo_config({**cfg["hand_servo"], "reacquire_frames": 2, "lost_timeout_s": 0.12})
        T_he = load_hand_eye()
        rm = get_shared_robot_model()
        q_init = resolve_sim_cam_q("ready", cfg=cfg, robot=rm)

        events: list[str] = []

        class _FakeStream:
            def __init__(self):
                self.active = False
                self.last_q = q_init.copy()
                self.gen = 1

            def eval_state_at(self, tq):
                if not self.active:
                    return None
                return (self.last_q.copy(), np.zeros(6), np.zeros(6), self.gen)

            def load(self, Q, dt, t0=None, V=None, rest_ends=True, A=None):
                self.active = True
                self.last_q = np.asarray(Q[-1], dtype=np.float64).copy()
                self.gen += 1
                events.append("load")
                return self.gen

            def cancel_pending(self):
                events.append("cancel_pending")

            def schedule_swap(self, Q, V, A, dt, t_swap, expected_gen, max_late_s=0.015):
                self.active = True
                self.last_q = np.asarray(Q[-1], dtype=np.float64).copy()
                self.gen += 1
                events.append("schedule_swap")
                return self.gen

            def cut(self, now, stop_s):
                self.active = False
                events.append("cut")

            def clear(self):
                self.active = False
                events.append("clear")

        class _FakeRtCore:
            def __init__(self):
                self.allow_lut = False

            def lookup_q_meas(self, t_mono):
                events.append("lookup_q_meas")
                return q_init.copy() if self.allow_lut else None

        class _FakeCtrl:
            def __init__(self):
                self._n = 6
                self._q_target = q_init.copy()
                self._smooth_stream = _FakeStream()

        class _FakeDriver:
            def __init__(self, _arm, _ctrl, **_kw):
                self._rt_core = _FakeRtCore()
                self._trace = type("Tr", (), {"enabled": True, "mark": lambda *a, **k: None, "dump": lambda *a, **k: None})()
                self._angle_open = 5.408
                self.gstate = "POSITION"
                self.grip_writes = []

            def start(self):
                events.append("drv_start")

            def _cached_arm_q(self, poll=False):
                return q_init.copy()

            def get_gripper_snapshot(self):
                return {"pos": 2.7, "state": self.gstate}

            def set_gripper_opening_async(self, d, *, allow_release_holding=False):
                if self.gstate in ("HOLDING", "CLOSING") and not allow_release_holding:
                    return None
                self.grip_writes.append(float(d))
                events.append("grip_write")
                return float(d) * 50.0

            def set_monitor_enabled(self, _b):
                pass

        class _FakeEStop:
            def __init__(self):
                self.latched = False

            def wait_finished(self, _cb=None):
                events.append("estop_wait")

            def release(self, _c):
                events.append("estop_release")
                self.latched = False
                return {"end_kind": "hold"}

        class _FakeHK:
            def stop(self):
                events.append("hk_stop")

        class _FakeCam:
            K = np.array([[570.0, 0.0, 424.0], [0.0, 570.0, 240.0], [0.0, 0.0, 1.0]])

            def __init__(self):
                self.emit_ts = False
                self.last_frame_meta = {}

            def get_latest_frame(self):
                color = np.zeros((480, 848, 3), dtype=np.uint8)
                depth = np.full((480, 848), 420, dtype=np.uint16)
                self.last_frame_meta = (
                    {"color_global_ts_us": int(time.time() * 1e6), "t_mono_arrival": time.monotonic(), "t_wall_arrival": time.time()}
                    if self.emit_ts else {"t_mono_arrival": time.monotonic(), "t_wall_arrival": time.time()}
                )
                return color, depth

            def close(self):
                events.append("cam_close")

        cam = _FakeCam()
        det = SyntheticHandDetector(open_ratio=0.75)
        fake_es = _FakeEStop()
        factories = {
            "RebotArm": lambda: object(),
            "RebotArmEndPose": lambda _a, **_kw: _FakeCtrl(),
            "GraspDriver": _FakeDriver,
            "estop_install": lambda *_a, **_kw: (fake_es, _FakeHK()),
            "move_ready": lambda *_a, **_kw: (events.append("move_ready") and None),
            "safe_exit": lambda *_a, **_kw: (events.append("safe_exit") or "ended"),
        }
        runner = LiveHandServoRunner(cfg, hs, T_he, camera=cam, detector=det, hw_factories=factories)
        runner.connect_and_ready()
        self.assertIn("drv_start", events)
        self.assertIn("move_ready", events)
        self.assertEqual(runner.state()["state"], "PAUSED")

        # Enable tracking via UI control, then test missing timestamp & missing lookup_q_meas.
        code, _ = runner.control({"action": "start"})
        self.assertEqual(code, 200)
        st = runner.step_once()
        self.assertEqual(st["ik_reason"], "no_hw_timestamp")
        self.assertNotIn("load", events)

        cam.emit_ts = True
        st = runner.step_once()
        self.assertEqual(st["ik_reason"], "no_q_meas")
        self.assertNotIn("load", events)

        # Allow lookup_q_meas: 2 frames to reacquire -> first IK chunk load, next chunk schedule_swap!
        runner.grasp_driver._rt_core.allow_lut = True
        st = runner.step_once()
        self.assertEqual(st["state"], "LOST")  # frame 1 of 2
        st = runner.step_once()
        self.assertEqual(st["state"], "TRACKING")
        self.assertIn("load", events)
        self.assertIn("grip_write", events)
        # Stationary hand -> deadzone skips redundant swap; moving hand -> schedule_swap!
        st_dz = runner.step_once()
        self.assertEqual(st_dz["reason"], "deadzone")
        self.assertNotIn("schedule_swap", events)
        det.center = (0.55, 0.48)
        time.sleep(0.05)
        st = runner.step_once()
        self.assertIn("cancel_pending", events)
        self.assertIn("schedule_swap", events)

        # Gripper HOLDING blocks continuous writes & UI switch -> 409.
        prev_writes = len(runner.grasp_driver.grip_writes)
        runner.grasp_driver.gstate = "HOLDING"
        det.open_ratio = 0.1
        runner.step_once()
        self.assertEqual(len(runner.grasp_driver.grip_writes), prev_writes)
        c409, _ = runner.control({"action": "gripper_continuous"})
        self.assertEqual(c409, 409)

        # Transient 1-frame dropout (< lost_timeout_s) must freeze gripper (no 0.0 close)!
        runner.grasp_driver.gstate = "POSITION"
        prev_writes = len(runner.grasp_driver.grip_writes)
        det.detected = False
        st_drop = runner.step_once()
        self.assertEqual(st_drop["state"], "TRACKING")
        self.assertEqual(len(runner.grasp_driver.grip_writes), prev_writes)

        # Hand lost past lost_timeout_s triggers stream.cut!
        time.sleep(0.15)
        st_lost = runner.step_once()
        self.assertEqual(st_lost["state"], "LOST")
        self.assertIn("cut", events)

        # EStop latch triggers recovery & ESTOP state; close() runs safe_exit.
        fake_es.latched = True
        st_es = runner.step_once()
        self.assertEqual(st_es["state"], "ESTOP")
        self.assertIn("estop_wait", events)
        runner.close()
        self.assertIn("safe_exit", events)
        self.assertIn("hk_stop", events)
        self.assertIn("cam_close", events)

    def test_urdf_manifest_and_selftest(self):
        u = UrdfMeshAssets()
        m = u.manifest
        self.assertEqual((m["link_count"], m["visual_count"], m["mesh_count"]), (10, 25, 25))
        for link in m["links"]:
            for vis in link["visuals"]:
                self.assertGreater(len(u.mesh_bytes(vis["mesh_id"])), 84)
        py = "/home/knox/miniforge3/envs/rebot/bin/python"
        r = subprocess.run(
            [py, str(ROOT / "tools" / "hand_servo_live.py"), "--selftest"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30,
        )
        self.assertEqual(r.returncode, 0, (r.stdout + r.stderr).decode("utf-8", "replace"))
        self.assertIn(b"HAND_SERVO_SELFTEST_OK", r.stdout)

    def test_500hz_smoothness_and_seam_continuity(self):
        cfg = yaml.safe_load((DEV / "config" / "default.yaml").read_text(encoding="utf-8"))
        hs = parse_hand_servo_config(cfg["hand_servo"])
        T_he = load_hand_eye()
        rm = get_shared_robot_model()
        ik = _RobotIkSafetyChecker(rm, cfg, hs, T_he)
        mapper = EyeInHandTargetMapper(hs, T_he, cfg, table_z_fn=lambda _x, _y: 0.0)
        mapper.resume()
        pf = OneEuroFilter()
        q_cur = resolve_sim_cam_q("ready", cfg=cfg, robot=rm)
        max_jvel = [0.9, 0.9, 0.9, 1.5, 1.5, 1.5]
        p0 = np.array([0.48, 0.0, 0.28])
        for k in range(6):
            t0_s = mapper.update(now=k * 0.02, detected=True, p_hand_base=p0, grip_open_m=0.05)
        q_init, _, _ = ik.solve_safe_q(mapper, t0_s, q_cur, require_native=True)
        self.assertIsNotNone(q_init)
        q_cur = np.asarray(q_init, dtype=np.float64)

        def eval_buf(buf, t):
            Q, V, A, dt, t0 = buf
            u = (t - t0) / dt
            if u <= 0.0:
                return Q[0].copy(), (V[0].copy() if u > -1e-9 else np.zeros(6)), np.zeros(6), False
            if u >= Q.shape[0] - 1:
                return Q[-1].copy(), np.zeros(6), np.zeros(6), True
            i = int(u)
            f = u - i
            f2, f3 = f * f, f * f * f
            q = (2 * f3 - 3 * f2 + 1) * Q[i] + (f3 - 2 * f2 + f) * dt * V[i] + (-2 * f3 + 3 * f2) * Q[i + 1] + (f3 - f2) * dt * V[i + 1]
            qd = (6 * f2 - 6 * f) / dt * Q[i] + (3 * f2 - 4 * f + 1) * V[i] + (-6 * f2 + 6 * f) / dt * Q[i + 1] + (3 * f2 - 2 * f) * V[i + 1]
            return q, qd, (1.0 - f) * A[i] + f * A[i + 1], False

        active = pending = None
        acc_list, seam_dq, seam_dv = [], [], []
        next_plan = 0.0
        dt_rt = 0.002
        for step in range(int(3.0 / dt_rt)):
            t = step * dt_rt
            p_true = p0 + np.array([0.05 * math.sin(1.1 * t), 0.10 * math.sin(0.9 * t), 0.04 * math.sin(1.3 * t)])
            if pending is not None and t >= pending[4]:
                if active is not None:
                    qo, vo, _, _ = eval_buf(active, t)
                    qn, vn, _, _ = eval_buf(pending, t)
                    seam_dq.append(float(np.max(np.abs(qn - qo))))
                    seam_dv.append(float(np.max(np.abs(vn - vo))))
                active, pending = pending, None
            if active is not None:
                q_cur, _, a_cmd, fin = eval_buf(active, t)
                if fin:
                    active = None
            else:
                a_cmd = np.zeros(6)
            acc_list.append(a_cmd)
            if t >= next_plan - 1e-9:
                next_plan += 1.0 / float(hs.retarget_hz)
                tgt = mapper.update(now=t, detected=True, p_hand_base=pf.filter(p_true, t), grip_open_m=0.05)
                if tgt.state == "TRACKING" and tgt.T_tcp_goal is not None and tgt.reason != "deadzone":
                    t_swap = t + hs.swap_lead_s
                    ev = None if active is None else eval_buf(active, t_swap)
                    if ev is not None and ev[3]:
                        ev = None
                    q_ref = ev[0] if ev is not None else q_cur
                    qg, _, _ = ik.solve_safe_q(mapper, tgt, q_ref, require_native=True)
                    self.assertIsNotNone(qg)
                    if ev is None or abs(float(ev[1][0])) < 0.03:
                        qg = apply_j1_deadzone(qg, q_ref, hs)
                    vsc = hs.reacquire_vel_scale if tgt.reacquiring else hs.vel_scale
                    if ev is not None:
                        ch = plan_hand_servo_quintic_chunk(
                            ev[0], ev[1], ev[2], qg, dt=0.01, max_joint_vel=max_jvel,
                            max_joint_acc_vec=_SMOOTH_JOINT_ACC, max_tcp_vel_m_s=hs.max_tcp_vel_m_s,
                            fk_fn=ik.fk_tcp, min_duration_s=hs.min_chunk_duration_s, horizon_s=hs.chunk_horizon_s,
                            vel_scale=vsc, j1_min_active_vel_rad_s=hs.j1_min_active_vel_rad_s, joint_lo=ik.lo, joint_hi=ik.hi,
                        )
                        self.assertTrue(ch["ok"])
                        pending = (ch["Q"], ch["V"], ch["A"], ch["dt"], t_swap)
                    else:
                        ch = plan_hand_servo_quintic_chunk(
                            q_cur, np.zeros(6), np.zeros(6), qg, dt=0.01, max_joint_vel=max_jvel,
                            max_joint_acc_vec=_SMOOTH_JOINT_ACC, max_tcp_vel_m_s=hs.max_tcp_vel_m_s,
                            fk_fn=ik.fk_tcp, min_duration_s=hs.min_chunk_duration_s, horizon_s=hs.chunk_horizon_s,
                            vel_scale=vsc, j1_min_active_vel_rad_s=hs.j1_min_active_vel_rad_s, joint_lo=ik.lo, joint_hi=ik.hi,
                        )
                        self.assertTrue(ch["ok"])
                        active = (ch["Q"], ch["V"], ch["A"], ch["dt"], t + 0.002)

        A = np.asarray(acc_list)
        jerk = np.diff(A, axis=0) / dt_rt
        self.assertGreater(len(seam_dq), 15)
        self.assertLess(math.degrees(max(seam_dq)), 0.01)
        self.assertLess(max(seam_dv), 0.005)
        self.assertLessEqual(float(np.max(np.abs(A))), 3.5)
        self.assertLess(float(np.percentile(np.abs(jerk), 99)), 90.0)

    def test_zero_mid_air_poweroff_and_exit_hardening(self):
        from utils.estop import EStopAbort
        cfg = yaml.safe_load((DEV / "config" / "default.yaml").read_text(encoding="utf-8"))
        hs = parse_hand_servo_config(cfg["hand_servo"])
        T_he = load_hand_eye()
        rm = get_shared_robot_model()
        q_init = resolve_sim_cam_q("ready", cfg=cfg, robot=rm)

        def _make_base(events, safe_exit_fn, move_ready_fn, *, active_stream=True, grip_state="HOLDING"):
            class _St:
                def __init__(self):
                    self.active = active_stream
                    self.last_q = q_init.copy()
                def cut(self, _now, stop_s):
                    events.append(("cut", stop_s))
                    self.active = False
            class _Ctrl:
                def __init__(self):
                    self._n = 6
                    self._q_target = q_init.copy()
                    self._smooth_stream = _St()
            class _Drv:
                def __init__(self, *_a, **_k):
                    self._rt_core = object()
                    self._trace = None
                    self._angle_open = 5.408
                    self.grip_writes = []
                def start(self): events.append(("drv_start", None))
                def _cached_arm_q(self, poll=False): return q_init.copy()
                def get_gripper_snapshot(self): return {"state": grip_state, "pos": 1.0}
                def set_gripper_opening_async(self, d, **_kw): self.grip_writes.append(d); return d
                def set_monitor_enabled(self, b): events.append(("mon", b))
            class _Es:
                latched = False
                def wait_finished(self, _cb=None): events.append(("es_wait", None))
                def release(self, _c): events.append(("es_rel", None)); return {"end_kind": "hold"}
            class _Cam:
                K = np.eye(3)
                def close(self): events.append(("cam_close", None))
            fac = {
                "selected_arm_config": lambda _r: type("Sel", (), {"controller_mode": "mit"})(),
                "RebotArm": lambda: object(),
                "RebotArmEndPose": lambda _a, **_k: _Ctrl(),
                "GraspDriver": _Drv,
                "estop_install": lambda *_a, **_k: (_Es(), None),
                "move_ready": move_ready_fn,
                "safe_exit": safe_exit_fn,
            }
            return LiveHandServoRunner(
                cfg, hs, T_he, camera=_Cam(),
                detector=SyntheticHandDetector(), hw_factories=fac,
            )

        # Case 1: partial startup failure in move_ready MUST trigger safe_exit (never strand powered motors).
        ev1 = []
        r1 = _make_base(
            ev1,
            safe_exit_fn=lambda *_a, **_k: ev1.append(("safe_exit", None)) or "ended",
            move_ready_fn=lambda *_a, **_k: "ready_ik_fail",
        )
        with self.assertRaises(RuntimeError):
            r1.connect_and_ready()
        self.assertIn(("safe_exit", None), ev1)

        # Case 2: close() while active & HOLDING -> cut before safe_exit, NO gripper release, EStopAbort retried!
        from unittest import mock as _mock
        ev2 = []
        calls = {"n": 0}
        def _flaky_exit(*_a, **_k):
            calls["n"] += 1
            ev2.append(("safe_exit_try", calls["n"]))
            if calls["n"] == 1:
                raise EStopAbort("mid-exit estop")
            return "ended"
        r2 = _make_base(
            ev2, safe_exit_fn=_flaky_exit, move_ready_fn=lambda *_a, **_k: None,
            active_stream=True, grip_state="HOLDING",
        )
        r2.connect_and_ready()
        r2._last_sent_grip_m = 0.02
        with _mock.patch("builtins.input", return_value=""):
            r2.close()
        names = [e[0] for e in ev2]
        self.assertIn("cut", names)
        self.assertIn("safe_exit_try", names)
        self.assertLess(names.index("cut"), names.index("safe_exit_try"))
        self.assertEqual(calls["n"], 2)
        self.assertEqual(r2.grasp_driver.grip_writes, [])

        # Case 2b: estop_close sets exit_requested on both LiveHandServoRunner & HandServoRuntime;
        # KeyboardInterrupt during safe_exit routes to _wait_operator_poweroff (never drops silently);
        # camera exception in _get_frame decays cleanly to LOST + cut.
        ev3 = []
        r3 = _make_base(
            ev3,
            safe_exit_fn=lambda *_a, **_k: (_ for _ in ()).throw(KeyboardInterrupt()),
            move_ready_fn=lambda *_a, **_k: None,
            active_stream=True, grip_state="POSITION",
        )
        r3.connect_and_ready()
        r3.control({"action": "start"})
        r3.camera.get_latest_frame = lambda: (_ for _ in ()).throw(RuntimeError("usb drop"))
        st_err = r3.step_once()
        self.assertEqual(st_err["state"], "LOST")
        self.assertIn(("cut", 0.3), ev3)
        self.assertFalse(r3.exit_requested)
        c200, _ = r3.control({"action": "estop_close"})
        self.assertEqual(c200, 200)
        self.assertTrue(r3.exit_requested)
        wait_op_calls = []
        import utils.safe_exit as _se_mod
        with _mock.patch.object(_se_mod, "_wait_operator_poweroff", side_effect=lambda reason, *_a, **_k: wait_op_calls.append(reason) or "held"):
            r3.close()
        self.assertEqual(len(wait_op_calls), 1)
        rt_sim = HandServoRuntime(cfg, hs, T_he, sim_only=True, detector=SyntheticHandDetector())
        self.assertFalse(rt_sim.exit_requested)
        rt_sim.control({"action": "estop_close"})
        self.assertTrue(rt_sim.exit_requested)

        # Case 3: hand_servo_live finally order runs runtime.stop() even if ui.close() raises.
        import importlib.util
        spec = importlib.util.spec_from_file_location("hand_servo_live_mod", str(ROOT / "tools" / "hand_servo_live.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        order = []
        class _FakeRT:
            exit_requested = True
            def state(self): return {"state": "PAUSED"}
            def control(self, _b): return 200, {}
            def camera_jpeg(self): return None
            def start(self): pass
            def stop(self): order.append("runtime.stop")
        class _FakeUI:
            url = "http://127.0.0.1:8768"
            def __init__(self, **_k): pass
            def start(self): pass
            def close(self):
                order.append("ui.close")
                raise RuntimeError("boom")
        orig = (mod._ensure_landmark_server, mod._open_wrist_camera, mod.HandServoRuntime, mod.HandServoUIServer, mod.UrdfMeshAssets)
        try:
            mod._ensure_landmark_server = lambda *_a, **_k: None
            mod._open_wrist_camera = lambda *_a, **_k: None
            mod.HandServoRuntime = lambda *_a, **_k: _FakeRT()
            mod.HandServoUIServer = _FakeUI
            mod.UrdfMeshAssets = lambda: None
            rc = mod.main(["--sim-only"])
        finally:
            mod._ensure_landmark_server, mod._open_wrist_camera, mod.HandServoRuntime, mod.HandServoUIServer, mod.UrdfMeshAssets = orig
        self.assertEqual(rc, 0)
        self.assertEqual(order, ["runtime.stop", "ui.close"])

    def test_cross_env_tcp_nodelay_and_auto_landmark(self):
        import importlib.util, socket, statistics
        spec = importlib.util.spec_from_file_location("hand_servo_live_mod2", str(ROOT / "tools" / "hand_servo_live.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        cfg = yaml.safe_load((DEV / "config" / "default.yaml").read_text(encoding="utf-8"))
        hs = parse_hand_servo_config({**cfg["hand_servo"], "landmark_url": f"http://127.0.0.1:{port}"})
        with self.assertRaises(RuntimeError):
            mod._ensure_landmark_server(hs, no_auto=True)
        proc = mod._ensure_landmark_server(hs, no_auto=False)
        self.assertIsNotNone(proc)
        try:
            det = LoopbackHandDetector(hs.landmark_url, timeout_s=0.5)
            hinfo = det.health()
            self.assertEqual(hinfo.get("running_mode"), "VIDEO")
            self.assertTrue(hinfo.get("multi_hand_api"))
            img = np.zeros((480, 848, 3), dtype=np.uint8)
            res0 = det.detect(img)
            self.assertIn("hands", res0)
            rtts = []
            for _ in range(5):
                t0 = time.perf_counter()
                det.detect(img)
                rtts.append((time.perf_counter() - t0) * 1000.0)
            det.close()
            self.assertLess(statistics.median(rtts), 35.0)
        finally:
            mod._stop_landmark_proc(proc)
            self.assertIsNotNone(proc.poll())

    def test_single_hand_exclusive_lock_with_two_hands(self):
        K = np.array([[570.0, 0.0, 424.0], [0.0, 570.0, 240.0], [0.0, 0.0, 1.0]])
        T_cb = np.eye(4)
        hand_a = SyntheticHandDetector(center=(0.30, 0.45), open_ratio=1.0).detect(np.zeros((480, 848, 3), dtype=np.uint8))
        hand_b = SyntheticHandDetector(center=(0.75, 0.45), open_ratio=0.0).detect(np.zeros((480, 848, 3), dtype=np.uint8))
        hand_a["handedness"], hand_a["score"] = "Right", 0.90
        hand_b["handedness"], hand_b["score"] = "Left", 0.99
        depth = np.full((480, 848), 550, dtype=np.uint16)
        # Hand A starts slightly closer in depth (400 mm), Hand B at 550 mm
        depth[:, :420] = 400
        lock = SingleHandLock()
        det_both = {"detected": True, "hands": [hand_b, hand_a], "num_hands_detected": 2}
        f1 = extract_hand_3d_features(det_both, depth, K, T_cb, t_mono=1.00, hand_lock=lock, lost_timeout_s=0.35)
        self.assertIsNotNone(f1)
        self.assertEqual(f1["handedness"], "Right")
        self.assertLess(float(f1["uv"][0]), 380.0)
        # Even if Hand B moves MUCH closer in depth (300 mm) and stays higher-score, lock MUST NOT jump to Hand B!
        depth[:, 460:] = 300
        f2 = extract_hand_3d_features(det_both, depth, K, T_cb, t_mono=1.04, hand_lock=lock, lost_timeout_s=0.35)
        self.assertIsNotNone(f2)
        self.assertEqual(f2["handedness"], "Right")
        self.assertLess(float(f2["uv"][0]), 380.0)
        # When Hand A disappears for 0.10 s (< lost_timeout_s=0.35) while Hand B remains -> MUST NOT jump!
        det_only_b = {"detected": True, "hands": [hand_b], "num_hands_detected": 1}
        f3 = extract_hand_3d_features(det_only_b, depth, K, T_cb, t_mono=1.14, hand_lock=lock, lost_timeout_s=0.35)
        self.assertIsNone(f3)
        # After lost_timeout_s expires, lock releases and cleanly acquires Hand B.
        f4 = extract_hand_3d_features(det_only_b, depth, K, T_cb, t_mono=1.50, hand_lock=lock, lost_timeout_s=0.35)
        self.assertIsNotNone(f4)
        self.assertEqual(f4["handedness"], "Left")
        self.assertGreater(float(f4["uv"][0]), 500.0)

    def test_shrunk_palm_polygon_depth_and_table_floor_guard(self):
        K = np.array([[570.0, 0.0, 424.0], [0.0, 570.0, 240.0], [0.0, 0.0, 1.0]])
        T_cb = np.eye(4)
        det = SyntheticHandDetector(center=(0.50, 0.50), open_ratio=1.0).detect(np.zeros((480, 848, 3), dtype=np.uint8))
        lm = np.asarray(det["landmarks_norm"], dtype=np.float64)
        # Put ALL 5 outer palm boundary vertices (and 7x7 patches) on 850 mm desk background, interior at 400 mm!
        depth = np.full((480, 848), 400, dtype=np.uint16)
        from utils.hand_servo_core import PALM_IDS
        for pid in PALM_IDS:
            u = int(round(lm[pid, 0] * 847.0))
            v = int(round(lm[pid, 1] * 479.0))
            depth[max(0, v - 4):min(480, v + 5), max(0, u - 4):min(848, u + 5)] = 850
        f = extract_hand_3d_features(det, depth, K, T_cb, t_mono=1.0)
        self.assertIsNotNone(f)
        self.assertAlmostEqual(float(f["depth_m"]), 0.400, delta=0.003)
        self.assertGreaterEqual(int(f["n_depth"]), 12)
        # Table floor guard: if camera looks horizontally at Z=0 and palm projects below table_z_m + 0.02, reject!
        T_below = np.array([[1, 0, 0, 0.45], [0, 0, 1, 0.0], [0, -1, 0, -0.05], [0, 0, 0, 1]], dtype=np.float64)
        self.assertIsNone(extract_hand_3d_features(det, depth, K, T_below, t_mono=1.1, table_z_m=0.0))

    def test_zero_jitter_stationary_lock_and_joint_micro_deadband(self):
        cfg = yaml.safe_load((DEV / "config" / "default.yaml").read_text(encoding="utf-8"))
        hs = parse_hand_servo_config(cfg["hand_servo"])
        self.assertAlmostEqual(hs.vel_lead_s, 0.0)
        mapper = EyeInHandTargetMapper(hs, load_hand_eye(), cfg)
        mapper.resume()
        p0 = np.array([0.45, 0.0, 0.25])
        # Establish TRACKING
        for i in range(hs.reacquire_frames):
            t_s = mapper.update(now=0.10 + i * 0.03, detected=True, p_hand_base=p0, grip_open_m=0.05)
        self.assertEqual(t_s.state, "TRACKING")
        T_locked = t_s.T_tcp_goal.copy()
        # 9 frames of small 5 mm jitter -> enters settled stationary lock
        for k in range(9):
            tk = mapper.update(now=0.20 + k * 0.03, detected=True, p_hand_base=p0 + np.array([0.005, 0.0, 0.0]), grip_open_m=0.05)
            self.assertEqual(tk.reason, "deadzone")
        self.assertTrue(mapper._settled)
        # With _settled=True, even 12 mm noise (< 15 mm wake hysteresis) stays bit-identical deadzone!
        t_hold = mapper.update(now=0.40, detected=True, p_hand_base=p0 + np.array([0.012, 0.0, 0.0]), grip_open_m=0.05)
        self.assertEqual(t_hold.reason, "deadzone")
        np.testing.assert_allclose(t_hold.T_tcp_goal, T_locked, atol=1e-12)
        # Deliberate 25 mm move wakes up cleanly and updates T_tcp_goal
        t_wake = mapper.update(now=0.44, detected=True, p_hand_base=p0 + np.array([0.025, 0.0, 0.0]), grip_open_m=0.05)
        self.assertFalse(mapper._settled)
        self.assertEqual(t_wake.reason, "")
        self.assertGreater(float(np.linalg.norm(t_wake.T_tcp_goal[:3, 3] - T_locked[:3, 3])), 0.01)

        # Idle sub-degree joint micro-deadband returns (False, "joint_deadzone")
        rm = get_shared_robot_model()
        q_init = resolve_sim_cam_q("ready", cfg=cfg, robot=rm)
        class _St0:
            active = False
            last_q = q_init.copy()
            def eval_state_at(self, _t): return None
        class _Ctrl0:
            _n = 6
            _q_target = q_init.copy()
            _smooth_stream = _St0()
        runner = LiveHandServoRunner(
            cfg, hs, load_hand_eye(),
            camera=type("Cam0", (), {"K": np.eye(3)})(),
            detector=SyntheticHandDetector(),
        )
        runner.controller = _Ctrl0()
        from utils.hand_servo_core import ServoTarget
        ok_dz, tag_dz = runner._apply_arm_command(
            ServoTarget("TRACKING", T_locked, T_locked, p0, 0.05),
            q_init + np.array([0.0, math.radians(0.4), 0.0, 0.0, 0.0, 0.0]),
            q_init,
        )
        self.assertFalse(ok_dz)
        self.assertEqual(tag_dz, "joint_deadzone")

    def test_no_jump_cap_deadlock_and_log_jsonl(self):
        from utils.hand_servo_core import ServoTarget
        cfg = yaml.safe_load((DEV / "config" / "default.yaml").read_text(encoding="utf-8"))
        hs = parse_hand_servo_config({**cfg["hand_servo"], "reacquire_frames": 1})
        T_he = load_hand_eye()
        rm = get_shared_robot_model()
        q_init = resolve_sim_cam_q("ready", cfg=cfg, robot=rm)
        actions: list[str] = []

        class _St:
            def __init__(self):
                self.active = False
                self.last_q = q_init.copy()
                self.gen = 1

            def eval_state_at(self, _tq):
                if not self.active:
                    return None
                return (q_init + np.array([0.0, 0.0, 0.0, 0.01, 0.0, 0.0]), np.array([0.1, 0, 0, 0.2, 0, 0]), np.zeros(6), self.gen)

            def load(self, Q, dt, t0=None, V=None, rest_ends=True, A=None):
                self.active = True
                self.gen += 1
                actions.append("load")
                return self.gen

            def cancel_pending(self):
                pass

            def schedule_swap(self, Q, V, A, dt, t_swap, expected_gen, max_late_s=0.015):
                self.active = True
                self.gen += 1
                actions.append("swap")
                return self.gen

            def cut(self, _now, _stop_s):
                self.active = False
                actions.append("cut")

            def clear(self):
                self.active = False

        class _Ctrl:
            def __init__(self):
                self._n = 6
                self._q_target = q_init.copy()
                self._smooth_stream = _St()

        class _Drv:
            def __init__(self, *_a, **_k):
                self._rt_core = type("Rt", (), {"lookup_q_meas": lambda _s, _t: q_init.copy()})()
                self._trace = None
                self._angle_open = 5.408
            def start(self): pass
            def _cached_arm_q(self, poll=False): return q_init.copy()
            def get_gripper_snapshot(self): return {"state": "POSITION", "pos": 2.7}
            def set_gripper_opening_async(self, d, **_kw): return d
            def set_monitor_enabled(self, _b): pass

        class _Es:
            latched = False
            def wait_finished(self, _cb=None): pass
            def release(self, _c): return {"end_kind": "hold"}

        class _Cam:
            K = np.array([[570.0, 0.0, 424.0], [0.0, 570.0, 240.0], [0.0, 0.0, 1.0]])
            last_frame_meta = {}
            def get_latest_frame(self):
                self.last_frame_meta = {"color_global_ts_us": int(time.time() * 1e6), "t_mono_arrival": time.monotonic(), "t_wall_arrival": time.time()}
                return np.zeros((480, 848, 3), dtype=np.uint8), np.full((480, 848), 420, dtype=np.uint16)
            def close(self): pass

        fac = {
            "RebotArm": lambda: object(),
            "RebotArmEndPose": lambda _a, **_k: _Ctrl(),
            "GraspDriver": _Drv,
            "estop_install": lambda *_a, **_k: (_Es(), None),
            "move_ready": lambda *_a, **_k: None,
            "safe_exit": lambda *_a, **_k: "ended",
        }
        runner = LiveHandServoRunner(
            cfg, hs, T_he, camera=_Cam(), detector=SyntheticHandDetector(),
            hw_factories=fac, log_enabled=True,
        )
        log_path = runner.log_path
        self.assertIsNotNone(log_path)
        try:
            runner.connect_and_ready()
            runner.control({"action": "start"})
            # Simulated goal 0.65 rad away from q_init (like ready -> right-hand pose J4=-20 deg)
            q_right = q_init + np.array([-0.15, 0.0, 0.0, 0.65, 0.0, 0.0])
            tgt = ServoTarget("TRACKING", np.eye(4), np.eye(4), np.array([0.45, -0.25, 0.25]), 0.05)
            ok1, tag1 = runner._apply_arm_command(tgt, q_right, q_init)
            self.assertTrue(ok1)
            self.assertEqual(tag1, "load")
            # Next tick 33 ms later: active stream has moved only 0.01 rad; remaining delta is 0.64 rad (> old 0.45 cap).
            # Must swap cleanly without triggering jump_cap deadlock!
            tgt2 = ServoTarget("TRACKING", np.eye(4), np.eye(4), np.array([0.45, -0.27, 0.25]), 0.05)
            ok2, tag2 = runner._apply_arm_command(tgt2, q_right, q_init)
            self.assertTrue(ok2)
            self.assertEqual(tag2, "swap")
            self.assertNotIn("cut", actions)
            # Large multi-joint smooth turn (~1.54 rad delta): step-clamped cleanly to <= 0.90 rad; >2.2 rad cuts!
            q_far_turn = q_right + np.array([0.0, 0.0, 0.0, 0.90, 0.0, 0.0])
            ok3, tag3 = runner._apply_arm_command(tgt2, q_far_turn, q_init)
            self.assertTrue(ok3)
            self.assertEqual(tag3, "swap")
            q_ref_ev = runner.controller._smooth_stream.eval_state_at(time.perf_counter())[0]
            self.assertLessEqual(float(np.max(np.abs(runner._last_accepted_qgoal - q_ref_ev))), 0.90 + 1e-6)
            ok4, tag4 = runner._apply_arm_command(tgt2, q_init + np.array([2.5, 0, 0, 0, 0, 0]), q_init)
            self.assertFalse(ok4)
            self.assertEqual(tag4, "joint_jump_cap")
            # Clear the cut triggered by jump_cap before testing step_once + transient CLAMPED.
            actions.clear()
            runner._cut_issued = False
            runner.step_once()
            # Even when arm is CLAMPED inside base column, continuous gripper still follows cleanly (when not HOLDING),
            # AND transient CLAMPED does NOT issue stream.cut (lets V[-1]=0 chunk glide cleanly to rest).
            prev_g = float(runner._last_sent_grip_m)
            runner.mapper.last_target_p = None
            runner.mapper._project_pose_to_workspace = lambda *_a, **_k: (None, None, ["too_close"])
            runner.detector.open_ratio = 0.05
            st_cl = runner.step_once()
            self.assertEqual(st_cl["state"], "CLAMPED")
            self.assertIn("hand_open_ratio", st_cl)
            self.assertLess(runner._last_sent_grip_m, prev_g - 0.004)
            self.assertNotIn("cut", actions)
            # True lost_timeout MUST still issue stream.cut.
            runner.detector.detected = False
            runner.mapper.last_seen_t = time.perf_counter() - float(hs.lost_timeout_s) - 0.1
            runner.controller._smooth_stream.active = True
            st_lt = runner.step_once()
            self.assertEqual(st_lt["state"], "LOST")
            self.assertEqual(st_lt["reason"], "lost_timeout")
            self.assertIn("cut", actions)
            runner.close()
            lines = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertGreaterEqual(len(lines), 3)
            self.assertIn("detect_ms", lines[0])
            self.assertIn("cmd_action", lines[0])
            self.assertIn("open_ratio", lines[0])
            self.assertEqual(lines[-2]["cmd_action"], "hold:clamped")
            self.assertEqual(lines[-1]["cmd_action"], "cut:lost")
        finally:
            if not runner._closed:
                runner.close()
            if log_path is not None and log_path.exists():
                log_path.unlink()

    def test_estop_hold_only_no_retrace_and_operator_choice(self):
        from utils.estop import DONE, FREEZE, PENDING, RETRACE, EStop

        # Invalid recovery_mode must fail closed.
        with self.assertRaises(ValueError):
            EStop({"recovery_mode": "invalid_mode"})
        # Default EStop preserves grasp/place/teach 'retrace' contract bit-for-bit.
        self.assertEqual(EStop().recovery_mode, "retrace")

        # hold_only EStop: records _ring for soft-brake velocity, NEVER accumulates _P, NEVER spawns retrace!
        es = EStop({"recovery_mode": "hold_only", "freeze_decel_rad_s2": 20.0, "freeze_max_ramp_s": 0.08}, n=6)
        q0 = np.zeros(6)
        v = np.array([0.6, 0.0, 0.0, 0.0, 0.0, 0.0])
        for k in range(25):
            t = 1.0 + k * 0.002
            es.record(q0 + v * (t - 1.0), t)
        self.assertEqual(es.path_len(), 0)
        self.assertEqual(es.trigger("test"), "estop")
        self.assertEqual(es.state, PENDING)

        # First tick -> PENDING->FREEZE with quartic qdd inertia braking; never spawns _plan_worker.
        t_cur = 1.050
        states_seen = []
        qdds_seen = []
        for k in range(30):
            es.control_tick(q0, t_cur + k * 0.002)
            states_seen.append(es.state)
            qdds_seen.append(float(np.max(np.abs(es.qdd_out))))
            if es.finished:
                break
        self.assertTrue(es.finished)
        self.assertEqual(es.state, DONE)
        self.assertIsNone(es._worker)
        self.assertIsNone(es._plan)
        self.assertNotIn(RETRACE, states_seen)
        self.assertIn(FREEZE, states_seen)
        self.assertGreater(max(qdds_seen), 1.0)
        self.assertEqual(es.report.get("end_kind"), "hold_only")

        class _CtrlE:
            _n = 6
            _q_target = np.zeros(6)
            _qd_target = np.ones(6)
            _stop_send = threading.Event()
            _send_thread = None

        ctrl = _CtrlE()
        rep = es.release(ctrl)
        self.assertEqual(rep["end_kind"], "hold_only")
        self.assertFalse(es.latched)
        np.testing.assert_allclose(ctrl._q_target, es._q_end, atol=1e-9)
        np.testing.assert_allclose(ctrl._qd_target, np.zeros(6), atol=1e-9)

        # LiveHandServoRunner passes recovery_mode="hold_only" and allows explicit start or go_ready after EStop!
        cfg = yaml.safe_load((DEV / "config" / "default.yaml").read_text(encoding="utf-8"))
        hs = parse_hand_servo_config(cfg["hand_servo"])
        T_he = load_hand_eye()
        rm = get_shared_robot_model()
        q_init = resolve_sim_cam_q("ready", cfg=cfg, robot=rm)
        seen_estop_cfg = {}
        move_calls = []

        class _StE:
            active = True
            last_q = q_init.copy()
            def cut(self, _n, _s): self.active = False
            def clear(self): self.active = False
        class _CtrlRunner:
            _n = 6
            _q_target = q_init.copy()
            _smooth_stream = _StE()
        class _DrvE:
            def __init__(self, *_a, **_k):
                self._rt_core = type("Rt", (), {"lookup_q_meas": lambda _s, _t: q_init.copy()})()
                self._trace = None
                self._angle_open = 5.408
            def start(self): pass
            def _cached_arm_q(self, poll=False): return q_init.copy()
            def get_gripper_snapshot(self): return {"state": "POSITION", "pos": 2.7}
            def set_monitor_enabled(self, _b): pass
        class _EsE:
            latched = True
            def wait_finished(self, _cb=None): pass
            def release(self, _c): self.latched = False; return {"end_kind": "hold_only"}

        es_mock = _EsE()
        def _estop_inst_cap(ecfg, _c, _d, _r):
            seen_estop_cfg.update(ecfg)
            return es_mock, None

        runner = LiveHandServoRunner(
            cfg, hs, T_he,
            camera=type("CamE", (), {"K": np.eye(3), "close": lambda _s: None})(),
            detector=SyntheticHandDetector(),
            hw_factories={
                "RebotArm": lambda: object(),
                "RebotArmEndPose": lambda _a, **_k: _CtrlRunner(),
                "GraspDriver": _DrvE,
                "estop_install": _estop_inst_cap,
                "move_ready": lambda *_a, **_k: move_calls.append("ready") and None,
                "safe_exit": lambda *_a, **_k: "ended",
            },
        )
        runner.connect_and_ready()
        self.assertEqual(seen_estop_cfg.get("recovery_mode"), "hold_only")
        runner._handle_estop()
        self.assertEqual(runner.mapper.state, "ESTOP")
        self.assertEqual(move_calls, ["ready"])  # still only initial connect_and_ready; no auto-retrace!
        # Operator explicitly picks go_ready (moves directly to ready) or start (resumes tracking)
        c200_r, _ = runner.control({"action": "go_ready"})
        self.assertEqual(c200_r, 200)
        self.assertEqual(len(move_calls), 2)
        self.assertEqual(runner.mapper.state, "PAUSED")
        runner.mapper.estop()
        c200_s, _ = runner.control({"action": "start"})
        self.assertEqual(c200_s, 200)
        self.assertEqual(runner.mapper.state, "LOST")
        runner.close()


if __name__ == "__main__":
    unittest.main()
