"""Offline tests for teleop_collect Gemini 305 RGB + RGB-D live preview reuse."""
from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEVARM = REPO_ROOT / "reference" / "reBot-DevArm-Grasp"
TOOLS = REPO_ROOT / "tools"
for _p in (str(DEVARM), str(TOOLS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _map_payload() -> dict:
    return {
        "schema_version": 1,
        "joints": [
            *[
                {
                    "leader_id": i,
                    "direction": 1.0,
                    "scale": 1.0,
                    "leader_zero_deg": 0.0,
                    "follower_zero_rad": 0.0,
                    "leader_range_deg": [-120.0, 120.0],
                    "follower_limit_rad": [-2.5, 2.5],
                }
                for i in range(6)
            ],
            {
                "leader_id": 6,
                "direction": 1.0,
                "scale": 1.0,
                "leader_zero_deg": 5.0,
                "follower_zero_rad": 0.0,
                "leader_range_deg": [-10.0, 70.0],
                "follower_limit_rad": [0.0, 5.3],
                "leader_closed_deg": 5.0,
                "leader_open_deg": 50.0,
            },
        ],
    }


class _FakeCv2:
    import cv2 as _real_cv2

    WINDOW_NORMAL = _real_cv2.WINDOW_NORMAL
    WINDOW_KEEPRATIO = _real_cv2.WINDOW_KEEPRATIO
    WND_PROP_VISIBLE = _real_cv2.WND_PROP_VISIBLE
    EVENT_LBUTTONDOWN = _real_cv2.EVENT_LBUTTONDOWN
    EVENT_RBUTTONDOWN = _real_cv2.EVENT_RBUTTONDOWN
    INTER_AREA = _real_cv2.INTER_AREA
    INTER_LINEAR = _real_cv2.INTER_LINEAR
    INTER_NEAREST = _real_cv2.INTER_NEAREST
    COLORMAP_TURBO = _real_cv2.COLORMAP_TURBO
    CV_32F = _real_cv2.CV_32F
    CC_STAT_AREA = _real_cv2.CC_STAT_AREA
    MARKER_CROSS = _real_cv2.MARKER_CROSS
    FONT_HERSHEY_SIMPLEX = _real_cv2.FONT_HERSHEY_SIMPLEX
    LINE_AA = _real_cv2.LINE_AA

    GaussianBlur = staticmethod(_real_cv2.GaussianBlur)
    Sobel = staticmethod(_real_cv2.Sobel)
    Laplacian = staticmethod(_real_cv2.Laplacian)
    erode = staticmethod(_real_cv2.erode)
    connectedComponentsWithStats = staticmethod(_real_cv2.connectedComponentsWithStats)
    applyColorMap = staticmethod(_real_cv2.applyColorMap)
    resize = staticmethod(_real_cv2.resize)
    addWeighted = staticmethod(_real_cv2.addWeighted)
    putText = staticmethod(_real_cv2.putText)
    drawMarker = staticmethod(_real_cv2.drawMarker)

    def __init__(self, keys=None, visible: float = 1.0):
        self.keys = list(keys or [])
        self.visible = visible
        self.windows = []
        self.shown = []
        self.destroyed = []
        self.mouse_cb = None

    def namedWindow(self, name, flags=0):
        self.windows.append((name, flags))

    def resizeWindow(self, name, w, h):
        pass

    def setMouseCallback(self, name, cb):
        self.mouse_cb = cb

    def imshow(self, name, img):
        self.shown.append((name, tuple(img.shape), img.copy()))

    def getWindowProperty(self, name, prop):
        return self.visible

    def waitKey(self, delay=0):
        if self.keys:
            return self.keys.pop(0)
        return -1

    def destroyWindow(self, name):
        self.destroyed.append(name)


class RgbdPreviewUnitTests(unittest.TestCase):
    def test_render_rgbd_split_panel_depth_height_blend_and_global(self):
        from utils.live_ui import render_rgbd_split_panel, rgbd_fit_table_plane

        h, w = 240, 320
        K = np.array([[300.0, 0.0, 160.0], [0.0, 300.0, 120.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        bgr = np.full((h, w, 3), 80, dtype=np.uint8)
        bgr[:, :160, 1] = 180
        mm = np.full((h, w), 420.0, dtype=np.float32)
        mm[80:140, 110:190] = 350.0  # raised tabletop object
        mm[0:5, :] = np.nan

        img_d, rects, info = render_rgbd_split_panel(
            bgr, mm, K=K, mode="depth", panel_width=240,
            hud_text="ACTIVE | scale=0.45", footer_text="test footer",
        )
        self.assertEqual(len(rects), 2)
        self.assertEqual(img_d.shape[1], 480)
        self.assertAlmostEqual(info["probe_z_mm"], 350.0, places=1)
        self.assertIsNotNone(info["probe_xyz_mm"])

        plane = rgbd_fit_table_plane(mm, K, far_mm=500.0)
        self.assertIsNotNone(plane)
        g_bgr = np.full((120, 160, 3), 40, dtype=np.uint8)
        img_h, _, _ = render_rgbd_split_panel(
            bgr, mm, K=K, mode="height", plane=plane, blend=True, global_bgr=g_bgr, panel_width=240,
        )
        self.assertGreater(img_h.shape[0], img_d.shape[0])
        self.assertEqual(img_h.shape[1], 480)

        img_no_d, _, info_no_d = render_rgbd_split_panel(bgr, None, K=K, panel_width=240)
        self.assertEqual(img_no_d.shape[1], 480)
        self.assertIsNone(info_no_d["probe_z_mm"])

    def test_async_preview_keys_mouse_probe_and_view_toggles(self):
        from utils.live_ui import AsyncRgbdPreview

        fake_cv = _FakeCv2(keys=[ord("m"), ord("b"), ord("g"), ord("v"), 32, ord("c"), ord("q")])
        prev = AsyncRgbdPreview(panel_width=240, max_fps=100.0, cv2_mod=fake_cv)
        self.assertTrue(prev.start())
        try:
            K = np.array([[300.0, 0.0, 160.0], [0.0, 300.0, 120.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            rgb = np.full((240, 320, 3), 100, dtype=np.uint8)
            mm = np.full((240, 320), 400.0, dtype=np.float32)
            prev.submit(rgb, mm, K=K, hud_text="ALIGNING", cam_seq=1)
            deadline = time.monotonic() + 2.0
            got_keys = []
            while time.monotonic() < deadline and (not fake_cv.shown or len(got_keys) < 4):
                k = prev.pump_window()
                if k is not None:
                    got_keys.append(k)
                time.sleep(0.01)
            self.assertGreater(len(fake_cv.shown), 0)
            # 20261209-01 T3: 'g' toggles edges (consumed; 'e' is the estop
            # window key); 'v' is the clutch key forwarded to the teleop loop
            # alongside space/c/q.
            self.assertEqual(got_keys, ["v", " ", "c", "q"])
            self.assertEqual(prev._mode, "height")
            self.assertTrue(prev._blend)
            self.assertFalse(prev._show_edges)

            # Simulate left-click inside right panel to probe pixel
            self.assertIsNotNone(fake_cv.mouse_cb)
            fake_cv.mouse_cb(fake_cv.EVENT_LBUTTONDOWN, 300, 100, 0, None)
            self.assertIsNotNone(prev._probe_uv)
            fake_cv.mouse_cb(fake_cv.EVENT_RBUTTONDOWN, 300, 100, 0, None)
            self.assertIsNone(prev._probe_uv)

            # Window close X triggers clean quit token
            fake_cv.visible = 0.0
            self.assertEqual(prev.pump_window(), "__close__")
        finally:
            prev.close()
        self.assertEqual(len(fake_cv.destroyed), 1)


class TeleopCollectPreviewWiringTests(unittest.TestCase):
    def test_cli_validation_fail_closed(self):
        import teleop_collect

        self.assertEqual(teleop_collect.main(["--sim-only", "--preview-width", "80"]), 2)
        self.assertEqual(teleop_collect.main(["--sim-only", "--scene-3d-cpp"]), 2)
        self.assertEqual(teleop_collect.main(["--sim-only", "--scene-3d", "--scene-3d-live-map", "--no-estop"]), 2)

    def test_run_live_opens_rgbd_preview_and_quits_via_cv_key(self):
        import teleop_collect

        with tempfile.TemporaryDirectory() as td:
            mpath = Path(td) / "map.json"
            mpath.write_text(json.dumps(_map_payload()), encoding="utf-8")
            cfg = yaml.safe_load((DEVARM / "config" / "default.yaml").read_text(encoding="utf-8"))
            cfg = dict(cfg)
            cfg["teleop"] = {**dict(cfg.get("teleop") or {}), "map_path": str(mpath), "poll_hz": 50.0}

            class _FakeTapCam:
                K = np.array([[300.0, 0.0, 160.0], [0.0, 300.0, 120.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                last_frame_meta = {"color_shape": [240, 320], "depth_shape": [240, 320]}

                def warm_up(self, n=1):
                    pass

                def get_frame(self):
                    return (
                        np.full((240, 320, 3), 90, dtype=np.uint8),
                        np.full((240, 320), 420.0, dtype=np.uint16),
                    )

                def close(self):
                    pass

            class _FakeLeader:
                def __init__(self, *a, **k):
                    pass

                def connect(self):
                    pass

                def close(self):
                    pass

                def read(self):
                    return type("S", (), {"ok": True, "positions_deg": np.zeros(7)})()

            class _FakePlanner:
                lo = np.full(6, -2.5)
                hi = np.full(6, 2.5)
                finger_pts = None
                housing_pts = None

                def fk_tcp(self, q):
                    return teleop_collect._FakeIK().fk_tcp(q)

                _planner = None

            class _FakeRunner:
                def __init__(self, *a, camera=None, **k):
                    self.camera = camera
                    self.ik = _FakePlanner()
                    self.T_he = np.eye(4)
                    self.robot = None
                    self._max_jvel = [0.9] * 6
                    self._ready_cfg = {}
                    self.estop = type("E", (), {"latched": False})()
                    gd = teleop_collect._FakeGripper()
                    gd._trace = teleop_collect._FakeTrace()
                    self.grasp_driver = gd
                    self.controller = type("C", (), {"_smooth_stream": teleop_collect._FakeStream()})()

                def connect_and_ready(self):
                    pass

                def _read_cached_q(self):
                    return np.zeros(6)

                def _wait_stream_cut(self, *a, **k):
                    pass

                def close(self, *, direct_to_rest=False):
                    if self.camera is not None:
                        self.camera.close()

            class _FakeRec:
                def __init__(self, *a, **k):
                    self.enabled = True
                    self.disabled_reason = ""

                def begin_episode(self, **k):
                    return "ep_prev"

                def push_demo_frame(self, *a, **k):
                    return True

                def end_episode(self, *a, **k):
                    pass

                def close(self, **k):
                    pass

            class _FakeArmPl:
                def _ensure_collision_model(self):
                    return True

                def _collision_check_q(self, *a, **k):
                    return []

            fake_cv = _FakeCv2(keys=[-1, -1, ord("q")])
            s3d_submits = []

            class _FakeS3dWorker:
                def submit(self, *a, **k):
                    s3d_submits.append((tuple(a[0].shape), tuple(a[1].shape)))

                def close(self):
                    pass

            class _FakeS3dServer:
                def close(self):
                    pass

            s3d_srv = _FakeS3dServer()
            s3d_w = _FakeS3dWorker()

            args = teleop_collect.build_parser().parse_args(
                ["--live", "--preview-width", "240", "--preview-mode", "depth", "--scene-3d"]
            )
            with mock.patch("hand_servo_live._open_wrist_camera", return_value=_FakeTapCam()):
                rc = teleop_collect.run_live(
                    args,
                    cfg,
                    max_loops=15,
                    hw_factories={
                        "check_can": lambda iface="can0": None,
                        "resolve_backend": lambda *a: "cpp",
                        "open_wrist_camera": lambda *a, **k: _FakeTapCam(),
                        "load_hand_eye": lambda: np.eye(4),
                        "LiveHandServoRunner": _FakeRunner,
                        "ArmPlanner": _FakeArmPl,
                        "DatasetRecorder": _FakeRec,
                        "LeaderArmReader": _FakeLeader,
                        "move_ready": lambda *a, **k: None,
                        "open_preview": True,
                        "cv2_mod": fake_cv,
                        "start_scene_3d_server": lambda *a, **k: (True, s3d_w, s3d_srv, None, None),
                    },
                )
            self.assertEqual(rc, 0)
            self.assertEqual(len(fake_cv.windows), 1)
            self.assertGreater(len(fake_cv.destroyed), 0)
            self.assertGreater(len(s3d_submits), 0)


if __name__ == "__main__":
    unittest.main()
