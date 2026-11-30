"""Offline tests for static two-view raw FK*HandEye overlap diagnostic."""
from __future__ import annotations

import json
import math
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import urllib.request

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
DEVARM = REPO / "reference" / "reBot-DevArm-Grasp"
for _p in (str(DEVARM), str(DEVARM.parent / "reBotArm_control_py")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.calib.two_view_overlap import (  # noqa: E402
    OVERLAP_BIN_MAGIC,
    OverlapStateStore,
    TwoViewOverlapServer,
    _build_synthetic_pair,
    _deg_array_to_rad,
    _parse_joint_offset_deg,
    _run_selftest,
    build_raw_view,
    capture_static_view,
    compute_fk_tcp,
    evaluate_two_view_overlap,
    main as overlap_main,
    pack_views_binary,
    save_overlap_session,
    wait_until_still,
)


class _FakeCam:
    def __init__(self, color: np.ndarray, depth: np.ndarray, K: np.ndarray) -> None:
        self._color = color
        self._depth = depth
        self.K = K
        self.calls = 0

    def get_frame(self):
        self.calls += 1
        return self._color.copy(), self._depth.copy()

    def get_latest_frame(self):
        self.calls += 1
        return self._color.copy(), self._depth.copy()


class TwoViewOverlapTests(unittest.TestCase):
    def test_raw_projection_preserves_tilt_without_leveling(self):
        # Verify build_raw_view NEVER flattens T_cam2base_raw to horizontal.
        v1, v2, rep = _build_synthetic_pair(err_tilt_deg=4.0, err_shift_m=(0.0, 0.0, 0.0))
        self.assertIsNotNone(v1.plane_raw)
        self.assertIsNotNone(v2.plane_raw)
        self.assertGreater(v1.plane_raw["raw_tilt_deg"], 3.0)
        self.assertGreater(v2.plane_raw["raw_tilt_deg"], 3.0)
        self.assertEqual(rep["verdict_code"], "FAIL")
        self.assertGreater(rep["plane_consistency"]["normal_angle_deg"], 1.5)

    def test_exact_vs_corrupted_handeye_verdict(self):
        _v1_ok, _v2_ok, rep_ok = _build_synthetic_pair(err_tilt_deg=0.0, err_shift_m=(0.0, 0.0, 0.0))
        self.assertEqual(rep_ok["verdict_code"], "PASS")
        self.assertLessEqual(rep_ok["foreground_overlap"]["median_3d_mm"], 3.0)
        self.assertLessEqual(rep_ok["plane_consistency"]["normal_angle_deg"], 0.3)

        _v1_bad, _v2_bad, rep_bad = _build_synthetic_pair(err_tilt_deg=3.5, err_shift_m=(0.012, -0.008, 0.0))
        self.assertEqual(rep_bad["verdict_code"], "FAIL")
        self.assertGreater(rep_bad["foreground_overlap"]["median_3d_mm"], 8.0)
        self.assertIsNotNone(rep_bad["icp_shift"])
        self.assertGreater(rep_bad["icp_shift"]["shift_norm_mm"], 8.0)

    def test_stillness_gate_and_capture_drain(self):
        # First 4 reads move > 1 deg, then stabilize cleanly.
        seq_q = [
            np.array([0.00, 0.5, 1.0, 0.0, 0.8, 0.0]),
            np.array([0.03, 0.5, 1.0, 0.0, 0.8, 0.0]),
            np.array([0.06, 0.5, 1.0, 0.0, 0.8, 0.0]),
            np.array([0.08, 0.5, 1.0, 0.0, 0.8, 0.0]),
        ]
        steady_q = np.array([math.radians(8.0), math.radians(56.05), math.radians(75.90), math.radians(-59.96), 0.0, 0.0])
        idx = {"i": 0}

        def _read_q():
            i = idx["i"]
            idx["i"] += 1
            return seq_q[i] if i < len(seq_q) else steady_q

        ok, span_deg = wait_until_still(_read_q, window_s=0.10, max_span_deg=0.08, timeout_s=1.0)
        self.assertTrue(ok)
        self.assertLessEqual(span_deg, 0.08)

        # Reject capture if joints are still moving continuously.
        mov_idx = {"i": 0}

        def _moving_q():
            mov_idx["i"] += 1
            return np.array([mov_idx["i"] * 0.02, 0.5, 1.0, 0.0, 0.8, 0.0])

        v1_ok, _v2_ok, _ = _build_synthetic_pair()
        cam = _FakeCam(v1_ok.color_bgr, v1_ok.depth_mm, v1_ok.K)
        res_moving = capture_static_view(
            cam, _moving_q, np.eye(4), {}, label="moving", drain_frames=2, log=lambda _s: None
        )
        self.assertIsNone(res_moving)

        # Valid static capture drains frames and checks q bracket.
        cam2 = _FakeCam(v1_ok.color_bgr, v1_ok.depth_mm, v1_ok.K)
        T_he = v1_ok.T_hand_eye
        res_ok = capture_static_view(
            cam2, lambda: steady_q, T_he, {}, label="static", drain_frames=4, apply_comp=False, log=lambda _s: None
        )
        self.assertIsNotNone(res_ok)
        self.assertEqual(cam2.calls, 5)  # 4 drained + 1 capture read
        self.assertLessEqual(res_ok.dq_capture_deg, 1e-6)

    def test_binary_pack_http_server_and_cli_replay(self):
        v1, v2, rep = _build_synthetic_pair()
        pkt = pack_views_binary(7, v1, v2)
        magic, seq, np1, np2, nmv1, nmi1, nmv2 = struct.unpack_from("<4sIIIIII", pkt, 0)
        (nmi2,) = struct.unpack_from("<I", pkt, 28)
        self.assertEqual(magic, OVERLAP_BIN_MAGIC)
        self.assertEqual(seq, 7)
        self.assertGreater(np1, 1000)
        self.assertGreater(np2, 1000)
        expected_len = 32 + (np1 + np2) * 28 + (nmv1 + nmv2) * 20 + (nmi1 + nmi2) * 4
        self.assertEqual(len(pkt), expected_len)

        with tempfile.TemporaryDirectory() as td:
            sdir = Path(td) / "sess"
            save_overlap_session(v1, v2, rep, sdir)
            rc = overlap_main(["--replay", str(sdir), "--no-serve", "--no-comp"])
            self.assertEqual(rc, 0)
            self.assertTrue((sdir / "overlap_top_side.png").is_file())
            png = cv2.imread(str(sdir / "overlap_top_side.png"))
            self.assertIsNotNone(png)
            self.assertEqual(png.shape, (720, 1360, 3))

            # Also verify POST /api/action queues action in live store.
            store = OverlapStateStore(mode="free-j1", interactive=True)
            store.set_views(v1, v2, rep, out_dir=str(sdir))
            srv = TwoViewOverlapServer(store, port=0)
            try:
                url = srv.start()
                req = urllib.request.Request(
                    f"{url}/api/action",
                    data=json.dumps({"action": "capture_1"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=2.0) as r:
                    self.assertTrue(json.loads(r.read().decode("utf-8"))["ok"])
                self.assertEqual(store.pop_action(), "capture_1")
            finally:
                srv.close()

    def test_selftest_entrypoint(self):
        self.assertEqual(_run_selftest(), 0)

    def test_joint_offset_deg_parse_fail_closed(self):
        arr = _parse_joint_offset_deg("0,4,-2.5,0,0,0")
        self.assertEqual(arr.shape, (6,))
        self.assertAlmostEqual(arr[1], 4.0)
        for bad in ("0,4,0,0,0", "0,4,0,0,0,0,0", "0,abc,0,0,0,0",
                    "0,20,0,0,0,0", "0,nan,0,0,0,0", ""):
            with self.assertRaises(ValueError, msg=f"{bad!r} must fail closed"):
                _parse_joint_offset_deg(bad)
        # Default-off contract: no offset -> None -> rad None (bitwise unchanged path).
        self.assertIsNone(_deg_array_to_rad(None))

    def test_replay_joint_offset_compare_and_fail_closed(self):
        v1, v2, rep = _build_synthetic_pair()
        with tempfile.TemporaryDirectory() as td:
            sdir = Path(td) / "sess"
            save_overlap_session(v1, v2, rep, sdir)
            rc = overlap_main([
                "--replay", str(sdir), "--no-serve", "--no-comp",
                "--joint-offset-deg", "0,4,0,0,0,0",
            ])
            self.assertEqual(rc, 0)
            self.assertTrue((sdir / "report_joint_offset.json").is_file())
            self.assertTrue((sdir / "overlap_joint_offset.png").is_file())
            cmp_report = json.loads((sdir / "report_joint_offset.json").read_text())
            self.assertIn("verdict_code", cmp_report)

            # Invalid offset string must exit 2 before any IO.
            rc_bad = overlap_main([
                "--replay", str(sdir), "--no-serve", "--no-comp",
                "--joint-offset-deg", "0,4,0",
            ])
            self.assertEqual(rc_bad, 2)

            # No new flag -> no compensated artifacts (existing contract unchanged).
            sdir2 = Path(td) / "sess_plain"
            save_overlap_session(v1, v2, rep, sdir2)
            rc_plain = overlap_main(["--replay", str(sdir2), "--no-serve", "--no-comp"])
            self.assertEqual(rc_plain, 0)
            self.assertFalse((sdir2 / "report_joint_offset.json").exists())

    def test_workspace_crop_drops_out_of_bounds_foreground(self):
        # 20261130-02 T1/T7: 默认 crop_fg_to_workspace=True 裁掉工作区外前景；
        # crop_fg_to_workspace=False 逐位恢复旧全场景口径；pts_all 均不裁剪。
        v1_ref, _, _ = _build_synthetic_pair()
        pose = v1_ref.T_cam2base_raw
        boxes = (
            ((0.36, -0.20, 0.0), (0.42, -0.14, 0.055), (40, 80, 220)),
            ((0.36, 0.30, 0.0), (0.42, 0.36, 0.060), (210, 110, 40)),
        )
        from scripts.calib.two_view_overlap import render_synthetic_boxes
        c, d = render_synthetic_boxes(v1_ref.K, v1_ref.depth_mm.shape, pose, boxes)
        cfg = {"calibration": {"hand_eye_compensation_m": {"x": 0.0, "y": 0.0, "z": 0.0}}}

        kw = dict(T_cam2base_fallback=pose, label="v", depth_stride=1, mesh_stride=2)
        v_crop = build_raw_view(c, d, v1_ref.K, None, None, cfg, **kw)
        v_full = build_raw_view(c, d, v1_ref.K, None, None, cfg, crop_fg_to_workspace=False, **kw)

        self.assertGreater(len(v_full.pts_fg), 0)
        self.assertGreater(float(v_full.pts_fg[:, 1].max()), 0.28)
        self.assertGreater(float(v_crop.pts_all[:, 1].max()), 0.28)
        self.assertLess(float(v_crop.pts_fg[:, 1].max()), 0.28)
        self.assertLess(len(v_crop.pts_fg), len(v_full.pts_fg))
        # In-workspace foreground survives the crop.
        self.assertGreater(len(v_crop.pts_fg), 0)

    def test_evaluate_workspace_xy_contract(self):
        # 20261130-02 T1/T7: workspace_xy=None 逐位保持旧行为；
        # 显式 workspace_xy 只收缩桌域采样区（dZ_max 不增）。
        v1, v2, rep = _build_synthetic_pair(err_tilt_deg=2.0)
        rep_none = evaluate_two_view_overlap(v1, v2, workspace_xy=None)
        rep_default = evaluate_two_view_overlap(v1, v2)
        self.assertEqual(rep_none, rep_default)

        ws_tight = ((0.40, 0.50), (-0.20, -0.14))
        rep_tight = evaluate_two_view_overlap(v1, v2, workspace_xy=ws_tight)
        z_wide = rep_default["plane_consistency"]["table_z_max_diff_mm"]
        z_tight = rep_tight["plane_consistency"]["table_z_max_diff_mm"]
        self.assertIsNotNone(z_wide)
        self.assertIsNotNone(z_tight)
        self.assertLessEqual(z_tight, z_wide)
        self.assertLess(z_tight, z_wide)

        # --no-ws-crop CLI 参数存在且 replay 可用。
        v1b, v2b, rep_b = _build_synthetic_pair()
        with tempfile.TemporaryDirectory() as td:
            sdir = Path(td) / "sess"
            save_overlap_session(v1b, v2b, rep_b, sdir)
            rc = overlap_main(["--replay", str(sdir), "--no-serve", "--no-comp", "--no-ws-crop"])
            self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
