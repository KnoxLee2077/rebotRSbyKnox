"""Offline tests for 20261201-04 asynchronous grasp dataset recorder.

All tests use synthetic arrays/temporary directories; no camera, motor, mount
or real dataset directory is touched.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np

_REPO = Path(__file__).resolve().parents[1]
_DEVARM = _REPO / "reference" / "reBot-DevArm-Grasp"
sys.path.insert(0, str(_DEVARM))

import scripts.main as main_mod  # noqa: E402
import utils.dataset_recorder as dr  # noqa: E402
from utils import live_ui  # noqa: E402
from utils.dataset_recorder import (  # noqa: E402
    DatasetRecorder,
    check_storage_ready,
    compute_calib_fingerprints,
    parse_dataset_log_config,
)


def _cfg(root: Path, **over):
    raw = {
        "enabled": True,
        "root_dir": str(root),
        "require_mount_root": None,
        "min_free_gb": 0.5,
        "queue_maxsize": over.pop("queue_maxsize", 4),
        "flush_timeout_s": over.pop("flush_timeout_s", 2.0),
    }
    raw.update(over)
    return parse_dataset_log_config(raw)


def _frame(seed: int = 1, shape=(24, 32, 3)) -> np.ndarray:
    img = np.zeros(shape, dtype=np.uint8)
    img[:, :, 1] = np.uint8(seed % 255)
    img[2:8, 3:9] = (seed * 37) % 255
    return img


def _depth(shape=(24, 32), value=500) -> np.ndarray:
    d = np.zeros(shape, dtype=np.uint16)
    d[4:20, 5:28] = value
    return d


class DatasetConfigTests(unittest.TestCase):
    def test_parse_valid_and_cli_override(self):
        c = parse_dataset_log_config(
            {"enabled": False, "root_dir": "abc", "queue_maxsize": 8},
            cli_enabled=True,
            cli_dir="/tmp/custom-dataset",
        )
        self.assertTrue(c.enabled)
        self.assertEqual(c.root_dir, "/tmp/custom-dataset")
        self.assertEqual(c.queue_maxsize, 8)
        self.assertTrue(c.save_global_cam)
        self.assertTrue(c.upgrade_on_failure)

    def test_parse_rejects_invalid_values_fail_closed(self):
        bad = [
            {"enabled": "yes"},
            {"queue_maxsize": True},
            {"queue_maxsize": 1},
            {"queue_maxsize": 129},
            {"flush_timeout_s": float("nan")},
            {"flush_timeout_s": 0.0},
            {"flush_timeout_s": 16.0},
            {"min_free_gb": -1.0},
            {"min_free_gb": 0.1},
            {"root_dir": ""},
            {"require_mount_root": 3},
            {"save_global_cam": 1},
            {"upgrade_on_failure": "false"},
            {"save_trace": None},
        ]
        for raw in bad:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                parse_dataset_log_config(raw)

    def test_root_dir_is_anchored_to_project_root_not_cwd(self):
        with tempfile.TemporaryDirectory() as td:
            proj = Path(td) / "project"
            proj.mkdir()
            cfg = parse_dataset_log_config({
                "enabled": True, "root_dir": "../data_out", "require_mount_root": None,
            })
            old = os.getcwd()
            try:
                os.chdir(td)
                rec = DatasetRecorder(cfg, project_root=proj, runtime_config={})
            finally:
                os.chdir(old)
            try:
                self.assertEqual(rec.root_dir, (proj / "../data_out").resolve())
            finally:
                rec.close(0.1)


class DatasetCliGateTests(unittest.TestCase):
    def _assert_exit2(self, argv):
        buf = io.StringIO()
        with contextlib.redirect_stderr(buf), self.assertRaises(SystemExit) as cm:
            main_mod.parse_args(argv)
        self.assertEqual(cm.exception.code, 2)
        self.assertIn("dataset", buf.getvalue())

    def test_dataset_mutexes_exit_before_power(self):
        self._assert_exit2(["--dataset-log", "--dry-run"])
        self._assert_exit2(["--dataset-log", "--stop"])
        self._assert_exit2(["--dataset-log", "--teach"])
        self._assert_exit2(["--dataset-dir", "/tmp/x"])

    def test_dataset_log_no_estop_is_not_mutually_exclusive(self):
        args = main_mod.parse_args(["--dataset-log", "--no-estop"])
        self.assertTrue(args.dataset_log)
        self.assertTrue(args.no_estop)

    def test_invalid_yaml_config_fails_before_camera_construction(self):
        from utils import live_ui
        cfg = {
            "robot": {},
            "camera": {"type": "realsense"},
            "dataset_log": {"enabled": True, "queue_maxsize": -1},
        }
        cam_factory = mock.Mock()
        ops = SimpleNamespace(
            project_root=_DEVARM,
            parse_teach_joints=lambda s: [True] * 6,
            load_config=lambda _p: cfg,
            make_camera=cam_factory,
        )
        args = main_mod.parse_args(["--dataset-log"])
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            st = live_ui.prepare_live_startup(
                args, ops=ops, validate_side_gates_fn=lambda _a, _c: 0,
            )
        self.assertIsNone(st)
        self.assertIn("invalid dataset_log configuration", buf.getvalue())
        cam_factory.assert_not_called()


class DatasetRecorderCoreTests(unittest.TestCase):
    def _project(self, td: str) -> Path:
        proj = Path(td) / "project"
        (proj / "config" / "calibration" / "orbbec_gemini2").mkdir(parents=True)
        return proj

    def test_atomic_publish_manifest_and_index(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "data" / "grasp_episodes"
            rec = DatasetRecorder(_cfg(root), project_root=self._project(td), runtime_config={})
            ep = rec.begin_episode(target_class="block")
            self.assertIsNotNone(ep)
            img, depth = _frame(9), _depth()
            self.assertTrue(rec.push_keyframe(
                ep, "ready", color_bgr=img, depth_mm=depth,
                mask=(depth > 0).astype(np.uint8), K=np.eye(3), T_cam2base=np.eye(4),
                t_cam_mono=2.0, t_q_mono=1.99,
            ))
            trace = Path(td) / "source_trace.npz"
            np.savez_compressed(trace, q=np.arange(6))
            rec.end_episode(ep, ok=True, trace_src_path=trace)
            out = rec.close(2.0)
            self.assertTrue(out["completed"])
            eps = list(root.glob("*/ep_*"))
            self.assertEqual(len(eps), 1)
            self.assertFalse(str(eps[0]).endswith(".partial"))
            self.assertEqual(list(root.glob("*/*.partial")), [])
            manifest = json.loads((eps[0] / "manifest.json").read_text())
            self.assertEqual(manifest["schema_version"], "1.0")
            self.assertEqual(manifest["status"], "raw")
            self.assertTrue(manifest["ok"])
            self.assertIsNone(manifest["failure_code"])
            self.assertEqual(manifest["trace_file"], "trace.npz")
            self.assertTrue((eps[0] / "trace.npz").is_file())
            self.assertEqual(len(manifest["frames"]), 1)
            fr = manifest["frames"][0]
            self.assertEqual(fr["camera_id"], "wrist")
            self.assertAlmostEqual(fr["dt_cam_q_ms"], 10.0, places=5)
            self.assertGreater(fr["valid_depth_frac"], 0.0)
            self.assertGreater(fr["mask_valid_depth_frac"], 0.99)
            self.assertIn("blur_laplacian_var", fr)
            idx = root.parent / "manifests" / "index.jsonl"
            lines = idx.read_text().strip().splitlines()
            self.assertEqual(len(lines), 1)
            self.assertEqual(json.loads(lines[0])["episode_id"], ep)

    def test_unfinished_episode_remains_partial(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "episodes"
            rec = DatasetRecorder(_cfg(root), project_root=Path(td), runtime_config={})
            ep = rec.begin_episode()
            self.assertTrue(rec.push_keyframe(ep, "ready", color_bgr=_frame()))
            time.sleep(0.15)
            partials = list(root.glob("*/*.partial"))
            self.assertEqual(len(partials), 1)
            rec.close(0.5)
            finals = [p for p in root.glob("*/ep_*") if not p.name.endswith(".partial")]
            self.assertEqual(finals, [])
            self.assertEqual(len(list(root.glob("*/*.partial"))), 1)

    def test_deepcopy_isolates_caller_mutation(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "episodes"
            rec = DatasetRecorder(_cfg(root), project_root=Path(td), runtime_config={})
            ep = rec.begin_episode()
            img = _frame(77)
            original_green = int(img[0, 0, 1])
            self.assertTrue(rec.push_keyframe(ep, "ready", color_bgr=img, depth_mm=_depth()))
            img[:] = 0
            rec.end_episode(ep, ok=True)
            self.assertTrue(rec.close(2.0)["completed"])
            final = next(root.glob("*/ep_*"))
            manifest = json.loads((final / "manifest.json").read_text())
            saved = cv2.imread(str(final / manifest["frames"][0]["color_file"]))
            self.assertEqual(int(saved[0, 0, 1]), original_green)
            self.assertTrue(np.any(saved != 0))

    def test_bounded_frame_backpressure_never_loses_end_or_close(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "episodes"
            rec = DatasetRecorder(
                _cfg(root, queue_maxsize=2), project_root=Path(td), runtime_config={},
            )
            ep = rec.begin_episode()
            entered = threading.Event()
            release = threading.Event()
            real_imwrite = cv2.imwrite

            def slow_imwrite(path, img):
                entered.set()
                release.wait(1.0)
                return real_imwrite(path, img)

            with mock.patch.object(dr.cv2, "imwrite", side_effect=slow_imwrite):
                self.assertTrue(rec.push_keyframe(ep, "ready", color_bgr=_frame(1)))
                self.assertTrue(entered.wait(1.0))
                t0 = time.monotonic()
                for i in range(8):
                    rec.push_keyframe(ep, "pre_close", color_bgr=_frame(i + 2), depth_mm=_depth())
                self.assertLess(time.monotonic() - t0, 0.05)
                self.assertGreater(rec.dropped_frames, 0)
                rec.end_episode(ep, ok=True)
                release.set()
                out = rec.close(2.0)
            self.assertTrue(out["completed"])
            self.assertGreater(out["dropped_frames"], 0)
            finals = list(root.glob("*/ep_*"))
            self.assertEqual(len(finals), 1)
            manifest = json.loads((finals[0] / "manifest.json").read_text())
            self.assertEqual(manifest["dropped_frames"], out["dropped_frames"])
            self.assertGreaterEqual(len(manifest["frames"]), 1)

    def test_mount_space_and_write_failures_are_contained(self):
        with tempfile.TemporaryDirectory() as td:
            under_mount = Path("/mnt/rebot/rebotRS/datasets/grasp_episodes")
            outside_mount = Path(td) / "episodes"
            with mock.patch.object(dr.os.path, "ismount", return_value=False):
                ok, reason = check_storage_ready(
                    under_mount, require_mount_root="/mnt/rebot", min_free_gb=0.5,
                )
                self.assertFalse(ok)
                self.assertIn("not mounted", reason)
                ok_out, reason_out = check_storage_ready(
                    outside_mount, require_mount_root="/mnt/rebot", min_free_gb=0.5,
                )
                self.assertTrue(ok_out, reason_out)
            usage = os.statvfs(td)
            del usage  # only ensure the real path itself is valid; disk result is mocked below
            fake_usage = type("U", (), {"free": 1})()
            with mock.patch.object(dr.shutil, "disk_usage", return_value=fake_usage):
                ok, reason = check_storage_ready(
                    outside_mount, require_mount_root=None, min_free_gb=0.5,
                )
                self.assertFalse(ok)
                self.assertIn("free space", reason)

            root = Path(td) / "episodes2"
            rec = DatasetRecorder(_cfg(root), project_root=Path(td), runtime_config={})
            ep = rec.begin_episode()
            with mock.patch.object(dr.cv2, "imwrite", side_effect=OSError("No space left")):
                rec.push_keyframe(ep, "ready", color_bgr=_frame())
                rec.end_episode(ep, ok=True)
                out = rec.close(1.0)
            self.assertIsInstance(out["completed"], bool)
            self.assertIsNotNone(rec.disabled_reason)

    def test_rapid_begin_push_end_close_never_drops_frames(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "episodes"
            for idx in range(5):
                sub = root / f"run_{idx}"
                rec = DatasetRecorder(_cfg(sub), project_root=Path(td), runtime_config={})
                ep = rec.begin_episode(target_class="block")
                self.assertIsNotNone(ep)
                self.assertTrue(rec.push_keyframe(ep, "ready", color_bgr=_frame(idx + 1), depth_mm=_depth()))
                rec.end_episode(ep, ok=True)
                out = rec.close(2.0)
                self.assertTrue(out["completed"])
                self.assertEqual(out["dropped_frames"], 0)
                final = next(sub.glob("*/ep_*"))
                manifest = json.loads((final / "manifest.json").read_text())
                self.assertEqual(len(manifest["frames"]), 1)
                self.assertEqual(manifest["frames"][0]["tag"], "ready")

    def test_end_episode_backfills_target_class(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "data" / "grasp_episodes"
            rec = DatasetRecorder(_cfg(root), project_root=Path(td), runtime_config={})
            ep = rec.begin_episode()
            rec.push_keyframe(ep, "ready", color_bgr=_frame(2))
            rec.end_episode(ep, ok=True, target_class="orange_block")
            self.assertTrue(rec.close(2.0)["completed"])
            final = next(root.glob("*/ep_*"))
            manifest = json.loads((final / "manifest.json").read_text())
            self.assertEqual(manifest["target_class"], "orange_block")
            idx_lines = (root.parent / "manifests" / "index.jsonl").read_text().strip().splitlines()
            self.assertEqual(json.loads(idx_lines[0])["target_class"], "orange_block")

    def test_vlm_flow_sync_capture_live_extrinsics_retry_pre_close_and_target_class(self):
        import utils.vlm_flow as vlm_flow

        T_ready = np.eye(4)
        T_pre1 = np.eye(4)
        T_pre1[0, 3] = 0.21
        T_pre2 = np.eye(4)
        T_pre2[0, 3] = 0.32
        T_post = np.eye(4)
        T_post[2, 3] = 0.44
        live_poses = iter([T_pre1, T_pre2, T_post])

        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "episodes"
            rec = DatasetRecorder(_cfg(root), project_root=Path(td), runtime_config={})
            ops = SimpleNamespace(
                project_root=Path(td),
                read_arm_joint_positions=lambda _c: np.zeros(6),
                cam_to_base=lambda _he, _gd, _cfg: next(live_poses),
            )

            def fake_impl(**kw):
                dctx = kw["dataset_ctx"]
                dctx["T_cam2base"] = T_ready
                self.assertTrue(dctx["push_snapshot"](
                    "ready", color_bgr=_frame(1), depth_mm=_depth(), T_cb=T_ready,
                ))
                self.assertTrue(dctx["capture_sync"]("pre_close"))
                self.assertTrue(dctx["capture_sync"]("pre_close"))
                self.assertTrue(dctx["capture_sync"]("post_lift"))
                self.assertTrue(dctx["capture_sync"]("post_lift"))
                return {
                    "status": "ok",
                    "grasp_ok": True,
                    "class_name": "purple_cup",
                    "exec_report": {
                        "status": "holding",
                        "ok": True,
                        "attempts": [{"attempt": 1}, {"attempt": 2}],
                    },
                }

            with mock.patch.object(vlm_flow, "_run_single_grasp_round_impl", side_effect=fake_impl):
                vlm_flow.run_single_grasp_round(
                    state=vlm_flow.LiveSessionState(),
                    ops=ops,
                    vlm_ctrl=mock.Mock(),
                    args=SimpleNamespace(dry_run=False, side=False),
                    rt_params={},
                    cfg={},
                    ready_cfg={},
                    yolo_opts={},
                    j1lead_cfg=None,
                    side_reobs_cfg={},
                    side_env=None,
                    place_state=None,
                    global_cam_session=None,
                    att_failed_keys=[],
                    controller=mock.Mock(),
                    grasp_driver=mock.Mock(),
                    cam=SimpleNamespace(get_frame=lambda: (_frame(5), _depth())),
                    model=mock.Mock(),
                    K=np.eye(3),
                    T_hand_eye=np.eye(4),
                    estop=None,
                    teach_mask=None,
                    window_name="t",
                    display_scale=1.0,
                    predict_live=lambda *a: None,
                    resolved_rt_backend="cpp",
                    resolved_planner_backend="cpp",
                    chat_server=None,
                    live_worker=None,
                    scene_3d_worker=None,
                    ui_ka=None,
                    dataset_recorder=rec,
                )
            self.assertTrue(rec.close(2.0)["completed"])
            final = next(root.glob("*/ep_*"))
            manifest = json.loads((final / "manifest.json").read_text())
            self.assertEqual(manifest["target_class"], "purple_cup")
            self.assertEqual(len(manifest["attempts"]), 2)
            by_fid = {fr["frame_id"]: fr for fr in manifest["frames"]}
            self.assertEqual(sorted(by_fid), [
                "wrist_post_lift", "wrist_pre_close", "wrist_pre_close_2", "wrist_ready",
            ])
            self.assertAlmostEqual(by_fid["wrist_ready"]["T_cam2base"][0][3], 0.0)
            self.assertAlmostEqual(by_fid["wrist_pre_close"]["T_cam2base"][0][3], 0.21)
            self.assertAlmostEqual(by_fid["wrist_pre_close_2"]["T_cam2base"][0][3], 0.32)
            self.assertAlmostEqual(by_fid["wrist_post_lift"]["T_cam2base"][2][3], 0.44)

    def test_confirm_abort_estop_without_side_dir_maps_to_estop(self):
        import utils.side_session as side_session
        import utils.vlm_flow as vlm_flow
        from utils.estop import EStopAbort

        ops = SimpleNamespace(
            project_root=_DEVARM,
            estop_ctx=lambda *a, **k: None,
            estop_check=lambda: None,
            estop_recover=lambda *a, **k: True,
            side_confirm_lines=lambda *a, **k: ["confirm?"],
            side_confirm_prompt=lambda *a, **k: "confirm",
            side_stdin_poll=lambda: None,
            show_scaled=lambda *a, **k: None,
            cv2=cv2,
        )
        stop_record: dict = {}
        with mock.patch.object(side_session, "run_side_confirm_prompt", side_effect=EStopAbort("e")):
            exec_res = side_session.execute_planned_grasp_stage(
                ops=ops,
                args=SimpleNamespace(stop=False, dry_run=False, log=False, observe_log=False, side=True, cam_sync=False),
                prep={
                    "att_sel": {"family": "side", "side": {"confirm_required": True}},
                    "att_family": "side",
                    "eff_vs_cfg": SimpleNamespace(),
                    "servo_state": {"result": None},
                    "planned_jaw_open_m": 0.09,
                    "direct_land_extra_m": 0.0,
                },
                sv_bundle=None,
                best=SimpleNamespace(class_name="block"),
                bf_info={},
                grasp6d=(0.3, 0.0, 0.05, 0.0, 1.0, 0.0),
                pre6d=(0.25, 0.0, 0.05, 0.0, 1.0, 0.0),
                tabletop_rpy=None,
                reobserve_record=None,
                att_scored=True,
                att_cfg=SimpleNamespace(side_confirm=True),
                att_failed_keys=[],
                asel={},
                side_skip_confirm=False,
                side_env=object(),
                side_dir=None,
                side_images=[],
                side_record=None,
                servo_dir_rel=None,
                stop_hook=None,
                stop_record=stop_record,
                exec_report={},
                table_z_m=0.0,
                pregrasp_offset_m=0.05,
                K=np.eye(3),
                T_hand_eye=np.eye(4),
                T_cam2base=np.eye(4),
                cfg={},
                grasp_cfg={},
                ready_cfg={},
                j1lead_cfg=None,
                side_reobs_cfg={"side_mode": "reobserve"},
                descend_lin_vel_m_s=None,
                to_pregrasp_lin_vel_m_s=None,
                to_pregrasp_scales={},
                descend_min_duration_s=None,
                descend_ease_out_alpha=0.0,
                pregrasp_settle_s=0.0,
                descend_settle_s=0.0,
                side_descend={},
                side_descend_scales={},
                controller=mock.Mock(),
                grasp_driver=mock.Mock(),
                cam=mock.Mock(),
                predict_live=lambda *a: [],
                resolved_rt_backend="cpp",
                resolved_planner_backend="cpp",
                estop=None,
                window_name="t",
                display_scale=1.0,
                need_ready=False,
                frozen=False,
                last_display=None,
                g_trace_start_mono=0.0,
                set_active_obs_recorder=lambda r: None,
                remount_free_j1_fn=lambda nr: None,
            )
        self.assertTrue(exec_res["estop_triggered"])
        self.assertEqual(exec_res["dataset_abort_kind"], "estop")
        ok, failure_code, abort_reason = vlm_flow._dataset_outcome_from_round({
            "status": "aborted",
            "estop_triggered": exec_res["estop_triggered"],
            "dataset_abort_kind": exec_res["dataset_abort_kind"],
        })
        self.assertIs(ok, False)
        self.assertIsNone(failure_code)
        self.assertEqual(abort_reason, "estop")

    def test_yaml_enabled_dataset_log_enables_motion_trace(self):
        with tempfile.TemporaryDirectory() as td:
            created = []
            orig_cls = dr.DatasetRecorder

            def _make(*a, **kw):
                inst = orig_cls(*a, **kw)
                created.append(inst)
                return inst

            for save_trace, expected in ((True, True), (False, False)):
                cfg = {
                    "robot": {"planner_backend": "python", "rt_backend": "python", "motion_trace": {"enabled": False}},
                    "camera": {"type": "realsense"},
                    "dataset_log": {
                        "enabled": True,
                        "root_dir": td,
                        "require_mount_root": None,
                        "save_trace": save_trace,
                    },
                }
                ops = SimpleNamespace(
                    project_root=_DEVARM,
                    parse_teach_joints=lambda s: [True] * 6,
                    load_config=lambda _p: cfg,
                    make_camera=mock.Mock(),
                )
                args = main_mod.parse_args(["--legacy", "--planner-backend", "python", "--rt-backend", "python"])
                with mock.patch.object(dr, "DatasetRecorder", side_effect=_make):
                    st = live_ui.prepare_live_startup(
                        args, ops=ops, validate_side_gates_fn=lambda _a, _c: 2,
                    )
                self.assertIsNone(st)
                self.assertEqual(cfg["robot"]["motion_trace"]["enabled"], expected)
            for inst in created:
                inst.close(0.5)

    def test_failure_upgrade_physical_copies_and_fingerprint_refresh(self):
        with tempfile.TemporaryDirectory() as td:
            proj = self._project(td)
            he = proj / "config" / "calibration" / "orbbec_gemini2" / "hand_eye.npz"
            he.write_bytes(b"first")
            root = Path(td) / "episodes"
            runtime_cfg = {"camera": {"type": "orbbec_gemini2"}, "calibration": {}}
            rec = DatasetRecorder(_cfg(root), project_root=proj, runtime_config=runtime_cfg)

            trace = Path(td) / "trace_src.npz"
            np.savez_compressed(trace, x=np.arange(4))
            servo = Path(td) / "servo_src"
            servo.mkdir()
            (servo / "iters.jsonl").write_text("{}\n")
            ep1 = rec.begin_episode()
            rec.end_episode(
                ep1, ok=False, failure_code="empty_grasp",
                attitude_full={"candidates": [{"why": "x"}]},
                trace_src_path=trace, servo_src_dir=servo,
            )
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and not [
                p for p in root.glob("*/ep_*") if not p.name.endswith(".partial")
            ]:
                time.sleep(0.01)
            finals1 = [p for p in root.glob("*/ep_*") if not p.name.endswith(".partial")]
            self.assertEqual(len(finals1), 1)
            final1 = finals1[0]
            trace.unlink()
            (servo / "iters.jsonl").unlink()
            servo.rmdir()
            self.assertTrue((final1 / "trace.npz").is_file())
            self.assertTrue((final1 / "servo" / "iters.jsonl").is_file())
            self.assertFalse((final1 / "trace.npz").is_symlink())
            m1 = json.loads((final1 / "manifest.json").read_text())
            self.assertEqual(m1["failure_code"], "empty_grasp")
            self.assertIsNone(m1["abort_reason"])
            self.assertEqual(m1["servo_dir"], "servo")
            self.assertEqual(m1["attitude_full_file"], "attitude_full.json")
            fp1 = m1["calib_fingerprints"]["hand_eye"]["sha256_12"]

            time.sleep(0.01)
            he.write_bytes(b"second")
            ep2 = rec.begin_episode()
            rec.end_episode(ep2, ok=True)
            self.assertTrue(rec.close(2.0)["completed"])
            finals = sorted(p for p in root.glob("*/ep_*") if not p.name.endswith(".partial"))
            self.assertEqual(len(finals), 2)
            ms = [json.loads((p / "manifest.json").read_text()) for p in finals]
            m2 = next(m for m in ms if m["ok"] is True)
            fp2 = m2["calib_fingerprints"]["hand_eye"]["sha256_12"]
            self.assertNotEqual(fp1, fp2)

    def test_estop_and_unknown_field_separation(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "episodes"
            rec = DatasetRecorder(_cfg(root), project_root=Path(td), runtime_config={})
            ep1 = rec.begin_episode()
            rec.end_episode(ep1, ok=False, abort_reason="estop")
            ep2 = rec.begin_episode()
            rec.end_episode(ep2, ok=False)
            self.assertTrue(rec.close(2.0)["completed"])
            manifests = [json.loads(p.read_text()) for p in sorted(root.glob("*/ep_*/manifest.json"))]
            by_abort = [m for m in manifests if m["abort_reason"] == "estop"]
            self.assertEqual(len(by_abort), 1)
            self.assertIsNone(by_abort[0]["failure_code"])
            self.assertIn("unknown", [m["failure_code"] for m in manifests])

    def test_close_timeout_returns_promptly_when_writer_is_stuck(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "episodes"
            rec = DatasetRecorder(_cfg(root), project_root=Path(td), runtime_config={})
            ep = rec.begin_episode()
            entered = threading.Event()
            release = threading.Event()
            real_imwrite = cv2.imwrite

            def stuck_imwrite(path, img):
                entered.set()
                release.wait(2.0)
                return real_imwrite(path, img)

            with mock.patch.object(dr.cv2, "imwrite", side_effect=stuck_imwrite):
                rec.push_keyframe(ep, "ready", color_bgr=_frame())
                self.assertTrue(entered.wait(1.0))
                t0 = time.monotonic()
                out = rec.close(0.3)
                elapsed = time.monotonic() - t0
                self.assertFalse(out["completed"])
                self.assertLess(elapsed, 0.8)
                release.set()
                out2 = rec.close(2.0)
            self.assertTrue(out2["completed"])

    def test_composed_pre_close_source_contract_and_capture(self):
        """Regression contract: dataset callback composes rather than replaces."""
        import inspect
        import utils.side_session as side_session
        src = inspect.getsource(side_session.execute_planned_grasp_stage)
        self.assertIn("_legacy_pre_close_photo", src)
        self.assertIn("_orig()", src)
        self.assertIn('_cap("pre_close")', src)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "episodes"
            rec = DatasetRecorder(_cfg(root), project_root=Path(td), runtime_config={})
            ep = rec.begin_episode()
            calls = []

            def legacy():
                calls.append("legacy")

            def composed():
                legacy()
                rec.push_keyframe(ep, "pre_close", color_bgr=_frame(3), depth_mm=_depth())

            composed()
            rec.end_episode(ep, ok=True)
            self.assertTrue(rec.close(2.0)["completed"])
            self.assertEqual(calls, ["legacy"])
            final = next(root.glob("*/ep_*"))
            manifest = json.loads((final / "manifest.json").read_text())
            self.assertEqual(manifest["frames"][0]["tag"], "pre_close")


class DatasetFingerprintUnitTests(unittest.TestCase):
    def test_missing_calibration_files_are_null_not_fatal(self):
        with tempfile.TemporaryDirectory() as td:
            fp = compute_calib_fingerprints(Path(td), {"camera": {"type": "missing"}}, cache={})
            self.assertIsNone(fp["hand_eye"])
            self.assertIsNone(fp["global_bridge"])
            self.assertIn("config_sha256_12", fp)


class DemoFrameStreamTests(unittest.TestCase):
    def test_push_demo_frame_writes_demo_trajectory_and_images(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "episodes"
            rec = DatasetRecorder(_cfg(root), project_root=Path(td), runtime_config={})
            ep = rec.begin_episode(task_mode="place_teach", target_class="wood block")
            self.assertIsNotNone(ep)
            for idx in range(2):
                ok = rec.push_demo_frame(
                    ep,
                    color_bgr=_frame(idx),
                    depth_mm=_depth(value=250 + idx * 10),
                    global_bgr=_frame(idx + 5),
                    q_meas=np.full(6, 0.1 * idx, dtype=np.float64),
                    tcp_mat4=np.eye(4, dtype=np.float64),
                    T_cam2base=np.eye(4, dtype=np.float64),
                    grip_pos=1.5 + 0.5 * idx,
                    gripper_open=(idx == 1),
                    phase="teach" if idx == 0 else "exit",
                )
                self.assertTrue(ok)
            rec.end_episode(ep, ok=True, place_outcome={"mode": "place_teach"})
            self.assertTrue(rec.close(3.0)["completed"])
            final = next(root.glob("*/ep_*"))
            manifest = json.loads((final / "manifest.json").read_text())
            self.assertEqual("demo_trajectory.npz", manifest["demo_trajectory_file"])
            self.assertEqual(2, manifest["demo_frame_count"])
            self.assertTrue((final / "demo_frames" / "wrist_0000.jpg").is_file())
            self.assertTrue((final / "demo_frames" / "wrist_0000_depth.png").is_file())
            self.assertTrue((final / "demo_frames" / "global_0000.jpg").is_file())
            npz = np.load(final / "demo_trajectory.npz", allow_pickle=True)
            self.assertEqual((2, 6), npz["q_meas"].shape)
            self.assertEqual([False, True], npz["gripper_open"].tolist())


if __name__ == "__main__":
    unittest.main()
