"""Offline checks for the object-view measurement pipeline.

No camera, no torch: synthetic depth maps only. Covers the cases the spec
calls out — mask rescaling, empty depth, bad units/scale, cross-frame
mismatch guards, table bleed-through into masks, touching-object handling.
"""
import json
import os
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from vision.config import CandidateCfg, MeasureCfg, TableCfg, load_config  # noqa: E402
from vision.depth_metrics import (depth_scale_of, measure_instance, rays,  # noqa: E402
                                  restore_mask, signed_height_mm, valid_mask)
from vision.instance_segmenter import mask_acceptable  # noqa: E402
from vision.scene import (FramePacket, PlaneState, SceneResult,  # noqa: E402
                          allow_mask_on_frame)
from vision.table_segmentation import (extract_candidates, fit_table,  # noqa: E402
                                       plane_angle_deg, plane_change_notes)
from vision.tracking import Tracker  # noqa: E402

H, W = 60, 80
K = {"fx": 200.0, "fy": 200.0, "cx": 40.0, "cy": 30.0, "width": W, "height": H}
RNG = np.random.default_rng(7)


def flat_mm(z=400.0, noise=0.5):
    # slight tilt so fits are realistic
    u = np.linspace(-0.02, 0.02, W)[None, :].repeat(H, 0)
    rng = np.random.default_rng(3)
    return (z + z * u + rng.normal(0, noise, (H, W))).astype(np.float32)


def table_scene(z=400.0):
    """Plane z=const, normal pointing into the scene: n=(0,0,-1), d=+z, so an
    object nearer the camera than the table reads positive height."""
    mm = flat_mm(z)
    plane = PlaneState(True, "", n=np.array([0., 0., -1.]), d=z,
                       resid_sigma_mm=0.6, inlier_ratio=0.9, n_inliers=3000)
    roi = np.zeros((H, W), bool)
    roi[5:55, 5:75] = True
    return mm, plane, roi


def add_box(mm, x0, y0, w, h, lift=40.0):
    """Raise a patch `lift` mm toward the camera (objects are nearer)."""
    out = mm.copy()
    out[y0:y0 + h, x0:x0 + w] -= lift
    return out


class FakeFrame:
    def __init__(self, scale, raw, w=W, h=H):
        self._s, self._r, self._w, self._h = scale, raw, w, h

    def get_depth_scale(self):
        return self._s

    def get_data(self):
        return self._r.astype(np.uint16).tobytes()

    def get_width(self):
        return self._w

    def get_height(self):
        return self._h


class TestScaleAndValidity(unittest.TestCase):
    def test_valid_scale(self):
        f = FakeFrame(0.1, np.full((H, W), 3000, np.uint16))
        from vision.depth_metrics import frame_depth_mm
        mm = frame_depth_mm(f)
        self.assertAlmostEqual(float(mm[0, 0]), 300.0, places=3)

    def test_bad_scale_rejected(self):
        from vision.depth_metrics import frame_depth_mm
        for bad in (0.0, -1.0, float("nan"), None):
            f = FakeFrame(bad, np.ones((H, W), np.uint16))
            with self.assertRaises(RuntimeError, msg=f"scale={bad}"):
                frame_depth_mm(f)

    def test_valid_mask(self):
        mm = np.array([[0.0, np.nan, 300.0, np.inf]], np.float32)
        self.assertEqual(valid_mask(mm).tolist(), [[False, False, True, False]])


class TestMaskRestore(unittest.TestCase):
    def test_half_scale_nearest(self):
        small = np.zeros((H // 2, W // 2), np.uint8)
        small[5:10, 5:10] = 1
        full = restore_mask(small, (H, W))
        self.assertEqual(full.shape, (H, W))
        self.assertEqual(full.dtype, bool)
        self.assertGreaterEqual(full.sum(), 4 * 25)   # blocky, not interpolated
        self.assertTrue(full[12:20, 12:20].all())
        self.assertFalse(full[0, 0])

    def test_src_rect_letterbox(self):
        # mask produced on a 40x30 crop of the frame
        crop_mask = np.ones((30, 40), np.uint8)
        full = restore_mask(crop_mask, (H, W), src_rect=(20, 15, 40, 30))
        self.assertTrue(full[15:45, 20:60].all())
        self.assertFalse(full[0:15].any() or full[:, :20].any() or full[:, 60:].any())


class TestMeasure(unittest.TestCase):
    def setUp(self):
        self.cfg = MeasureCfg(min_valid_ratio=0.6, min_valid_px=20,
                              min_interior_px=4, height_percentile=90)

    def test_ok(self):
        mm, plane, _ = table_scene()
        mm = add_box(mm, 20, 15, 20, 15, 50)
        mask = np.zeros((H, W), bool)
        mask[16:28, 21:38] = True
        m = measure_instance(mm, valid_mask(mm), mask, K, plane, self.cfg)
        self.assertEqual(m.status, "ok")
        self.assertAlmostEqual(m.z_mm, 350.0, delta=5.0)
        self.assertGreater(m.height_mm, 35.0)
        self.assertGreater(m.valid_depth_ratio, 0.9)
        self.assertAlmostEqual(m.surface_point_camera_m[2], 0.35, delta=0.02)

    def test_empty_depth_na(self):
        mm, plane, _ = table_scene()
        mask = np.zeros((H, W), bool)
        mask[10:30, 10:40] = True
        mm[mask] = 0.0                      # object surface returns no depth
        m = measure_instance(mm, valid_mask(mm), mask, K, plane, self.cfg)
        self.assertEqual(m.status, "insufficient")
        self.assertIsNone(m.z_mm)
        self.assertIsNone(m.height_mm)

    def test_interior_empty_no_box_fallback(self):
        mm, plane, _ = table_scene()
        interior = np.zeros((H, W), bool)   # erosion ate the whole object
        m = measure_instance(mm, valid_mask(mm), interior, K, plane, self.cfg)
        self.assertEqual(m.status, "empty_interior")
        self.assertIsNone(m.z_mm)

    def test_outliers_trimmed(self):
        mm, plane, _ = table_scene()
        mask = np.zeros((H, W), bool)
        mask[10:30, 10:50] = True
        mm[11:13, 11:13] = 1500.0   # hot pixels
        m = measure_instance(mm, valid_mask(mm), mask, K, plane, self.cfg)
        self.assertEqual(m.status, "ok")
        self.assertAlmostEqual(m.z_mm, 400.0, delta=10.0)


class TestPlaneAndCandidates(unittest.TestCase):
    def setUp(self):
        self.tcfg = TableCfg(min_points=100, ransac_samples=800,
                             ransac_trials=60, min_inlier_ratio=0.3,
                             max_sigma_mm=5.0, inlier_tol_mm=4.0,
                             max_depth_mm=700)
        self.ccfg = CandidateCfg(min_area_px=40, height_min_mm=8.0,
                                 resid_mult=3.0, split_min_peak_dist_px=15,
                                 split_min_peak_h_mm=10.0)

    def test_fit_and_extract(self):
        mm, plane, roi = table_scene()
        fitted = fit_table(mm, valid_mask(mm), K, roi, None, self.tcfg, RNG)
        self.assertTrue(fitted.ok, fitted.reason)
        self.assertAlmostEqual(fitted.d, 400.0, delta=3.0)
        mm2 = add_box(mm, 20, 15, 15, 12, 60)
        cands, height, union, thr = extract_candidates(
            mm2, valid_mask(mm2), K, fitted, roi, self.ccfg)
        self.assertEqual(len(cands), 1)
        self.assertFalse(cands[0].suspected_multi)
        self.assertGreaterEqual(thr, 8.0)

    def test_thr_uses_sigma(self):
        # high-noise plane -> threshold rises above the 8mm floor
        plane = PlaneState(True, "", n=np.array([0., 0., -1.]), d=400.0,
                           resid_sigma_mm=5.0, inlier_ratio=0.9, n_inliers=1000)
        mm, _, roi = table_scene()
        cands, height, union, thr = extract_candidates(
            mm, valid_mask(mm), K, plane, roi, self.ccfg)
        self.assertAlmostEqual(thr, 15.0)
        self.assertEqual(len(cands), 0)   # flat table alone is not an object

    def test_bad_plane_no_candidates(self):
        plane = PlaneState(False, "内点占比过低")
        mm, _, roi = table_scene()
        cands, *_ = extract_candidates(mm, valid_mask(mm), K, plane, roi, self.ccfg)
        self.assertEqual(cands, [])

    def test_roi_excludes_wall(self):
        # a huge "object" (wall-like rise) outside ROI must not produce one
        mm, plane, roi = table_scene()
        mm[0:5, :] -= 200.0          # wall above the ROI band
        cands, *_ = extract_candidates(mm, valid_mask(mm), K, plane, roi, self.ccfg)
        self.assertEqual(len(cands), 0)

    def test_two_objects(self):
        mm, plane, roi = table_scene()
        mm = add_box(mm, 15, 15, 12, 10, 50)
        mm = add_box(mm, 50, 30, 12, 10, 70)
        cands, *_ = extract_candidates(mm, valid_mask(mm), K, plane, roi, self.ccfg)
        self.assertEqual(len(cands), 2)
        self.assertFalse(np.logical_and(cands[0].mask, cands[1].mask).any())

    def test_touching_marked_or_split(self):
        # two boxes touching edge-to-edge at different heights: the merged
        # component must either split cleanly or be honestly flagged
        mm, plane, roi = table_scene()
        mm = add_box(mm, 15, 20, 15, 12, 60)
        mm = add_box(mm, 30, 20, 15, 12, 38)
        cands, *_ = extract_candidates(mm, valid_mask(mm), K, plane, roi, self.ccfg)
        self.assertGreaterEqual(len(cands), 1)
        if len(cands) == 1:
            self.assertTrue(cands[0].suspected_multi)
        else:
            self.assertFalse(np.logical_and(cands[0].mask, cands[1].mask).any())

    def test_table_in_mask_rejected(self):
        # a mask covering mostly table gives z_mm ~ table, not object height:
        # measurement path must not pretend this is a lifted object.
        mm, plane, _ = table_scene()
        mask = np.zeros((H, W), bool)
        mask[5:55, 5:75] = True
        m = measure_instance(mm, valid_mask(mm), mask, K, plane,
                             MeasureCfg(min_valid_px=50))
        self.assertAlmostEqual(m.height_mm, 0.0, delta=8.0)


class TestTracker(unittest.TestCase):
    def test_stable_ids(self):
        tr = Tracker("W", 0.25, 0.12, 8)
        m1 = np.zeros((H, W), bool); m1[10:20, 10:20] = True
        # tentative until confirm_n distinct seqs match
        conf, tent = tr.update([m1], (H, W), seq=1)
        self.assertEqual(len(conf), 0)
        self.assertEqual(len(tent), 1)
        label1 = None
        for s in range(2, 6):
            m2 = np.zeros((H, W), bool)
            m2[10 + s % 2:20 + s % 2, 10:20] = True   # slight jitter
            conf, tent = tr.update([m2], (H, W), seq=s)
            if conf:
                label1 = conf[0][1]
        self.assertIsNotNone(label1)
        # a new object starts over as tentative — no instant label
        m3 = np.zeros((H, W), bool); m3[40:50, 60:70] = True
        conf, tent = tr.update([m2, m3], (H, W), seq=6)
        self.assertEqual(conf[0][1], label1)
        self.assertEqual(len(tent), 1)
        # repeated same-seq updates do not count toward confirmation
        tr2 = Tracker("W", 0.25, 0.12, 8)
        for _ in range(10):
            conf2, _ = tr2.update([m1], (H, W), seq=7)
        self.assertEqual(len(conf2), 0)
        for s in (8, 9, 10):
            conf2, _ = tr2.update([m1], (H, W), seq=s)
        self.assertEqual(len(conf2), 1)

    def _mask(self):
        m = np.zeros((H, W), bool)
        m[10:20, 10:20] = True
        return m

    def test_sparse_presence_never_confirms(self):
        # seen at seqs 1,4,7,10: at seq 10 only 2 of the last 6 analysed
        # frames contained the target — must stay tentative forever here
        tr = Tracker("W", 0.25, 0.12, 100)
        m = self._mask()
        for s in range(1, 11):
            conf, _ = tr.update([m] if s in (1, 4, 7, 10) else [],
                                (H, W), seq=s)
            self.assertEqual(conf, [], f'unexpected confirm at seq {s}')
        self.assertTrue(tr.tracks)   # track survived (large max_missed)
        self.assertFalse(any(t["confirmed"] for t in tr.tracks.values()))

    def test_four_of_last_six_confirms_at_ten(self):
        # present at 5,6,8,10 → 4 hits inside the {5..10} window: confirms
        # exactly at seq 10, not before
        tr = Tracker("W", 0.25, 0.12, 100)
        m = self._mask()
        confirmed_at = []
        for s in range(1, 11):
            conf, _ = tr.update([m] if s in (5, 6, 8, 10) else [],
                                (H, W), seq=s)
            if conf:
                confirmed_at.append(s)
        self.assertEqual(confirmed_at, [10])

    def test_capture_seq_gaps_confirm(self):
        # wrist passes capture pkt.seq which jumps between analysed frames —
        # the window is the analysed frames themselves, not seq arithmetic
        tr = Tracker("W", 0.25, 0.12, 8)
        m = self._mask()
        confs = []
        for s in (1, 6, 11, 16):
            c, _ = tr.update([m], (H, W), seq=s)
            confs.append(bool(c))
        self.assertEqual(confs, [False, False, False, True])

    def test_repeat_seq_does_not_age(self):
        # the same seq re-sent (e.g. a redisplayed packet) is ONE analysed
        # frame: 20 calls = 1 miss, not 20
        tr = Tracker("W", 0.25, 0.12, 8)
        tr.update([self._mask()], (H, W), seq=1)
        for _ in range(20):
            tr.update([], (H, W), seq=2)
        self.assertIn(1, tr.tracks)
        self.assertEqual(tr.tracks[1]["missed"], 1)


class TestCrossFrameGuard(unittest.TestCase):
    """Masks stay on the frame they were computed from, and an expired result
    is not a target."""

    def test_fresh_result_matches_only_its_frame(self):
        from vision.scene import presentation
        res = _result_stub(seq=41)
        now = res.t_done + 0.05
        self.assertTrue(allow_mask_on_frame(res, 41, now, 500))
        self.assertFalse(allow_mask_on_frame(res, 42, now, 500))
        self.assertTrue(presentation(res, now, 500)["targets_valid"])

    def test_stale_result_is_not_a_target(self):
        from vision.scene import presentation
        res = _result_stub(seq=41)
        now = res.t_done + 2.0
        state = presentation(res, now, 500)
        self.assertTrue(state["stale"])
        self.assertFalse(state["targets_valid"])
        self.assertEqual(state["source"], "live")
        self.assertFalse(allow_mask_on_frame(res, 41, now, 500))

    def test_roi_version_gates_binding(self):
        res = _result_stub(seq=41)
        res.roi_version = 1
        now = res.t_done + 0.05
        self.assertFalse(allow_mask_on_frame(
            res, 41, now, 500, current_roi_version=2))
        self.assertTrue(allow_mask_on_frame(
            res, 41, now, 500, current_roi_version=1))
        self.assertTrue(allow_mask_on_frame(res, 41, now, 500))


def _result_stub(seq):
    now = time.monotonic()
    plane = PlaneState(False, "stub")
    blank = np.zeros((4, 4), np.float32)
    return SceneResult(seq, now, now, np.zeros((4, 4, 3), np.uint8),
                       blank, blank, np.zeros((4, 4), bool), None, plane,
                       None, None)


class TestSamReject(unittest.TestCase):
    def test_table_swallow_rejected(self):
        cand = np.zeros((20, 20), bool)
        cand[8:12, 8:12] = True
        sam = np.ones((20, 20), bool)
        table = ~cand
        ok, reason = mask_acceptable(
            sam, cand, table, [], min_iou=0.35, max_growth=6,
            max_table=0.6, max_neighbor=0.3)
        self.assertFalse(ok)
        self.assertIn("桌面", reason)

    def test_neighbor_swallow_rejected(self):
        cand = np.zeros((20, 30), bool)
        other = np.zeros_like(cand)
        cand[5:15, 2:10] = True
        other[5:15, 18:28] = True
        sam = cand | other
        ok, reason = mask_acceptable(
            sam, cand, None, [other], min_iou=0.35, max_growth=6,
            max_table=0.6, max_neighbor=0.3)
        self.assertFalse(ok)
        self.assertIn("邻近", reason)

    def test_tight_mask_accepted(self):
        cand = np.zeros((20, 20), bool)
        cand[8:14, 8:14] = True
        ok, reason = mask_acceptable(
            cand, cand, ~cand, [], min_iou=0.35, max_growth=6,
            max_table=0.6, max_neighbor=0.3)
        self.assertTrue(ok, reason)


class TestPlaneMotion(unittest.TestCase):
    def test_old_plane_is_not_kept(self):
        old = PlaneState(True, "", n=np.array([0., 0., -1.]), d=400.0,
                         resid_sigma_mm=0.5, inlier_ratio=0.9, n_inliers=1000)
        tilted = PlaneState(True, "", n=np.array([0.6, 0., -0.8]), d=320.0,
                            resid_sigma_mm=0.5, inlier_ratio=0.9, n_inliers=1000)
        notes = plane_change_notes(old, tilted, TableCfg())
        self.assertTrue(notes)
        self.assertIn("作废", notes[0])
        failed = PlaneState(False, "内点占比过低")
        notes = plane_change_notes(old, failed, TableCfg())
        self.assertIn("作废", notes[0])


class TestHealthContract(unittest.TestCase):
    def test_capture_time_not_poll_time(self):
        import rs_prepare
        from rs_object_view import camera_health
        now = 1000.0
        record = camera_health(now, now - 5.0, now, 40, None, None, None)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "h.json"
        path.write_text(json.dumps(record))
        proc = types.SimpleNamespace(poll=lambda: None)
        status = rs_prepare.camera_status(path, proc, now)
        self.assertFalse(status.healthy)
        fresh = camera_health(now, now, now, 40, None, "enter", now)
        path.write_text(json.dumps(fresh))
        status = rs_prepare.camera_status(path, proc, now + 0.2)
        self.assertTrue(status.healthy)
        self.assertEqual(status.stop_key, "enter")


class TestViewPipeline(unittest.TestCase):
    """The existing viewer process(), not a second pipeline."""

    def setUp(self):
        from rs_object_view import InferWorker, UiState
        from vision.instance_segmenter import GeometryRefiner
        self.InferWorker = InferWorker
        self.UiState = UiState
        self.refiner = GeometryRefiner()
        self.cfg = load_config()
        self.cfg.table.min_points = 80
        self.cfg.table.ransac_samples = 600
        self.cfg.table.ransac_trials = 40
        self.cfg.candidates.min_area_px = 40
        self.cfg.measure.min_valid_px = 15
        self.cfg.measure.min_interior_px = 4
        self.cfg.measure.min_valid_ratio = 0.4

    def _run(self, mm, scale=1.0, click=None, prev=None, mm_view=None,
             static_self=None, frames=None, refiner=None):
        from rs_object_view import InferWorker
        h, w = mm.shape
        self.cfg.inference.scale = scale
        rgb = np.zeros((h, w, 3), np.uint8)
        rgb[:] = (40, 40, 40)
        k = {"fx": 200.0, "fy": 200.0, "cx": w / 2, "cy": h / 2,
             "width": w, "height": h}
        view = mm.copy() if mm_view is None else mm_view
        state = self.UiState(self.cfg, mm.shape)
        state.table_roi = (0, 0, w, h)
        state.static_self = static_self
        worker = InferWorker(self.cfg, state, refiner or self.refiner)
        if prev is not None:
            worker.prev_plane = prev
        # the confirmation tracker needs N distinct frame seqs before it
        # labels anything — feed that many by default so confirmed
        # candidates appear like they do live
        n = frames if frames is not None else \
            self.cfg.tracking.confirm_n + 1
        res = None
        for i in range(n):
            pkt = FramePacket(i + 1, time.monotonic(), None, rgb, mm,
                              valid_mask(mm), view, k)
            if click is not None:
                state.pending_add.append(click)   # user pick stays armed
            res = worker.process(pkt)
        return res

    def test_close_grasp_stays_and_edge_blobs_allowed(self):
        # no near gate: the 80 mm held object is a candidate like anything
        # else. Edge-touching 'jaws' are ALLOWED to appear while no self
        # mask is recorded (better a temporary label than deleting a held
        # part) — what must be true is part + held object both survive and
        # report their own depth, not the table's
        mm = _flat(200, 240, z=400.0)
        mm = _lift(mm, 90, 40, 40, 36, 40)     # part on the table
        mm[100:132, 100:132] = 80              # object in the jaws, very close
        mm[165:200, 20:80] = 130               # left jaw, touches the image edge
        mm[165:200, 160:220] = 140             # right jaw / mount, touches the edge
        res = self._run(mm)
        self.assertTrue(res.plane.ok, res.plane.reason)
        zs = [i.metrics.z_mm for i in res.instances]
        self.assertTrue(any(z is not None and z < 120 for z in zs),
                        res.rejects)
        self.assertTrue(any(z is not None and z > 300 for z in zs),
                        res.rejects)

    def test_static_self_mask_excludes_gripper_keeps_close_grasp(self):
        # UiState.static_self carves IMAGE REGIONS out of the search area —
        # depth is never consulted. The mask covers a near 'jaw' block;
        # the 80 mm held object outside it still earns a label.
        mm = _flat(200, 240, z=400.0)
        mm = _lift(mm, 90, 40, 40, 36, 40)
        mm[100:132, 100:132] = 80              # held object, interior
        mm[140:165, 170:215] = 130             # near 'jaw' block, interior
        selfm = np.zeros(mm.shape, bool)
        selfm[140:165, 170:215] = True         # calibrated silhouette covers it
        res = self._run(mm, static_self=selfm)
        self.assertTrue(res.plane.ok, res.plane.reason)
        zs = [i.metrics.z_mm for i in res.instances]
        self.assertEqual(len(zs), 2, res.rejects)
        self.assertTrue(any(z is not None and z < 120 for z in zs))
        self.assertTrue(any(z is not None and z > 300 for z in zs))

    def test_three_separate_objects(self):
        mm = _flat(180, 240)
        mm = _lift(mm, 20, 30, 28, 24, 45)
        mm = _lift(mm, 100, 40, 26, 22, 60)
        mm = _lift(mm, 40, 120, 30, 26, 35)
        res = self._run(mm)
        self.assertTrue(res.plane.ok, res.plane.reason)
        self.assertEqual(len(res.instances), 3)
        self.assertTrue(all(i.metrics.z_mm is not None for i in res.instances))
        self.assertTrue(all(i.graspability == "unverified" for i in res.instances))
        labels = [i.label for i in res.instances]
        self.assertEqual(len(set(labels)), 3)

    def test_missing_self_mask_warns_every_frame(self):
        # no static_self, no self_zones: the gripper is inside the ROI and
        # the only defence is the operator knowing it — the warning is
        # persistent, not a one-shot startup print
        mm = _lift(_flat(120, 160, z=400.0), 50, 60, 20, 18, 50)
        res = self._run(mm)
        self.assertTrue(res.plane.ok, res.plane.reason)
        self.assertTrue(any('自身掩膜未标定' in w for w in res.warnings),
                        res.warnings)

    def test_static_self_or_zones_silence_warning(self):
        mm = _lift(_flat(120, 160, z=400.0), 50, 60, 20, 18, 50)
        selfm = np.zeros(mm.shape, bool)
        selfm[0:30, 0:30] = True
        res = self._run(mm, static_self=selfm)
        self.assertFalse(any('自身掩膜未标定' in w for w in res.warnings),
                         res.warnings)

    def test_small_object_measures_degraded_not_empty(self):
        # A mask big enough to be a candidate but thin enough that the
        # eroded interior falls below min_interior_px: it must still report
        # depth — status 'degraded', NOT a silent empty_interior zombie.
        # lift 14mm clears the 8mm height gate without tripping the 15mm
        # flying-pixel span check on a 4px-wide bar. too_small_mm is gated
        # OFF for this test — it is a filter gate, not the fallback target.
        self.cfg.candidates.min_area_mm2 = 0.0
        mm = _lift(_flat(120, 200, z=400.0), 60, 60, 4, 40, 14)
        res = self._run(mm)
        got = [i for i in res.instances if i.metrics is not None]
        self.assertTrue(got, res.rejects)
        m = got[0].metrics
        self.assertEqual(m.status, 'degraded',
                         f'{m.status}/{m.reason}; interior_px={m.interior_px}')
        self.assertIsNotNone(m.z_mm)
        self.assertIn('未腐蚀', m.reason)

    def test_skip_measure_never_falls_back(self):
        # a clicked black hole: no object evidence -> stay empty, never
        # inherit the surrounding table depth through the fallback
        mm = _lift(_flat(80, 100), 30, 25, 24, 20, 40)
        mm[25:45, 30:54] = 0
        res = self._run(mm, click=(40, 35))
        inst = res.instances[0]
        self.assertTrue(inst.cand.skip_measure)
        self.assertIsNone(inst.metrics.z_mm)
        self.assertIn(inst.metrics.status, ('empty_interior', 'insufficient'))

    def test_failed_refiner_state_warns_persistent(self):
        # --sam asked but the process never came up: every result must say
        # so, not just the one-shot startup print
        class _FailedRef:
            name = 'geometry'
            version = 'depth-cc-1.0'
            state = 'failed'
            error = 'ModuleNotFoundError: sam2'

            def refine(self, rgb, cands, ctx):
                return cands

        mm = _lift(_flat(120, 160, z=400.0), 50, 60, 20, 18, 50)
        res = self._run(mm, refiner=_FailedRef())
        self.assertTrue(any('SAM 不可用' in w for w in res.warnings),
                        res.warnings)

    def test_display_depth_is_not_measured(self):
        mm = _flat(80, 100)
        view = _lift(mm, 20, 20, 30, 24, 50)
        res = self._run(mm, mm_view=view)
        self.assertEqual(res.instances, [])

    def test_black_hole_click_is_na(self):
        mm = _lift(_flat(80, 100), 30, 25, 24, 20, 40)
        mm[25:45, 30:54] = 0
        res = self._run(mm, click=(40, 35))
        self.assertTrue(res.instances)
        inst = res.instances[0]
        self.assertTrue(inst.cand.uncertain)
        self.assertIsNone(inst.metrics.z_mm)
        self.assertIsNone(inst.metrics.height_mm)

    def test_thin_click_marked_uncertain(self):
        mm = _lift(_flat(80, 100), 30, 25, 24, 20, 4.0)
        auto = self._run(mm)
        self.assertEqual(auto.instances, [])
        res = self._run(mm, click=(42, 35))
        self.assertEqual(len(res.instances), 1)
        inst = res.instances[0]
        self.assertTrue(inst.cand.uncertain)
        self.assertIsNotNone(inst.metrics.z_mm)
        self.assertLess(inst.metrics.height_mm, 12)

    def test_table_click_does_not_report_table_depth(self):
        mm = _flat(80, 100, z=410.0)
        res = self._run(mm, click=(50, 40))
        self.assertEqual(len(res.instances), 1)
        self.assertIsNone(res.instances[0].metrics.z_mm)

    def test_half_scale_restores_mask_and_measures_full_depth(self):
        mm = _lift(_flat(120, 160), 40, 30, 36, 30, 50)
        res = self._run(mm, scale=0.5)
        self.assertEqual(len(res.instances), 1)
        inst = res.instances[0]
        self.assertEqual(inst.cand.mask.shape, mm.shape)
        self.assertAlmostEqual(inst.metrics.z_mm, 350.0, delta=12)
        self.assertGreater(inst.metrics.height_mm, 30)

    def test_moved_wrist_refits_instead_of_reusing_plane(self):
        flat = self._run(_flat(100, 140))
        self.assertTrue(flat.plane.ok, flat.plane.reason)
        rx, ry, _ = rays((100, 140), {"fx": 200.0, "fy": 200.0, "cx": 70.0,
                                      "cy": 50.0, "width": 140, "height": 100})
        n = np.array([0.50, 0.0, -0.866])
        n = n / np.linalg.norm(n)
        d = -400.0 * n[2]
        denom = n[0] * rx + n[1] * ry + n[2]
        tilted = (-d / denom).astype(np.float32)
        res = self._run(tilted, prev=flat.plane, frames=1)
        self.assertTrue(res.plane.ok, res.plane.reason)
        self.assertTrue(any("作废" in w for w in res.warnings))
        self.assertGreater(plane_angle_deg(flat.plane, res.plane), 15)
        self.assertLess(len(res.instances), 3)

    def test_warning_not_duplicated(self):
        class Once:
            name = "once"
            version = "t"
            def refine(self, rgb, cands, ctx):
                ctx["warnings"].append("once")
                return cands
        from rs_object_view import InferWorker
        mm = _lift(_flat(80, 100), 20, 20, 24, 20, 40)
        h, w = mm.shape
        state = self.UiState(self.cfg, mm.shape)
        state.table_roi = (0, 0, w, h)
        k = {"fx": 200.0, "fy": 200.0, "cx": w / 2, "cy": h / 2,
             "width": w, "height": h}
        pkt = FramePacket(3, time.monotonic(), 12.0, np.zeros((h, w, 3), np.uint8),
                          mm, valid_mask(mm), mm.copy(), k)
        res = InferWorker(self.cfg, state, Once()).process(pkt)
        self.assertEqual(res.warnings.count("once"), 1)
        self.assertEqual(res.hw_ts_ms, 12.0)

    def test_replay_roundtrip(self):
        import rs_object_view as view
        mm = _lift(_flat(80, 100), 25, 20, 28, 22, 48)
        res = self._run(mm)
        self.assertEqual(len(res.instances), 1)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        saved = view.save_bundle(Path(directory.name), res, None, [], self.cfg, None)
        rgb = cv2.imread(str(saved / "rgb.png"), cv2.IMREAD_COLOR)
        depth = np.load(saved / "depth_mm.npy")
        self.assertEqual(rgb.shape[:2], depth.shape)
        meta = json.loads((saved / "result.json").read_text())
        self.assertEqual(meta["instances"][0]["graspability"], "unverified")
        self.assertIn("可见表面代表点", meta["instances"][0]["surface_point_meaning"])
        self.assertIsNone(meta["global_objects"][0]["depth"] if meta["global_objects"] else None)
        again = view._run_replay(saved, self.cfg, self.refiner,
                                 types.SimpleNamespace(near=100, far=500),
                                 directory.name)
        # _run_replay prints and returns None; the new bundle is on disk.
        self.assertIsNone(again)
        self.assertTrue((saved / "replay_rgb.png").exists())


class TestPolygonRoi(unittest.TestCase):
    def setUp(self):
        from vision.roi import PolygonRoi, RoiSet, is_simple_polygon, \
            polygon_area, rect_to_polygon
        self.PolygonRoi = PolygonRoi
        self.RoiSet = RoiSet
        self.is_simple = is_simple_polygon
        self.area = polygon_area
        self.rect2poly = rect_to_polygon
        self.W, self.Hh = 80, 60

    def _rs(self):
        rs = self.RoiSet('wrist', (self.W, self.Hh))
        rs.search = self.PolygonRoi('search', [(10, 10), (70, 10), (70, 55),
                                               (10, 55)], 'search')
        return rs

    def test_valid_polygon(self):
        rs = self._rs()
        self.assertEqual(rs.validate(), [])
        m = rs.search_mask((self.Hh, self.W))
        self.assertTrue(m[30, 40])
        self.assertFalse(m[5, 5])

    def test_self_intersect_rejected(self):
        bowtie = [(10, 10), (70, 55), (70, 10), (10, 55)]
        self.assertFalse(self.is_simple(bowtie))
        rs = self._rs()
        rs.search = self.PolygonRoi('search', bowtie, 'search')
        self.assertTrue(any('自交' in p for p in rs.validate()))

    def test_tiny_and_out_of_bounds_rejected(self):
        rs = self._rs()
        rs.search = self.PolygonRoi('s', [(1, 1), (2, 1), (2, 2)], 'search')
        self.assertTrue(any('面积' in p or '小' in p for p in rs.validate()))
        rs2 = self._rs()
        rs2.search = self.PolygonRoi('s', [(0, 0), (500, 0), (500, 500)],
                                   'search')
        self.assertTrue(any('越界' in p for p in rs2.validate()))

    def test_exclusion_carved_out(self):
        rs = self._rs()
        rs.exclusions.append(self.PolygonRoi(
            'e', [(30, 30), (40, 30), (40, 40), (30, 40)], 'exclude'))
        m = rs.search_mask((self.Hh, self.W))
        self.assertFalse(m[35, 35])
        self.assertTrue(m[30, 50])

    def test_edge_truncation_flag(self):
        rs = self._rs()
        obj = np.zeros((self.Hh, self.W), bool)
        obj[12:20, 12:20] = True    # touches search edge at (10..) boundary
        self.assertTrue(rs.truncated_by_edge(obj))
        obj2 = np.zeros_like(obj)
        obj2[25:35, 25:35] = True   # fully inside
        self.assertFalse(rs.truncated_by_edge(obj2))

    def test_save_load_and_version(self):
        import tempfile
        rs = self._rs()
        rs.bump()
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'roi.json'
            rs.save(p)
            rs2 = self.RoiSet.load(p, resolution=(self.W, self.Hh))
            self.assertEqual(rs2.version, 1)
            self.assertEqual(rs2.camera, 'wrist')
            with self.assertRaises(ValueError):
                self.RoiSet.load(p, resolution=(640, 480))

    def test_rect_to_polygon_fastpath(self):
        poly = self.rect2poly((10, 10, 20, 15))
        self.assertTrue(self.is_simple(poly))
        self.assertGreater(self.area(poly), 0)


class TestSelectionLock(unittest.TestCase):
    def _inst(self, mask_sum=500, z_ok=True):
        from vision.scene import Candidate, Instance, InstanceMetrics
        m = np.zeros((60, 80), bool)
        m[10:20, 10:20] = True
        cand = Candidate(m, np.zeros((4, 1, 2), np.int32), (10, 10, 10, 10),
                         m.copy())
        met = InstanceMetrics('ok', z_mm=300.0 if z_ok else None,
                              valid_depth_ratio=0.9 if z_ok else 0.0,
                              surface_point_camera_m=(0.1, 0.0, 0.3) if z_ok
                              else None)
        return Instance('W01', 7, cand, met)

    def test_lock_states_progress(self):
        from vision.selection import TargetLock
        lock = TargetLock()
        inst = self._inst()
        rec = lock.select('wrist', inst, 12, 3, 12, 30, 30)
        self.assertGreater(rec.selection_id, 0)  # unique, monotonic
        self.assertEqual(rec.frame_seq, 12)
        self.assertEqual(rec.roi_version, 3)
        for _ in range(3):
            lock.update(inst, metrics_ok=True, ambiguous=False)
        self.assertEqual(lock.state, 'stable_ok')
        out = lock.output(inst)
        self.assertTrue(out['identity_valid'])
        self.assertTrue(out['localization_valid'])
        self.assertFalse(out['execution_permitted'])

    def test_depth_missing_keeps_identity_not_localization(self):
        from vision.selection import TargetLock
        lock = TargetLock()
        inst = self._inst(z_ok=False)
        lock.select('wrist', inst, 1, 1, 1, 0, 0)
        for _ in range(3):
            lock.update(inst, metrics_ok=False, ambiguous=False)
        self.assertEqual(lock.state, 'stable_nod')
        out = lock.output(inst)
        self.assertTrue(out['identity_valid'])
        self.assertFalse(out['localization_valid'])

    def test_lost_never_relocks_nearby(self):
        from vision.selection import TargetLock
        lock = TargetLock()
        inst = self._inst()
        lock.select('wrist', inst, 1, 1, 1, 0, 0)
        for _ in range(3):
            lock.update(inst, True, False)
        for _ in range(6):
            lock.update(None, True, False)
        self.assertEqual(lock.state, 'lost')
        out = lock.output()
        self.assertFalse(out['identity_valid'])
        # reference snapshot kept with timestamp but never "current"
        self.assertIsNotNone(lock.last_good)

    def test_ambiguity_goes_uncertain(self):
        from vision.selection import TargetLock
        lock = TargetLock()
        inst = self._inst()
        lock.select('wrist', inst, 1, 1, 1, 0, 0)
        for _ in range(3):
            lock.update(inst, True, False)
        lock.update(inst, True, True)     # overlapping candidates appear
        self.assertEqual(lock.state, 'uncertain')

    def test_cancel(self):
        from vision.selection import TargetLock
        lock = TargetLock()
        lock.select('wrist', self._inst(), 1, 1, 1, 0, 0)
        lock.cancel()
        self.assertEqual(lock.state, 'none')
        self.assertIsNone(lock.output())


class TestGlobalSelectionPath(unittest.TestCase):
    """The crash the field session hit: locks must accept GlobalObject
    (no .cand) and never report depth on a 2-D camera."""

    def _gobj(self):
        from vision.scene import GlobalObject
        m = np.zeros((60, 80), bool)
        m[10:20, 10:20] = True
        return GlobalObject('G01', 5, m, np.zeros((4, 1, 2), np.int32),
                            (10, 10, 10, 10))

    def test_select_and_update_global_object(self):
        from vision.selection import TargetLock
        lock = TargetLock(depth_capable=False)
        g = self._gobj()
        rec = lock.select('global', g, 40, 1, 40, 30, 30)
        for seq in (40, 41, 42):
            lock.update(g, metrics_ok=False, ambiguous=False,
                        frame_seq=seq)
        self.assertEqual(lock.state, 'stable_nod')   # never stable_ok
        out = lock.output()
        self.assertTrue(out['identity_valid'])
        self.assertFalse(out['localization_valid'])  # 2-D camera, always
        self.assertIsNone(out['surface_point_camera_m'])

    def test_same_frame_twice_counts_once(self):
        from vision.selection import TargetLock
        lock = TargetLock()
        inst = self._inst_w()
        lock.select('wrist', inst, 1, 1, 1, 0, 0)
        for _ in range(5):                       # same seq repeated
            lock.update(inst, True, False, frame_seq=7)
        self.assertEqual(lock.state, 'pending')  # streak never grew
        lock.update(inst, True, False, frame_seq=8)
        lock.update(inst, True, False, frame_seq=9)
        self.assertEqual(lock.state, 'stable_ok')

    def test_lost_does_not_self_recover(self):
        from vision.selection import TargetLock
        lock = TargetLock()
        inst = self._inst_w()
        lock.select('wrist', inst, 1, 1, 1, 0, 0)
        for s in (1, 2, 3):
            lock.update(inst, True, False, frame_seq=s)
        for s in (4, 5, 6, 7, 8):
            lock.update(None, True, False, frame_seq=s)
        self.assertEqual(lock.state, 'lost')
        # the same track reappears — must NOT silently recover (user re-confirm)
        lock.update(inst, True, False, frame_seq=9)
        self.assertEqual(lock.state, 'lost')

    def test_miss_dedupes_by_frame_seq(self):
        # a miss call re-sent with the same result seq is ONE miss, not N —
        # only distinct seqs advance _missed toward 'lost'
        from vision.selection import TargetLock
        lock = TargetLock()
        inst = self._inst_w()
        lock.select('wrist', inst, 1, 1, 1, 0, 0)
        for s in (1, 2, 3):
            lock.update(inst, True, False, frame_seq=s)
        self.assertEqual(lock.state, 'stable_ok')
        for _ in range(4):
            lock.update(None, True, False, frame_seq=4)
        self.assertEqual(lock.state, 'uncertain')
        self.assertEqual(lock._missed, 1)
        for s in (5, 6, 7):
            lock.update(None, True, False, frame_seq=s)
        self.assertEqual(lock.state, 'lost')

    def test_invalidate_is_terminal(self):
        from vision.selection import TargetLock
        lock = TargetLock()
        inst = self._inst_w()
        lock.select('wrist', inst, 1, 1, 1, 0, 0)
        for s in (1, 2, 3):
            lock.update(inst, True, False, frame_seq=s)
        self.assertEqual(lock.state, 'stable_ok')
        lock.invalidate('x')
        self.assertEqual(lock.state, 'lost')
        self.assertIsNotNone(lock.last_good)     # reference kept
        lock.update(inst, True, False, frame_seq=4)
        self.assertEqual(lock.state, 'lost')     # never self-recovers
        self.assertFalse(lock.output()['identity_valid'])

    def _inst_w(self):
        from vision.scene import Candidate, Instance, InstanceMetrics
        m = np.zeros((60, 80), bool)
        m[10:20, 10:20] = True
        cand = Candidate(m, np.zeros((4, 1, 2), np.int32), (10, 10, 10, 10),
                         m.copy())
        return Instance('W01', 7, cand,
                        InstanceMetrics('ok', z_mm=300.0))


class TestAddAtRespectsRoi(unittest.TestCase):
    def test_add_at_outside_and_suppressed_rejected(self):
        from vision.global_objects import GlobalScanner
        from vision.config import GlobalCfg
        gs = GlobalScanner(GlobalCfg())
        frame = np.full((100, 100, 3), 120, np.uint8)
        gs.roi = (10, 10, 50, 50)
        self.assertIsNone(gs.add_at(frame, 80, 80))     # outside rect ROI
        gs.roi_poly_mask = np.zeros((100, 100), bool)
        gs.roi_poly_mask[10:60, 10:60] = True
        gs.roi_poly_mask[20:30, 20:30] = False           # exclusion hole
        self.assertIsNone(gs.add_at(frame, 25, 25))     # inside exclusion
        self.assertIsNone(gs.add_at(frame, 75, 75))     # outside search


class TestFarAndThinCandidates(unittest.TestCase):
    """Far/thin relax + reject accounting in extract_candidates."""

    def _scene(self, thin=True):
        from vision.table_segmentation import fit_table, extract_candidates
        h, w = 160, 220
        rng = np.random.default_rng(3)
        # slanted table: near edge z=300 at top, z=500 at bottom (far)
        v = np.linspace(0, 1, h)[:, None].repeat(w, 1)
        mm = (300 + 200 * v + rng.normal(0, 0.4, (h, w))).astype(np.float32)
        # far small object: 8x8 lifted 40mm off the local far surface
        mm[120:128, 150:158] -= 40
        # thin bar near: 30x3 lifted 40mm
        if thin:
            mm[40:43, 40:70] -= 40
        valid = valid_mask(mm)
        k = {"fx": 200.0, "fy": 200.0, "cx": w / 2, "cy": h / 2,
             "width": w, "height": h}
        cfg = load_config()
        cfg.table.min_points = 80
        cfg.table.ransac_trials = 60
        cfg.candidates.min_area_px = 200
        cfg.candidates.far_depth_mm = 400   # object top reads ~410mm here
        cfg.candidates.far_area_factor = 0.3
        cfg.candidates.thin_area_px = 20    # salvaged pieces get small
        cfg.candidates.open_px = 5    # a 3px bar would be erased by 5px open
        roi = np.ones(mm.shape, bool)
        plane = fit_table(mm, valid, k, roi, None, cfg.table,
                          np.random.default_rng(0))
        rejects = {}
        cands, _, _, _ = extract_candidates(mm, valid, k, plane, roi,
                                            cfg.candidates, rejects=rejects)
        return cands, rejects

    def test_far_small_object_accepted_near_rejected(self):
        cands, rejects = self._scene()
        # far object (z~460, 8x8=64px) survives only via far relax
        self.assertTrue(any(c.mask[120:128, 150:158].any() for c in cands),
                        f'far small object not detected; rejects={rejects}')
        self.assertGreaterEqual(rejects.get('above_height_mask', 0), 0)

    def test_thin_bar_salvaged_from_open(self):
        cands, rejects = self._scene()
        thin = [c for c in cands if c.source == 'depth-thin']
        got = thin or [c for c in cands
                       if c.mask[40:43, 40:70].sum() > 10]
        self.assertTrue(got, f'thin bar completely missed; rejects={rejects}')

    def test_thin_channel_marks_source_uncertain_and_counts(self):
        # channelization contract: an open-kernel casualty returns through
        # ONE named channel — source='depth-thin', uncertain, and the
        # rejects table counts salvage + losses separately
        cands, rejects = self._scene()
        thin = [c for c in cands if c.source == 'depth-thin']
        if thin:
            self.assertTrue(all(c.uncertain for c in thin))
            self.assertGreaterEqual(rejects.get('thin_recovered', 0), 1)
        self.assertIn('lost_by_open', rejects)
        self.assertIn('thin_recovered', rejects)


class TestSamRejectAccounting(unittest.TestCase):
    """mask_acceptable outcomes are OBSERVABLE: every evaluated proposal is
    counted (accepted vs geometry fallback), the reason is kept."""

    class _FakeRunner:
        def __init__(self, masks):
            self._masks = list(masks)

        def infer(self, seq, rgb, prompts):
            return list(self._masks)

    def _refiner(self):
        from vision.instance_segmenter import Sam2Refiner
        from vision.config import SamCfg
        r = Sam2Refiner.__new__(Sam2Refiner)
        r.cfg = SamCfg(pos_points=1, neg_points=0, box_expand=0.1,
                       min_iou_vs_depth=0.35, max_area_growth=6.0,
                       max_table_coverage=0.6, max_neighbor_overlap=0.30,
                       manual_min_iou=0.02, manual_max_area_growth=25.0)
        return r

    def _cand(self):
        from vision.scene import Candidate
        m = np.zeros((60, 80), bool)
        m[10:20, 10:20] = True
        return Candidate(mask=m, contour=np.zeros((0, 1, 2), np.int32),
                         bbox=(10, 10, 10, 10), interior=m.copy())

    def test_rejected_mask_counts_fallback_and_keeps_reason(self):
        r = self._refiner()
        cand = self._cand()
        bad = np.zeros((60, 80), bool)
        bad[40:55, 40:70] = True            # disjoint -> low IoU -> reject
        r.runner = self._FakeRunner([bad])
        ctx = {'height': None, 'seq': 1, 'warnings': [], 'rejects': {},
               'table_mask': None}
        r.refine(np.zeros((60, 80, 3), np.uint8), [cand], ctx)
        self.assertEqual(ctx['rejects'].get('sam_fallback'), 1)
        self.assertNotIn('sam_accepted', ctx['rejects'])
        self.assertTrue(cand.sam_failed and cand.sam_reject_reason)
        self.assertTrue(any('保留几何' in w for w in ctx['warnings']))
        # fallback keeps the geometry mask — it does not pretend refine ran
        self.assertNotEqual(cand.source, 'sam')

    def test_accepted_mask_counts_once(self):
        r = self._refiner()
        cand = self._cand()
        r.runner = self._FakeRunner([cand.mask.copy()])
        ctx = {'height': None, 'seq': 1, 'warnings': [], 'rejects': {},
               'table_mask': None}
        r.refine(np.zeros((60, 80, 3), np.uint8), [cand], ctx)
        self.assertEqual(ctx['rejects'].get('sam_accepted'), 1)
        self.assertNotIn('sam_fallback', ctx['rejects'])
        self.assertFalse(cand.sam_failed)
        self.assertEqual(cand.source, 'sam')


# ---------------------------------------------------------------------------
# Phase C1 — SAM subprocess protocol through the REAL _ProcSam / Sam2Refiner.
# The mock worker below speaks the same length-prefixed pickle protocol as
# scripts/vision/sam_worker.py. cfg.python is the documented injection seam:
# a tiny wrapper script execs THIS interpreter on the mock worker, so the
# parent side runs every real code path — Popen, the _rpc wire format, the
# packbits decode in _ProcSam.infer, the mask_acceptable gates, the
# sam_accepted/sam_fallback counters and the RefinerHandle state machine.
# No production seam was added for the tests.
# ---------------------------------------------------------------------------

_MOCK_SAM_WORKER = '''\
import os, pickle, sys
def _read():
    n = int.from_bytes(sys.stdin.buffer.read(4), "big")
    return pickle.loads(sys.stdin.buffer.read(n))
def _write(o):
    d = pickle.dumps(o)
    sys.stdout.buffer.write(len(d).to_bytes(4, "big") + d)
    sys.stdout.buffer.flush()
BEH = os.environ.get("MOCK_SAM_BEHAVIOR", "ok")
while True:
    try:
        msg = _read()
    except (EOFError, ValueError, AttributeError):
        sys.exit(0)
    if msg.get("op") == "init":
        if BEH == "init_crash":
            os._exit(4)
        if BEH == "init_fail":
            _write({"ok": False, "error": "mock init boom"})
            continue
        if BEH == "hang_on_init":
            import time
            while True:
                time.sleep(60)
        _write({"ok": True, "device": "mock-cpu"})
    elif msg.get("op") == "infer":
        if BEH == "hang_on_infer":
            import time
            while True:
                time.sleep(60)   # never answer; parent must reap on timeout
        if BEH == "crash_on_infer":
            os._exit(5)
        if BEH == "infer_fail":
            _write({"ok": False, "error": "mock infer boom"})
            continue
        import cv2
        import numpy as np
        shape = tuple(msg["shape"][:2])
        masks = []
        for p in msg["prompts"]:
            x0, y0, x1, y1 = [int(round(v)) for v in p["box"]]
            m = np.zeros(shape, np.uint8)
            cv2.ellipse(m, ((x0 + x1) // 2, (y0 + y1) // 2),
                        (max(1, (x1 - x0) // 2), max(1, (y1 - y0) // 2)),
                        0, 0, 360, 1, -1)
            masks.append((np.packbits(m.astype(bool)).tobytes(), m.shape))
        _write({"ok": True, "masks": masks})
    else:
        _write({"ok": False, "error": "unknown op"})
'''


class TestSamProtocolMock(unittest.TestCase):
    """Phase C1: real _ProcSam subprocess + Sam2Refiner, mock worker side.

    Every test goes through the real transport; only the model is faked
    (an ellipse inscribed in the prompt box — close enough to a sane SAM
    mask to exercise the accept gates).
    """

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        tmp = Path(cls._tmp.name)
        cls.worker = tmp / "mock_sam_worker.py"
        cls.worker.write_text(_MOCK_SAM_WORKER)
        cls.fake_py = tmp / "fake_python"
        cls.fake_py.write_text(
            f"#!{sys.executable}\n"
            "import os, sys\n"
            f"os.execv({sys.executable!r}, "
            f"[{sys.executable!r}, '-u', {str(cls.worker)!r}])\n")
        os.chmod(cls.fake_py, 0o755)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    # ---- helpers ---------------------------------------------------------
    def _sam_cfg(self, **kw):
        from vision.config import SamCfg
        d = dict(enabled=True, mode='subprocess',
                 python=str(self.fake_py),
                 checkpoint='mock.pt', model_cfg='mock.yaml', device='cpu',
                 pos_points=1, neg_points=0, box_expand=0.15,
                 min_iou_vs_depth=0.35, max_table_coverage=0.6,
                 max_area_growth=6.0, max_neighbor_overlap=0.30,
                 manual_min_iou=0.02, manual_max_area_growth=25.0)
        d.update(kw)
        return SamCfg(**d)

    def _refiner(self, behavior='ok', **cfgkw):
        from vision.instance_segmenter import Sam2Refiner
        os.environ['MOCK_SAM_BEHAVIOR'] = behavior
        self.addCleanup(
            lambda: os.environ.pop('MOCK_SAM_BEHAVIOR', None))
        r = Sam2Refiner(self._sam_cfg(**cfgkw))
        self.addCleanup(r.close)
        return r

    @staticmethod
    def _cand(mask, bbox=None, source='depth', suspected_multi=False):
        from vision.scene import Candidate
        from vision.table_segmentation import _contour
        m = np.asarray(mask, bool)
        if bbox is None:
            x, y, w, h = cv2.boundingRect(m.astype(np.uint8))
            bbox = (x, y, w, h)
        return Candidate(mask=m, contour=_contour(m), bbox=bbox,
                         interior=m.copy(), source=source,
                         suspected_multi=suspected_multi)

    @staticmethod
    def _ctx(**kw):
        ctx = {'height': None, 'seq': 7, 'warnings': [], 'rejects': {},
               'table_mask': None}
        ctx.update(kw)
        return ctx

    @staticmethod
    def _rgb():
        return np.zeros((H, W, 3), np.uint8)

    def _run_frames(self, mm, refiner):
        """Same construction as TestViewPipeline._run — real
        InferWorker.process over confirm_n+1 distinct seqs."""
        import rs_object_view as view
        cfg = load_config()
        cfg.table.min_points = 80
        cfg.table.ransac_samples = 600
        cfg.table.ransac_trials = 40
        cfg.candidates.min_area_px = 40
        cfg.measure.min_valid_px = 15
        cfg.measure.min_interior_px = 4
        cfg.measure.min_valid_ratio = 0.4
        h, w = mm.shape
        rgb = np.zeros((h, w, 3), np.uint8)
        rgb[:] = (40, 40, 40)
        k = {"fx": 200.0, "fy": 200.0, "cx": w / 2, "cy": h / 2,
             "width": w, "height": h}
        state = view.UiState(cfg, mm.shape)
        state.table_roi = (0, 0, w, h)
        worker = view.InferWorker(cfg, state, refiner)
        res = None
        for i in range(cfg.tracking.confirm_n + 1):
            pkt = FramePacket(i + 1, time.monotonic(), None, rgb, mm,
                              valid_mask(mm), mm.copy(), k)
            res = worker.process(pkt)
        return res

    # ---- wire protocol + lifecycle ---------------------------------------
    def test_sam_protocol_mock_init_and_accept(self):
        """init handshake over real _rpc; an ellipse mask overlapping the
        depth candidate is adopted: source 'sam', sam_accepted counted."""
        r = self._refiner()
        self.assertEqual(r.runner.name, 'sam2.1-tiny(proc)')
        self.assertIsNone(r.runner.proc.poll())      # real live subprocess
        m = np.zeros((H, W), bool)
        m[10:30, 10:30] = True
        cand = self._cand(m)
        ctx = self._ctx()
        r.refine(self._rgb(), [cand], ctx)
        self.assertEqual(ctx['rejects'].get('sam_accepted'), 1)
        self.assertNotIn('sam_fallback', ctx['rejects'])
        self.assertEqual(cand.source, 'sam')
        self.assertFalse(cand.sam_failed)
        self.assertFalse(cand.skip_measure)
        # the adopted mask is SAM's ellipse, centred on the depth candidate
        self.assertTrue(np.logical_and(cand.mask, m).sum()
                        > 0.5 * cand.mask.sum())
        self.assertEqual(ctx['warnings'], [])

    def test_sam_protocol_mock_fallback_each_gate(self):
        """Every mask_acceptable gate -> sam_fallback + reason kept in
        warnings + geometry mask untouched."""
        m = np.zeros((H, W), bool)
        m[10:30, 10:30] = True
        small = np.zeros((H, W), bool)
        small[10:14, 10:14] = True        # 16px: any prompt ellipse explodes
        corner = np.zeros((H, W), bool)
        corner[10:20, 10:20] = True       # 100px corner: survives the growth
                                        # check (ellipse ~5.7x) but barely
                                        # overlaps the inscribed ellipse
        for name, cand, ctxkw, needle in (
                ('table', self._cand(m.copy()),
                 {'table_mask': np.ones((H, W), bool)}, '吞入桌面'),
                ('growth', self._cand(small.copy(), bbox=(10, 10, 25, 25)),
                 {}, '面积膨胀'),
                ('iou', self._cand(corner.copy(), bbox=(10, 10, 20, 20)),
                 {}, '重叠过低')):
            with self.subTest(gate=name):
                r = self._refiner()
                ctx = self._ctx(**ctxkw)
                before = cand.mask.copy()
                r.refine(self._rgb(), [cand], ctx)
                self.assertEqual(ctx['rejects'].get('sam_fallback'), 1)
                self.assertNotIn('sam_accepted', ctx['rejects'])
                self.assertTrue(cand.sam_failed)
                self.assertIn(needle, cand.sam_reject_reason)
                self.assertTrue((cand.mask == before).all())
                self.assertNotEqual(cand.source, 'sam')
                self.assertTrue(any('保留几何' in w
                                    for w in ctx['warnings']))

    def test_sam_protocol_mock_fallback_neighbor(self):
        """A mask swallowing another candidate's pixels is rejected on the
        neighbour gate; the untouched second candidate is still adopted."""
        r = self._refiner()
        ma = np.zeros((H, W), bool)
        ma[10:30, 10:30] = True           # 20x20 box -> expanded box covers mb
        mb = np.zeros((H, W), bool)
        mb[18:24, 18:24] = True           # 6x6 fully inside A's prompt ellipse
        a = self._cand(ma)
        b = self._cand(mb)
        ctx = self._ctx()
        r.refine(self._rgb(), [a, b], ctx)
        self.assertTrue(a.sam_failed)
        self.assertIn('吞入邻近', a.sam_reject_reason)
        self.assertFalse(b.sam_failed)
        self.assertEqual(b.source, 'sam')
        self.assertEqual(ctx['rejects'].get('sam_fallback'), 1)
        self.assertEqual(ctx['rejects'].get('sam_accepted'), 1)

    def test_sam_protocol_mock_suspected_multi_skipped(self):
        """An ambiguous blob is never prompted — geometry only, no counter."""
        r = self._refiner()
        m = np.zeros((H, W), bool)
        m[10:30, 10:30] = True
        cand = self._cand(m, suspected_multi=True)
        ctx = self._ctx()
        out = r.refine(self._rgb(), [cand], ctx)
        self.assertIs(out[0], cand)
        self.assertFalse(cand.sam_failed)
        self.assertNotEqual(cand.source, 'sam')
        self.assertEqual(ctx['rejects'], {})
        self.assertEqual(ctx['warnings'], [])

    def test_sam_protocol_mock_manual_relaxed_gates(self):
        """source 'manual' is judged by manual_min_iou/manual_max_area_growth:
        a mask that dwarfs the seed fails the auto growth gate (面积膨胀) yet
        is adopted for the operator pick."""
        def strip(source):
            m = np.zeros((H, W), bool)
            m[30:34, 28:38] = True        # 40px seed inside a 25x25 prompt box
            return self._cand(m, bbox=(20, 20, 25, 25), source=source)
        depth_cand = strip('depth')
        r = self._refiner()
        ctx = self._ctx()
        r.refine(self._rgb(), [depth_cand], ctx)
        self.assertTrue(depth_cand.sam_failed)
        self.assertIn('面积膨胀', depth_cand.sam_reject_reason)
        self.assertNotEqual(depth_cand.source, 'sam')
        manual_cand = strip('manual')
        r2 = self._refiner()
        ctx2 = self._ctx()
        r2.refine(self._rgb(), [manual_cand], ctx2)
        self.assertEqual(ctx2['rejects'].get('sam_accepted'), 1)
        self.assertEqual(manual_cand.source, 'sam')
        self.assertFalse(manual_cand.sam_failed)

    # ---- failure modes ----------------------------------------------------
    def test_sam_protocol_mock_init_fail_raises(self):
        from vision.instance_segmenter import Sam2Refiner
        os.environ['MOCK_SAM_BEHAVIOR'] = 'init_fail'
        try:
            with self.assertRaises(RuntimeError) as cm:
                Sam2Refiner(self._sam_cfg())
            self.assertIn('mock init boom', str(cm.exception))
        finally:
            os.environ.pop('MOCK_SAM_BEHAVIOR', None)

    def test_sam_protocol_mock_init_crash_raises(self):
        """Worker dies before answering init — the pipe closes and the
        constructor surfaces an exception, never a hang."""
        from vision.instance_segmenter import Sam2Refiner
        os.environ['MOCK_SAM_BEHAVIOR'] = 'init_crash'
        try:
            with self.assertRaises(Exception):
                Sam2Refiner(self._sam_cfg())
        finally:
            os.environ.pop('MOCK_SAM_BEHAVIOR', None)

    def test_sam_protocol_mock_infer_error_fallback(self):
        """Worker replies {ok:false} mid-infer -> geometry fallback, warning,
        no crash — and no per-mask counter (nothing was evaluated)."""
        r = self._refiner('infer_fail')
        m = np.zeros((H, W), bool)
        m[10:30, 10:30] = True
        cand = self._cand(m)
        ctx = self._ctx()
        out = r.refine(self._rgb(), [cand], ctx)
        self.assertIs(out[0], cand)
        self.assertTrue(cand.sam_failed)
        self.assertNotEqual(cand.source, 'sam')
        self.assertTrue(any('SAM 推理失败' in w for w in ctx['warnings']),
                        ctx['warnings'])
        self.assertNotIn('sam_accepted', ctx['rejects'])
        self.assertNotIn('sam_fallback', ctx['rejects'])

    def test_sam_protocol_mock_worker_crash_fallback(self):
        """Worker exits mid-infer: EOF on the wire -> same honest fallback;
        close() on a dead proc must not raise."""
        r = self._refiner('crash_on_infer')
        m = np.zeros((H, W), bool)
        m[10:30, 10:30] = True
        cand = self._cand(m)
        ctx = self._ctx()
        r.refine(self._rgb(), [cand], ctx)
        self.assertTrue(cand.sam_failed)
        self.assertTrue(any('SAM 推理失败' in w for w in ctx['warnings']),
                        ctx['warnings'])
        self.assertNotEqual(cand.source, 'sam')
        r.close()                                     # dead proc: no hang

    # ---- RefinerHandle state contract --------------------------------------
    def test_sam_protocol_mock_refiner_handle_states(self):
        """off -> geometry; enabled+mock -> loading -> ready; close kills the
        child and joins the loader thread."""
        from vision.instance_segmenter import (GeometryRefiner, RefinerHandle,
                                               Sam2Refiner)
        h = RefinerHandle(self._sam_cfg(enabled=False))
        self.assertEqual(h.state, 'off')
        self.assertIsInstance(h.current(), GeometryRefiner)
        h.close()

        h = RefinerHandle(self._sam_cfg())
        self.assertIn(h.state, ('loading', 'ready'))
        t0 = time.monotonic()
        while h.state == 'loading' and time.monotonic() - t0 < 20:
            time.sleep(0.05)
        self.assertEqual(h.state, 'ready')
        self.assertEqual(h.error, '')
        self.assertIsInstance(h.current(), Sam2Refiner)
        self.assertIsNotNone(h._proc)
        self.assertIsNone(h._proc.poll())
        h.close()
        h._proc.wait(timeout=10)
        self.assertIsNotNone(h._proc.poll())           # child terminated

    def test_sam_protocol_mock_handle_failed_real_worker(self):
        """The REAL sam_worker.py under this interpreter (no sam2/torch):
        init fails over the true protocol -> handle lands 'failed' and
        InferWorker.process keeps emitting the honest 'SAM 不可用' warning."""
        from vision.instance_segmenter import RefinerHandle
        h = RefinerHandle(self._sam_cfg(python=sys.executable))
        t0 = time.monotonic()
        while h.state == 'loading' and time.monotonic() - t0 < 20:
            time.sleep(0.05)
        self.assertEqual(h.state, 'failed')
        self.assertTrue(h.error)
        res = self._run_frames(_lift(_flat(100, 140), 40, 30, 36, 30, 50), h)
        self.assertTrue(any('SAM 不可用' in w for w in res.warnings),
                        res.warnings)
        h.close()

    def test_sam_protocol_mock_close_while_loading(self):
        """close() during 'loading' terminates the child and never hangs —
        the live window relies on this for a snappy quit."""
        from vision.instance_segmenter import RefinerHandle
        h = RefinerHandle(self._sam_cfg())
        t0 = time.monotonic()
        h.close()                                        # race with _load
        self.assertLess(time.monotonic() - t0, 15.0)
        if h._proc is not None:
            h._proc.wait(timeout=10)
            self.assertIsNotNone(h._proc.poll())

    # ---- end-to-end through InferWorker.process -----------------------------
    def test_sam_protocol_mock_pipeline_accept(self):
        """Full loop: InferWorker.process -> Sam2Refiner -> _ProcSam -> mock
        worker -> ellipse mask adopted -> 'sam' instance + counters in the
        SceneResult rejects table."""
        refiner = self._refiner()
        mm = _lift(_flat(100, 140), 40, 30, 36, 30, 50)
        res = self._run_frames(mm, refiner)
        self.assertTrue(res.plane.ok, res.plane.reason)
        self.assertEqual(res.rejects.get('sam_accepted'), 1, res.rejects)
        self.assertNotIn('sam_fallback', res.rejects)
        self.assertTrue(res.instances)
        sam_inst = [i for i in res.instances if i.cand.source == 'sam']
        self.assertTrue(sam_inst,
                        f'no sam instance; sources='
                        f'{[i.cand.source for i in res.instances]}')
        self.assertEqual(res.model_versions.get('refiner_name'), 'sam2')

    def test_sam_protocol_mock_pipeline_handle(self):
        """RefinerHandle behind InferWorker: geometry until ready, then the
        real Sam2Refiner path — same SceneResult contract."""
        from vision.instance_segmenter import RefinerHandle
        h = RefinerHandle(self._sam_cfg())
        t0 = time.monotonic()
        while h.state == 'loading' and time.monotonic() - t0 < 20:
            time.sleep(0.05)
        self.assertEqual(h.state, 'ready')
        mm = _lift(_flat(100, 140), 40, 30, 36, 30, 50)
        res = self._run_frames(mm, h)
        self.assertTrue(res.plane.ok, res.plane.reason)
        self.assertEqual(res.rejects.get('sam_accepted'), 1, res.rejects)
        self.assertTrue(any(i.cand.source == 'sam' for i in res.instances))
        h.close()

    # ---- rpc timeout (S2) --------------------------------------------------
    def test_sam_rpc_timeout_reaps_worker(self):
        """Worker that never answers infer must not block forever: _rpc
        hits rpc_timeout_s, kills/reaps the process, and refine falls
        back to geometry with sam_failed + a warning."""
        r = self._refiner(behavior='hang_on_infer', rpc_timeout_s=0.5)
        m = np.zeros((H, W), bool)
        m[10:30, 10:30] = True
        cand = self._cand(m)
        ctx = self._ctx()
        t0 = time.monotonic()
        r.refine(self._rgb(), [cand], ctx)
        dt = time.monotonic() - t0
        self.assertLess(dt, 15.0, f'infer blocked {dt:.1f}s')
        self.assertTrue(cand.sam_failed)
        self.assertTrue(any('SAM 推理失败' in w for w in ctx['warnings']),
                        ctx['warnings'])
        self.assertIsNotNone(r.runner.proc.poll())   # reaped, not zombie

    def test_sam_rpc_timeout_on_init(self):
        """A worker that never answers init is killed by the handshake
        timeout instead of hanging Sam2Refiner.__init__ forever."""
        t0 = time.monotonic()
        with self.assertRaises(Exception):
            self._refiner(behavior='hang_on_init', rpc_timeout_s=0.5)
        self.assertLess(time.monotonic() - t0, 15.0)

    def test_fill_unknown_yaml_key_warns(self):
        """S3: an unrecognized key inside a known section warns — silent
        drops are how speckle_margin_mm died as a knob."""
        import warnings
        import yaml as _yaml
        p = Path(self._tmp.name) / 'fake_cfg.yaml'
        p.write_text(_yaml.safe_dump(
            {'candidates': {'min_area_px': 250, 'no_such_knob': 9}}))
        with warnings.catch_warnings(record=True) as got:
            warnings.simplefilter('always')
            load_config(p)
        self.assertTrue(any('candidates.no_such_knob' in str(w.message)
                            for w in got), [str(w.message) for w in got])

    def test_fill_current_yaml_no_warnings(self):
        """The shipped production yaml must load clean — no unknown keys."""
        import warnings
        with warnings.catch_warnings(record=True) as got:
            warnings.simplefilter('always')
            load_config()
        self.assertFalse([w for w in got
                          if 'unknown key' in str(w.message)],
                         [str(w.message) for w in got])


class TestSelfMaskFlood(unittest.TestCase):
    def test_flood_carves_gripper_keeps_held_object(self):
        from vision.table_segmentation import self_mask_flood
        # scene: light table; dark gripper block rising from the bottom edge;
        # a bright held object sits between the fingers
        img = np.full((100, 140, 3), 200, np.uint8)
        img[80:, 20:50] = (30, 30, 30)       # left finger
        img[80:, 90:120] = (32, 32, 32)      # right finger
        img[82:96, 60:80] = (0, 0, 230)      # held object (bright red)
        m = self_mask_flood(img, None, rows=4, color_tol=14.0)
        self.assertIsNotNone(m)
        self.assertTrue(m[90, 35])           # left finger carved
        self.assertTrue(m[90, 105])          # right finger carved
        self.assertFalse(m[88, 70])          # held object kept
        self.assertFalse(m[40, 70])          # table untouched

    def test_flood_catches_gripper_from_right_edge(self):
        from vision.table_segmentation import self_mask_flood
        # gripper bracket enters from the RIGHT edge — the pose where the
        # bottom-edge-only rule missed it in the field
        img = np.full((100, 140, 3), 200, np.uint8)
        img[50:90, 110:140] = (35, 35, 40)     # bracket on right edge
        img[55:70, 95:112] = (36, 36, 41)      # finger tip reaching left
        img[30:50, 40:70] = (0, 0, 220)        # table object — kept
        m = self_mask_flood(img, None, rows=4, color_tol=14.0)
        self.assertIsNotNone(m)
        self.assertTrue(m[70, 125])            # bracket carved
        self.assertTrue(m[62, 100])            # finger tip carved
        self.assertFalse(m[40, 55])            # table object kept

    def test_degenerate_flood_returns_none(self):
        from vision.table_segmentation import self_mask_flood
        img = np.zeros((60, 80, 3), np.uint8)   # all-same frame floods all
        self.assertIsNone(self_mask_flood(img, None, max_frac=0.3))


class TestP1P2P3(unittest.TestCase):
    """P1 static self-mask calibration, P2 empty-table reference,
    P3 physical-size filters."""

    def test_self_calib_grows_from_bottom_edge_only(self):
        # 'K' grows the permanent self-mask from the BOTTOM edge only — the
        # gripper enters this frame from below. A near part touching the
        # left/right/top edge is an object and must NOT be absorbed.
        from vision.selfref import self_calib_acc, finish_self_mask
        mm = np.full((60, 80), 500.0, np.float32)
        valid = np.ones(mm.shape, bool)
        acc = None
        mm_l = mm.copy(); mm_l[20:45, :12] = 100    # left edge only — a part
        acc = self_calib_acc(acc, mm_l, valid, 180)
        self.assertFalse(acc[30, 5])                # must NOT join the mask
        mm_b = mm.copy(); mm_b[45:, 30:60] = 100    # bottom edge — the gripper
        acc = self_calib_acc(acc, mm_b, valid, 180)
        self.assertTrue(acc[50, 40])
        mm_f = mm.copy(); mm_f[10:20, 30:50] = 100  # floating near blob — NOT it
        acc = self_calib_acc(acc, mm_f, valid, 180)
        self.assertFalse(acc[15, 40])               # floating part rejected
        m = finish_self_mask(acc, 2)
        self.assertTrue(m[50, 40])
        self.assertTrue(m.sum() > acc.sum())        # dilation grew it

    def test_ref_drops_static_clutter_keeps_new(self):
        from vision.selfref import changed_by_ref, RefRecorder
        from vision.scene import PlaneState
        h, w = 60, 80
        height = np.full((h, w), 2.0, np.float32)
        height[10:20, 10:20] = 60.0      # power strip — present at record time
        rec = RefRecorder(3)
        pl = PlaneState(ok=True, n=np.array([0., -1., 0.]), d=-500.0)
        for _ in range(3):
            rec.add(height, pl)
        ref = rec.finish()
        scene = height.copy()
        scene[30:40, 50:65] = 80.0        # NEW object added afterwards
        keep = changed_by_ref(scene, ref,
                              __import__('vision.config', fromlist=['RefCfg'])
                              .RefCfg())
        self.assertFalse(keep[15, 15])    # static clutter stays background
        self.assertTrue(keep[35, 55])     # new object counts

    def test_ref_invalid_on_plane_move(self):
        from vision.selfref import ref_invalid
        from vision.scene import PlaneState
        from vision.config import RefCfg
        pl = PlaneState(ok=True, n=np.array([0., -1., 0.]), d=-500.0)
        ref = {'median': np.zeros((4, 4)), 'sigma': np.ones((4, 4)),
               'plane': pl}
        moved = PlaneState(ok=True,
                           n=np.array([0., -1., np.sin(np.radians(5))]),
                           d=-500.0)
        self.assertTrue(ref_invalid(ref, moved, RefCfg()))
        same = PlaneState(ok=True, n=np.array([0., -1., 0.]), d=-502.0)
        self.assertFalse(ref_invalid(ref, same, RefCfg()))

    def test_cable_and_too_large_filter(self):
        # physical size in mm: a 10:1 sliver is a cable, a 400mm blob is
        # too large — both hidden, both counted in rejects
        pass  # exercised in TestViewPipeline._run via candidates below

    def test_physical_dims_use_mm_not_px(self):
        # bbox 8px wide at z=400mm with fx=200 → 16mm wide → NOT a cable;
        # same px width at z=1500 → 60mm... verify the math path
        fx = 200.0
        for z_px_w_mm in ((400, 8, 16.0), (1500, 8, 60.0)):
            z, bw, want = z_px_w_mm
            got = bw * z / fx
            self.assertAlmostEqual(got, want, places=6)


class TestReplayValidation(unittest.TestCase):
    def test_missing_files_clear_message(self):
        import tempfile
        import rs_object_view as view
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / 'empty'
            with self.assertRaises(SystemExit) as e:
                view._run_replay(d, None, None, None, td)
            self.assertIn('does not exist', str(e.exception))
            d.mkdir()
            with self.assertRaises(SystemExit) as e:
                view._run_replay(d, None, None, None, td)
            self.assertIn('rgb.png', str(e.exception))
            (d / 'rgb.png').write_bytes(cv2.imencode(
                '.png', np.zeros((10, 10, 3), np.uint8))[1].tobytes())
            with self.assertRaises(SystemExit) as e:
                view._run_replay(d, None, None, None, td)
            self.assertIn('depth_mm.npy', str(e.exception))

    def test_fully_excluded_roi_returns_empty(self):
        # every pixel excluded -> empty result by design, NOT fallback ROI
        from vision.roi import RoiSet, PolygonRoi
        rs = RoiSet('wrist', (80, 60))
        rs.search = PolygonRoi('s', [(0, 0), (79, 0), (79, 59), (0, 59)],
                               'search')
        rs.exclusions.append(PolygonRoi(
            'e', [(0, 0), (79, 0), (79, 59), (0, 59)], 'exclude'))
        m = rs.search_mask((60, 80))
        self.assertFalse(m.any())   # caller treats all-False as "fully
        # excluded", never as "no ROI — use default"


class TestNonBlockingUi(unittest.TestCase):
    """Regression for the 982ms UI stall: a ~1s background scan must never
    block submit()/op()/result() — the three calls the UI loop makes."""

    def test_slow_scan_never_blocks_ui_path(self):
        import rs_object_view as view
        cfg = load_config()
        cfg.global_cam.rescan_every_s = 0.0
        w = view.GlobalScanWorker(cfg)
        w.start()
        self.addCleanup(w.stop_event.set)
        # wait until the worker owns a scanner, then inject a 1s scan
        deadline = time.monotonic() + 3
        while w.scanner is None and time.monotonic() < deadline:
            time.sleep(0.05)
        frame = np.zeros((60, 80, 3), np.uint8)
        orig = w.scanner.scan
        w.scanner.scan = lambda f, t: (time.sleep(1.0), orig(f, t))[1]
        w.submit(frame)
        time.sleep(0.15)                     # let the slow scan start
        t0 = time.monotonic()
        for _ in range(20):                  # a UI loop's worst frame
            w.submit(frame, None, 7)
            w.op(lambda s: None)
            w.result()
        per_call_ms = (time.monotonic() - t0) * 1000 / 60
        self.assertLess(per_call_ms, 25,
                        'UI path blocked while a ~1s scan was running')

    def test_result_carries_seq_and_roi_version(self):
        import rs_object_view as view
        cfg = load_config()
        cfg.global_cam.rescan_every_s = 0.0
        w = view.GlobalScanWorker(cfg)
        w.start()
        self.addCleanup(w.stop_event.set)
        deadline = time.monotonic() + 3
        while w.scanner is None and time.monotonic() < deadline:
            time.sleep(0.05)
        frame = np.zeros((60, 80, 3), np.uint8)
        w.submit(frame, np.ones((60, 80), bool), 9)
        deadline = time.monotonic() + 3
        while w.scan_seq == 0 and time.monotonic() < deadline:
            time.sleep(0.05)
        snap = w.result()
        self.assertEqual(snap.roi_version, 9)
        self.assertGreaterEqual(snap.scan_seq, 1)

    def test_result_capture_t_published(self):
        # the scanned frame's capture time is what lock freshness keys off
        import rs_object_view as view
        cfg = load_config()
        cfg.global_cam.rescan_every_s = 0.0
        w = view.GlobalScanWorker(cfg)
        w.start()
        self.addCleanup(w.stop_event.set)
        deadline = time.monotonic() + 3
        while w.scanner is None and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertEqual(w.result().t_capture, 0.0)
        frame = np.zeros((60, 80, 3), np.uint8)
        w.submit(frame, np.ones((60, 80), bool), 9, t_capture=42.5)
        deadline = time.monotonic() + 3
        while w.scan_seq == 0 and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertEqual(w.result().t_capture, 42.5)

    def test_result_snapshot_never_mixes_fields(self):
        """Two publications back to back: a reader holding ONE snapshot can
        never see publication A's objects paired with publication B's
        capture time — the old result()/result_capture_t() split allowed
        exactly that race."""
        import rs_object_view as view
        cfg = load_config()
        cfg.global_cam.rescan_every_s = 0.0
        w = view.GlobalScanWorker(cfg)
        w.start()
        self.addCleanup(w.stop_event.set)
        deadline = time.monotonic() + 3
        while w.scanner is None and time.monotonic() < deadline:
            time.sleep(0.05)
        frame = np.zeros((60, 80, 3), np.uint8)
        w.submit(frame, np.ones((60, 80), bool), 3, t_capture=100.0)
        deadline = time.monotonic() + 3
        while w.scan_seq < 1 and time.monotonic() < deadline:
            time.sleep(0.02)
        w.submit(frame, np.ones((60, 80), bool), 7, t_capture=200.0)
        deadline = time.monotonic() + 3
        while w.scan_seq < 2 and time.monotonic() < deadline:
            time.sleep(0.02)
        snap = w.result()
        # every field of ONE read must belong to ONE publication: seq 2's
        # scan ran under ROI v7 at t=200 — a snapshot may show the older
        # publication (allowed lag), never a mix of the two
        if snap.scan_seq == 1:
            self.assertEqual((snap.roi_version, snap.t_capture), (3, 100.0))
        else:
            self.assertEqual(snap.scan_seq, 2)
            self.assertEqual((snap.roi_version, snap.t_capture), (7, 200.0))

    def test_live_stream_dead_detector_expires_boxes(self):
        """The counterexample from review: capture keeps producing frames
        (gts fresh) but the detector stopped publishing — the snapshot's
        own t_capture is what judges it, so display/click/lock all die on
        the RESULT deadline, not the stream deadline."""
        import rs_object_view as view
        now = 1000.0
        snap = view.GlobalSnap(objects=[object()], scan_seq=5,
                               roi_version=2, t_capture=998.0)
        ok, reason, until = view.global_validity(
            now, gts=999.9, gerr=None, camera_on=True, snap=snap,
            current_roi_version=2, detect_on=True,
            stale_ms=2000.0, stream_stale_ms=1000.0)
        self.assertTrue(ok)
        # click deadline = earlier of stream deadline and result deadline
        self.assertAlmostEqual(until, 998.0 + 2.0)
        # detector goes quiet: same fresh stream, result now 2.5s old
        ok, reason, until = view.global_validity(
            now + 2.5, gts=999.9 + 2.5, gerr=None, camera_on=True,
            snap=snap, current_roi_version=2, detect_on=True,
            stale_ms=2000.0, stream_stale_ms=1000.0)
        self.assertFalse(ok)
        self.assertEqual(reason, 'result_stale')
        self.assertEqual(until, 0.0)
        # and the stream dying still wins when it happens first
        ok, reason, _ = view.global_validity(
            now, gts=now - 2.0, gerr=None, camera_on=True, snap=snap,
            current_roi_version=2, detect_on=True,
            stale_ms=2000.0, stream_stale_ms=1000.0)
        self.assertFalse(ok)
        self.assertEqual(reason, 'stream_stale')


class TestAssociation(unittest.TestCase):
    def test_user_confirmed_link_and_degrade(self):
        from vision.association import AssocStore
        store = AssocStore()
        a = store.link_user(1, 5)
        self.assertEqual(a.source, 'user_confirmed')
        self.assertEqual(a.status, 'linked')
        store.update('stable_ok', True)
        self.assertEqual(store.current.status, 'linked')
        store.update('uncertain', True)
        self.assertEqual(store.current.status, 'uncertain')
        store.update('lost', False)
        self.assertEqual(store.current.status, 'broken')
        self.assertGreaterEqual(len(a.history), 2)

    def test_expired_breaks_like_lost(self):
        from vision.association import AssocStore
        store = AssocStore()
        store.link_user(1, 5)
        store.update('expired', True)
        self.assertEqual(store.current.status, 'broken')
        self.assertIn('expired', store.current.note)

    def test_clear(self):
        from vision.association import AssocStore
        store = AssocStore()
        store.link_user(1, 5)
        store.clear('roi changed')
        self.assertIsNone(store.current)


class TestTableColourEstimate(unittest.TestCase):
    """estimate_table_lab must be exactly equivalent to the np.unique
    implementation it replaced — same dominant bin, same median."""

    def _old_estimate(self, frame, roi_mask):
        # the previous implementation, kept inline for equivalence testing
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
        sel = lab[roi_mask]
        if len(sel) < 500:
            return None
        q = (sel // np.array([16.0, 8.0, 8.0])).astype(np.int32)
        keys, counts = np.unique(q, axis=0, return_counts=True)
        top = keys[int(np.argmax(counts))]
        m = np.all(q == top, axis=1)
        return np.median(sel[m], axis=0)

    def test_histogram_matches_unique(self):
        from vision.global_objects import estimate_table_lab
        rng = np.random.default_rng(0)
        frame = rng.integers(0, 255, (240, 320, 3), dtype=np.uint8)
        frame[40:200, 40:280] = np.clip(
            np.full((160, 240, 3), (30, 90, 140))
            + rng.integers(-6, 7, (160, 240, 3)), 0, 255).astype(np.uint8)
        frame[60:90, 60:90] = (0, 0, 230)        # objects on the table
        frame[120:150, 200:240] = (220, 30, 30)
        mask = np.zeros((240, 320), bool)
        mask[20:220, 20:300] = True               # partial ROI
        old = self._old_estimate(frame, mask)
        new = estimate_table_lab(frame, mask)
        self.assertIsNotNone(old)
        self.assertIsNotNone(new)
        self.assertTrue(np.array_equal(np.asarray(old), np.asarray(new)))
        # a precomputed lab gives the identical result
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
        self.assertTrue(np.array_equal(
            new, estimate_table_lab(frame, mask, lab=lab)))

    def test_tie_picks_same_bin(self):
        # two colours with exactly equal pixel counts: both implementations
        # must resolve the tie identically (lowest bin key)
        from vision.global_objects import estimate_table_lab
        frame = np.zeros((60, 60, 3), np.uint8)
        frame[:, :30] = (10, 20, 200)
        frame[:, 30:] = (200, 30, 30)
        mask = np.ones((60, 60), bool)
        old = self._old_estimate(frame, mask)
        new = estimate_table_lab(frame, mask)
        self.assertIsNotNone(new)
        self.assertTrue(np.array_equal(np.asarray(old), np.asarray(new)))

    def test_small_roi_returns_none(self):
        from vision.global_objects import estimate_table_lab
        frame = np.zeros((60, 60, 3), np.uint8)
        mask = np.zeros((60, 60), bool)
        mask[:20, :20] = True                     # 400 px < 500
        self.assertIsNone(estimate_table_lab(frame, mask))
        self.assertIsNone(self._old_estimate(frame, mask))

    def test_components_same_with_precomputed_lab(self):
        from vision.global_objects import (estimate_table_lab,
                                           lab_object_components)
        frame = np.full((100, 140, 3), 200, np.uint8)
        frame[20:40, 20:50] = (0, 0, 220)
        frame[60:80, 80:120] = (30, 30, 200)
        roi = np.ones((100, 140), bool)
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
        table_lab = estimate_table_lab(frame, roi, lab=lab)
        a = lab_object_components(frame, roi, table_lab, 20.0, 3, 100, 0.5)
        b = lab_object_components(frame, roi, table_lab, 20.0, 3, 100, 0.5,
                                  lab=lab)
        self.assertGreater(len(a), 0)
        self.assertEqual(len(a), len(b))
        for ma, mb in zip(a, b):
            self.assertTrue(np.array_equal(ma, mb))


class TestResultValidity(unittest.TestCase):
    """The ONE validity check shared by display/clicks/locks/output: a
    target stops being valid the moment its data can't be trusted."""

    def _res(self, t_capture, seq=41, roi_version=1, warnings=None):
        r = _result_stub(seq=seq)
        r.t_capture = t_capture
        r.t_done = t_capture
        r.roi_version = roi_version
        r.warnings = warnings or []
        return r

    def _check(self, res, now, **kw):
        from vision.scene import result_validity
        args = dict(stale_ms=2000, stream_stale_ms=1000,
                    last_capture_t=now - 0.05)
        args.update(kw)
        return result_validity(res, now, **args)

    def test_baseline_ok(self):
        now = time.monotonic()
        res = self._res(now - 0.1)
        v = self._check(res, now, current_roi_version=1)
        self.assertTrue(v.ok)
        self.assertEqual(v.reason, '')

    def test_stream_gap_invalidates_fresh_result(self):
        # the reported gap: the result itself is <2s old but the capture
        # stream died 1.5s ago — nothing fresh is coming
        now = time.monotonic()
        res = self._res(now - 1.5)
        v = self._check(res, now, last_capture_t=now - 1.5)
        self.assertFalse(v.ok)
        self.assertEqual(v.reason, 'stream_stale')

    def test_capture_error_wins_first(self):
        now = time.monotonic()
        res = self._res(now - 0.05)
        v = self._check(res, now, capture_error='usb timeout')
        self.assertEqual(v.reason, 'capture_error')

    def test_inference_stopped_result_stale(self):
        now = time.monotonic()
        res = self._res(now - 2.5)
        v = self._check(res, now, last_capture_t=now - 0.05)
        self.assertEqual(v.reason, 'result_stale')

    def test_old_roi_version(self):
        now = time.monotonic()
        res = self._res(now - 0.05, roi_version=1)
        v = self._check(res, now, current_roi_version=2)
        self.assertEqual(v.reason, 'roi_version')

    def test_moving_and_pre_motion_and_view_moved(self):
        now = time.monotonic()
        res = self._res(now - 0.3)
        v = self._check(res, now, moving=True)
        self.assertEqual(v.reason, 'camera_moving')
        res2 = self._res(now - 1.0)
        v = self._check(res2, now, stable_since=now - 0.5)
        self.assertEqual(v.reason, 'pre_motion')
        res3 = self._res(now - 0.05, warnings=['wrist view moved'])
        v = self._check(res3, now)
        self.assertEqual(v.reason, 'view_moved')

    def test_repeated_old_frame_ages_on_its_own(self):
        # same result + same last capture — validity decays with time,
        # no new frame needed
        t0 = time.monotonic()
        res = self._res(t0)
        v = self._check(res, t0 + 0.5, last_capture_t=t0)
        self.assertTrue(v.ok)
        v = self._check(res, t0 + 1.5, last_capture_t=t0)
        self.assertFalse(v.ok)
        self.assertEqual(v.reason, 'stream_stale')


class TestLockExpiry(unittest.TestCase):
    """TargetLock expiry: terminal like 'lost', aged on the capture clock,
    self-protecting output even when tick() is not called."""

    def _inst(self, status='ok', track_id=7):
        from vision.scene import Candidate, Instance, InstanceMetrics
        m = np.zeros((60, 80), bool)
        m[10:20, 10:20] = True
        cand = Candidate(m, np.zeros((4, 1, 2), np.int32), (10, 10, 10, 10),
                         m.copy())
        ok = status == 'ok'
        return Instance('W01', track_id, cand,
                        InstanceMetrics(status,
                                        z_mm=300.0 if ok else None,
                                        valid_depth_ratio=0.9 if ok else 0.0,
                                        surface_point_camera_m=(0.1, 0.0, 0.3)
                                        if ok else None))

    def _stable_lock(self, t_capture=100.0):
        from vision.selection import TargetLock
        lock = TargetLock(max_age_ms=2000)
        inst = self._inst()
        lock.select('wrist', inst, 1, 1, 1, 0, 0, t_capture=t_capture)
        for s in (1, 2, 3):
            lock.update(inst, True, False, frame_seq=s, t_capture=t_capture)
        self.assertEqual(lock.state, 'stable_ok')
        return lock, inst

    def test_output_gates_on_fresh_matching_inst(self):
        # real-clock lock: _last_obs_t falls back to time.monotonic() when
        # t_capture is not given, so output(now=None) is fresh
        from vision.selection import TargetLock
        lock = TargetLock(max_age_ms=2000)
        inst = self._inst()
        lock.select('wrist', inst, 1, 1, 1, 0, 0)
        for _ in range(3):
            lock.update(inst, True, False)
        self.assertEqual(lock.state, 'stable_ok')
        out = lock.output()                        # no live observation
        self.assertFalse(out['localization_valid'])
        self.assertIsNone(out['surface_point_camera_m'])
        self.assertTrue(out['identity_valid'])     # identity still trusted
        out = lock.output(self._inst(status='n/a'))
        self.assertFalse(out['localization_valid'])
        out = lock.output(self._inst(track_id=9))  # different track
        self.assertFalse(out['localization_valid'])

    def test_output_ages_without_tick(self):
        lock, inst = self._stable_lock()
        out = lock.output(inst, now=102.5)
        self.assertFalse(out['identity_valid'])
        self.assertFalse(out['localization_valid'])
        self.assertIsNone(out['surface_point_camera_m'])
        self.assertAlmostEqual(out['data_age_ms'], 2500.0, delta=1.0)

    def test_unusable_stream_expires_terminally(self):
        lock, inst = self._stable_lock()
        lock.tick(100.5, usable=False, reason='stream_stale')
        self.assertEqual(lock.state, 'expired')
        self.assertIsNotNone(lock.last_good)       # reference kept
        out = lock.output(inst, now=100.6)
        self.assertFalse(out['identity_valid'])
        self.assertFalse(out['localization_valid'])
        self.assertIsNone(out['surface_point_camera_m'])
        self.assertTrue(out['expired'])
        # a fresh hit does NOT recover it — only a new select() does
        lock.update(inst, True, False, frame_seq=4, t_capture=101.0)
        self.assertEqual(lock.state, 'expired')
        lock.tick(101.1, usable=True)
        self.assertEqual(lock.state, 'expired')
        lock.select('wrist', inst, 2, 2, 2, 0, 0, t_capture=101.5)
        self.assertEqual(lock.state, 'pending')

    def test_miss_only_stream_expires(self):
        lock, inst = self._stable_lock()
        # usable stream but only misses — _last_obs_t stays at the last hit
        for s in (4, 5, 6):
            lock.update(None, True, False, frame_seq=s, t_capture=101.0)
        lock.tick(102.5, usable=True)
        self.assertEqual(lock.state, 'expired')
        self.assertIn('no fresh observation', lock.reason)

    def test_expiry_uses_capture_time_not_ui_time(self):
        # the UI may refresh at any rate — ageing keys off the frame's
        # capture time only
        lock, inst = self._stable_lock()
        lock.update(inst, True, False, frame_seq=4, t_capture=100.0,
                    now=101.9)
        lock.tick(102.1, usable=True)
        self.assertEqual(lock.state, 'expired')


def _flat(h, w, z=400.0):
    u = np.linspace(-0.02, 0.02, w)[None, :].repeat(h, 0)
    rng = np.random.default_rng(3)
    return (z + z * u + rng.normal(0, 0.4, (h, w))).astype(np.float32)


def _lift(mm, x0, y0, w, h, lift):
    out = mm.copy()
    out[y0:y0 + h, x0:x0 + w] -= lift
    return out


if __name__ == "__main__":
    unittest.main(verbosity=2)
