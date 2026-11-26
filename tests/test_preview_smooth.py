"""Offline tests for the 2026-11-22 preview-smoothing task book (T1..T4).

Covers, with fake motors / synthetic data only:
  T1  estimate_grasp mask dedup — one .cpu() + one cv2.resize per detection,
      output bit-identical to the old float32-resize-then-threshold path.
  T2  GraspDriver._cached_arm_q — get_tcp_pose / _send_arm_frame read the
      cached _mm snapshots (0 JointGroup.get_positions, 0 main-thread
      poll_feedback_once); cold cache still falls back.
  T3  _LiveInferWorker — capacity-1 latest-frame slot, quiesce parks the
      thread at zero work (the G-motion guard), resume re-arms, close joins.
  T4  UI keepalive — _trace_mark -> _ui_stage_hook, _pump_ui inside
      _wait_motion / _watched_wait_motion / _stream_path / _wait_settle,
      legacy no-hook behaviour byte-identical, _MotionUIKeepalive stage
      dirty-flag render + 12.5 Hz waitKey(1) throttle + waitKey gate.

Run: python -m unittest tests/test_preview_smooth.py -v
"""

import importlib.util
import sys
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np

GRASP_ROOT = Path(__file__).resolve().parents[1] / "reference" / "reBot-DevArm-Grasp"
spec = importlib.util.spec_from_file_location("grasp_main", GRASP_ROOT / "scripts" / "main.py")
main = importlib.util.module_from_spec(spec)
sys.modules["grasp_main"] = main
spec.loader.exec_module(main)          # main.py puts GRASP_ROOT on sys.path
sys.path.insert(0, str(GRASP_ROOT))

from utils import ordinary_grasp as og      # noqa: E402
from utils import safe_exit as se          # noqa: E402
from utils import grasp_flow as gf         # noqa: E402
from utils.smooth_motion import SetpointStream  # noqa: E402
from drivers.robot.grasp_driver import GraspDriver  # noqa: E402


# ---------------------------------------------------------------------------
# T1 — mask dedup in estimate_grasp
# ---------------------------------------------------------------------------

class _CountingTensor:
    """torch-tensor stand-in: only .cpu().numpy() is used by the pipeline."""

    def __init__(self, arr: np.ndarray) -> None:
        self._arr = np.asarray(arr)
        self.cpu_calls = 0

    def cpu(self):
        self.cpu_calls += 1
        return self

    def numpy(self):
        return self._arr


class _Masks:
    def __init__(self, arrs):
        self.data = [_CountingTensor(a) for a in arrs]

    def __len__(self):
        return len(self.data)


class _BoxRow:
    def __init__(self, xyxy, cls_id, conf):
        self.xyxy = [_CountingTensor(np.asarray(xyxy, dtype=np.float32))]
        self.cls = [cls_id]
        self.conf = [conf]


class _Boxes:
    def __init__(self, rows):
        self._rows = list(rows)

    def __len__(self):
        return len(self._rows)

    def __getitem__(self, i):
        return self._rows[i]


def _fake_result(mask_arr, xyxy=(500, 300, 780, 430), cls_id=0, conf=0.9):
    return SimpleNamespace(
        masks=_Masks([mask_arr]),
        boxes=_Boxes([_BoxRow(xyxy, cls_id, conf)]),
        obb=None,
        names={cls_id: "block"},
        orig_shape=(720, 1280, 3),
    )


class TestMaskDedup(unittest.TestCase):
    def test_single_cpu_single_resize_bit_identical(self):
        # Fractional values on both sides of 0.5 in an irregular pattern —
        # threshold-then-resize must equal resize-then-threshold for
        # INTER_NEAREST (nearest only remaps source indices).
        mask = np.zeros((384, 640), dtype=np.float32)
        cv2.rectangle(mask, (200, 120), (460, 300), 0.7, -1)
        cv2.circle(mask, (330, 210), 40, 0.3, -1)
        cv2.circle(mask, (560, 100), 18, 0.51, -1)
        result = _fake_result(mask)
        tensor = result.masks.data[0]
        depth = np.full((720, 1280), 700.0, dtype=np.float32)
        K = np.array([[600.0, 0.0, 640.0],
                      [0.0, 600.0, 360.0],
                      [0.0, 0.0, 1.0]], dtype=np.float32)

        real_resize = cv2.resize
        resize_calls = []

        def counting_resize(*a, **kw):
            resize_calls.append(a)
            return real_resize(*a, **kw)

        with mock.patch.object(cv2, "resize", counting_resize):
            pose = og.estimate_grasp(result, 0, depth, K, depth_quantile=0.5)

        self.assertEqual(tensor.cpu_calls, 1, "mask must be copied GPU->CPU once")
        self.assertEqual(len(resize_calls), 1, "mask must be resized once")

        # Reference: the OLD algorithm — float32 resize THEN threshold.
        ref_u8 = (real_resize(mask, (1280, 720), interpolation=cv2.INTER_NEAREST) > 0.5).astype(np.uint8)
        np.testing.assert_array_equal(pose.mask, ref_u8)
        ref_rect = og._rect_from_mask(ref_u8)
        self.assertIsNotNone(ref_rect)
        np.testing.assert_array_equal(pose.rect_points, ref_rect)
        self.assertIsNotNone(pose.position)
        self.assertIsNotNone(pose.rotation)

        # Depth path consumes the same mask -> position is the old value too.
        # Oracle = the pipeline's own steps replayed on the reference mask.
        depth_vals = depth[ref_u8 > 0]
        z_m = float(np.quantile(depth_vals, 0.5) / 1000.0)
        center = ref_rect.mean(axis=0).astype(np.float32)
        short_vec_uv, short_len_px = og._short_edge(ref_rect)
        short_dir_uv = og._normalize(short_vec_uv)
        edge_lengths = [float(np.linalg.norm(ref_rect[(i + 1) % 4] - ref_rect[i])) for i in range(4)]
        refined = og._refine_grasp_line_from_mask(ref_u8, center, short_dir_uv, max(edge_lengths))
        c = refined[0] if refined is not None else center
        np.testing.assert_allclose(
            pose.position,
            og._backproject(float(c[0]), float(c[1]), z_m, K))

    def test_no_masks_keeps_polygon_fallback(self):
        result = SimpleNamespace(
            masks=None,
            boxes=_Boxes([_BoxRow((500, 300, 780, 430), 0, 0.9)]),
            obb=None,
            names={0: "block"},
            orig_shape=(720, 1280, 3),
        )
        depth = np.full((720, 1280), 700.0, dtype=np.float32)
        K = np.eye(3, dtype=np.float32) * 600.0
        K[0, 2], K[1, 2], K[2, 2] = 640.0, 360.0, 1.0
        pose = og.estimate_grasp(result, 0, depth, K, depth_quantile=0.5)
        self.assertIsNotNone(pose.mask)
        self.assertEqual(pose.mask.dtype, np.uint8)


# ---------------------------------------------------------------------------
# T2 — _cached_arm_q: cached-snapshot reads, zero redundant CAN
# ---------------------------------------------------------------------------

class _SnapGroup:
    """JointGroup stand-in: _mm/_jcfgs snapshots + counting fallbacks."""

    def __init__(self, q):
        self.num_joints = len(q)
        self._jcfgs = [SimpleNamespace(name=f"joint{i + 1}", vendor="robstride")
                       for i in range(len(q))]
        self._mm = {}
        for i, jc in enumerate(self._jcfgs):
            st = SimpleNamespace(pos=float(q[i]), vel=0.0, torq=0.0)
            self._mm[jc.name] = SimpleNamespace(get_state=lambda st=st: st)
        self._mit_kp = np.ones(len(q))
        self._mit_kd = np.ones(len(q))
        self._pv_vlim = np.ones(len(q))
        self.get_positions_calls = 0
        self.poll_calls = 0
        self.sent = []

    def get_positions(self, request_feedback=True):
        self.get_positions_calls += 1
        return np.full(self.num_joints, -9.9)   # poison: must never be used

    def _poll_feedback(self):
        self.poll_calls += 1                    # drain only — sends nothing

    def send_mit(self, pos, **kw):
        self.sent.append(("mit", pos, kw))

    def send_pos_vel(self, pos, vlim=None):
        self.sent.append(("pv", pos, vlim))


class TestCachedArmQ(unittest.TestCase):
    def _gd(self, q):
        grp = _SnapGroup(q)
        gd = object.__new__(GraspDriver)
        gd._arm_group = grp
        gd._arm = mock.Mock()
        gd._n = len(q)
        gd._model = object()
        gd._pad_q_for_model = mock.Mock(side_effect=lambda _m, qq, _n: qq)
        gd._compute_fk = mock.Mock(return_value=(np.array([0.4, 0.1, 0.3]),
                                                 np.eye(3), None))
        return gd, grp

    def test_get_tcp_pose_zero_can(self):
        q = np.array([0.10, -0.40, 0.80, -0.50, 0.20, -0.10])
        gd, grp = self._gd(q)
        T = gd.get_tcp_pose()
        self.assertEqual(grp.get_positions_calls, 0)
        self.assertEqual(grp.poll_calls, 0, "main thread must not drain the CAN queue")
        gd._arm.get_state.assert_not_called()
        np.testing.assert_allclose(T[:3, 3], [0.4, 0.1, 0.3])
        np.testing.assert_allclose(gd._compute_fk.call_args[0][1], q,
                                   err_msg="FK must see the cached joints, not a request")

    def test_get_tcp_pose_fallback_when_no_mm(self):
        grp = SimpleNamespace(num_joints=6)      # minimal stub: no _mm/_jcfgs
        gd = object.__new__(GraspDriver)
        gd._arm_group = grp
        gd._arm = mock.Mock()
        gd._arm.get_state.return_value = (np.arange(7.0), np.zeros(7), np.zeros(7))
        gd._n = 6
        gd._model = object()
        gd._pad_q_for_model = mock.Mock(side_effect=lambda _m, qq, _n: qq)
        gd._compute_fk = mock.Mock(return_value=(np.zeros(3), np.eye(3), None))
        gd.get_tcp_pose()
        gd._arm.get_state.assert_called_once_with(request_feedback=False)
        np.testing.assert_allclose(gd._compute_fk.call_args[0][1], np.arange(6.0))

    def test_get_tcp_pose_missing_snapshot_returns_fallback_not_zero(self):
        q = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
        grp = _SnapGroup(q)
        grp._mm["joint3"] = SimpleNamespace(get_state=lambda: None)   # dead feedback
        gd, _ = self._gd(q)
        gd._arm_group = grp
        gd._arm.get_state.return_value = (np.arange(7.0), np.zeros(7), np.zeros(7))
        gd.get_tcp_pose()
        # A None snapshot is 'unknown' -> falls back, never fabricates 0.0.
        gd._arm.get_state.assert_called_once_with(request_feedback=False)
        np.testing.assert_allclose(gd._compute_fk.call_args[0][1], np.arange(6.0))

    def test_send_arm_frame_zero_get_positions(self):
        q = np.linspace(-0.5, 0.5, 6)
        gd, grp = self._gd(q)
        gd._controller = SimpleNamespace(
            _arm_control_mode="mit", _use_gravity_ff=True,
            _model=object(), _data=object(), _n=6, _vlim_override=None)
        with mock.patch(
                "reBotArm_control_py.dynamics.compute_generalized_gravity",
                return_value=np.zeros(7)) as gg:
            gd._send_arm_frame(np.zeros(6), np.zeros(6), None)
        self.assertEqual(grp.get_positions_calls, 0,
                         "500 Hz tick must not send 6 CAN request frames")
        self.assertEqual(grp.poll_calls, 1, "control-thread drain of the RX queue is allowed")
        self.assertEqual(gg.call_count, 1)
        np.testing.assert_allclose(gd._pad_q_for_model.call_args[0][1], q)
        self.assertEqual(len(grp.sent), 1, "the MIT frame itself still goes out")

    def test_monitor_tick_uses_snapshot_not_get_positions(self):
        q = np.array([0.10, -0.40, 0.80, -0.50, 0.20, -0.10])
        gd, grp = self._gd(q)
        gd._estop = SimpleNamespace(latched=False)
        gd._mon_cfg = {"enabled": True, "active_tail_s": 0.5,
                       "limit_overshoot_deg": 5.0, "track_err_deg": 20.0,
                       "track_hold_s": 0.5}
        gd._stream = SimpleNamespace(active=True, gen=1)
        gd._mon_active_until = 0.0
        gd._mon_lo = np.full(6, -3.0)
        gd._mon_hi = np.full(6, 3.0)
        gd._mon_gen = None
        gd._mon_done_gen = None
        gd._mon_fired = False
        gd._mon_bad_since = None
        gd._controller = SimpleNamespace(_q_target=np.zeros(7))
        gd._monitor_tick(time.perf_counter())
        self.assertEqual(grp.get_positions_calls, 0)
        self.assertEqual(grp.poll_calls, 1)


# ---------------------------------------------------------------------------
# T3 — _LiveInferWorker latest-frame semantics / quiesce guard
# ---------------------------------------------------------------------------

class TestLiveInferWorker(unittest.TestCase):
    def test_latest_slot_drops_stale_frames(self):
        started = threading.Event()
        release = threading.Event()
        calls = []

        def runner(c, d):
            calls.append(c)
            started.set()
            release.wait(2.0)
            return ([c], [])

        w = main._LiveInferWorker(runner)
        try:
            f0 = np.zeros((4, 4, 3), np.uint8)
            w.submit(f0, np.zeros((4, 4)))
            self.assertTrue(started.wait(1.0), "worker never picked up frame 0")
            for v in range(1, 6):
                w.submit(np.full((4, 4, 3), v, np.uint8), np.zeros((4, 4)))
            release.set()
            deadline = time.monotonic() + 2.0
            while len(calls) < 2 and time.monotonic() < deadline:
                time.sleep(0.005)
            self.assertEqual(len(calls), 2, "stale queued frames must be dropped")
            self.assertTrue((calls[0] == 0).all())
            self.assertTrue((calls[1] == 5).all(),
                            "the newest submitted frame is the one processed")
        finally:
            w.close()
        self.assertFalse(w._th.is_alive())

    def test_quiesce_resume_close(self):
        calls = []

        def runner(c, d):
            calls.append(c)
            return ([c], [])

        w = main._LiveInferWorker(runner)
        f = np.zeros((4, 4, 3), np.uint8)
        try:
            w.submit(f, np.zeros((4, 4)))
            out = None
            for _ in range(200):
                out = w.poll()
                if out is not None:
                    break
                time.sleep(0.005)
            self.assertIsNotNone(out)
            self.assertIsNone(w.poll(), "poll() consumes the result exactly once")

            w.quiesce()
            n = len(calls)
            w.submit(f, np.zeros((4, 4)))           # paused -> dropped
            time.sleep(0.05)
            self.assertEqual(len(calls), n, "no inference while quiesced")
            self.assertIsNone(w.poll())

            w.resume()
            w.submit(f, np.zeros((4, 4)))
            for _ in range(200):
                if w.poll() is not None:
                    break
                time.sleep(0.005)
            self.assertEqual(len(calls), n + 1, "resume() re-arms inference")
        finally:
            w.close()
        self.assertFalse(w._th.is_alive())

    def test_quiesce_waits_inflight_and_discards_result(self):
        started = threading.Event()
        release = threading.Event()
        calls = []

        def runner(c, d):
            calls.append(c)
            started.set()
            release.wait(2.0)
            return ([c], [])

        w = main._LiveInferWorker(runner)
        f = np.zeros((4, 4, 3), np.uint8)
        try:
            w.submit(f, np.zeros((4, 4)))
            self.assertTrue(started.wait(1.0))
            done = []
            t = threading.Thread(target=lambda: (w.quiesce(), done.append(1)))
            t.start()
            time.sleep(0.05)
            self.assertFalse(done, "quiesce returned while a frame was in flight")
            release.set()
            t.join(2.0)
            self.assertTrue(done, "quiesce never returned after in-flight pass")
            self.assertIsNone(w.poll(), "a result landing mid-motion is dropped")
            self.assertEqual(len(calls), 1)
        finally:
            release.set()
            w.close()


# ---------------------------------------------------------------------------
# T4 — UI keepalive hooks (safe_exit + grasp_flow + _MotionUIKeepalive)
# ---------------------------------------------------------------------------

class TestUIKeepaliveHooks(unittest.TestCase):
    def setUp(self):
        self._p, self._s = se._ui_pump_hook, se._ui_stage_hook
        se._ui_pump_hook = None
        se._ui_stage_hook = None

    def tearDown(self):
        se._ui_pump_hook, se._ui_stage_hook = self._p, self._s

    def test_trace_mark_drives_stage_hook(self):
        rec = []
        se._ui_stage_hook = rec.append
        gd = SimpleNamespace(_trace=None)
        gf._trace_mark(gd, "descend")
        gf._trace_mark(gd, "to_pregrasp_ptp", extra=1)
        self.assertEqual(rec, ["descend", "to_pregrasp_ptp"])

    def test_wait_motion_hooked_pumps_and_noop_sleep(self):
        pumps = []
        se._ui_pump_hook = lambda: pumps.append(1)
        ctrl = SimpleNamespace(_send_thread=None)
        with mock.patch.object(time, "sleep", lambda _s: None):
            se._wait_motion(ctrl, 0.2, extra=0.0)
        self.assertGreaterEqual(len(pumps), 2,
                                "sliced wait must pump the UI each <=80 ms step")

    def test_wait_motion_legacy_no_hook_byte_identical(self):
        self.assertIsNone(se._ui_pump_hook)
        sleeps = []
        ctrl = SimpleNamespace(_send_thread=None)
        with mock.patch.object(time, "sleep", lambda s: sleeps.append(s)):
            se._wait_motion(ctrl, 0.2, extra=0.3)
        self.assertEqual(sleeps, [0.5], "no-hook path must be the single legacy sleep")

        th = SimpleNamespace(is_alive=lambda: True, joins=[])
        th.join = lambda timeout=None: th.joins.append(timeout)
        ctrl2 = SimpleNamespace(_send_thread=th)
        with mock.patch.object(time, "sleep", lambda s: sleeps.append(s)):
            se._wait_motion(ctrl2, 0.2, extra=0.3)
        self.assertEqual(th.joins, [2.5], "legacy thread path joins once with +2.0 headroom")

    def test_watched_wait_motion_pumps(self):
        pumps = []
        se._ui_pump_hook = lambda: pumps.append(1)
        stream = mock.Mock()
        ctrl = SimpleNamespace(_send_thread=None)
        # duration 0.05 -> wait_until = now+0.65; sleep real 20 ms steps
        out = se._watched_wait_motion(ctrl, 0.05, lambda: None, stream, 0.3, "leg")
        self.assertIsNone(out)
        self.assertGreaterEqual(len(pumps), 2)

    def test_stream_path_pumps(self):
        pumps = []
        se._ui_pump_hook = lambda: pumps.append(1)
        stream = SimpleNamespace(gen=0, done_gen=None)
        stream.load = lambda Q, dt, t0, V=None, A=None: setattr(stream, "gen", stream.gen + 1) or stream.gen
        waits = []

        def wait_gen_end(gen, t):
            waits.append(t)
            if len(waits) >= 3:
                stream.done_gen = gen
                return True
            return False

        stream.wait_gen_end = wait_gen_end
        with mock.patch.object(time, "sleep", lambda _s: None):
            out = se._stream_path(stream, np.zeros((5, 6)), lambda: None, 0.3, "leg")
        self.assertIsNone(out)
        self.assertGreaterEqual(len(pumps), 3)

    def test_wait_settle_pumps(self):
        pumps = []
        se._ui_pump_hook = lambda: pumps.append(1)
        gf._wait_settle(0.05)
        self.assertGreaterEqual(len(pumps), 1)

    def test_waitkey_gate(self):
        self.assertTrue(main._waitkey_pumps_real_events(cv2.waitKey))
        self.assertFalse(main._waitkey_pumps_real_events(lambda *_a: -1))
        self.assertFalse(main._waitkey_pumps_real_events(mock.Mock()))
        fake = lambda *_a: -1
        fake._estop_patched = True
        self.assertTrue(main._waitkey_pumps_real_events(fake))

    def test_keepalive_stage_render_and_throttle(self):
        imshows = []
        fake_wk = mock.Mock(return_value=-1)
        fake_wk._estop_patched = True
        img = np.zeros((720, 1280, 3), np.uint8)
        ka = main._MotionUIKeepalive("win", 0.5, display_fn=lambda: img)
        ka.stage_hook("descend")
        with mock.patch.object(cv2, "imshow", lambda *a, **k: imshows.append(a)), \
                mock.patch.object(cv2, "waitKey", fake_wk):
            for _ in range(10):
                ka.pump_hook()
        self.assertEqual(len(imshows), 1, "stage dirty-flag renders exactly once")
        shown = imshows[0][1]
        self.assertEqual(shown.shape[:2], (360, 640), "display_scale must still apply")
        self.assertEqual(fake_wk.call_count, 1, "waitKey(1) is throttled to <=12.5 Hz")

        # After the throttle window the pump fires again.
        ka._last_pump = 0.0
        with mock.patch.object(cv2, "imshow", lambda *a, **k: None), \
                mock.patch.object(cv2, "waitKey", fake_wk):
            ka.pump_hook()
        self.assertEqual(fake_wk.call_count, 2)

    def test_keepalive_never_calls_scripted_waitkey(self):
        # The q_release-style key queue: a plain-function waitKey must NOT be
        # consumed by the motion pump or the scripted keys get eaten.
        eaten = []
        ka = main._MotionUIKeepalive("win", 0.5, display_fn=lambda: None)
        with mock.patch.object(cv2, "waitKey", lambda *_a: eaten.append(1) or -1):
            for _ in range(5):
                ka._last_pump = 0.0
                ka.pump_hook()
        self.assertFalse(eaten)


class SetpointStreamEvalAccTests(unittest.TestCase):
    """2026-11-23 Phase-2 T3: SetpointStream.eval_acc — piecewise-linear
    C0 acceleration stream derived from the sampled-velocity grid. Zero
    at both ends, continuous across every 10 ms node, and propagated into
    last_qdd only while the stream is actually streaming."""

    def _stream(self):
        st = SetpointStream(6)
        dt = 0.01
        t = np.arange(0.0, 1.0 + dt * 0.5, dt)
        Q = np.zeros((len(t), 6))
        s = t
        # min-jerk quintic: v=a=0 at BOTH ends, so the load() boundary
        # zeroing introduces no discretization spike — the sampled A grid
        # is genuinely smooth.
        mj = 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5
        Q[:, 0] = 0.10 * mj
        Q[:, 1] = 0.05 * mj
        st.load(Q, dt, t0=0.0)
        return st, t

    def test_endpoints_and_outside_zero(self):
        st, t = self._stream()
        z = np.zeros(6)
        np.testing.assert_array_equal(st.eval_acc(0.0), z)
        np.testing.assert_array_equal(st.eval_acc(float(t[-1])), z)
        np.testing.assert_array_equal(st.eval_acc(-0.01), z)
        np.testing.assert_array_equal(st.eval_acc(float(t[-1]) + 0.01), z)
        np.testing.assert_array_equal(st.eval_acc(-1e9), z)

    def test_c0_continuity_across_nodes(self):
        st, t = self._stream()
        # Piecewise-linear => continuous by construction; the node values
        # are the sampled-grid second derivative.
        for k in range(1, len(t) - 1):
            lo = st.eval_acc(float(t[k]) - 1e-4)
            hi = st.eval_acc(float(t[k]) + 1e-4)
            np.testing.assert_allclose(lo, hi, atol=2e-3,
                                       err_msg=f"jump at node {k}")
        # Min-jerk analytic acc at s=0.25: (60s - 180s^2 + 120s^3)*dq/T^2
        # = (15 - 11.25 + 1.875) * 0.10 = 0.5625 rad/s^2.
        mid = st.eval_acc(0.25)
        self.assertAlmostEqual(mid[0], 0.5625, delta=0.05)
        self.assertAlmostEqual(mid[1], 0.28125, delta=0.03)

    def test_tick_propagates_last_qdd(self):
        st, t = self._stream()
        ctrl = SimpleNamespace(_q_target=np.zeros(6),
                               _qd_target=np.zeros(6))
        # mid-motion tick -> last_qdd mirrors eval_acc
        self.assertTrue(st.tick(ctrl, 0.5))
        np.testing.assert_allclose(st.last_qdd, st.eval_acc(0.5), atol=1e-12)
        # finished tick -> last_qdd back to zero (no stale accel leakage)
        self.assertTrue(st.tick(ctrl, 5.0))
        np.testing.assert_array_equal(st.last_qdd, np.zeros(6))
        # cleared stream -> zero and tick reports idle
        st.clear()
        self.assertFalse(st.tick(ctrl, 0.3))
        np.testing.assert_array_equal(st.last_qdd, np.zeros(6))

    def test_external_writer_zeroes_last_qdd(self):
        """An outside writer owns the arm: the stream is dropped and the
        acceleration channel zeroed — no stale qdd leaks into the loop."""
        st, t = self._stream()
        ctrl = SimpleNamespace(_q_target=np.zeros(6),
                               _qd_target=np.zeros(6))
        st.tick(ctrl, 0.4)
        self.assertTrue(np.any(st.last_qdd != 0.0))
        ctrl._q_target[:] = 0.123          # someone else wrote the arm
        self.assertFalse(st.tick(ctrl, 0.5))
        np.testing.assert_array_equal(st.last_qdd, np.zeros(6))

    def test_eval_acc_unloaded_zero(self):
        st = SetpointStream(6)
        np.testing.assert_array_equal(st.eval_acc(0.3), np.zeros(6))


class InertiaFeedForwardTests(unittest.TestCase):
    """Phase-2 T3: GraspDriver._compute_inertia_extra — analytic RNEA
    braking feed-forward driven ONLY by the stream's qd_cmd/qdd_cmd.
    Static and constant-velocity segments emit exactly zero; the clip
    bounds hold; a lost-feedback tick never synthesizes a 0.0 pose; null
    config values fail loudly at startup."""

    INER = {"enabled": True, "scale": 0.8,
            "acc_clip_rad_s2": 4.0,
            "tau_clip_nm": [1.5, 2.0, 1.5, 0.5, 0.5, 0.3]}

    def _driver(self, q_target=None):
        from reBotArm_control_py.kinematics import (
            load_robot_model, pad_q_for_model)
        gd = GraspDriver.__new__(GraspDriver)
        gd._n = 6
        gd._model = load_robot_model()
        gd._pad_q_for_model = pad_q_for_model
        gd._arm_group = None          # _cached_arm_q -> None (lost feedback)
        gd._controller = SimpleNamespace(
            _n=6, _model=gd._model,
            _q_target=np.zeros(6) if q_target is None
            else np.asarray(q_target, dtype=np.float64),
            _qd_target=np.zeros(6))
        gd._parse_inertia(dict(self.INER))
        return gd

    def test_decel_emits_braking_torque(self):
        gd = self._driver()
        # J1 moving +0.5 rad/s and decelerating at -1 rad/s^2: the inertia
        # term opposes the motion, i.e. a negative (braking) torque on J1.
        qd = np.zeros(6); qd[0] = 0.5
        qdd = np.zeros(6); qdd[0] = -1.0
        tau = gd._compute_inertia_extra(qd, qdd)
        self.assertEqual(tau.shape, (6,))
        self.assertLess(tau[0], 0.0)
        # Accelerating leg -> positive inertial torque (sign follows qdd).
        qdd[0] = 1.0
        tau = gd._compute_inertia_extra(qd, qdd)
        self.assertGreater(tau[0], 0.0)

    def test_scale_and_clip_honoured(self):
        gd = self._driver()
        qd = np.zeros(6)
        qdd = np.zeros(6); qdd[0] = -1.0
        tau = gd._compute_inertia_extra(qd, qdd)
        self.assertGreater(-tau[0], 0.0)
        # scale: raw RNEA torque is strictly larger than the emitted one
        gd2 = self._driver()
        gd2._iner_scale = 1.0
        tau_raw = gd2._compute_inertia_extra(qd, qdd)
        self.assertAlmostEqual(tau[0], 0.8 * tau_raw[0], places=9)
        # acc clip: a = -50 rad/s^2 must produce the SAME torque as the
        # clipped a = -4.0 — wild accelerations can't blow up the feed.
        qdd[0] = -50.0
        tau_clip = gd._compute_inertia_extra(qd, qdd)
        qdd[0] = -4.0
        tau_a4 = gd._compute_inertia_extra(qd, qdd)
        np.testing.assert_allclose(tau_clip, tau_a4, atol=1e-12)
        np.testing.assert_array_less(
            np.abs(tau_clip),
            np.asarray(self.INER["tau_clip_nm"]) + 1e-12)

    def test_static_and_cruise_zero(self):
        gd = self._driver()
        z = np.zeros(6)
        np.testing.assert_array_equal(gd._compute_inertia_extra(z, z), z)
        np.testing.assert_array_equal(
            gd._compute_inertia_extra(np.full(6, 0.5), z), z)
        np.testing.assert_array_equal(
            gd._compute_inertia_extra(np.full(6, 0.5), None), z)
        np.testing.assert_array_equal(gd._compute_inertia_extra(z, None), z)
        # tiny numeric noise < 1e-6 -> still zero (no spurious torque)
        np.testing.assert_array_equal(
            gd._compute_inertia_extra(z, np.full(6, 5e-7)), z)

    def test_lost_feedback_never_synthesizes_zero_pose(self):
        """_arm_group=None (feedback lost) -> q_ref falls back to the last
        commanded _q_target, NEVER a synthesized 0.0 pose."""
        q_cmd = np.radians([10.0, -5.0, 8.0, 3.0, -2.0, 4.0])
        gd = self._driver(q_target=q_cmd)
        captured = {}

        def fake_rnea(model, q, v, a, fext=None, data=None):
            captured["q"] = np.asarray(q, dtype=np.float64).copy()
            captured["a"] = np.asarray(a, dtype=np.float64).copy()
            return np.zeros(model.nv)

        qd = np.zeros(6); qd[0] = 0.4
        qdd = np.zeros(6); qdd[0] = -0.8
        with mock.patch(
                "reBotArm_control_py.dynamics.compute_inverse_dynamics",
                side_effect=fake_rnea), \
                mock.patch(
                "reBotArm_control_py.dynamics.compute_generalized_gravity",
                side_effect=lambda m, q, data=None: np.zeros(m.nv)):
            gd._compute_inertia_extra(qd, qdd)
        np.testing.assert_allclose(captured["q"][:6], q_cmd, atol=1e-12)
        self.assertFalse(np.allclose(captured["q"][:6], 0.0),
                         "must NOT fall back to a synthesized 0.0 pose")
        # analytic command accel reaches the model clipped, not differenced
        np.testing.assert_allclose(captured["a"][:6], qdd, atol=1e-12)

    def test_broken_target_returns_zero(self):
        """Even the commanded pose is unusable -> zero, never a 0.0 config."""
        gd = self._driver(q_target=np.full(6, np.nan))
        qdd = np.zeros(6); qdd[0] = -1.0
        np.testing.assert_array_equal(
            gd._compute_inertia_extra(np.zeros(6), qdd), np.zeros(6))

    def test_disabled_and_no_data_zero(self):
        gd = self._driver()
        gd._iner_on = False
        qdd = np.ones(6)
        np.testing.assert_array_equal(
            gd._compute_inertia_extra(np.zeros(6), qdd), np.zeros(6))
        gd._iner_on = True
        gd._iner_data = None       # fake model without createData
        np.testing.assert_array_equal(
            gd._compute_inertia_extra(np.zeros(6), qdd), np.zeros(6))

    def test_null_config_raises_at_startup(self):
        from reBotArm_control_py.kinematics import load_robot_model
        gd = GraspDriver.__new__(GraspDriver)
        gd._n = 6
        gd._model = load_robot_model()
        bad = ({"enabled": True, "scale": None,
                "acc_clip_rad_s2": 4.0, "tau_clip_nm": 1.0},
               {"enabled": True, "scale": 0.8,
                "acc_clip_rad_s2": None, "tau_clip_nm": 1.0},
               {"enabled": True, "scale": 0.8,
                "acc_clip_rad_s2": 4.0, "tau_clip_nm": None},
               {"enabled": True, "scale": 0.0,
                "acc_clip_rad_s2": 4.0, "tau_clip_nm": 1.0},
               {"enabled": True, "scale": 1.2,
                "acc_clip_rad_s2": 4.0, "tau_clip_nm": 1.0},
               {"enabled": True, "scale": 0.8,
                "acc_clip_rad_s2": 0.0, "tau_clip_nm": 1.0},
               {"enabled": True, "scale": True,
                "acc_clip_rad_s2": 4.0, "tau_clip_nm": 1.0},
               {"enabled": True, "scale": 0.8,
                "acc_clip_rad_s2": 4.0, "tau_clip_nm": [1.0] * 5},
               {"enabled": True, "scale": 0.8,
                "acc_clip_rad_s2": 4.0, "tau_clip_nm": [1.0, -1.0, 1.0, 1.0, 1.0, 1.0]},
               {"enabled": True, "scale": 0.8,
                "acc_clip_rad_s2": 4.0, "tau_clip_nm": [float("nan")] * 6})
        for cfg in bad:
            with self.assertRaises(ValueError, msg=f"cfg={cfg}"):
                gd._parse_inertia(dict(cfg))

    def test_disabled_parses_anything(self):
        gd = GraspDriver.__new__(GraspDriver)
        gd._n = 6
        gd._model = SimpleNamespace()   # no createData needed when off
        gd._parse_inertia(None)
        self.assertFalse(gd._iner_on)
        gd._parse_inertia({"enabled": False, "scale": None})
        self.assertFalse(gd._iner_on)

    def test_rnea_cost_per_tick(self):
        """500 Hz budget: RNEA+gravity must stay far under the 2 ms loop —
        acceptance target <20 us; guard at 500 us against pathological
        regressions and report the measured value."""
        import time
        gd = self._driver()
        qd = np.zeros(6); qd[0] = 0.5
        qdd = np.zeros(6); qdd[0] = -1.0
        gd._compute_inertia_extra(qd, qdd)          # warm up
        k = 2000
        t0 = time.perf_counter()
        for _ in range(k):
            gd._compute_inertia_extra(qd, qdd)
        us = (time.perf_counter() - t0) / k * 1e6
        print(f"\n[inertia_ff] {us:.2f} us/tick (target <20 us)")
        self.assertLess(us, 500.0)

    def test_vel_clip_follows_vel_ff_max(self):
        gd = self._driver()
        captured = []

        def fake_rnea(model, q, v, a, fext=None, data=None):
            captured.append(np.asarray(v, dtype=np.float64)[:6].copy())
            return np.zeros(model.nv)

        qdd = np.zeros(6)
        qdd[0] = -0.8
        with mock.patch(
                "reBotArm_control_py.dynamics.compute_inverse_dynamics",
                side_effect=fake_rnea), \
                mock.patch(
                "reBotArm_control_py.dynamics.compute_generalized_gravity",
                side_effect=lambda m, q, data=None: np.zeros(m.nv)):
            # Default fallback (no _smooth_cfg): clipped at 1.5 rad/s
            qd_over_legacy = np.array([0.0, 0.0, 0.0, 2.2, 0.0, 0.0])
            gd._compute_inertia_extra(qd_over_legacy, qdd)
            self.assertAlmostEqual(captured[-1][3], 1.5, places=12)

            # With vel_ff_max=2.7: 2.2 passes unclipped, 4.0 clips to 2.7
            gd._smooth_cfg = {"vel_ff_max": 2.7}
            gd._compute_inertia_extra(qd_over_legacy, qdd)
            self.assertAlmostEqual(captured[-1][3], 2.2, places=12)
            gd._compute_inertia_extra(
                np.array([0.0, 0.0, 0.0, 4.0, 0.0, 0.0]), qdd)
            self.assertAlmostEqual(captured[-1][3], 2.7, places=12)


if __name__ == "__main__":
    unittest.main()
