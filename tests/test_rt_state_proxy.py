"""T5 gates — task book 20261124-01.

Single-writer SeqLock shared-vector proxies (utils/rt_state_proxy.py +
cpp_core/seqlock_vec.hpp):

  * E3's five whole-re-assignment sites keep working through the
    descriptors (the proxy commits instead of de-aliasing), and the
    ``__class__`` swap preserves ``isinstance``;
  * 10k concurrent [v]*6 / slice writes vs a reader thread: every
    snapshot is internally consistent — zero torn reads;
  * NaN/inf and wrong-dimension commits are ValueError and never poison
    the last good value;
  * read-your-own-write: a just-committed value is returned before the
    RT thread adopts it; the live state value afterwards;
  * E6: an external ``_q_target`` write makes ``SetpointStream.tick``
    drop the stream and zero ``_qd_target`` — identical to the
    un-proxied behaviour.
"""
from __future__ import annotations

import sys
import threading
import time
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT / "reference" / "reBot-DevArm-Grasp"
for p in (str(DEV), str(DEV / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)


def _have_cpp() -> bool:
    try:
        import cpp_core._rebot_cpp_core  # noqa: F401
        return True
    except Exception:
        return False


class _FakeArmGroup:
    """Minimum surface of upstream JointGroup for the proxies."""

    def __init__(self) -> None:
        self._mit_kp = np.full(6, 120.0)
        self._mit_kd = np.full(6, 2.5)
        self._pv_vlim = np.full(6, 0.9)


class _FakeController:
    """Minimum surface of upstream RebotArmEndPose."""

    def __init__(self) -> None:
        self._n = 6
        self._q_target = np.zeros(6)
        self._qd_target = np.zeros(6)
        self._vlim_override = None


@unittest.skipUnless(_have_cpp(), "cpp_core._rebot_cpp_core not built")
class RtStateProxyTests(unittest.TestCase):

    def _make(self):
        import cpp_core._rebot_cpp_core as M
        from utils.rt_state_proxy import install_rt_state_proxies
        shared = M.RtSharedState()
        group, ctrl = _FakeArmGroup(), _FakeController()
        info = install_rt_state_proxies(None, group, ctrl, shared)
        self.assertIn("RTSynced", info["controller_class"])
        return shared, group, ctrl

    def test_e3_whole_reassignment_sites(self):
        """All five E3 sites: proxy keeps routing, isinstance holds."""
        shared, group, ctrl = self._make()
        self.assertIsInstance(ctrl, _FakeController)
        self.assertIsInstance(group, _FakeArmGroup)

        # rebotarm.py mode_mit: _mit_kp/_mit_kd = np.asarray(k).reshape(-1)
        group._mit_kp = np.asarray(np.arange(6.0)).reshape(-1)
        group._mit_kd = np.asarray(np.full(6, 4.0)).reshape(-1)
        np.testing.assert_array_equal(np.asarray(group._mit_kp), np.arange(6.0))
        np.testing.assert_array_equal(np.asarray(group._mit_kd), np.full(6, 4.0))

        # rebotarm.py mode_pos_vel: _pv_vlim = np.asarray(v).reshape(-1)
        group._pv_vlim = np.asarray(np.full(6, 1.7)).reshape(-1)
        np.testing.assert_array_equal(np.asarray(group._pv_vlim), np.full(6, 1.7))

        # rebotarm_endpose_controller.py safe_home: _vlim_override =
        # np.full(n, v) ... then None
        ctrl._vlim_override = np.full(6, 0.5, dtype=np.float64)
        np.testing.assert_array_equal(np.asarray(ctrl._vlim_override),
                                      np.full(6, 0.5))
        ctrl._vlim_override = None
        self.assertIsNone(ctrl._vlim_override)

        # rebotarm_endpose_controller.py move_to_ik / teach_flow:148:
        # _q_target = q.copy()  (whole re-assignment)
        ctrl._q_target = np.full(6, 0.31)
        np.testing.assert_array_equal(np.asarray(ctrl._q_target),
                                      np.full(6, 0.31))
        # slice write keeps routing too
        ctrl._q_target[:] = np.arange(6) * 0.1
        np.testing.assert_allclose(np.asarray(ctrl._q_target),
                                   np.arange(6) * 0.1, atol=0)
        ctrl._qd_target[2] = 0.7
        self.assertAlmostEqual(ctrl._qd_target[2], 0.7)

        # the shared state really received every commit
        for ch in ("mit_kp", "mit_kd", "pv_vlim", "vlim", "q_target",
                   "qd_target"):
            self.assertGreater(shared.epoch(ch), 1, ch)

    def test_validation_rejects_nan_inf_dim(self):
        shared, _g, ctrl = self._make()
        before = np.asarray(ctrl._q_target).copy()
        for bad in (np.array([1.0, np.nan, 0, 0, 0, 0]),
                    np.full(6, np.inf),
                    np.zeros(5), np.zeros(7), 3.14, "abc"):
            with self.assertRaises(ValueError, msg=f"accepting {bad!r}"):
                ctrl._q_target = bad
        np.testing.assert_array_equal(np.asarray(ctrl._q_target), before)
        # partial write of non-finite values is rejected the same way
        with self.assertRaises((ValueError, FloatingPointError)):
            ctrl._q_target[1] = np.nan
        np.testing.assert_array_equal(np.asarray(ctrl._q_target), before)

    def test_read_own_write_pending_then_adopted(self):
        shared, _g, ctrl = self._make()
        v_new = np.full(6, 7.7)
        ctrl._q_target = v_new                       # pending, unadopted
        np.testing.assert_array_equal(np.asarray(ctrl._q_target), v_new)
        # the RT tick adopts it -> subsequent reads come from state
        changed = shared.consume()
        self.assertTrue(changed.get("q_target"))
        np.testing.assert_array_equal(np.asarray(ctrl._q_target), v_new)
        # RT's own publish (stream output) is what python reads next
        v_live = np.full(6, 3.3)
        shared.publish("q_target", v_live)
        np.testing.assert_array_equal(np.asarray(ctrl._q_target), v_live)

    def test_concurrent_writes_no_torn_reads(self):
        shared, _g, ctrl = self._make()
        # 4 writers x 2500 = the task-book's 10k writes; reader spins on
        # the same seqlock path the RT thread uses.
        N = 2500
        stop = threading.Event()
        tears = []

        def writer(i):
            for k in range(N):
                v = np.full(6, float((i + k) % 97))
                ctrl._q_target = v            # whole commit
                ctrl._qd_target[:] = v        # slice commit

        def reader():
            # stands in for the RT read: every snapshot must be uniform
            while not stop.is_set():
                q = np.asarray(ctrl._q_target)
                if not np.all(q == q[0]):
                    tears.append(q.copy())
                if len(tears) > 3:
                    return

        ths = [threading.Thread(target=writer, args=(i,), daemon=True)
               for i in range(4)]
        rd = threading.Thread(target=reader, daemon=True)
        rd.start()
        for t in ths:
            t.start()
        for t in ths:
            t.join()
        stop.set()
        rd.join(timeout=2.0)
        self.assertFalse(tears, f"torn reads: {tears[:2]}")
        self.assertEqual(shared.epoch("q_target"), 1 + 4 * N)

    def test_e6_external_write_drops_stream(self):
        """Un-proxied vs proxied SetpointStream.tick must agree: an
        external _q_target write drops the stream and zeroes _qd_target."""
        from utils.smooth_motion import SetpointStream

        def run(proxied: bool):
            shared = None
            ctrl = _FakeController()
            group = _FakeArmGroup()
            if proxied:
                import cpp_core._rebot_cpp_core as M
                from utils.rt_state_proxy import install_rt_state_proxies
                shared = M.RtSharedState()
                install_rt_state_proxies(None, group, ctrl, shared)
            st = SetpointStream(6)
            Q = np.stack([np.full(6, 0.05 * i) for i in range(40)])
            st.load(Q, 0.01, t0=time.perf_counter())
            # one internal tick: the stream owns the write
            moved = st.tick(ctrl, time.perf_counter(), 1.0, 1.5)
            self.assertTrue(moved)
            # external write (another writer owns the arm now)
            ctrl._q_target = np.full(6, 9.9)
            dropped = st.tick(ctrl, time.perf_counter(), 1.0, 1.5)
            return st, ctrl, dropped

        st_p, ctrl_p, drop_p = run(True)
        st_r, ctrl_r, drop_r = run(False)
        self.assertEqual(drop_p, drop_r)
        self.assertFalse(drop_p)                    # tick refused the write
        self.assertIsNone(getattr(st_p, "_Q", None))  # stream cleared
        np.testing.assert_array_equal(np.asarray(ctrl_p._qd_target),
                                      np.zeros(6))
        np.testing.assert_array_equal(np.asarray(ctrl_p._q_target),
                                      np.asarray(ctrl_r._q_target))


if __name__ == "__main__":
    unittest.main()
