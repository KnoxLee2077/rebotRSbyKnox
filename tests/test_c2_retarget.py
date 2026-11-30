"""Offline gates for 20261126-01 continuous-observation C2 retargeting."""
import glob
import json
import math
import os
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
_DEVARM = _REPO / "reference" / "reBot-DevArm-Grasp"
sys.path.insert(0, str(_DEVARM))
sys.path.insert(0, str(_REPO / "reference" / "reBotArm_control_py"))

from cpp_core import _rebot_cpp_core as C  # noqa: E402
from reBotArm_control_py.kinematics import robot_model  # noqa: E402
import pinocchio as pin  # noqa: E402

import utils.grasp_flow as gf  # noqa: E402
from utils.continuous_obs import (  # noqa: E402
    ContinuousObsRecorder,
    OnlineTargetFuser,
)
from utils.grasp_flow import (  # noqa: E402
    _controller_cpp_planner_bundle,
    _execute_grasp,
    compute_retarget_grasp_pose,
    parse_side_reobserve_cfg,
)
from utils.rt_backend import RtStreamFacade  # noqa: E402
from utils.safe_exit import _stream_path  # noqa: E402
from utils.transforms import mat4_to_pose6d, pose6d_to_mat4  # noqa: E402

_URDF, _ = robot_model._resolve_urdf(None)
_MODEL = robot_model.load_robot_model()
_Q0 = np.array([0.0, 0.5, 1.0, 0.0, 0.5, 0.0], dtype=np.float64)


def _rt_cfg():
    return dict(
        dt=0.002,
        mode="mit",
        use_gravity_ff=True,
        lo=np.asarray(_MODEL.lowerPositionLimit[:6], dtype=np.float64),
        hi=np.asarray(_MODEL.upperPositionLimit[:6], dtype=np.float64),
        monitor=dict(
            enabled=True,
            track_err_rad=math.radians(12.0),
            track_hold_s=0.25,
            limit_overshoot_rad=math.radians(4.0),
            active_tail_s=0.6,
        ),
    )


def _make_rt():
    rt = C.RtLoopCore(str(_URDF), "gripper_end", 6, _rt_cfg())
    mock = C.MockMotorAbi(6)
    rt.set_sink(mock.make_sink())
    for i in range(6):
        mock.set_state(i, float(_Q0[i]), 0.0, 0.0, True)
    sh = rt.shared
    for name, vals in [
        ("q_target", _Q0),
        ("qd_target", np.zeros(6)),
        ("mit_kp", np.full(6, 20.0)),
        ("mit_kd", np.full(6, 1.5)),
        ("pv_vlim", np.full(6, 1.0)),
    ]:
        sh.commit(name, np.asarray(vals, dtype=np.float64))
    sh.sync_baseline()
    return rt, mock


def _fk_pose(q):
    data = _MODEL.createData()
    fid = _MODEL.getFrameId("gripper_end")
    qf = np.zeros(_MODEL.nq, dtype=np.float64)
    qf[:6] = np.asarray(q, dtype=np.float64)[:6]
    pin.framesForwardKinematics(_MODEL, data, qf)
    return data.oMf[fid].homogeneous.copy()


class QMeasRingTests(unittest.TestCase):
    def test_lookup_never_fabricates_zero_and_interpolates_valid_window(self):
        rt, mock = _make_rt()
        # Keep mock torque u=0 so the 2nd-order dummy plant remains stationary at _Q0
        sh = rt.shared
        sh.commit("mit_kp", np.zeros(6, dtype=np.float64))
        sh.commit("mit_kd", np.zeros(6, dtype=np.float64))
        sh.commit("qd_target", np.zeros(6, dtype=np.float64))
        sh.sync_baseline()
        # Or verify exact linear midpoint using trace timestamps: test static + moving!
        rt.trace_enable(1024)
        th = threading.Thread(target=rt.run_loop, daemon=True)
        th.start()
        try:
            time.sleep(0.05)
            now = time.perf_counter()
            q = rt.lookup_q_meas(now - 0.010)
            self.assertIsNotNone(q)
            self.assertEqual(np.asarray(q).shape, (6,))
            self.assertTrue(np.all(np.isfinite(q)))
            # Query the exact midpoint of two adjacent recorded trace samples
            dumped = rt.trace_dump()
            self.assertIsNotNone(dumped)
            t_arr = np.asarray(dumped[0], dtype=np.float64)
            data_arr = np.asarray(dumped[1], dtype=np.float64)
            # q_meas cols are 2+12 .. 2+18 -> 14:20 in RtMotionTrace
            q_col0 = 2 + 2 * 6
            idx = max(2, len(t_arr) - 6)
            t_a, t_b = float(t_arr[idx]), float(t_arr[idx + 1])
            q_a = data_arr[idx, q_col0:q_col0 + 6]
            q_b = data_arr[idx + 1, q_col0:q_col0 + 6]
            q_mid = rt.lookup_q_meas(0.5 * (t_a + t_b))
            self.assertIsNotNone(q_mid)
            self.assertLess(float(np.max(np.abs(np.asarray(q_mid) - 0.5 * (q_a + q_b)))), 1e-5)
            # Out-of-window & NaN return None (never extrapolated)
            self.assertIsNone(rt.lookup_q_meas(now + 10.0))
            self.assertIsNone(rt.lookup_q_meas(now - 5.0))
            self.assertIsNone(rt.lookup_q_meas(float("nan")))
            # Missing feedback (has_value=False) -> invalid slot -> None (never 0.0)
            t_miss_start = time.perf_counter()
            mock.set_state(2, 0.0, 0.0, 0.0, False)
            time.sleep(0.03)
            t_miss_mid = time.perf_counter() - 0.010
            if t_miss_mid > t_miss_start + 0.005:
                self.assertIsNone(rt.lookup_q_meas(t_miss_mid))
        finally:
            rt.request_stop()
            rt.stop_and_join()
            th.join(timeout=1.0)


class RtStreamSwapTests(unittest.TestCase):
    def test_timed_swap_applies_and_generation_mismatch_rejects(self):
        rt, mock = _make_rt()
        th = threading.Thread(target=rt.run_loop, daemon=True)
        th.start()
        try:
            t0 = time.perf_counter() + 0.01
            n = 60
            k = np.arange(n)[:, None]
            Q = np.tile(_Q0, (n, 1)) + 0.004 * np.sin(k / n * math.pi) * np.linspace(1.0, 0.4, 6)
            V = np.gradient(Q, 0.01, axis=0)
            A = np.gradient(V, 0.01, axis=0)
            gen1 = rt.stream_load(Q, V, A, 0.01, t0)
            time.sleep(0.025)
            ts = time.perf_counter() + 0.030
            st = rt.stream_eval_state_at(ts)
            self.assertIsNotNone(st)
            q0, v0, a0, g0 = st
            self.assertEqual(int(g0), gen1)
            pl = C.IkPlannerCore(str(_URDF), "gripper_end", 6, {}, 0.0)
            T0 = _fk_pose(q0)
            Tg = T0.copy()
            Tg[:3, 3] += T0[:3, 0] * 0.025
            pcfg = dict(
                dt=0.01,
                max_vel=[0.9] * 6,
                max_acc=3.8,
                hard_max_acc=4.0,
                max_step_rad=0.02,
                has_jerk_cap=False,
                jerk_cap=[0.0] * 6,
                beta_pass=0.75,
                t1_min_s=0.25,
                t2_min_s=0.55,
                max_line_dev_m=0.004,
                stretch_iters=12,
                stretch_factor=1.15,
                check_clearance=False,
            )
            plan = pl.plan_c2_retarget(T0, Tg, q0, v0, a0, pcfg)
            self.assertTrue(plan["ok"], plan.get("reason"))
            Q2, V2, A2 = np.asarray(plan["Q"]), np.asarray(plan["V"]), np.asarray(plan["A"])
            self.assertEqual(rt.stream_schedule_swap(Q2, V2, A2, 0.01, ts, gen1 + 1), -1)
            gen2 = rt.stream_schedule_swap(Q2, V2, A2, 0.01, ts, gen1)
            self.assertGreater(gen2, gen1)
            deadline = time.time() + 1.5
            while time.time() < deadline and rt.stream_done_gen() != gen2:
                time.sleep(0.01)
            self.assertEqual(rt.stream_swap_stats(), (1, 0))
            self.assertEqual(rt.stream_done_gen(), gen2)
            # Check sent MIT frame continuity around t_swap (no position or velocity jump)
            n_sent = mock.sent_count(0)
            self.assertGreater(n_sent, 50)
            times0 = [mock.sent_frame(0, k)["t"] for k in range(n_sent)]
            sw_k = int(np.searchsorted(times0, ts))
            self.assertGreater(sw_k, 2)
            self.assertLess(sw_k, n_sent - 2)
            for j in range(6):
                f_prev = mock.sent_frame(j, sw_k - 1)
                f_swap = mock.sent_frame(j, sw_k)
                dt_f = max(1e-4, f_swap["t"] - f_prev["t"])
                dq_res = abs((f_swap["pos"] - f_prev["pos"]) - f_prev["vel"] * dt_f)
                dv_res = abs(f_swap["vel"] - f_prev["vel"])
                self.assertLess(dq_res, 1e-4, f"J{j+1} pos jump at swap: {dq_res}")
                self.assertLess(dv_res, 2e-2, f"J{j+1} vel jump at swap: {dv_res}")
        finally:
            rt.request_stop()
            rt.stop_and_join()
            th.join(timeout=1.0)

    def test_late_swap_missed_and_gen1_finishes(self):
        rt, _mock = _make_rt()
        th = threading.Thread(target=rt.run_loop, daemon=True)
        th.start()
        try:
            Q = np.tile(_Q0, (25, 1))
            V = np.zeros_like(Q)
            A = np.zeros_like(Q)
            gen1 = rt.stream_load(Q, V, A, 0.01, time.perf_counter() + 0.005)
            late_ts = time.perf_counter() - 0.050
            gen2 = rt.stream_schedule_swap(Q, V, A, 0.01, late_ts, gen1, 0.015)
            self.assertGreater(gen2, gen1)
            deadline = time.time() + 0.6
            while time.time() < deadline and rt.stream_done_gen() != gen1:
                time.sleep(0.01)
            self.assertEqual(rt.stream_done_gen(), gen1)
            applied, missed = rt.stream_swap_stats()
            self.assertEqual(applied, 0)
            self.assertGreaterEqual(missed, 1)
        finally:
            rt.request_stop()
            rt.stop_and_join()
            th.join(timeout=1.0)

    def test_cancel_pending_clear_and_cut_disarm(self):
        rt, _mock = _make_rt()
        th = threading.Thread(target=rt.run_loop, daemon=True)
        th.start()
        try:
            Q = np.tile(_Q0, (40, 1))
            V = np.zeros_like(Q)
            A = np.zeros_like(Q)
            gen1 = rt.stream_load(Q, V, A, 0.01, time.perf_counter() + 0.005)
            gen2 = rt.stream_schedule_swap(Q, V, A, 0.01, time.perf_counter() + 0.06, gen1)
            self.assertGreater(gen2, gen1)
            rt.stream_cancel_pending()
            time.sleep(0.08)
            self.assertEqual(rt.stream_swap_stats()[0], 0)
            # Arm again then cut() before t_swap
            gen1b = rt.stream_gen()
            if rt.stream_active():
                gen3 = rt.stream_schedule_swap(Q, V, A, 0.01, time.perf_counter() + 0.05, gen1b)
                self.assertGreater(gen3, gen1b)
                rt.stream_cut(time.perf_counter(), 0.03)
                time.sleep(0.08)
                self.assertEqual(rt.stream_swap_stats()[0], 0)
        finally:
            rt.request_stop()
            rt.stop_and_join()
            th.join(timeout=1.0)


class PlannerC2Tests(unittest.TestCase):
    def _poses(self):
        T0 = _fk_pose(_Q0)
        Tg = T0.copy()
        Tg[:3, 3] += T0[:3, 0] * 0.03
        return T0, Tg

    def test_exact_boundaries_grid_and_c2_handoff(self):
        T0, Tg = self._poses()
        pl = C.IkPlannerCore(str(_URDF), "gripper_end", 6, {}, 0.0)
        cfg = dict(
            dt=0.01,
            max_vel=[0.9] * 6,
            max_acc=3.8,
            hard_max_acc=4.0,
            max_step_rad=0.02,
            has_jerk_cap=False,
            jerk_cap=[0.0] * 6,
            beta_pass=0.75,
            t1_min_s=0.25,
            t2_min_s=0.55,
            max_line_dev_m=0.004,
            stretch_iters=12,
            stretch_factor=1.15,
            check_clearance=False,
        )
        r = pl.plan_c2_retarget(T0, Tg, _Q0, np.zeros(6), np.zeros(6), cfg)
        self.assertTrue(r["ok"], r.get("reason"))
        Q = np.asarray(r["Q"])
        V = np.asarray(r["V"])
        A = np.asarray(r["A"])
        self.assertLess(np.max(np.abs(Q[0] - _Q0)), 1e-12)
        self.assertLess(np.max(np.abs(V[0])), 1e-12)
        self.assertLess(np.max(np.abs(A[0])), 1e-12)
        self.assertLess(np.max(np.abs(V[-1])), 1e-12)
        self.assertLess(np.max(np.abs(A[-1])), 1e-12)
        idx = int(r["idx_pre"])
        self.assertEqual(len(Q), idx + int(round(float(r["t2_s"]) / 0.01)) + 1)
        self.assertLess(np.max(np.abs(Q[idx - 1] + Q[idx + 1] - 2 * Q[idx])), 2e-3)

    def test_gates_reject_and_bundle_cache_respects_live_table_z(self):
        T0, Tg = self._poses()
        pl = C.IkPlannerCore(str(_URDF), "gripper_end", 6, {}, 0.0)
        base_cfg = dict(
            dt=0.01,
            max_vel=[0.9] * 6,
            max_acc=3.8,
            hard_max_acc=4.0,
            max_step_rad=0.02,
            has_jerk_cap=False,
            jerk_cap=[0.0] * 6,
            beta_pass=0.75,
            t1_min_s=0.25,
            t2_min_s=0.55,
            max_line_dev_m=0.004,
            stretch_iters=12,
            stretch_factor=1.15,
            check_clearance=True,
            tz=(0.0, 0.0, 0.8),
            finger_pts=np.zeros((1, 3)),
            housing_pts=np.zeros((1, 3)),
            body_frames=["link6"],
            finger_clearance_m=0.005,
            body_clearance_m=0.020,
        )
        # Elevated table rejects on clearance
        r_clr = pl.plan_c2_retarget(T0, Tg, _Q0, np.zeros(6), np.zeros(6), base_cfg)
        self.assertFalse(r_clr["ok"])
        # Line deviation threshold triggers cleanly on non-zero chord deviation
        tight_cfg = {**base_cfg, "check_clearance": False, "max_line_dev_m": 1e-8}
        r_ld = pl.plan_c2_retarget(T0, Tg, _Q0, np.zeros(6), np.zeros(6), tight_cfg)
        self.assertFalse(r_ld["ok"])
        # _controller_cpp_planner_bundle cache override check
        cached = {"core": pl, "tz": (0.0, 0.0, 0.0)}
        ctrl = SimpleNamespace(_cpp_traj_bundle=cached)
        out = _controller_cpp_planner_bundle(ctrl, {}, table_z_m=0.015)
        self.assertEqual(out["tz"], (0.0, 0.0, 0.015))
        self.assertEqual(cached["tz"], (0.0, 0.0, 0.0))


class OnlineTargetFuserReplayTests(unittest.TestCase):
    def test_missing_q_meas_never_uses_stale_pose(self):
        fuser = OnlineTargetFuser(
            lookup_q_fn=lambda _t: None,
            fk_cam2base_fn=lambda _q: np.eye(4),
            seed_base_xyz=[0.0, 0.0, 0.2],
        )
        res = fuser.add_frame(
            p_cam=[0.0, 0.0, 0.19],
            z_cam_m=0.19,
            bbox_xyxy=[200, 100, 320, 220],
            image_shape=(480, 848),
            n_pts=400,
            conf=0.9,
            t_mono_arrival=100.02,
            t_wall_arrival=1000.02,
            color_global_ts_us=1000_000_000,
            now_mono=100.02,
        )
        self.assertFalse(res["accepted"])
        self.assertEqual(res["reject_reason"], "no_q_meas")
        self.assertIsNone(fuser.snapshot(now_mono=100.02))

    def test_real_logs_or_synthetic_convergence_and_accuracy(self):
        obs_files = sorted(glob.glob(str(_DEVARM / "Log" / "obs" / "20261126-17*.json")))
        stop_dirs = sorted(glob.glob(str(_DEVARM / "Log" / "stop" / "20261126-17*")))
        if len(obs_files) == 10 and len(stop_dirs) == 10:
            import scripts.analysis.continuous_obs_report as cor

            lats_848, zs_848 = [], []
            conv_normal = 0
            for obs_path, stop_dir in zip(obs_files, stop_dirs):
                stamp = os.path.basename(obs_path).split("_")[0]
                trace_path = _DEVARM / "Log" / "trace" / f"{stamp}_normal.npz"
                with open(obs_path, encoding="utf-8") as f:
                    obs = json.load(f)
                with open(os.path.join(stop_dir, "info.json"), encoding="utf-8") as f:
                    inf = json.load(f)
                tr = cor.load_trace(trace_path)
                t_tr = np.asarray(tr["t"], dtype=float)
                q_tr = np.asarray(tr["q_meas"], dtype=float)
                qd_cmd = np.asarray(tr["qd_cmd"], dtype=float)
                frames = obs["frames"]
                min_t = float(frames[0]["t_mono_arrival"])
                cutoff_t, _ = cor.find_pre_close_cutoff_t(tr, min_t_mono=min_t)
                t_close = float(cutoff_t) if cutoff_t is not None else float(t_tr[-1])
                marks = {}
                for item in tr.get("marks", []):
                    mt = float(item.get("t_mono", item.get("t", 0.0)))
                    ml = str(item.get("label", item.get("seg", "")))
                    if mt >= min_t - 1.0:
                        marks.setdefault(ml, []).append(mt)
                t_to_pre = marks.get("to_pregrasp_ptp", marks.get("to_pregrasp", [min_t]))[0]
                qd_max = np.max(np.abs(qd_cmd), axis=1)
                idx0 = int(np.searchsorted(t_tr, t_to_pre))
                moving = False
                t_stop_pre = t_close
                for k in range(idx0, len(t_tr)):
                    if t_tr[k] > t_close:
                        break
                    if not moving and qd_max[k] > 0.05:
                        moving = True
                    elif moving and qd_max[k] < 1e-4:
                        t_stop_pre = float(t_tr[k])
                        break

                T_he = np.asarray(obs["T_hand_eye"], dtype=float)
                fk_cb = cor.make_pinocchio_cam2base_fn(T_he, obs.get("hand_eye_comp_m") or {})
                K = np.asarray(obs["K"], dtype=float)
                H, W = (480, 848) if K[0, 2] < 500 else (720, 1280)

                def _lq(t, _t=t_tr, _q=q_tr):
                    qa, ok = cor.interpolate_q_at_times(_t, _q, np.array([t]))
                    return qa[0] if ok[0] else None

                fuser = OnlineTargetFuser(
                    lookup_q_fn=_lq,
                    fk_cam2base_fn=fk_cb,
                    seed_base_xyz=obs.get("seed_base_xyz"),
                )
                s6_xyz = np.asarray(inf["visual_servo"]["iterations"][0]["xyz_base_m"], dtype=float)
                Rg = pose6d_to_mat4(*inf["final_grasp6d"])[:3, :3]
                tx = Rg[:3, 0]
                ulat = np.array([-tx[1], tx[0], 0.0])
                ulat /= np.linalg.norm(ulat)
                first_conv = None
                for fr in frames:
                    tm = float(fr["t_mono_arrival"])
                    if tm >= t_stop_pre - 0.08:
                        break
                    fuser.note_frame_timing(tm, fr["t_wall_arrival"])
                    if tm < t_to_pre or not fr.get("detected") or fr.get("p_top_cam") is None:
                        continue
                    fuser.add_frame(
                        p_cam=fr["p_top_cam"],
                        z_cam_m=fr["z_cam_m"],
                        bbox_xyxy=fr["bbox_xyxy"],
                        image_shape=(H, W),
                        n_pts=fr["n_pts"],
                        conf=fr["conf"],
                        t_mono_arrival=tm,
                        t_wall_arrival=fr["t_wall_arrival"],
                        color_global_ts_us=fr.get("color_global_ts_us"),
                        color_sys_ts_us=fr.get("color_sys_ts_us"),
                        now_mono=tm,
                    )
                    sn = fuser.snapshot(now_mono=tm)
                    if sn is not None and sn.converged and first_conv is None:
                        first_conv = sn
                if stamp == "20261126-170801":
                    self.assertIsNone(first_conv, "170801 sparse far-only run must be rejected")
                else:
                    self.assertIsNotNone(first_conv, f"{stamp} should converge before S6")
                    conv_normal += 1
                    d = (first_conv.xyz_base - s6_xyz) * 1000.0
                    if (W, H) == (848, 480):
                        lats_848.append(abs(float(np.dot(d, ulat))))
                        zs_848.append(abs(float(d[2])))
            self.assertEqual(conv_normal, 9)
            self.assertEqual(len(lats_848), 6)
            self.assertLessEqual(float(np.median(lats_848)), 1.0)
            self.assertLessEqual(float(np.max(lats_848)), 4.0)
            self.assertLessEqual(float(np.max(zs_848)), 2.0)
        else:
            # Synthetic fallback when hardware Log/obs is absent
            fuser = OnlineTargetFuser(
                lookup_q_fn=lambda _t: _Q0.copy(),
                fk_cam2base_fn=lambda _q: np.eye(4),
                seed_base_xyz=[0.01, -0.01, 0.20],
            )
            for k in range(8):
                z = 0.218 - 0.005 * k
                fuser.add_frame(
                    p_cam=[0.012, -0.008, z],
                    z_cam_m=z,
                    bbox_xyxy=[200, 120, 300, 220],
                    image_shape=(480, 848),
                    n_pts=400,
                    conf=0.9,
                    t_mono_arrival=10.0 + 0.02 * k,
                    t_wall_arrival=100.0 + 0.02 * k,
                    color_global_ts_us=int((100.0 + 0.02 * k - 0.005) * 1e6),
                    now_mono=10.0 + 0.02 * k,
                )
            sn = fuser.snapshot(now_mono=10.145)
            self.assertIsNotNone(sn)
            self.assertTrue(sn.converged, sn.reject_reason)


class ContinuousRetargetEndToEndTests(unittest.TestCase):
    def test_stream_path_follows_timed_swap_to_gen2_completion(self):
        rt, _mock = _make_rt()
        th = threading.Thread(target=rt.run_loop, daemon=True)
        th.start()
        try:
            facade = RtStreamFacade(rt, 6)
            Q1 = np.tile(_Q0, (50, 1))
            V1 = np.zeros_like(Q1)
            A1 = np.zeros_like(Q1)
            armed = {"gen2": None}

            def hook(stream, active_gen):
                if armed["gen2"] is not None:
                    return armed["gen2"]
                if float(stream.end_time()) - time.perf_counter() > 0.35:
                    return None
                ts = time.perf_counter() + 0.030
                st = stream.eval_state_at(ts)
                if st is None:
                    return None
                q0, _v0, _a0, g1 = st
                Q2 = np.tile(np.asarray(q0), (20, 1))
                V2 = np.zeros_like(Q2)
                A2 = np.zeros_like(Q2)
                g2 = stream.schedule_swap(Q2, V2, A2, 0.01, ts, int(g1), 0.015)
                armed["gen2"] = int(g2)
                return int(g2)

            reason = _stream_path(
                facade, Q1, lambda: None, 0.1, "[TestRetarget]", V=V1, A=A1, gen_update_hook=hook
            )
            self.assertIsNone(reason)
            self.assertIsNotNone(armed["gen2"])
            self.assertGreater(armed["gen2"], 0)
            self.assertEqual(facade.done_gen, armed["gen2"])
            self.assertEqual(facade.swap_stats()[0], 1)
        finally:
            rt.request_stop()
            rt.stop_and_join()
            th.join(timeout=1.0)

    def _run_mock_execute_grasp(self, *, applied_case: bool):
        q_start = np.array([0.25, 1.85, 1.15, 0.0, -0.60, 0.0], dtype=np.float64)
        q_pre_goal = np.array([0.0, 2.20, 1.40, 0.0, -0.85, 0.0], dtype=np.float64)
        rt = C.RtLoopCore(str(_URDF), "gripper_end", 6, _rt_cfg())
        mock = C.MockMotorAbi(6)
        rt.set_sink(mock.make_sink())
        for i in range(6):
            mock.set_state(i, float(q_start[i]), 0.0, 0.0, True)
        sh = rt.shared
        for name, vals in [
            ("q_target", q_start),
            ("qd_target", np.zeros(6)),
            ("mit_kp", np.full(6, 20.0)),
            ("mit_kd", np.full(6, 1.5)),
            ("pv_vlim", np.full(6, 1.0)),
        ]:
            sh.commit(name, np.asarray(vals, dtype=np.float64))
        sh.sync_baseline()
        th = threading.Thread(target=rt.run_loop, daemon=True)
        th.start()
        facade = RtStreamFacade(rt, 6)
        q_target_ref = q_start.copy()

        from reBotArm_control_py.kinematics.inverse_kinematics import IKParams

        class FakeCtrl:
            def __init__(self):
                self._model = _MODEL
                self._data = _MODEL.createData()
                self._n = 6
                self._running = True
                self._end_frame_id = _MODEL.getFrameId("gripper_end")
                self._ik_solver_params = IKParams(max_iter=200, tolerance=1e-4, step_size=0.5, damping=1e-6)
                self._q_target = q_target_ref
                self._smooth_stream = facade
                self._rt_core = rt
                self.cartesian_calls = []

            def get_joint_positions(self):
                return self._q_target.copy()

            def move_to_traj(self, *args, **kwargs):
                self.cartesian_calls.append(args)
                return True

        class FakeDriver:
            def __init__(self):
                self._model = _MODEL
                self._n = 6
                self._trace = None
                self.closed = 0

            def open_gripper(self, *a, **kw):
                return True

            def grasp(self):
                self.closed += 1
                return True

            def rest_gripper(self):
                return True

            def get_tcp_pose(self):
                return _fk_pose(q_target_ref)

        ctrl = FakeCtrl()
        drv = FakeDriver()
        s6_calls = []

        def s6_hook(*a, **kw):
            s6_calls.append(1)
            return None

        T_pre_goal = _fk_pose(q_pre_goal)
        pre6d = tuple(float(v) for v in mat4_to_pose6d(T_pre_goal))
        seed_top = T_pre_goal[:3, 3] + T_pre_goal[:3, 0] * 0.062
        grasp6d = (*seed_top.tolist(), pre6d[3], pre6d[4], pre6d[5])
        Rg = pose6d_to_mat4(*grasp6d)[:3, :3]
        u_lat = np.array([-Rg[1, 0], Rg[0, 0], 0.0])
        u_lat /= np.linalg.norm(u_lat)
        fused_pos = seed_top + u_lat * (0.008 if applied_case else 0.060)
        snap = SimpleNamespace(
            xyz_base=fused_pos,
            std_xyz_m=np.full(3, 0.001),
            live_table_z_m=-0.08,
            n_used=8,
            n_raw=8,
            z_cam_min_m=0.19,
            z_cam_last_m=0.19,
            t_last_exp_mono=time.perf_counter(),
            converged=True,
            reject_reason=None,
        )
        # Keep controller._q_target synchronized with RtLoopCore stream ticks
        sync_stop = threading.Event()

        def _sync():
            while not sync_stop.is_set():
                lq = facade.last_q
                if lq is not None:
                    ctrl._q_target[:] = lq
                time.sleep(0.002)

        sth = threading.Thread(target=_sync, daemon=True)
        sth.start()
        rep = {}
        try:
            orig_make_wd = gf._make_watchdog
            orig_move_ready = gf._move_ready_g
            gf._make_watchdog = lambda *a, **kw: (lambda: None)
            gf._move_ready_g = lambda *a, **kw: None
            try:
                ok = _execute_grasp(
                    ctrl,
                    drv,
                    grasp6d,
                    pre6d,
                    {"x": 0.25, "y": 0.0, "z": 0.35, "roll": 0.0, "pitch": 0.7, "yaw": 0.0},
                    dry_run=False,
                    table_z_m=0.0,
                    pregrasp_offset_m=0.062,
                    pregrasp_adjust_hook=s6_hook,
                    pregrasp_joint_ptp=True,
                    descend_joint_ptp=True,
                    post_grasp_lift=False,
                    direct_return_blended_arc=False,
                    to_pregrasp_lin_vel_m_s=0.12,
                    descend_lin_vel_m_s=0.11,
                    side_descend_settle_s=0.0,
                    descend_settle_s=0.0,
                    exec_report=rep,
                    retarget_ctx={
                        "config": parse_side_reobserve_cfg({
                            "side_mode": "continuous_retarget",
                            "retarget_max_rem_s": 0.90,
                            "retarget_min_rem_s": 0.02,
                        }),
                        "seed_top_xyz": seed_top,
                        "snapshot_fn": lambda: snap,
                        "oneshot_side_insertion_m": 0.0,
                        "oneshot_z_down_limit_m": 0.02,
                        "oneshot_z_up_limit_m": 0.02,
                        "oneshot_live_table_clear_m": 0.005,
                        "palm_drop_m": 0.0,
                        "tip_drop_m": 0.0,
                        "fingertip_clearance_m": 0.005,
                    },
                )
            finally:
                gf._make_watchdog = orig_make_wd
                gf._move_ready_g = orig_move_ready
        finally:
            sync_stop.set()
            sth.join(timeout=1.0)
            rt.request_stop()
            rt.stop_and_join()
            th.join(timeout=1.0)
        return ok, rep, s6_calls, drv.closed

    def test_execute_grasp_skips_s6_when_applied_and_falls_back_on_reject(self):
        # Simulate non-zero travel to a slightly displaced pregrasp pose so
        # outbound PTP takes >0.25s and triggers the retarget window.
        ok, rep, s6_calls, closed = self._run_mock_execute_grasp(applied_case=True)
        self.assertTrue(ok)
        self.assertEqual(closed, 1)
        self.assertTrue(rep["c2_retarget"]["applied"], rep["c2_retarget"])
        self.assertEqual(s6_calls, [])
        # Over-limit lateral jump (60 mm > 30 mm) rejects retarget and falls back to S6
        ok2, rep2, s6_calls2, closed2 = self._run_mock_execute_grasp(applied_case=False)
        self.assertTrue(ok2)
        self.assertEqual(closed2, 1)
        self.assertFalse(rep2["c2_retarget"]["applied"])
        self.assertEqual(rep2["c2_retarget"]["reason"], "corr_over_limit")
        self.assertEqual(len(s6_calls2), 1)

    def test_main_continuous_retarget_fail_closed_requires_cpp(self):
        proc = subprocess.run(
            [
                sys.executable,
                str(_DEVARM / "scripts" / "main.py"),
                "--side",
                "--side-mode",
                "continuous_retarget",
                "--rt-backend",
                "python",
                "--dry-run",
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 2)
        self.assertIn("continuous_retarget", proc.stdout + proc.stderr)


class RetargetFixesRegressionTests(unittest.TestCase):
    def test_real_pregrasp_offset_48mm_and_p0_clamp(self):
        # 1. compute_retarget_grasp_pose uses real ||grasp - raw_pre|| = 48 mm
        #    even when top default pregrasp_offset_m=0.080 is passed.
        Tg = _fk_pose(_Q0)
        tx = Tg[:3, 0]
        raw_pre = Tg[:3, 3] - 0.048 * tx
        g6d = tuple(float(v) for v in mat4_to_pose6d(Tg))
        geom = compute_retarget_grasp_pose(
            fused_xyz_base=Tg[:3, 3],
            seed_top_xyz=Tg[:3, 3],
            grasp6d=g6d,
            pregrasp_offset_m=0.080,
            oneshot_side_insertion_m=0.0,
            oneshot_z_down_limit_m=0.02,
            oneshot_z_up_limit_m=0.02,
            live_table_z_m=float(Tg[2, 3]) - 0.10,
            palm_drop_m=0.0,
            tip_drop_m=0.0,
            fingertip_clearance_m=0.005,
            oneshot_live_table_clear_m=0.005,
            raw_pregrasp_xyz=raw_pre,
        )
        self.assertTrue(geom["ok"], geom.get("reason"))
        dist = float(np.linalg.norm(
            np.asarray(geom["grasp6d_new"][:3]) - np.asarray(geom["pre6d_new"][:3])
        ))
        self.assertAlmostEqual(dist, 0.048, places=6)
        self.assertEqual(parse_side_reobserve_cfg({})["retarget_max_rem_s"], 0.350)

        # 2. _make_c2_retarget_hook clamps pre6d_new ahead of p0 (>= 12 mm)
        #    when p0 has passed pre6d_new, and rejects if < 25 mm push remains.
        pl = C.IkPlannerCore(str(_URDF), "gripper_end", 6, {}, 0.0)
        p0 = _fk_pose(_Q0)[:3, 3]

        class _DummyStream:
            def __init__(self, t_end):
                self._t_end = t_end
                self.scheduled = None

            def end_time(self):
                return self._t_end

            def eval_state_at(self, _t):
                return (_Q0.copy(), np.zeros(6), np.zeros(6), 1)

            def schedule_swap(self, Q, V, A, dt, t_swap, gen1, max_late_s):
                self.scheduled = (Q, V, A)
                return 2

        ctrl = SimpleNamespace(
            _cpp_traj_bundle={
                "core": pl, "tz": (0.0, 0.0, 0.0),
                "finger_pts": np.zeros((1, 3)), "housing_pts": np.zeros((1, 3)),
                "body_frames": ["link6"], "T_he": None,
                "finger_clearance_m": 0.005, "body_clearance_m": 0.020,
            }
        )
        # Case A: p0 is 5 mm past pre (s_pre=-5 mm, s_grasp=+43 mm -> clamp to +12 mm, 31 mm push)
        T_g_a = Tg.copy()
        T_g_a[:3, 3] = p0 + 0.043 * tx
        g6d_a = tuple(float(v) for v in mat4_to_pose6d(T_g_a))
        raw_pre_a = T_g_a[:3, 3] - 0.048 * tx
        snap_a = SimpleNamespace(
            xyz_base=T_g_a[:3, 3], live_table_z_m=-0.20,
            n_used=6, z_cam_min_m=0.18, converged=True,
        )
        diag_a = {}
        hook_a = gf._make_c2_retarget_hook(
            ctrl, {},
            seed_top_xyz=T_g_a[:3, 3], grasp6d=g6d_a,
            snapshot_fn=lambda: snap_a,
            retarget_cfg=parse_side_reobserve_cfg({"side_mode": "continuous_retarget"}),
            pregrasp_offset_m=0.080,
            oneshot_side_insertion_m=0.0, oneshot_z_down_limit_m=0.02,
            oneshot_z_up_limit_m=0.02, palm_drop_m=0.0, tip_drop_m=0.0,
            fingertip_clearance_m=0.005, oneshot_live_table_clear_m=0.005,
            max_joint_vel=[0.9] * 6, max_line_dev_m=0.004,
            diag=diag_a, raw_pregrasp_xyz=raw_pre_a,
        )
        st_a = _DummyStream(time.perf_counter() + 0.28)
        orig_cfg = gf._cpp_traj_cfg
        gf._cpp_traj_cfg = lambda b, **kw: {**orig_cfg(b, **kw), "check_clearance": False}
        try:
            g2 = hook_a(st_a, 1)
        finally:
            gf._cpp_traj_cfg = orig_cfg
        self.assertEqual(g2, 2, diag_a)
        s_pre_out = float(np.dot(np.asarray(diag_a["pre6d_new"][:3]) - p0, tx))
        s_push_out = float(np.dot(np.asarray(diag_a["grasp6d_new"][:3]) - np.asarray(diag_a["pre6d_new"][:3]), tx))
        self.assertGreaterEqual(s_pre_out, 0.0119)
        self.assertGreaterEqual(s_push_out, 0.025)

        # Case B: p0 is too close to grasp (only 20 mm left < 12 + 25 mm) -> reject to S6
        T_g_b = Tg.copy()
        T_g_b[:3, 3] = p0 + 0.020 * tx
        g6d_b = tuple(float(v) for v in mat4_to_pose6d(T_g_b))
        raw_pre_b = T_g_b[:3, 3] - 0.048 * tx
        snap_b = SimpleNamespace(
            xyz_base=T_g_b[:3, 3], live_table_z_m=-0.20,
            n_used=6, z_cam_min_m=0.18, converged=True,
        )
        diag_b = {}
        hook_b = gf._make_c2_retarget_hook(
            ctrl, {},
            seed_top_xyz=T_g_b[:3, 3], grasp6d=g6d_b,
            snapshot_fn=lambda: snap_b,
            retarget_cfg=parse_side_reobserve_cfg({"side_mode": "continuous_retarget"}),
            pregrasp_offset_m=0.080,
            oneshot_side_insertion_m=0.0, oneshot_z_down_limit_m=0.02,
            oneshot_z_up_limit_m=0.02, palm_drop_m=0.0, tip_drop_m=0.0,
            fingertip_clearance_m=0.005, oneshot_live_table_clear_m=0.005,
            max_joint_vel=[0.9] * 6, max_line_dev_m=0.004,
            diag=diag_b, raw_pregrasp_xyz=raw_pre_b,
        )
        st_b = _DummyStream(time.perf_counter() + 0.28)
        self.assertIsNone(hook_b(st_b, 1))
        self.assertEqual(diag_b.get("reason"), "pre_passed_too_close")

    def test_anti_backup_gate_beta_ladder_and_reject(self):
        pl = C.IkPlannerCore(str(_URDF), "gripper_end", 6, {}, 0.0)
        T0 = _fk_pose(_Q0)
        tx = T0[:3, 0]
        p0 = T0[:3, 3]
        Tg = T0.copy()
        Tg[:3, 3] = p0 + 0.030 * tx
        cfg = dict(
            dt=0.01, max_vel=[0.9] * 6, max_acc=3.8, hard_max_acc=4.0,
            max_step_rad=0.02, has_jerk_cap=False, jerk_cap=[0.0] * 6,
            beta_pass=0.75, t1_min_s=0.25, t2_min_s=0.55,
            max_line_dev_m=0.004, stretch_iters=12, stretch_factor=1.15,
            check_clearance=False,
        )
        # T0 == T_pre triggers beta_pass auto-step-down (0.75 -> 0.45) to keep backup <= 1.5 mm
        r = pl.plan_c2_retarget(T0, Tg, _Q0, np.zeros(6), np.zeros(6), cfg)
        self.assertTrue(r["ok"], r.get("reason"))
        self.assertLess(float(r["beta_used"]), 0.75)
        Q = np.asarray(r["Q"])
        projs = [float(np.dot(_fk_pose(Q[k])[:3, 3] - p0, tx)) for k in range(len(Q))]
        drops = [max(projs[: k + 1]) - projs[k] for k in range(len(projs))]
        self.assertLessEqual(max(drops), 0.0015 + 1e-9)

        # Strong backward initial velocity (cannot avoid >1.5 mm backup even at beta=0) rejects
        Tp = T0.copy()
        Tp[:3, 3] = p0 + 0.020 * tx
        Tg2 = T0.copy()
        Tg2[:3, 3] = p0 + 0.068 * tx
        qp = np.asarray(pl.solve_ik_checked(Tp, _Q0)[0])
        v_back = -0.8 * (qp - _Q0) / max(1e-3, float(np.linalg.norm(qp - _Q0)))
        r_bad = pl.plan_c2_retarget(Tp, Tg2, _Q0, v_back, np.zeros(6), cfg)
        self.assertFalse(r_bad["ok"])
        self.assertIn("backup", r_bad["reason"])

    def test_skip_descend_uses_short_settle(self):
        calls = {"still": [], "settle": []}
        orig_still = gf._wait_arm_still
        orig_settle = gf._wait_settle
        orig_mark = gf._trace_mark
        gf._wait_arm_still = lambda drv, s, **kw: calls["still"].append((s, kw))
        gf._wait_settle = lambda s: calls["settle"].append(float(s))
        gf._trace_mark = lambda *a, **kw: None
        try:
            drv = SimpleNamespace(grasp=lambda: True)
            ctrl = SimpleNamespace(_n=6, _q_target=np.zeros(6))
            T0 = _fk_pose(_Q0)
            g6d = tuple(float(v) for v in mat4_to_pose6d(T0))
            res = gf._attempt_close(
                ctrl, drv, g6d, pre6d=g6d, ready_cfg={},
                pregrasp_offset_m=0.062, stop_hook=None, pre_close_check=None,
                wrap_informative=False, max_joint_vel=0.9,
                side_descend_settle_s=0.25, descend_settle_s=0.10,
                skip_descend=True,
            )
            self.assertTrue(res["ok"])
            self.assertEqual(calls["still"], [])
            self.assertEqual(len(calls["settle"]), 1)
            self.assertLessEqual(calls["settle"][0], 0.04)
        finally:
            gf._wait_arm_still = orig_still
            gf._wait_settle = orig_settle
            gf._trace_mark = orig_mark

    def test_online_target_fuser_near_fast_convergence_and_exec_dict(self):
        from scripts.main import _side_exec_dict

        c2_diag = {
            "applied": True, "reason": "applied", "dy_mm": 4.2, "dz_mm": -1.1,
            "t1_s": 0.26, "t2_s": 0.55, "plan_ms": 1.8,
        }
        ex = _side_exec_dict("done", {"ok": True, "status": "holding", "c2_retarget": c2_diag})
        self.assertEqual(ex["c2_retarget"], c2_diag)
        self.assertIsNone(_side_exec_dict("pending")["c2_retarget"])

        # 4 tight frames at z<=0.20 m converge
        fuser = OnlineTargetFuser(
            lookup_q_fn=lambda _t: _Q0.copy(),
            fk_cam2base_fn=lambda _q: np.eye(4),
            seed_base_xyz=[0.01, -0.01, 0.19],
        )
        for k in range(4):
            fuser.add_frame(
                p_cam=[0.01 + 0.0002 * k, -0.01, 0.19 + 0.0001 * k],
                z_cam_m=0.19 - 0.002 * k,
                bbox_xyxy=[200, 120, 300, 220], image_shape=(480, 848),
                n_pts=400, conf=0.9,
                t_mono_arrival=10.0 + 0.02 * k, t_wall_arrival=100.0 + 0.02 * k,
                color_global_ts_us=int((100.0 + 0.02 * k - 0.005) * 1e6),
                now_mono=10.0 + 0.02 * k,
            )
        sn = fuser.snapshot(now_mono=10.07)
        self.assertIsNotNone(sn)
        self.assertTrue(sn.converged, sn.reject_reason)
        self.assertEqual(sn.n_used, 4)

        # 4 tight frames at z=0.215 m (> 0.20 m) do NOT converge yet
        fuser_far = OnlineTargetFuser(
            lookup_q_fn=lambda _t: _Q0.copy(),
            fk_cam2base_fn=lambda _q: np.eye(4),
            seed_base_xyz=[0.01, -0.01, 0.215],
        )
        for k in range(4):
            fuser_far.add_frame(
                p_cam=[0.01, -0.01, 0.215], z_cam_m=0.215,
                bbox_xyxy=[200, 120, 300, 220], image_shape=(480, 848),
                n_pts=400, conf=0.9,
                t_mono_arrival=10.0 + 0.02 * k, t_wall_arrival=100.0 + 0.02 * k,
                color_global_ts_us=int((100.0 + 0.02 * k - 0.005) * 1e6),
                now_mono=10.0 + 0.02 * k,
            )
        sn_far = fuser_far.snapshot(now_mono=10.07)
        self.assertIsNotNone(sn_far)
        self.assertFalse(sn_far.converged)
        self.assertEqual(sn_far.reject_reason, "insufficient_inliers")

    def test_real_trace_7_retarget_boundaries_backup_within_limit(self):
        trace_path = _DEVARM / "Log" / "trace" / "20261126-184825_normal.npz"
        stop_paths = sorted(glob.glob(str(_DEVARM / "Log" / "stop" / "20261126-184*" / "info.json")))
        if not trace_path.exists() or len(stop_paths) < 7:
            self.skipTest("20261126-184825 trace/stop logs absent")

        tr = np.load(trace_path, allow_pickle=True)
        t = tr["t"]
        D = tr["data"]
        cols = list(tr["cols"])
        marks = json.loads(str(tr["marks"][0]))
        gen_col = cols.index("gen")
        q_idx = [cols.index(f"q_cmd_{i}") for i in range(6)]
        qd_idx = [cols.index(f"qd_cmd_{i}") for i in range(6)]

        stops = [
            json.load(open(s, encoding="utf-8"))
            for s in stop_paths
            if json.load(open(s, encoding="utf-8")).get("execution", {}).get("ok")
        ]
        attempts = []
        cur = {}
        for m in marks:
            lbl = m["label"]
            if lbl == "to_pregrasp_ptp":
                cur = {"to_pregrasp_ptp": m}
                attempts.append(cur)
            elif cur and lbl in ("c2_retarget_armed", "c2_retarget_applied"):
                cur[lbl] = m

        retarget_atts = [a for a in attempts if "c2_retarget_applied" in a]
        self.assertEqual(len(retarget_atts), 7)
        pl = C.IkPlannerCore(str(_URDF), "gripper_end", 6, {}, 0.0)

        for idx, att in enumerate(retarget_atts):
            gen2 = int(att["c2_retarget_applied"]["meta"]["gen2"])
            idxs = np.where(np.round(D[:, gen_col]).astype(int) == gen2)[0]
            i_sw = int(idxs[0])
            q0 = np.asarray(D[i_sw, q_idx], dtype=np.float64)
            v0 = np.asarray(D[i_sw, qd_idx], dtype=np.float64)
            a0 = (np.asarray(D[i_sw, qd_idx], dtype=np.float64)
                  - np.asarray(D[i_sw - 1, qd_idx], dtype=np.float64)) / max(1e-4, float(t[i_sw] - t[i_sw - 1]))
            p0 = _fk_pose(q0)[:3, 3]
            st = stops[idx]
            pre_off = float((st.get("attitude_select") or {}).get("pregrasp_offset_used_m") or 0.062)
            T_g = pose6d_to_mat4(*st["execution"]["final_grasp6d"])
            tx = T_g[:3, 0]
            T_p = T_g.copy()
            T_p[:3, 3] = T_g[:3, 3] - pre_off * tx
            s_pre = float(np.dot(T_p[:3, 3] - p0, tx))
            if s_pre < 0.012:
                T_p[:3, 3] += (0.012 - s_pre) * tx
            cfg = dict(
                dt=0.01, max_vel=[0.9, 0.9, 0.9, 1.5, 1.5, 1.5],
                max_acc=3.8, hard_max_acc=4.0, max_step_rad=0.02,
                has_jerk_cap=False, jerk_cap=[0.0] * 6,
                beta_pass=0.75, t1_min_s=0.22, t2_min_s=0.55,
                max_line_dev_m=0.004, stretch_iters=12, stretch_factor=1.15,
                check_clearance=False,
            )
            res = pl.plan_c2_retarget(T_p, T_g, q0, v0, a0, cfg)
            self.assertTrue(res["ok"], f"grasp #{idx+1} failed: {res.get('reason')}")
            Q = np.asarray(res["Q"], dtype=np.float64)
            projs = [float(np.dot(_fk_pose(Q[k])[:3, 3] - p0, tx)) for k in range(len(Q))]
            drops = [max(projs[: k + 1]) - projs[k] for k in range(len(projs))]
            self.assertLessEqual(max(drops) * 1000.0, 1.5, f"grasp #{idx+1} drop={max(drops)*1000:.2f}mm")
            self.assertGreaterEqual(min(projs) * 1000.0, -1.5, f"grasp #{idx+1} min={min(projs)*1000:.2f}mm")

    def test_fast_preset_expansion_and_fail_closed(self):
        # Reuse the canonical scripts.main module instead of exec_module under
        # an alias, which would rebind safe_exit._wait_motion_impl away from
        # scripts.main for later test suites (e.g. test_steepest_grasp).
        import scripts.main as main_mod

        a_fast = main_mod.parse_args(["--side", "--fast"])
        self.assertTrue(a_fast.fast)
        self.assertEqual(a_fast.side_mode, "continuous_retarget")
        self.assertEqual(a_fast.rt_backend, "cpp")
        self.assertEqual(a_fast.planner_backend, "cpp")
        self.assertEqual(a_fast.cam_res, "848x480@60")
        self.assertEqual(a_fast.cam_align, "hw")
        self.assertTrue(a_fast.cam_sync)
        self.assertTrue(a_fast.cpp_vision)
        self.assertFalse(a_fast.observe_log)

        import utils.base_frame_grasp as bfg
        self.assertFalse(bfg._USE_CPP_VISION)
        a_default = main_mod.parse_args(["--legacy", "--side"])
        self.assertFalse(a_default.cpp_vision)
        a_explicit = main_mod.parse_args(["--side", "--cpp-vision"])
        self.assertTrue(a_explicit.cpp_vision)

        # --cpp-vision fails closed before any camera/motor init when extension missing
        from unittest import mock
        import cpp_core
        orig_pb = cpp_core.active_planner_backend()
        orig_rt = cpp_core.active_rt_backend()
        orig_vis = bfg._USE_CPP_VISION
        try:
            with mock.patch.object(sys, "argv", ["main.py", "--cpp-vision", "--dry-run"]):
                with mock.patch.object(main_mod, "_vision_cpp", side_effect=RuntimeError("missing vision")):
                    with mock.patch.object(main_mod, "make_camera", side_effect=AssertionError("must not open camera")):
                        rc = main_mod.main()
            self.assertEqual(rc, 2)
            self.assertFalse(bfg._USE_CPP_VISION)
        finally:
            cpp_core.set_planner_backend(orig_pb)
            cpp_core.set_rt_backend(orig_rt)
            bfg.set_cpp_vision_enabled(orig_vis)

        a_log = main_mod.parse_args(["--side", "--fast", "--log"])
        self.assertTrue(a_log.log)
        # 20261128-01: fused default no longer couples --log -> --observe-log
        self.assertFalse(a_log.observe_log)
        a_log_legacy = main_mod.parse_args(["--legacy", "--side", "--fast", "--log"])
        self.assertTrue(a_log_legacy.log)
        self.assertTrue(a_log_legacy.observe_log)

        a_ov = main_mod.parse_args(["--side", "--fast", "--cam-res", "1280x720@60", "--rt-backend", "python"])
        self.assertEqual(a_ov.cam_res, "1280x720@60")
        self.assertEqual(a_ov.rt_backend, "python")

        proc = subprocess.run(
            [sys.executable, str(_DEVARM / "scripts" / "main.py"), "--legacy", "--fast", "--dry-run"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)
        self.assertIn("--side", proc.stdout + proc.stderr)


class RetargetHotfix20261126Tests(unittest.TestCase):
    """2026-11-26 hot-swap收口离线门禁 — Log/trace/20261126-192509_normal.npz.

    * The 6 attempts the old planner killed with ``seg1 acc cap after
      stretch`` (#9/#11/#14/#15/#16/#17) must now plan OK at rem=0.25/0.20 s
      with the boundary-tolerant per-axis seg1 caps.
    * The 10 applied attempts replayed with ``max_acc_vec`` must keep J1
      under its per-axis cap whenever the immutable a0[0] is inside it.
    * The hook waits 1-2 ticks on a hot |a0|>3.75 boundary and retries a
      rejected plan instead of latching after the first failure.
    * _pregrasp_ptp only softens phase_acc_cap to 1.6 for far (>0.55 m)
      phase-sync outbound moves.
    * ContinuousObsRecorder reprojects the fused base point once n_used>=2.
    """

    _TRACE = "20261126-192509"
    _REJECTED = {9: "192304", 11: "192339", 14: "192422",
                 15: "192434", 16: "192444", 17: "192454"}
    _APPLIED = [(1, "192144", 6), (2, "192153", 11), (3, "192201", 16),
                (4, "192211", 21), (5, "192220", 26), (6, "192234", 33),
                (7, "192245", 40), (8, "192253", 45), (10, "192315", 62),
                (18, "192504", 135)]

    def _load_trace(self):
        p = _DEVARM / "Log" / "trace" / f"{self._TRACE}_normal.npz"
        if not p.exists():
            self.skipTest(f"{self._TRACE} trace absent")
        tr = np.load(p, allow_pickle=True)
        t = np.asarray(tr["t"], dtype=np.float64)
        D = np.asarray(tr["data"], dtype=np.float64)
        cols = list(tr["cols"])
        marks = json.loads(str(tr["marks"][0]))
        return t, D, cols.index("gen"), \
            [cols.index(f"q_cmd_{i}") for i in range(6)], \
            [cols.index(f"qd_cmd_{i}") for i in range(6)], marks

    def _stop_info(self, stamp):
        hits = sorted(glob.glob(
            str(_DEVARM / "Log" / "stop" / f"20261126-{stamp}_*" / "info.json")))
        if not hits:
            self.skipTest(f"stop/{stamp} info.json absent")
        with open(hits[0], encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def _outbound_end_row(t, D, gen_col, t_ptp):
        """Last trace row of the outbound (to_pregrasp_ptp) stream."""
        i_ptp = int(np.searchsorted(t, t_ptp))
        g_out = int(round(D[min(i_ptp + 4, len(t) - 1), gen_col]))
        i1 = i_ptp
        while i1 + 1 < len(t) and int(round(D[i1 + 1, gen_col])) == g_out:
            i1 += 1
        return i1

    def _boundary_at(self, t, D, q_idx, qd_idx, i_eval):
        q0 = np.asarray(D[i_eval, q_idx], dtype=np.float64)
        v0 = np.asarray(D[i_eval, qd_idx], dtype=np.float64)
        a0 = ((np.asarray(D[i_eval, qd_idx], dtype=np.float64)
               - np.asarray(D[i_eval - 1, qd_idx], dtype=np.float64))
              / max(1e-4, float(t[i_eval] - t[i_eval - 1])))
        return q0, v0, a0

    @staticmethod
    def _c2_cfg(rem, j1_acc):
        return dict(
            dt=0.01, max_vel=[0.9, 0.9, 0.9, 1.5, 1.5, 1.5], max_acc=3.8,
            hard_max_acc=4.0,
            max_acc_vec=[j1_acc, 3.8, 3.8, 3.8, 3.8, 3.8],
            max_step_rad=0.02, has_jerk_cap=False, jerk_cap=[0.0] * 6,
            beta_pass=0.75, t1_min_s=float(np.clip(rem, 0.14, 0.35)),
            t2_min_s=0.55, max_line_dev_m=0.004, max_backup_m=0.0015,
            stretch_iters=12, stretch_factor=1.15, check_clearance=False,
        )

    @staticmethod
    def _backup_mm(Q, p0, tx):
        projs = [float(np.dot(_fk_pose(Q[k])[:3, 3] - p0, tx))
                 for k in range(len(Q))]
        drops = [max(projs[:k + 1]) - projs[k] for k in range(len(projs))]
        return max(drops) * 1000.0

    def test_seg1_acc_cap_rescues_6_rejected_attempts(self):
        t, D, gen_col, q_idx, qd_idx, marks = self._load_trace()
        # to_pregrasp_ptp marks in attempt order
        t_ptps = [float(m["t_mono"]) for m in marks
                  if m["label"] == "to_pregrasp_ptp"]
        self.assertGreaterEqual(len(t_ptps), 18)
        pl = C.IkPlannerCore(str(_URDF), "gripper_end", 6, {}, 0.0)
        n_checked = 0
        for num, stamp in self._REJECTED.items():
            inf = self._stop_info(stamp)
            ex = inf["execution"]
            g6 = ex["final_grasp6d"]
            pre_off = float((inf.get("attitude_select") or {})
                            .get("pregrasp_offset_used_m") or 0.062)
            t_ptp = t_ptps[num - 1]
            i_end = self._outbound_end_row(t, D, gen_col, t_ptp)
            t_end = float(t[i_end])
            T_g = pose6d_to_mat4(*g6)
            tx = T_g[:3, 0].copy()
            reach = math.hypot(float(g6[0]), float(g6[1]))
            j1_acc = 1.2 if reach > 0.58 else 1.5
            for rem in (0.25, 0.20):
                i_sw = int(np.searchsorted(t, t_end - rem))
                q0, v0, a0 = self._boundary_at(t, D, q_idx, qd_idx, i_sw)
                p0 = _fk_pose(q0)[:3, 3]
                T_p = T_g.copy()
                T_p[:3, 3] = T_g[:3, 3] - pre_off * tx
                s_pre = float(np.dot(T_p[:3, 3] - p0, tx))
                if s_pre < 0.012:
                    T_p[:3, 3] += (0.012 - s_pre) * tx
                res = pl.plan_c2_retarget(
                    T_p, T_g, q0, v0, a0, self._c2_cfg(rem, j1_acc))
                self.assertTrue(
                    res["ok"],
                    f"#{num} {stamp} rem={rem} rejected: {res.get('reason')}")
                backup = self._backup_mm(np.asarray(res["Q"]), p0, tx)
                self.assertLessEqual(
                    backup, 1.5,
                    f"#{num} {stamp} rem={rem} backup={backup:.2f} mm")
                n_checked += 1
        self.assertEqual(n_checked, 12)

    def test_max_acc_vec_bounds_j1_on_10_applied_attempts(self):
        t, D, gen_col, q_idx, qd_idx, _marks = self._load_trace()
        pl = C.IkPlannerCore(str(_URDF), "gripper_end", 6, {}, 0.0)
        n_checked = 0
        for num, stamp, gen2 in self._APPLIED:
            inf = self._stop_info(stamp)
            c2 = inf["execution"]["c2_retarget"]
            g6 = c2.get("grasp6d_new") or inf["execution"]["final_grasp6d"]
            p6 = c2.get("pre6d_new") or inf["execution"]["final_pregrasp6d"]
            idxs = np.where(
                np.round(D[:, gen_col]).astype(int) == gen2)[0]
            self.assertGreater(len(idxs), 1, f"#{num} gen2 rows missing")
            q0, v0, a0 = self._boundary_at(
                t, D, q_idx, qd_idx, int(idxs[0]))
            T_p = pose6d_to_mat4(*p6)
            T_g = pose6d_to_mat4(*g6)
            reach = math.hypot(float(g6[0]), float(g6[1]))
            j1_acc = 1.2 if reach > 0.58 else 1.5
            res = pl.plan_c2_retarget(
                T_p, T_g, q0, v0, a0, self._c2_cfg(0.25, j1_acc))
            self.assertTrue(
                res["ok"],
                f"#{num} {stamp} rejected: {res.get('reason')}")
            if abs(float(a0[0])) <= j1_acc:
                j1_pk = float(np.abs(np.asarray(res["A"])[:, 0]).max())
                self.assertLessEqual(
                    j1_pk, j1_acc + 1e-3,
                    f"#{num} {stamp} J1 peak {j1_pk:.3f} > {j1_acc}")
            n_checked += 1
        self.assertEqual(n_checked, 10)

    def _make_hook_rig(self, boundary_states, *, plan_fail_n=0):
        """Shared rig: dummy stream + real planner + converged snapshot."""
        pl = C.IkPlannerCore(str(_URDF), "gripper_end", 6, {}, 0.0)
        Tg = _fk_pose(_Q0)
        tx = Tg[:3, 0].copy()
        p0 = Tg[:3, 3].copy()
        T_g_a = Tg.copy()
        T_g_a[:3, 3] = p0 + 0.043 * tx
        g6d_a = tuple(float(v) for v in mat4_to_pose6d(T_g_a))
        raw_pre_a = T_g_a[:3, 3] - 0.048 * tx
        snap = SimpleNamespace(
            xyz_base=T_g_a[:3, 3], live_table_z_m=-0.20,
            n_used=6, z_cam_min_m=0.18, converged=True,
        )

        class _Stream:
            def __init__(self):
                self.calls = 0
                self.scheduled = None

            def end_time(self):
                return time.perf_counter() + 0.30

            def eval_state_at(self, _t):
                st = boundary_states[min(self.calls,
                                        len(boundary_states) - 1)]
                self.calls += 1
                return st

            def schedule_swap(self, Q, V, A, dt, t_swap, gen1, max_late_s):
                self.scheduled = (Q, V, A)
                return 2

        real_pl = pl

        class _FlakyCore:
            def __init__(self, inner, fail_n):
                self._inner = inner
                self._fail = int(fail_n)
                self.plan_calls = 0

            def fk(self, q):
                return self._inner.fk(q)

            def plan_c2_retarget(self, *args):
                self.plan_calls += 1
                if self.plan_calls <= self._fail:
                    return {"ok": False,
                            "reason": "seg1 acc cap after stretch"}
                return self._inner.plan_c2_retarget(*args)

        core = _FlakyCore(real_pl, plan_fail_n)
        ctrl = SimpleNamespace(
            _cpp_traj_bundle={
                "core": core, "tz": (0.0, 0.0, 0.0),
                "finger_pts": np.zeros((1, 3)),
                "housing_pts": np.zeros((1, 3)),
                "body_frames": ["link6"], "T_he": None,
                "finger_clearance_m": 0.005, "body_clearance_m": 0.020,
            }
        )
        diag = {}
        hook = gf._make_c2_retarget_hook(
            ctrl, {},
            seed_top_xyz=T_g_a[:3, 3], grasp6d=g6d_a,
            snapshot_fn=lambda: snap,
            retarget_cfg=parse_side_reobserve_cfg(
                {"side_mode": "continuous_retarget"}),
            pregrasp_offset_m=0.080,
            oneshot_side_insertion_m=0.0, oneshot_z_down_limit_m=0.02,
            oneshot_z_up_limit_m=0.02, palm_drop_m=0.0, tip_drop_m=0.0,
            fingertip_clearance_m=0.005, oneshot_live_table_clear_m=0.005,
            max_joint_vel=[0.9] * 6, max_line_dev_m=0.004,
            diag=diag, raw_pregrasp_xyz=raw_pre_a,
        )
        stream = _Stream()
        return hook, stream, diag, core

    def test_hook_waits_on_hot_a0_then_swaps_next_tick(self):
        a0_hot = np.array([0.0, 0.0, 0.0, -3.90, 0.0, 0.0])
        a0_calm = np.zeros(6)
        states = [(_Q0.copy(), np.zeros(6), a0_hot, 1),
                  (_Q0.copy(), np.zeros(6), a0_calm, 1)]
        hook, stream, diag, _core = self._make_hook_rig(states)
        orig_cfg = gf._cpp_traj_cfg
        gf._cpp_traj_cfg = lambda b, **kw: {
            **orig_cfg(b, **kw), "check_clearance": False}
        try:
            g1 = hook(stream, 1)
            self.assertIsNone(g1)
            self.assertEqual(diag.get("reason"), "waiting_a0_calm")
            g2 = hook(stream, 1)
        finally:
            gf._cpp_traj_cfg = orig_cfg
        self.assertEqual(g2, 2, diag)

    def test_hook_retries_plan_reject_then_latches_after_4(self):
        a0_calm = np.zeros(6)
        states = [(_Q0.copy(), np.zeros(6), a0_calm, 1)]

        # one transient rejection -> retry on the next tick succeeds
        hook, stream, diag, core = self._make_hook_rig(states, plan_fail_n=1)
        orig_cfg = gf._cpp_traj_cfg
        gf._cpp_traj_cfg = lambda b, **kw: {
            **orig_cfg(b, **kw), "check_clearance": False}
        try:
            self.assertIsNone(hook(stream, 1))
            self.assertTrue(str(diag.get("reason", "")).startswith("plan_reject:"))
            g2 = hook(stream, 1)
        finally:
            gf._cpp_traj_cfg = orig_cfg
        self.assertEqual(g2, 2, diag)
        self.assertEqual(core.plan_calls, 2)

        # 4 consecutive rejections -> tried latches; no 5th plan call
        hook2, stream2, diag2, core2 = self._make_hook_rig(states, plan_fail_n=99)
        gf._cpp_traj_cfg = lambda b, **kw: {
            **orig_cfg(b, **kw), "check_clearance": False}
        try:
            for _ in range(4):
                self.assertIsNone(hook2(stream2, 1))
            self.assertEqual(core2.plan_calls, 4)
            self.assertTrue(str(diag2.get("reason", "")).startswith("plan_reject:"))
            self.assertIsNone(hook2(stream2, 1))
        finally:
            gf._cpp_traj_cfg = orig_cfg
        self.assertEqual(core2.plan_calls, 4)

    def test_pregrasp_ptp_phase_acc_cap_far_vs_near(self):
        from reBotArm_control_py.kinematics.inverse_kinematics import IKParams

        class _RecCore:
            def __init__(self):
                self.cfgs = []

            def plan_phase_sync_ptp(self, T, qa, q_seed, cfg):
                self.cfgs.append(dict(cfg))
                Q = np.tile(np.asarray(qa, dtype=np.float64)[:6], (5, 1))
                return {"ok": True, "used_phase_sync": True, "reason": "",
                        "duration_s": 0.4, "T_axes": np.full(6, 0.4),
                        "Q": Q, "V": np.zeros_like(Q), "A": np.zeros_like(Q)}

        core = _RecCore()
        ctrl = SimpleNamespace(
            _model=_MODEL, _data=_MODEL.createData(), _n=6, _running=True,
            _end_frame_id=_MODEL.getFrameId("gripper_end"),
            _ik_solver_params=IKParams(max_iter=200, tolerance=1e-4,
                                       step_size=0.5, damping=1e-6),
            _q_target=_Q0.copy(),
            _cpp_traj_bundle={
                "core": core, "tz": (0.0, 0.0, 0.0),
                "finger_pts": np.zeros((1, 3)),
                "housing_pts": np.zeros((1, 3)),
                "body_frames": ["link6"], "T_he": None,
                "finger_clearance_m": 0.005, "body_clearance_m": 0.020,
            },
        )
        ctrl.get_joint_positions = lambda: ctrl._q_target.copy()
        drv = SimpleNamespace()

        # Far target (reach 0.607 m) and near target (reach 0.424 m), both
        # logged grasp poses -> IK-solvable from _Q0.
        far6d = self._stop_info("192444")["execution"]["final_grasp6d"]
        near6d = self._stop_info("192339")["execution"]["final_grasp6d"]

        orig_wd, orig_run = gf._make_watchdog, gf._run_path
        gf._make_watchdog = lambda *a, **kw: (lambda: None)
        gf._run_path = lambda *a, **kw: None
        try:
            ok_far = gf._pregrasp_ptp(
                ctrl, drv, pose6d_to_mat4(*far6d), nominal_s=1.2,
                max_joint_vel=[0.9] * 6, label="[TestFar]",
                phase_sync=True)
            ok_near = gf._pregrasp_ptp(
                ctrl, drv, pose6d_to_mat4(*near6d), nominal_s=1.2,
                max_joint_vel=[0.9] * 6, label="[TestNear]",
                phase_sync=True)
        finally:
            gf._make_watchdog, gf._run_path = orig_wd, orig_run
        self.assertTrue(ok_far)
        self.assertTrue(ok_near)
        self.assertEqual(len(core.cfgs), 2)
        reach_far = math.hypot(float(far6d[0]), float(far6d[1]))
        reach_near = math.hypot(float(near6d[0]), float(near6d[1]))
        self.assertGreater(reach_far, 0.55)
        self.assertLessEqual(reach_near, 0.55)
        self.assertAlmostEqual(core.cfgs[0]["phase_acc_cap"], 1.6)
        self.assertAlmostEqual(core.cfgs[1]["phase_acc_cap"], 2.2)

    def test_fused_anchor_reprojection_selects_true_candidate(self):
        h, w = 480, 848
        K = np.array([[600.0, 0.0, 424.0], [0.0, 600.0, 240.0],
                      [0.0, 0.0, 1.0]], dtype=np.float64)
        seed_xyz = np.array([0.020, 0.0, 0.19])   # drifted +63 px in u
        true_xyz = np.array([0.0, 0.0, 0.19])      # projects to (424, 240)
        dist_xyz = np.array([0.030, 0.0, 0.19])    # projects to ~(519, 240)

        def _mask_at(uc, vc, r=14):
            m = np.zeros((h, w), dtype=np.uint8)
            m[vc - r:vc + r, uc - r:uc + r] = 1
            return m

        class _Arr:
            def __init__(self, arr):
                self._a = np.asarray(arr)

            def cpu(self):
                return self

            def numpy(self):
                return self._a

        class _Box:
            def __init__(self, xyxy):
                self.xyxy = [_Arr(xyxy)]
                self.cls = np.array([0])
                self.conf = np.array([0.9], dtype=np.float32)

        class _Res:
            def __init__(self, mask, bbox):
                self.names = {0: "block"}
                self.obb = None
                self.boxes = [_Box(bbox)]
                self.orig_shape = mask.shape

                class _TW:
                    def __init__(self, arr):
                        self._a = arr

                    def cpu(self):
                        return self

                    def numpy(self):
                        return self._a

                class _M:
                    pass

                masks = _M()
                masks.data = [_TW(mask.astype(np.float32))]
                self.masks = masks

        depth = np.full((h, w), 190, dtype=np.uint16)
        color = np.zeros((h, w, 3), dtype=np.uint8)
        res_true = _Res(_mask_at(424, 240), (410, 226, 438, 254))
        res_dist = _Res(_mask_at(519, 240), (505, 226, 533, 254))

        class _Cam:
            def __init__(self):
                self.last_frame_meta = {
                    "t_mono_arrival": time.monotonic(),
                    "t_wall_arrival": time.time(),
                    "color_global_ts_us": int(time.time() * 1e6),
                    "color_sys_ts_us": int(time.time() * 1e6),
                }

            def get_frame(self):
                return color.copy(), depth.copy()

        def _build(with_fuser):
            rec = ContinuousObsRecorder(
                cam=_Cam(), predict_fn=lambda _img: [res_true, res_dist],
                get_q_fn=lambda: np.zeros(6),
                fk_cam2base_fn=lambda _q: np.eye(4),
                lookup_q_fn=lambda _t: np.zeros(6),
                enable_fuser=with_fuser)
            rec._target_class = "block"
            rec._seed_base_xyz = seed_xyz.copy()
            rec._K = K.copy()
            if with_fuser:
                rec._fuser = OnlineTargetFuser(
                    lookup_q_fn=rec._lookup_q_fn,
                    fk_cam2base_fn=rec._fk_cam2base_fn,
                    seed_base_xyz=seed_xyz)
                for k in range(2):
                    out = rec._fuser.add_frame(
                        p_cam=[float(v) for v in true_xyz],
                        z_cam_m=0.19, bbox_xyxy=[400, 220, 448, 260],
                        image_shape=(h, w), n_pts=400, conf=0.9,
                        t_mono_arrival=10.0 + 0.02 * k,
                        t_wall_arrival=100.0 + 0.02 * k,
                        color_global_ts_us=int(
                            (100.0 + 0.02 * k - 0.005) * 1e6),
                        now_mono=10.0 + 0.02 * k)
                    self.assertTrue(out["accepted"], out.get("reject_reason"))
            rec._active_evt.set()
            return rec

        # Fuser has n_used>=2 -> fused anchor picks the true candidate even
        # though the drifted seed sits closer to the distractor.
        rec_fused = _build(True)
        rec_fused._step_once()
        fr = rec_fused._records[-1]
        self.assertTrue(fr["detected"])
        self.assertAlmostEqual(fr["center_px"][0], 424.0, delta=8.0)
        self.assertLessEqual(float(fr["anchor_dist_px"]), 20.0)

        # Same scene with the fuser off -> stale seed anchor keeps the old
        # behaviour (nearest within max_px_jump -> the distractor).
        rec_seed = _build(False)
        rec_seed._step_once()
        fr2 = rec_seed._records[-1]
        self.assertTrue(fr2["detected"])
        self.assertAlmostEqual(fr2["center_px"][0], 519.0, delta=8.0)

    def test_hook_scales_max_step_rad_for_scaled_wrist_vel(self):
        # Under side_descend_vel_scale=1.25, J4-J6 cap is 1.875 rad/s (> 1.745
        # rad/s = 1 deg/10ms). The hook must raise max_step_rad accordingly.
        pl = C.IkPlannerCore(str(_URDF), "gripper_end", 6, {}, 0.0)
        q_v = np.array([0.0, 0.5, 1.0, 0.0, 0.5, -0.80], dtype=np.float64)
        v_fast = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.80], dtype=np.float64)
        T_ref = _fk_pose(_Q0)
        tx = T_ref[:3, 0].copy()
        T_pre_tgt = T_ref.copy()
        T_pre_tgt[:3, 3] = T_ref[:3, 3] + 0.020 * tx
        T_g = T_ref.copy()
        T_g[:3, 3] = T_ref[:3, 3] + 0.068 * tx
        g6d = tuple(float(v) for v in mat4_to_pose6d(T_g))
        raw_pre = T_pre_tgt[:3, 3].copy()
        snap = SimpleNamespace(
            xyz_base=T_g[:3, 3], live_table_z_m=-0.20,
            n_used=6, z_cam_min_m=0.18, converged=True,
        )
        seen_cfgs = []

        class _WrapCore:
            def fk(self, q):
                return pl.fk(q)

            def plan_c2_retarget(self, T_p, T_g_in, q0, v0, a0, cfg):
                seen_cfgs.append(dict(cfg))
                return pl.plan_c2_retarget(T_p, T_g_in, q0, v0, a0, cfg)

        ctrl = SimpleNamespace(
            _cpp_traj_bundle={
                "core": _WrapCore(), "tz": (0.0, 0.0, 0.0),
                "finger_pts": np.zeros((1, 3)),
                "housing_pts": np.zeros((1, 3)),
                "body_frames": ["link6"], "T_he": None,
                "finger_clearance_m": 0.005, "body_clearance_m": 0.020,
            }
        )
        stream = SimpleNamespace(
            end_time=lambda: time.perf_counter() + 0.30,
            eval_state_at=lambda _t: (q_v.copy(), v_fast.copy(), np.zeros(6), 1),
            schedule_swap=lambda *a: 2,
        )
        diag = {}
        hook = gf._make_c2_retarget_hook(
            ctrl, {},
            seed_top_xyz=T_g[:3, 3], grasp6d=g6d,
            snapshot_fn=lambda: snap,
            retarget_cfg=parse_side_reobserve_cfg({"side_mode": "continuous_retarget"}),
            pregrasp_offset_m=0.062,
            oneshot_side_insertion_m=0.0, oneshot_z_down_limit_m=0.02,
            oneshot_z_up_limit_m=0.02, palm_drop_m=0.0, tip_drop_m=0.0,
            fingertip_clearance_m=0.005, oneshot_live_table_clear_m=0.005,
            max_joint_vel=[1.125, 1.125, 1.125, 1.875, 1.875, 1.875],
            max_line_dev_m=0.004, diag=diag, raw_pregrasp_xyz=raw_pre,
        )
        orig_cfg = gf._cpp_traj_cfg
        gf._cpp_traj_cfg = lambda b, **kw: {**orig_cfg(b, **kw), "check_clearance": False}
        try:
            g2 = hook(stream, 1)
        finally:
            gf._cpp_traj_cfg = orig_cfg
        self.assertEqual(len(seen_cfgs), 1)
        self.assertAlmostEqual(seen_cfgs[0]["max_step_rad"], 1.875 * 0.01 * 1.05)
        self.assertEqual(g2, 2, diag)

    def test_compute_retarget_fwd_bwd_clamp_floor_buffer_and_too_late_diag(self):
        import yaml
        from types import SimpleNamespace

        # 1. Shipped default.yaml contracts for depth fix + speedup keys
        cfg = yaml.safe_load((_DEVARM / "config" / "default.yaml").read_text(encoding="utf-8"))
        reobs = cfg["grasp_pipeline"]["grasp"]["reobserve"]
        parsed = parse_side_reobserve_cfg(reobs)
        self.assertAlmostEqual(parsed["retarget_min_rem_s"], 0.050)
        self.assertAlmostEqual(parsed["retarget_t2_min_s"], 0.45)
        self.assertAlmostEqual(parsed["retarget_fwd_limit_m"], 0.020)
        self.assertAlmostEqual(parsed["retarget_bwd_limit_m"], 0.022)
        self.assertAlmostEqual(parsed["direct_return_vel_scale"], 1.75)
        self.assertAlmostEqual(parsed["direct_return_lift_min_s"], 0.48)

        # Bounds validation on new keys
        for bad in (-0.01, 0.045, True, float("nan")):
            with self.assertRaises(ValueError):
                parse_side_reobserve_cfg({"retarget_fwd_limit_m": bad})
            with self.assertRaises(ValueError):
                parse_side_reobserve_cfg({"retarget_bwd_limit_m": bad})
        for bad_t in (0.10, 2.5, True, float("nan")):
            with self.assertRaises(ValueError):
                parse_side_reobserve_cfg({"retarget_t2_min_s": bad_t})
                
        # 2. Tilted 55 deg pose: bounded u_fwd correction keeps zero Z crosstalk,
        # preserves pregrasp_offset, and adds +0.002 m safety margin to tip floor.
        Tg = pose6d_to_mat4(0.40, 0.0, 0.050, 0.0, math.radians(35.0), 0.0)
        tx = Tg[:3, 0]
        raw_pre = Tg[:3, 3] - 0.054 * tx
        g6d = tuple(float(v) for v in mat4_to_pose6d(Tg))
        seed = Tg[:3, 3].copy()
        # Fused target is 35 mm farther backward (-X) and 5 mm higher (+Z -> dz=+5mm)
        fused = seed + np.array([-0.035, 0.004, 0.005])
        geom = compute_retarget_grasp_pose(
            fused_xyz_base=fused, seed_top_xyz=seed, grasp6d=g6d,
            pregrasp_offset_m=0.062, oneshot_side_insertion_m=0.0,
            oneshot_z_down_limit_m=0.022, oneshot_z_up_limit_m=0.018,
            live_table_z_m=0.045, palm_drop_m=0.0, tip_drop_m=0.009,
            fingertip_clearance_m=0.005, oneshot_live_table_clear_m=0.009,
            raw_pregrasp_xyz=raw_pre,
            retarget_fwd_limit_m=0.020, retarget_bwd_limit_m=0.022,
        )
        self.assertTrue(geom["ok"], geom.get("reason"))
        self.assertAlmostEqual(geom["dfwd_m"], -0.022, places=9)
        self.assertAlmostEqual(geom["dy_m"], 0.004, places=9)
        # floor_z = 0.045 + max(0.009, 0.009+0.005+0.002) = 0.061
        self.assertAlmostEqual(geom["floor_z_m"], 0.061, places=9)
        self.assertAlmostEqual(geom["grasp6d_new"][2], 0.061, places=9)
        self.assertAlmostEqual(geom["grasp6d_new"][0], 0.40 - 0.022, places=9)
        dist = float(np.linalg.norm(
            np.asarray(geom["grasp6d_new"][:3]) - np.asarray(geom["pre6d_new"][:3])
        ))
        self.assertAlmostEqual(dist, 0.054, places=6)

        # 3. _make_c2_retarget_hook attaches last snapshot diagnostics on too_late
        ctrl = SimpleNamespace()
        diag = {}
        snap_wait = SimpleNamespace(
            converged=False, reject_reason="not_close_enough",
            n_used=0, n_raw=0, z_cam_min_m=0.25, std_xyz_m=np.array([0.001, 0.001, 0.001]),
        )
        hook = gf._make_c2_retarget_hook(
            ctrl, {}, seed_top_xyz=seed, grasp6d=g6d,
            snapshot_fn=lambda: snap_wait,
            retarget_cfg=parsed,
            pregrasp_offset_m=0.062, oneshot_side_insertion_m=0.015,
            oneshot_z_down_limit_m=0.022, oneshot_z_up_limit_m=0.018,
            palm_drop_m=0.0, tip_drop_m=0.0, fingertip_clearance_m=0.005,
            oneshot_live_table_clear_m=0.009, max_joint_vel=0.9,
            max_line_dev_m=0.004, diag=diag,
        )
        t_now = time.perf_counter()
        self.assertIsNone(hook(SimpleNamespace(end_time=lambda: t_now + 0.12), 1))
        self.assertIsNone(hook(SimpleNamespace(end_time=lambda: t_now + 0.02), 1))
        self.assertEqual(diag["reason"], "too_late")
        self.assertEqual(diag["last_snap_reason"], "not_close_enough")
        self.assertAlmostEqual(diag["last_z_min_m"], 0.25)


class MotionTraceSliceTests(unittest.TestCase):
    """Offline gate for MotionTrace.dump(..., since_t_mono=...) window slicing."""

    def test_dump_since_t_mono_slices_samples_and_realigns_marks(self):
        import tempfile
        from utils.motion_trace import MotionTrace, load_trace

        tr = MotionTrace(capacity_s=0.16, rate_hz=500.0, n=6)  # cap=80 -> test ring wrap too
        base_t = 100.0
        for k in range(110):  # wraps ring (110 > 80): keeps samples 30..109
            t_k = base_t + 0.002 * k
            tr.tick(t_k, 0.25)
            if k == 40:
                with tr._lock:
                    tr._marks.append({
                        "tick": tr._n, "t_mono": t_k, "t_wall": 1000.0 + t_k,
                        "label": "prev_g", "meta": {"g": 1},
                    })
            elif k == 75:
                with tr._lock:
                    tr._marks.append({
                        "tick": tr._n, "t_mono": t_k, "t_wall": 1000.0 + t_k,
                        "label": "cur_g_start", "meta": {"g": 2},
                    })
            elif k == 95:
                with tr._lock:
                    tr._marks.append({
                        "tick": tr._n, "t_mono": t_k, "t_wall": 1000.0 + t_k,
                        "label": "cur_g_mid", "meta": {"g": 2},
                    })

        # Add a boundary mark slightly after last sample to exercise upper clamp
        with tr._lock:
            tr._marks.append({
                "tick": tr._n, "t_mono": base_t + 0.002 * 120,
                "t_wall": 1000.0, "label": "cur_g_tail", "meta": {},
            })

        cutoff = base_t + 0.002 * 70
        with tempfile.TemporaryDirectory() as td:
            p_full = Path(td) / "full.npz"
            p_slice = Path(td) / "slice.npz"
            self.assertIsNotNone(tr.dump(p_full))
            self.assertIsNotNone(tr.dump(p_slice, since_t_mono=cutoff))

            full = load_trace(p_full)
            sl = load_trace(p_slice)

        # since_t_mono=None preserves original full ring
        self.assertEqual(len(full["t"]), 80)
        self.assertEqual(len(full["marks"]), 4)
        self.assertEqual(full["marks"][0]["label"], "prev_g")

        # since_t_mono strictly shrinks t/data and keeps only window marks
        self.assertEqual(len(sl["t"]), 40)
        self.assertEqual(sl["q_cmd"].shape[0], 40)
        self.assertLess(len(sl["t"]), len(full["t"]))
        self.assertGreaterEqual(float(sl["t"][0]), cutoff - 1e-9)

        labels = [m["label"] for m in sl["marks"]]
        self.assertEqual(labels, ["cur_g_start", "cur_g_mid", "cur_g_tail"])
        # Re-dump shouldn't have mutated internal mark ticks
        self.assertEqual(tr._marks[1]["tick"], 76)

        for m in sl["marks"]:
            tk = int(m["tick"])
            self.assertGreaterEqual(tk, 0)
            self.assertLess(tk, len(sl["t"]))
            if m["label"] != "cur_g_tail":
                self.assertAlmostEqual(float(sl["t"][tk]), float(m["t_mono"]), places=9)
            else:
                self.assertEqual(tk, len(sl["t"]) - 1)


if __name__ == "__main__":
    unittest.main()
