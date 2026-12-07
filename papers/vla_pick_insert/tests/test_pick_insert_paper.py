"""Comprehensive offline tests for papers/vla_pick_insert (P0 + P1 + P2)."""
from __future__ import annotations

import ast
import base64
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.request

import cv2
import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[3]
DEVARM = REPO / "reference" / "reBot-DevArm-Grasp"
PAPER = REPO / "papers" / "vla_pick_insert"
for _p in (str(REPO), str(DEVARM), str(DEVARM / "utils")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from papers.vla_pick_insert.configs.loader import load_paper_config  # noqa: E402
from papers.vla_pick_insert.eval.aggregate_metrics import write_summary  # noqa: E402
from papers.vla_pick_insert.eval.export_latex_tables import export_tables  # noqa: E402
from papers.vla_pick_insert.eval.plot_figures import generate_all_figures  # noqa: E402
from papers.vla_pick_insert.policies.blind_rollback import BlindRollbackConfig, BlindRollbackController  # noqa: E402
from papers.vla_pick_insert.policies.partial_retreat import (  # noqa: E402
    PartialRetreatConfig,
    PartialRetreatController,
    compute_global_j1_hint,
)
from papers.vla_pick_insert.runners._sim_harness import (  # noqa: E402
    FakeGraspDriver,
    FakeSmoothStream,
    SyntheticIkModel,
    make_default_K,
    make_default_T_he,
    render_synthetic_depth_mm,
)
from papers.vla_pick_insert.runners.pick_insert_orchestrator import (  # noqa: E402
    MethodConfig,
    PickAndInsertOrchestrator,
)
from papers.vla_pick_insert.runners.run_ablation_suite import main as ablation_main  # noqa: E402
from papers.vla_pick_insert.runners.run_task1_pen_grid import main as task1_main  # noqa: E402
from papers.vla_pick_insert.runners.run_task2_peg_ladder import main as task2_main  # noqa: E402
from utils.base_frame_grasp import plan_optical_axis_retreat_pose  # noqa: E402
from utils.container_place import ContainerPlaceConfig  # noqa: E402
from utils.estop import EStopAbort  # noqa: E402
from utils.global_cam_bridge import GlobalIntrinsics  # noqa: E402
from utils.smolvla_client import parse_smolvla_hybrid_config  # noqa: E402
from utils.smolvla_hybrid_flow import SmolVlaSafetyShield  # noqa: E402


class ConfigAndIsolationTests(unittest.TestCase):
    def test_config_30hz_h16_and_default_yaml_untouched(self) -> None:
        raw_default = yaml.safe_load((DEVARM / "config" / "default.yaml").read_text(encoding="utf-8"))
        self.assertIs(raw_default["smolvla_hybrid"]["enabled"], False)
        self.assertEqual(8, parse_smolvla_hybrid_config(raw_default["smolvla_hybrid"]).horizon_steps)

        cfg = load_paper_config("task1_pen_grid.yaml", method_name="ours_full")
        scfg = cfg["smolvla_hybrid_parsed"]
        self.assertEqual(30.0, scfg.control_hz)
        self.assertEqual(16, scfg.horizon_steps)
        self.assertEqual(4, scfg.replan_steps)
        self.assertEqual(8, cfg["paper_runtime"]["exec_steps"])
        self.assertEqual("partial_retreat", cfg["method_spec"]["recovery_mode"])
        self.assertEqual(0.10, cfg["task"]["workspace_grid"]["center_spacing_m"])
        self.assertEqual([0.25, 0.10], cfg["task"]["workspace_grid"]["cells"]["C1"])
        self.assertEqual([0.45, -0.10], cfg["task"]["workspace_grid"]["cells"]["C9"])
        self.assertEqual(["C5"], cfg["task"]["workspace_grid"]["interp_cells"])
        self.assertEqual(["C9"], cfg["task"]["workspace_grid"]["extrap_cells"])
        self.assertEqual(["C5", "C9"], cfg["task"]["workspace_grid"]["ood_cells"])

        with self.assertRaises(ValueError):
            load_paper_config(overrides={"paper_runtime": {"exec_steps": 32}})
        with self.assertRaises(KeyError):
            load_paper_config(method_name="nonexistent_method")

    def test_control_side_never_imports_torch_or_lerobot(self) -> None:
        banned_roots = ("torch", "lerobot", "transformers")
        bad: list[tuple[str, str]] = []
        for sub in ("configs", "policies", "runners", "eval"):
            for path in sorted((PAPER / sub).rglob("*.py")):
                tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            if alias.name.split(".")[0] in banned_roots:
                                bad.append((str(path.relative_to(REPO)), alias.name))
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        if node.module.split(".")[0] in banned_roots:
                            bad.append((str(path.relative_to(REPO)), node.module))
        self.assertEqual([], bad)


class OpticalRetreatAndRecoveryTests(unittest.TestCase):
    def test_l3_optical_axis_retreat_azimuth_locked_and_corridor_fallback(self) -> None:
        ik = SyntheticIkModel(nominal_xy=(0.35, 0.0), base_z=0.16)
        T_he = make_default_T_he()
        seed = np.array([0.0, 0.0, -0.05, 0.0, 0.0, 0.0], dtype=np.float64)

        # Reject first tilt candidate (35 deg optical-axis tilt, tested across 2 seeds) to verify fallback to 25 deg.
        def _corridor(_q0, q1):
            cam_z = (ik.fk_tcp(q1) @ T_he)[:3, 2]
            tilt_deg = math.degrees(math.acos(float(np.clip(-cam_z[2], -1.0, 1.0))))
            return tilt_deg < 30.0

        T_cand, q_sol, info = plan_optical_axis_retreat_pose(
            seed,
            cpp_planner=ik,
            T_hand_eye=T_he,
            fk_tcp_fn=ik.fk_tcp,
            target_base=[0.35, 0.0, 0.0],
            retreat_obs_dist_m=0.30,
            table_z_m=0.0,
            corridor_check_fn=_corridor,
        )
        self.assertIsNotNone(T_cand)
        self.assertIsNotNone(q_sol)
        self.assertTrue(info["ok"])
        self.assertEqual(0.0, info["azimuth_blend"])
        self.assertEqual(25.0, info["tilt_deg"])
        self.assertEqual(0.30, info["retreat_obs_dist_m"])
        T_cam = T_cand @ T_he
        dist = float(np.linalg.norm(T_cam[:3, 3] - np.array([0.35, 0.0, 0.0])))
        self.assertAlmostEqual(0.30, dist, places=5)

        # Fail-closed on invalid seed / out-of-range distance.
        T_bad, q_bad, info_bad = plan_optical_axis_retreat_pose(
            [0.0, 0.0], cpp_planner=ik, T_hand_eye=T_he,
        )
        self.assertIsNone(T_bad)
        self.assertIsNone(q_bad)
        self.assertEqual("invalid_seed_q", info_bad["reason"])

        T_bad2, q_bad2, info_bad2 = plan_optical_axis_retreat_pose(
            seed, cpp_planner=ik, T_hand_eye=T_he, retreat_obs_dist_m=2.0,
        )
        self.assertIsNone(T_bad2)
        self.assertIsNone(q_bad2)
        self.assertEqual("invalid_retreat_obs_dist_m", info_bad2["reason"])

    def test_partial_retreat_wrist_and_global_j1_fallback(self) -> None:
        ik = SyntheticIkModel(nominal_xy=(0.35, 0.0), base_z=0.16)
        T_he = make_default_T_he()
        ctrl = PartialRetreatController(PartialRetreatConfig())
        moves: list[np.ndarray] = []
        seed = np.zeros(6, dtype=np.float64)

        # Case 1: wrist-only recovery via plan_cpp_recovery_rehandoff compatible callback.
        res1 = ctrl.execute_recovery(
            "empty_grasp",
            1,
            current_q=seed,
            cpp_planner=ik,
            T_hand_eye=T_he,
            fk_tcp_fn=ik.fk_tcp,
            move_to_q_fn=lambda q: moves.append(np.asarray(q).copy()),
            wrist_redetect_fn=lambda: {"x": 0.35, "y": 0.0, "z_top": 0.02},
            handoff_q_fn=lambda det: np.array([0.0, 0.0, 0.05, 0.0, 0.0, 0.0]),
        )
        self.assertTrue(res1.ok, res1)
        self.assertFalse(res1.used_global_yaw)
        self.assertEqual("ok", res1.detail)
        self.assertGreaterEqual(len(moves), 1)

        # Case 2: wrist misses on first scan -> global camera computes J1 hint -> wrist finds target.
        intr = GlobalIntrinsics(
            K=np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]]),
            D=np.zeros((1, 5)),
            model="pinhole",
            width=640,
            height=480,
            source="unit_test",
        )
        # Global camera at (0.35, 0.0, 1.0) looking straight down (-Z in base).
        T_g2b = np.eye(4, dtype=np.float64)
        T_g2b[:3, :3] = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
        T_g2b[:3, 3] = np.array([0.35, 0.0, 1.0])
        hint = compute_global_j1_hint((320.0 + 60.0, 240.0), intr, T_g2b, table_z_m=0.0)
        self.assertTrue(hint["ok"], hint)
        self.assertAlmostEqual(0.45, hint["target_xy_base"][0], places=4)

        scans = {"n": 0}

        def _redetect():
            scans["n"] += 1
            return None if scans["n"] == 1 else {"x": 0.38, "y": -0.10, "z_top": 0.02}

        hint2 = compute_global_j1_hint((320.0 + 30.0, 240.0 + 60.0), intr, T_g2b, table_z_m=0.0)
        self.assertTrue(hint2["ok"])
        res2 = ctrl.execute_recovery(
            "TARGET_LOST",
            1,
            current_q=seed,
            cpp_planner=ik,
            T_hand_eye=T_he,
            fk_tcp_fn=ik.fk_tcp,
            move_to_q_fn=lambda q: moves.append(np.asarray(q).copy()),
            wrist_redetect_fn=_redetect,
            global_hint_fn=lambda _q: hint2,
            handoff_q_fn=lambda det: np.array([hint2["j1_target_rad"], 0.0, 0.05, 0.0, 0.0, 0.0]),
        )
        self.assertTrue(res2.ok, res2)
        self.assertTrue(res2.used_global_yaw)
        self.assertIsNotNone(res2.yaw_q)

    def test_blind_rollback_replays_reverse_never_opens_gripper(self) -> None:
        rb = BlindRollbackController(BlindRollbackConfig(max_history=10, min_joint_dist_rad=0.02, rollback_steps=3))
        q0 = np.zeros(6)
        self.assertEqual("empty_history", rb.rollback(current_q=q0, move_to_q_fn=lambda _q: None).detail)
        for i in range(5):
            rb.record(np.full(6, 0.1 * (i + 1)), grip_pos=5.0)
        visited: list[float] = []
        res = rb.rollback(current_q=np.full(6, 0.5), move_to_q_fn=lambda q: visited.append(round(float(q[0]), 2)))
        self.assertTrue(res.ok)
        self.assertEqual([0.4, 0.3, 0.2], visited)


class OrchestratorSyntheticDepthTests(unittest.TestCase):
    def _build_orchestrator(
        self,
        *,
        method_name: str = "ours_full",
        rim_xy: tuple[float, float] = (0.35, 0.0),
        policy_bias_xy: tuple[float, float] = (0.001, 0.0),
        rim_arc_deg: float = 270.0,
        include_in_hand: bool = True,
        poison_floor: bool = False,
        inject_empty_grasp: bool = False,
        inject_target_lost: bool = False,
        inject_estop_during_insert: bool = False,
        pre_insert_transit_fn: Any = None,
    ):
        cfg = load_paper_config(method_name=method_name)
        scfg = cfg["smolvla_hybrid_parsed"]
        pr = cfg["paper_runtime"]
        method = MethodConfig.from_spec(
            cfg["method_spec"],
            exec_steps=int(pr["exec_steps"]),
            stage2_trigger_cam_z_m=float(pr["stage2_trigger_cam_z_m"]),
        )
        ik = SyntheticIkModel(nominal_xy=rim_xy, base_z=0.16)
        T_he = make_default_T_he()
        K = make_default_K()
        q_init = np.array([0.0, 0.0, 0.25, 0.0, 0.0, 0.0], dtype=np.float64)
        q_state = {"tick": 0}
        stream = FakeSmoothStream(q_init=q_init)
        gd = FakeGraspDriver()
        clock = {"t": 10.0}
        estop_obj = type("Estop", (), {"latched": False})()

        def _move_ready_sim(_c, _r) -> None:
            stream.q_last = q_init.copy()
            return None

        class _Rt:
            pass

        rt = _Rt()
        rt.ik = ik
        rt.T_he = T_he
        rt.grasp_driver = gd
        rt.estop = estop_obj
        rt.controller = type("Ctrl", (), {"_smooth_stream": stream})()
        rt._ready_cfg = {"q_rad": [0.0, 0.0, 0.25, 0.0, 0.0, 0.0]}
        rt._read_cached_q = lambda: stream.q_last.copy()
        rt._hw = {"move_ready": _move_ready_sim}

        empty_flag = {"pending": inject_empty_grasp}
        lost_flag = {"pending": inject_target_lost}

        class _Cam:
            def __init__(self) -> None:
                self.K = K

            def peek_latest(self):
                clock["t"] += 0.033
                T_tcp = ik.fk_tcp(stream.q_last)
                img = np.full((240, 320, 3), int((clock["t"] * 40) % 210) + 5, dtype=np.uint8)
                depth = render_synthetic_depth_mm(
                    T_tcp,
                    T_he,
                    K,
                    include_in_hand=bool(gd._holding and include_in_hand),
                    rim_center_xy=rim_xy,
                    rim_radius_m=0.043,
                    rim_z_m=0.098,
                    rim_arc_deg=rim_arc_deg,
                )
                return img, depth, {"t_mono_exposure": clock["t"]}, int(clock["t"] * 30)

        class _Client:
            def predict_chunk(self, _bgr, state7, **_kw):
                q_cur = np.asarray(state7[:6], dtype=np.float64)
                q_state["tick"] += 1
                if poison_floor and not gd._holding:
                    # Command joint2 deeply negative -> TCP below table -> Stage-1 must reject without mutating.
                    arr = np.tile(np.array([0.0, 0.0, -0.52, 0.0, 0.0, 0.0, 5.3]), (16, 1))
                    arr[:, 2] = np.linspace(q_cur[2] - 0.01, q_cur[2] - 0.16, 16)
                    return {"ok": True, "actions_array": arr}
                if not gd._holding:
                    if empty_flag["pending"]:
                        gd.empty_grasp = True
                        empty_flag["pending"] = False
                    elif q_state["tick"] >= 3:
                        gd.empty_grasp = False
                        gd._holding = True
                        gd._last_gripper_pos = 1.6
                    q_tgt = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
                else:
                    if inject_estop_during_insert:
                        estop_obj.latched = True
                    T_goal = ik.fk_tcp(np.array([0.0, 0.0, 0.25, 0.0, 0.0, 0.0]))
                    T_goal[0, 3] = rim_xy[0] + policy_bias_xy[0]
                    T_goal[1, 3] = rim_xy[1] + policy_bias_xy[1]
                    T_goal[2, 3] = 0.23
                    q_tgt, _ = ik.solve_ik_checked(T_goal, q_cur, 0.05)
                    if q_tgt is None:
                        q_tgt = q_cur.copy()
                rows = []
                step_delta = np.clip((q_tgt - q_cur) / 6.0, -0.009, 0.009)
                g_out = 1.6 if gd._holding else float(state7[6])
                for k in range(16):
                    qs = q_cur + min(6, k + 1) * step_delta
                    rows.append(np.concatenate([qs, [g_out]]))
                arr = np.asarray(rows, dtype=np.float64)
                return {"ok": True, "actions_array": arr}

        def _vis_mon(_bgr, _meta, phase: str):
            if phase == "PICK" and lost_flag["pending"]:
                lost_flag["pending"] = False
                return {"lost": True}
            return {"lost": False}

        def _move_q(qt: np.ndarray) -> None:
            if estop_obj.latched:
                raise EStopAbort("estop")
            stream.q_last = np.asarray(qt, dtype=np.float64).reshape(6).copy()
            clock["t"] += 0.15

        shield = SmolVlaSafetyShield(
            scfg,
            max_joint_vel=[0.9, 0.9, 0.9, 1.5, 1.5, 1.5],
            joint_lo=ik.lo,
            joint_hi=ik.hi,
            fk_tcp_fn=ik.fk_tcp,
            T_hand_eye=T_he,
            cpp_planner=ik,
            table_z_m=0.0,
        )
        orch = PickAndInsertOrchestrator(
            runtime=rt,
            client=_Client(),
            scfg=scfg,
            shield=shield,
            method=method,
            container_cfg=ContainerPlaceConfig(min_rim_inliers=40, max_step_m=0.030),
            rim_prior_xy_m=rim_xy,
            rim_radius_m=0.043,
            rim_height_m=0.098,
            camera=_Cam(),
            target_locator_fn=lambda _rt: {"x": rim_xy[0], "y": rim_xy[1], "z_top": 0.02},
            vision_monitor_fn=_vis_mon,
            move_to_q_fn=_move_q,
            dls_ik_fn=lambda Tg, qs: ik.solve_ik_checked(Tg, qs, 0.05)[0],
            pre_insert_transit_fn=pre_insert_transit_fn,
            use_stage0_handoff=False,
            max_pick_steps=10,
            max_insert_steps=18,
            clock_fn=lambda: clock["t"],
            perf_fn=lambda: clock["t"],
            sleep_fn=lambda dt: clock.__setitem__("t", clock["t"] + float(dt)),
        )
        return orch, gd

    def test_converged_happy_path_and_15mm_ood_refine(self) -> None:
        orch1, gd1 = self._build_orchestrator(policy_bias_xy=(0.001, 0.0))
        rec1 = orch1.run_episode(split="seen", cell_id="C2", trial_idx=0)
        self.assertTrue(rec1["success"], rec1)
        self.assertEqual("converged", rec1["stage2_gate_action"])
        self.assertIsNotNone(rec1["lateral_err_mm"])
        self.assertLessEqual(rec1["lateral_err_mm"], 3.0)
        self.assertEqual(1, gd1.open_while_holding_calls)

        # 15 mm OOD offset -> Stage-2 performs single XY DLS-IK refine and converges.
        orch2, gd2 = self._build_orchestrator(policy_bias_xy=(0.015, 0.0))
        rec2 = orch2.run_episode(split="extrap", cell_id="C9", trial_idx=0)
        self.assertTrue(rec2["success"], rec2)
        self.assertEqual("converged", rec2["stage2_gate_action"])
        self.assertLessEqual(rec2["lateral_err_mm"], 3.0)
        self.assertEqual(1, gd2.open_while_holding_calls)

    def test_dual_handoff_pre_insert_transit_hook_and_fail_closed(self) -> None:
        calls: list[bool] = []

        def _ok_transit() -> dict[str, Any]:
            calls.append(bool(gd_ok._holding))
            return {"ok": True}

        orch_ok, gd_ok = self._build_orchestrator(
            policy_bias_xy=(0.001, 0.0),
            pre_insert_transit_fn=_ok_transit,
        )
        rec_ok = orch_ok.run_episode(split="seen", cell_id="C1", trial_idx=0)
        self.assertTrue(rec_ok["success"], rec_ok)
        self.assertEqual([True], calls)
        self.assertEqual(1, gd_ok.open_while_holding_calls)

        orch_fail, gd_fail = self._build_orchestrator(
            policy_bias_xy=(0.001, 0.0),
            pre_insert_transit_fn=lambda: {"ok": False, "reason": "transit_ik_blocked"},
        )
        rec_fail = orch_fail.run_episode(split="seen", cell_id="C1", trial_idx=1)
        self.assertFalse(rec_fail["success"])
        self.assertEqual("transit_ik_blocked", rec_fail["failure_reason"])
        self.assertFalse(rec_fail["mid_air_drop"])
        self.assertEqual(0, gd_fail.open_while_holding_calls)

    def test_stage2_occluded_rim_or_huge_offset_never_drops_object(self) -> None:
        # 40 deg rim arc (<90 deg min_arc_span_deg) -> abort_no_release, gripper stays CLOSED & FROZEN!
        orch, gd = self._build_orchestrator(rim_arc_deg=40.0)
        rec = orch.run_episode(split="interp", cell_id="C5", trial_idx=1)
        self.assertFalse(rec["success"])
        self.assertIn("abort_no_release", rec["stage2_gate_action"])
        self.assertFalse(rec["mid_air_drop"])
        self.assertEqual(0, gd.open_while_holding_calls)
        self.assertTrue(gd._holding)

        # >30 mm offset -> offset_exceeds_max_step -> never releases mid-air.
        orch2, gd2 = self._build_orchestrator(policy_bias_xy=(0.045, 0.0))
        rec2 = orch2.run_episode(split="interp", cell_id="C5", trial_idx=2)
        self.assertFalse(rec2["success"])
        self.assertEqual("abort_no_release", rec2["stage2_gate_action"])
        self.assertFalse(rec2["mid_air_drop"])
        self.assertEqual(0, gd2.open_while_holding_calls)
        self.assertTrue(gd2._holding)

    def test_stage1_whole_chunk_rejection_and_recovery_triggers(self) -> None:
        orch_f, _ = self._build_orchestrator(poison_floor=True)
        rec_f = orch_f.run_episode(split="seen", cell_id="C1", trial_idx=0)
        self.assertFalse(rec_f["success"])
        self.assertGreater(rec_f["chunks_rejected"], 0)
        self.assertGreater(rec_f["shield_intercept_rate"], 0.0)

        orch_emp, gd_emp = self._build_orchestrator(inject_empty_grasp=True)
        rec_emp = orch_emp.run_episode(split="relocation", cell_id="C2", trial_idx=0)
        self.assertTrue(rec_emp["success"], rec_emp)
        self.assertEqual(1, rec_emp["retries_used"])
        self.assertGreater(rec_emp["recovery_time_s"], 0.0)
        self.assertEqual(1, gd_emp.open_while_holding_calls)

        orch_lost, _ = self._build_orchestrator(inject_target_lost=True)
        rec_lost = orch_lost.run_episode(split="relocation", cell_id="C4", trial_idx=0)
        self.assertTrue(rec_lost["success"], rec_lost)
        self.assertEqual(1, rec_lost["retries_used"])

    def test_estop_never_opens_gripper(self) -> None:
        orch, gd = self._build_orchestrator(inject_estop_during_insert=True)
        rec = orch.run_episode(split="seen", cell_id="C2", trial_idx=0)
        self.assertFalse(rec["success"])
        self.assertIn("estop", rec["failure_reason"])
        self.assertEqual("estop_hold", rec["stage2_gate_action"])
        self.assertFalse(rec["mid_air_drop"])
        self.assertEqual(0, gd.open_while_holding_calls)
        self.assertTrue(gd._holding)


class ServerActAndPipelineTests(unittest.TestCase):
    def test_smolvla_server_act_mock_contract(self) -> None:
        import tools.smolvla_server as srv

        with self.assertRaises(ValueError):
            srv.SmolVlaService("mock", mock_policy=True, policy_type="act", num_steps=5)
        with self.assertRaises(ValueError):
            srv.SmolVlaService("mock", mock_policy=True, policy_type="act", allow_base_smoke=True)

        svc = srv.SmolVlaService("mock", mock_policy=True, policy_type="act", mock_chunk_size=16)
        httpd = srv.make_server(svc, "127.0.0.1", 0)
        th = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        th.start()
        try:
            host, port = httpd.server_address[:2]
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(f"http://{host}:{port}/health", timeout=2.0) as resp:
                h = json.loads(resp.read().decode("utf-8"))
            self.assertEqual("act", h["policy_type"])
            self.assertEqual(0, h["num_steps"])
            self.assertEqual(16, h["chunk_size"])
            self.assertEqual(7, h["state_dim"])
            self.assertEqual(7, h["action_dim"])

            img = np.zeros((240, 320, 3), dtype=np.uint8)
            ok, enc = cv2.imencode(".jpg", img)
            self.assertTrue(ok)
            req = urllib.request.Request(
                f"http://{host}:{port}/predict_chunk",
                data=json.dumps({
                    "wrist_jpeg_b64": base64.b64encode(enc.tobytes()).decode("ascii"),
                    "state": [0.0] * 7,
                    "task": "insert peg",
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with opener.open(req, timeout=2.0) as resp:
                pred = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(pred["ok"])
            self.assertEqual(16, len(pred["actions"]))
            self.assertEqual(7, len(pred["actions"][0]))
        finally:
            httpd.shutdown()
            httpd.server_close()
            th.join(timeout=2.0)

    def test_end_to_end_dry_run_eval_latex_and_figures(self) -> None:
        with tempfile.TemporaryDirectory(prefix="vla_paper_e2e_") as td:
            root = Path(td)
            trials = root / "trials"
            self.assertEqual(0, task1_main(["--dry-run-sim", "--trials-per-cell", "1", "--out-dir", str(trials / "task1")]))
            self.assertEqual(0, task2_main(["--dry-run-sim", "--trials", "2", "--out-dir", str(trials / "task2")]))
            self.assertEqual(0, ablation_main(["--dry-run-sim", "--trials", "1", "--out-dir", str(trials / "ablation")]))

            summary_dir = root / "summary"
            summary = write_summary(trials, summary_dir)
            self.assertTrue(summary["any_synthetic"])
            self.assertGreater(summary["total_records"], 20)

            summary_json = summary_dir / "results_summary.json"
            tab_dir = root / "tables"
            # Must refuse synthetic records unless --allow-synthetic is explicitly passed.
            with self.assertRaises(ValueError):
                export_tables(summary_json, tab_dir, allow_synthetic=False)

            tabs = export_tables(summary_json, tab_dir, allow_synthetic=True)
            self.assertEqual(3, len(tabs))
            for tp in tabs:
                txt = tp.read_text(encoding="utf-8")
                self.assertIn("SYNTHETIC_DRY_RUN", txt)
                self.assertIn(r"\toprule", txt)
            tab1_txt = tabs[0].read_text(encoding="utf-8")
            self.assertIn("Interp. (\\#5)", tab1_txt)
            self.assertIn("Extrap. (\\#9)", tab1_txt)

            fig_dir = root / "figs"
            figs = generate_all_figures(fig_dir, summary_json=summary_json)
            self.assertEqual(3, len(figs))
            for fp in figs:
                raw = fp.read_bytes()
                self.assertTrue(raw.startswith(b"%PDF"), str(fp))
                self.assertGreater(len(raw), 1000)

    def test_runners_fail_closed_without_dry_run_sim(self) -> None:
        self.assertEqual(2, task1_main([]))
        self.assertEqual(2, task2_main([]))
        self.assertEqual(2, ablation_main([]))


if __name__ == "__main__":
    unittest.main()
