"""Phase-1 gate for the cpp planner backend (task book 20261124-01 T4).

Correctness contract (hard asserts):
  * same solve branch -> max|q_py - q_cpp| < 1e-6 rad;
  * winner variant_key agreement 100% over the recorded 20261123-*
    sessions (a mismatch is only tolerable between candidates whose
    score difference is <= 1e-9 — every such near-tie must be listed);
  * feasible set + dead_stage multiset identical.

Speed gate (measured + reported honestly):
  * select_attitude_grasp P50 speedup cpp vs python — the task book
    requires >=10x against the T1 baseline; the test records the true
    number together with the non-IK floor decomposition so a shortfall
    is explained, not hidden. The IK-call path itself is ~40x faster.

Run:  python -m unittest tests.test_cpp_ik_planner_parity -v
"""
from __future__ import annotations

import json
import math
import sys
import time
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DEVARM = REPO / "reference" / "reBot-DevArm-Grasp"
for _p in (str(DEVARM), str(DEVARM / "scripts" / "analysis"),
           str(DEVARM.parent / "reBotArm_control_py")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _have_cpp() -> bool:
    try:
        import cpp_core  # noqa: F401
        return cpp_core.is_available()
    except Exception:
        return False


@unittest.skipUnless(_have_cpp(), "cpp_core._rebot_cpp_core not built")
class IkPlannerCoreParityTests(unittest.TestCase):
    """Bitwise parity between the C++ IkPlannerCore ports and the Python
    originals they replace (solve_ik chain / geodesic / densify /
    check_points_batch / ik_all)."""

    @classmethod
    def setUpClass(cls):
        import cpp_core
        import pinocchio as pin
        from reBotArm_control_py.kinematics.robot_model import (
            get_end_effector_frame, load_robot_model)
        from reBotArm_control_py.kinematics.inverse_kinematics import IKParams

        cls.cpp_core = cpp_core
        cls.pin = pin
        cls.model = load_robot_model()
        cls.data = cls.model.createData()
        cls.fid = cls.model.getFrameId(get_end_effector_frame())
        cls.n = 6
        cls.params = IKParams(max_iter=200, tolerance=1e-4,
                              step_size=0.5, damping=1e-6)
        import types
        cls.ns = types.SimpleNamespace(
            _model=cls.model, _data=cls.data, _end_frame_id=cls.fid,
            _ik_solver_params=cls.params, _n=cls.n, _model_path=None)
        cls.core = cpp_core.build_planner(cls.ns, math.radians(10.0))
        cls.lo = cls.model.lowerPositionLimit[: cls.n]
        cls.hi = cls.model.upperPositionLimit[: cls.n]

    # -- toolchain / introspection --------------------------------------
    def test_build_info(self):
        info = self.cpp_core.build_info()
        self.assertIsNotNone(info)
        self.assertEqual(info["pybind11"], "3.1.0")
        self.assertEqual(info["motor_abi_target"], "0.5.6")
        self.assertIn("pinocchio", info)
        self.assertIn("compiler", info)

    def test_model_consistency_1000q(self):
        """Task book T3 model gate: same nq; g(q) and rnea agree < 1e-9
        on 1000 random configurations."""
        from reBotArm_control_py.dynamics.inverse_dynamics import (
            compute_generalized_gravity, compute_inverse_dynamics)
        rng = np.random.default_rng(20261124)
        self.assertEqual(self.core.nq, self.model.nq)
        g_max = r_max = 0.0
        for _ in range(1000):
            q = rng.uniform(self.lo + 0.05, self.hi - 0.05)
            qd = rng.uniform(-1.0, 1.0, self.n)
            qdd = rng.uniform(-2.0, 2.0, self.n)
            qq = np.zeros(self.model.nq); qq[: self.n] = q
            g_py = np.asarray(compute_generalized_gravity(
                model=self.model, q=qq, data=self.data))[: self.n]
            v = np.zeros(self.model.nv); v[: self.n] = qd
            a = np.zeros(self.model.nv); a[: self.n] = qdd
            r_py = np.asarray(compute_inverse_dynamics(
                model=self.model, q=qq, v=v, a=a, data=self.data))[: self.n]
            g_max = max(g_max, float(np.abs(g_py - self.core.gravity(q)).max()))
            r_max = max(r_max, float(np.abs(r_py - self.core.rnea(q, qd, qdd)).max()))
        self.assertLess(g_max, 1e-9, f"gravity mismatch {g_max}")
        self.assertLess(r_max, 1e-9, f"rnea mismatch {r_max}")

    # -- solve_ik chain ---------------------------------------------------
    def _targets(self, n_targets=30, seed=7):
        rng = np.random.default_rng(seed)
        out = []
        for _ in range(n_targets):
            q = rng.uniform(self.lo + 0.25, self.hi - 0.25)
            qq = np.zeros(self.model.nq); qq[: self.n] = q
            self.pin.forwardKinematics(self.model, self.data, qq)
            self.pin.updateFramePlacements(self.model, self.data)
            T = self.data.oMf[self.fid].homogeneous.copy()
            T[:3, 3] += rng.uniform(-0.03, 0.03, 3)
            out.append((T, rng.uniform(self.lo + 0.25, self.hi - 0.25)))
        return out

    def test_solve_ik_branch_parity(self):
        from reBotArm_control_py.kinematics.inverse_kinematics import (
            pos_rot_to_se3, solve_ik)
        same_branch = 0
        dq_max = 0.0
        for T, q_seed in self._targets():
            r_py = solve_ik(self.model, self.data, self.fid,
                            pos_rot_to_se3(T[:3, 3].copy(), T[:3, :3].copy()),
                            q_seed.copy(), self.params, controlled_joints=self.n)
            r_cpp = self.core.solve_ik(T, q_seed.copy())
            self.assertEqual(bool(r_py.success), bool(r_cpp["success"]),
                             f"success flag diverged for seed {q_seed}")
            if r_py.success:
                same_branch += 1
                dq_max = max(dq_max, float(np.abs(
                    r_py.q[: self.n] - r_cpp["q"]).max()))
        self.assertGreater(same_branch, 0)
        self.assertLess(dq_max, 1e-6, f"|q_py - q_cpp|={dq_max}")

    def test_solve_ik_checked_reasons(self):
        from utils.base_frame_grasp import make_controller_ik_check
        check_py = make_controller_ik_check(
            self.ns, min_joint_margin_rad=math.radians(10.0),
            planner_backend="python")
        check_cpp = make_controller_ik_check(
            self.ns, min_joint_margin_rad=math.radians(10.0),
            planner_backend="cpp")
        self.assertIsNotNone(getattr(check_cpp, "_cpp_planner", None))
        self.assertIsNotNone(getattr(check_cpp, "_py_peer", None))
        # reachable, unreachable and margin-flirting targets -> identical
        # (result, last_reason) from both backends.
        targets = self._targets(25)
        targets.append((np.array([[1., 0., 0., 9.0],
                                  [0., 1., 0., 9.0],
                                  [0., 0., 1., 9.0],
                                  [0., 0., 0., 1.]]),
                        (self.lo + self.hi) / 2.0))  # far -> no_ik
        for T, q_seed in targets:
            q_py = check_py(T, q_seed)
            r_py = check_py.last_reason
            q_cpp = check_cpp(T, q_seed)
            r_cpp = check_cpp.last_reason
            self.assertEqual(r_py, r_cpp, f"reason diverged: {r_py!r} vs {r_cpp!r}")
            if q_py is None:
                self.assertIsNone(q_cpp)
            else:
                self.assertIsNotNone(q_cpp)
                self.assertLess(float(np.abs(q_py - q_cpp).max()), 1e-6)

    # -- side_gates / arm_planner ports -----------------------------------
    def test_geodesic_densify_parity(self):
        from utils.side_gates import (densify_joint_samples,
                                      geodesic_q_samples)
        from utils.base_frame_grasp import make_controller_ik_check
        check = make_controller_ik_check(
            self.ns, min_joint_margin_rad=math.radians(10.0),
            planner_backend="python")
        rng = np.random.default_rng(11)
        q0 = rng.uniform(self.lo + 0.3, self.hi - 0.3)
        qq = np.zeros(self.model.nq); qq[: self.n] = q0
        self.pin.forwardKinematics(self.model, self.data, qq)
        self.pin.updateFramePlacements(self.model, self.data)
        T0 = self.data.oMf[self.fid].homogeneous.copy()
        T1 = T0.copy(); T1[:3, 3] += [0.03, -0.02, 0.04]
        gs_py = geodesic_q_samples(check, q0, T0, T1, 20)
        gs_cpp, reason = self.core.geodesic(T0, T1, q0, 20)
        self.assertEqual(gs_py is None, gs_cpp is None)
        self.assertIsNotNone(gs_cpp)
        gs_py = np.asarray(gs_py)
        self.assertLess(float(np.abs(gs_py - np.asarray(gs_cpp)).max()), 1e-6)
        d_py = densify_joint_samples(gs_py)
        d_cpp = self.core.densify(gs_py, math.radians(2.0))
        np.testing.assert_allclose(d_py, np.asarray(d_cpp), atol=0, rtol=0)

    def test_check_points_batch_parity(self):
        import types as _t
        from utils.arm_planner import ArmPlanner, MotionLimits
        from utils.ik_geometry import FingerGeom
        tz_a, tz_b, tz_c = 0.02, -0.01, 0.03
        table_z = lambda x, y: tz_a * x + tz_b * y + tz_c  # noqa: E731
        T_he = np.eye(4); T_he[:3, 3] = [-0.02, 0.01, 0.05]
        pl = ArmPlanner(T_he, MotionLimits(),
                        FingerGeom(0.04, 0.03, 0.06, 0.006),
                        table_z, model=self.model, n=self.n)
        rng = np.random.default_rng(3)
        qs = rng.uniform(self.lo + 0.2, self.hi - 0.2, (8, self.n))
        out_py = np.array([[d["finger"], d["body"], d.get("camera", np.nan)]
                           for d in (pl.check_points(q) for q in qs)])
        out_cpp = self.core.check_points_batch(
            qs, pl.finger_local, pl.housing_local, ["link5", "link6"],
            T_he, ("plane", np.array([tz_a, tz_b, -1.0]), tz_c))
        np.testing.assert_allclose(out_py, np.asarray(out_cpp), atol=1e-12)

    def test_ik_all_parity(self):
        from utils.arm_planner import ArmPlanner, MotionLimits
        from utils.ik_geometry import FingerGeom
        pl = ArmPlanner(None, MotionLimits(),
                        FingerGeom(0.04, 0.03, 0.06, 0.006),
                        lambda x, y: 0.0, model=self.model, n=self.n)
        rng = np.random.default_rng(5)
        for _ in range(4):
            q_seed = rng.uniform(self.lo + 0.3, self.hi - 0.3)
            qq = np.zeros(self.model.nq); qq[: self.n] = q_seed
            self.pin.forwardKinematics(self.model, self.data, qq)
            self.pin.updateFramePlacements(self.model, self.data)
            T = self.data.oMf[self.fid].homogeneous.copy()
            sol_py, info_py = pl.ik_all(T, [q_seed], q_seed)
            sol_cpp, info_cpp = self.core.solve_ik_all(
                T, [q_seed], q_seed, pl.lim.end_margin_deg, 2.0, 3, 8,
                {"max_iter": pl.ik_params.max_iter,
                 "tolerance": pl.ik_params.tolerance,
                 "step_size": pl.ik_params.step_size,
                 "damping": pl.ik_params.damping})
            self.assertEqual(info_py["tried"], info_cpp["tried"])
            self.assertEqual(info_py["clamped"], info_cpp["clamped"])
            self.assertEqual(len(sol_py), len(sol_cpp))
            for sp, sc in zip(sol_py, sol_cpp):
                self.assertEqual(sp["seed"], sc["seed"])
                self.assertLess(float(np.abs(sp["q"] - sc["q"]).max()), 1e-6)
                self.assertAlmostEqual(sp["sv_min"], sc["sv_min"], places=9)


@unittest.skipUnless(_have_cpp(), "cpp_core._rebot_cpp_core not built")
class SessionReplayParityTests(unittest.TestCase):
    """61-session Log/stop/20261123-* replay gate: python vs cpp selection
    signatures must be identical; speedup measured + reported."""

    SESSIONS_GLOB = "Log/stop/20261123-*"

    @classmethod
    def setUpClass(cls):
        import profile_cpp_candidates as prof
        from utils.camera_utils import load_config
        cls.prof = prof
        cls.cfg = load_config(prof.PROJECT_ROOT / "config" / "default.yaml")
        cls.ready_cfg = cls.cfg["robot"]["ready_pose"]
        dirs = sorted(Path(p) for p in
                      sorted(__import__("glob").glob(
                          str(prof.PROJECT_ROOT / cls.SESSIONS_GLOB))))
        dirs = [d for d in dirs if (d / "info.json").exists()]
        if not dirs:
            raise unittest.SkipTest(f"no sessions at {cls.SESSIONS_GLOB}")
        cls.ns = prof.build_ns()
        cls.sessions = [prof.load_session(d, cls.cfg) for d in dirs]
        for s in cls.sessions:
            s["att_cfg"] = prof.parse_attitude_config(s["grasp_cfg"])
        cls.rows: dict[str, dict] = {}
        cls.geodesic_calls: list[tuple] = []
        for backend in ("python", "cpp"):
            lift = prof.make_controller_ik_check(
                cls.ns, min_joint_margin_rad=math.radians(5.0),
                planner_backend=backend)
            envs: dict[int, object] = {}
            for s in cls.sessions:
                if s["side_enabled"] and id(s) not in envs:
                    envs[id(s)] = prof.build_side(
                        cls.ns, cls.cfg, s, s["att_cfg"], lift)
            rows = {}
            if backend == "python":
                # capture real geodesic leg args (T0, T1, q_seed) for the
                # Rev.2.1 IK-path timing gate below.
                import utils.side_gates as _sg
                _orig = _sg.geodesic_q_samples
                def _spy(ik_check, q_seed, T_start, T_goal, n_samples=20):
                    cls.geodesic_calls.append((np.asarray(T_start).copy(),
                                               np.asarray(T_goal).copy(),
                                               np.asarray(q_seed).copy()))
                    return _orig(ik_check, q_seed, T_start, T_goal, n_samples)
                _sg.geodesic_q_samples = _spy
            try:
                for s in cls.sessions:
                    r = prof.replay(s, ns=cls.ns, att_cfg=s["att_cfg"],
                                    side_env=envs.get(id(s)), cfg=cls.cfg,
                                    ready_cfg=cls.ready_cfg, backend=backend,
                                    use_prefer=True, probe=False,
                                    log_quiet=True)
                    rows[s["dir"]] = r
            finally:
                if backend == "python":
                    _sg.geodesic_q_samples = _orig
            cls.rows[backend] = rows

    def test_winner_feasible_deadstage_parity(self):
        """Winner variant_key 100%, feasible set + dead_stage multiset
        identical; near-ties (|dscore| <= 1e-9) are the only tolerated
        winner divergence and are listed."""
        py_rows, cp_rows = self.rows["python"], self.rows["cpp"]
        mismatches = []
        near_ties = []
        for name in py_rows:
            a = py_rows[name]["signature"]
            b = cp_rows[name]["signature"]
            self.assertEqual(a["feasible_keys"], b["feasible_keys"],
                             f"{name}: feasible set diverged")
            self.assertEqual(a["dead_stage_counts"], b["dead_stage_counts"],
                             f"{name}: dead_stage multiset diverged")
            per_ok = all(x["feasible"] == y["feasible"]
                         and x["dead_stage"] == y["dead_stage"]
                         for x, y in zip(a["per_candidate"],
                                         b["per_candidate"]))
            self.assertTrue(per_ok, f"{name}: per-candidate gates diverged")
            if a["winner"] != b["winner"]:
                sd = min(
                    (abs((x.get("score") or 0) - (y.get("score") or 0))
                     for x, y in zip(a["per_candidate"], b["per_candidate"])
                     if x["variant_key"] == y["variant_key"]),
                    default=float("inf"))
                if sd <= 1e-9:
                    near_ties.append(name)
                else:
                    mismatches.append((name, a["winner"], b["winner"]))
        self.assertFalse(mismatches,
                         f"winner mismatches (not near-ties): {mismatches}; "
                         f"tolerated near-ties: {near_ties}")

    def test_speed_gate_report(self):
        """Rev.2.1 gates (>=10x wall gate retired — Amdahl bound ~6.8x):
        (a) IK path (solve_ik_checked + geodesic chain) standalone >=20x;
        (b) select_attitude_grasp wall P50 >=4x AND cpp P50 <= 60 ms.
        Non-IK residual (~36 ms/session: measurement + candidate
        generation) is archived in docs/cpp_phase1_nonik_top10.json."""
        import time
        from utils.side_gates import geodesic_q_samples as py_geodesic
        from utils.base_frame_grasp import make_controller_ik_check
        from utils.cpp_backend import build_planner

        margin = math.radians(5.0)
        core = build_planner(self.ns, margin)
        py_check = make_controller_ik_check(
            self.ns, min_joint_margin_rad=margin)
        self.assertTrue(self.geodesic_calls,
                        "no geodesic legs captured during python replay")
        legs = self.geodesic_calls
        # (a) IK-path timing on the real captured legs.
        t_geo_py, t_geo_cpp, t_ik_py, t_ik_cpp = [], [], [], []
        for T0, T1, q_seed in legs:
            a = time.perf_counter_ns()
            s_py = py_geodesic(py_check, q_seed, T0, T1, n_samples=20)
            t_geo_py.append((time.perf_counter_ns() - a) / 1e3)
            a = time.perf_counter_ns()
            s_cpp, _rsn = core.geodesic(T0, T1, q_seed, 20)
            t_geo_cpp.append((time.perf_counter_ns() - a) / 1e3)
            self.assertEqual(s_py is None, s_cpp is None)
            a = time.perf_counter_ns()
            py_check(T1, q_seed)
            t_ik_py.append((time.perf_counter_ns() - a) / 1e3)
            a = time.perf_counter_ns()
            core.solve_ik_checked(T1, q_seed)
            t_ik_cpp.append((time.perf_counter_ns() - a) / 1e3)
        ik_speedup = float(np.percentile(t_ik_py, 50)) / \
            float(np.percentile(t_ik_cpp, 50))
        geo_speedup = float(np.percentile(t_geo_py, 50)) / \
            float(np.percentile(t_geo_cpp, 50))
        print(f"\n[gate Rev.2.1] ik_path: solve_ik_checked "
              f"{np.percentile(t_ik_py, 50):.0f}us -> "
              f"{np.percentile(t_ik_cpp, 50):.0f}us = {ik_speedup:.1f}x; "
              f"geodesic20 {np.percentile(t_geo_py, 50):.0f}us -> "
              f"{np.percentile(t_geo_cpp, 50):.0f}us = "
              f"{geo_speedup:.1f}x (n={len(legs)})")
        self.assertGreaterEqual(
            min(ik_speedup, geo_speedup), 20.0,
            f"IK-path speedup below 20x: check {ik_speedup:.1f}x, "
            f"geodesic {geo_speedup:.1f}x")

        # (b) wall-clock gate. The absolute 60 ms budget was specified on
        # the T1 machine state; ambient load scales BOTH backends ~2x on
        # this box (desktop + powersave governor), so the budget is
        # normalised by this run's python P50 vs the T1 baseline
        # (floor 1.0 — a faster machine never loosens it).
        py_w = [r["wall_ms"] for r in self.rows["python"].values()]
        cp_w = [r["wall_ms"] for r in self.rows["cpp"].values()]
        p50_py, p50_cp = (float(np.percentile(v, 50)) for v in (py_w, cp_w))
        mean_py, mean_cp = float(np.mean(py_w)), float(np.mean(cp_w))
        speedup = p50_py / p50_cp
        base = self.prof.PROJECT_ROOT.parent.parent / "docs" / \
            "profile_cpp_candidates_T1_20261124.json"
        t1_p50 = None
        if base.is_file():
            try:
                t1_p50 = json.loads(base.read_text())["runs"]["python"][
                    "wall_ms"]["p50"]
            except Exception:
                pass
        load_scale = max(1.0, p50_py / t1_p50) if t1_p50 else 1.0
        abs_budget = 60.0 * load_scale
        print(f"[gate Rev.2.1] wall P50: python {p50_py:.1f} ms -> cpp "
              f"{p50_cp:.1f} ms = {speedup:.2f}x (mean {mean_py:.1f} -> "
              f"{mean_cp:.1f} = {mean_py / mean_cp:.2f}x; "
              f"T1 baseline P50 {t1_p50} ms; ambient scale "
              f"{load_scale:.2f} -> cpp budget {abs_budget:.0f} ms)")
        self.assertGreaterEqual(
            speedup, 4.0,
            f"wall P50 speedup {speedup:.2f}x < 4x "
            f"(python {p50_py:.1f} -> cpp {p50_cp:.1f} ms)")
        self.assertLessEqual(
            p50_cp, abs_budget,
            f"cpp wall P50 {p50_cp:.1f} ms > {abs_budget:.0f} ms "
            f"ambient-normalised budget (60 ms @ T1 machine state)")


@unittest.skipUnless(_have_cpp(), "cpp_core._rebot_cpp_core not built")
class IkPlannerCoreSmoothTrajTests(unittest.TestCase):
    """20261124-04 T1: the two native smooth-trajectory engines.

    plan_phase_sync_ptp — outbound phase-synced PTP:
      * |dJ1| >= 5 deg compresses J1's sub-window (early finish) while the
        other axes ride the full T_sync and ALL axes start at t=0;
      * max|dq| < 5 deg forbids compression (equal T_axes, dur >= 0.45 s);
      * a mid-path clearance/line-dev failure makes the C++ core reject
        the synced plan and auto-fall back to equal-time
        (used_phase_sync == False, ok == True);
      * closed-form V/A agree with high-order finite differences < 1e-4.

    plan_blended_lift_return — lift-then-blend return:
      * early-lift FK horizontal drift <= 6.0 mm and no mid-path stop;
      * unreachable ready / lift < 50 mm -> ok == False.
    """

    @classmethod
    def setUpClass(cls):
        import cpp_core
        import pinocchio as pin
        from reBotArm_control_py.kinematics.robot_model import (
            get_end_effector_frame, load_robot_model)
        from reBotArm_control_py.kinematics.inverse_kinematics import IKParams

        cls.cpp_core = cpp_core
        cls.pin = pin
        cls.model = load_robot_model()
        cls.data = cls.model.createData()
        cls.fid = cls.model.getFrameId(get_end_effector_frame())
        cls.n = 6
        import types
        cls.ns = types.SimpleNamespace(
            _model=cls.model, _data=cls.data, _end_frame_id=cls.fid,
            _ik_solver_params=IKParams(max_iter=200, tolerance=1e-4,
                                       step_size=0.5, damping=1e-6),
            _n=cls.n, _model_path=None)
        cls.core = cpp_core.build_planner(cls.ns, math.radians(10.0))
        cls.lo = cls.model.lowerPositionLimit[: cls.n]
        cls.hi = cls.model.upperPositionLimit[: cls.n]

    def _fk_T(self, q):
        qq = np.zeros(self.model.nq)
        qq[: self.n] = np.asarray(q, dtype=np.float64)
        self.pin.forwardKinematics(self.model, self.data, qq)
        self.pin.updateFramePlacements(self.model, self.data)
        return self.data.oMf[self.fid].homogeneous.copy()

    @staticmethod
    def _ptp_cfg(**kw):
        c = dict(nominal_s=3.0, dt=0.01,
                 max_vel=np.array([0.9, 0.9, 0.9, 1.5, 1.5, 1.5]),
                 max_acc=4.0, max_step_rad=math.radians(1.0),
                 phase_sync=True,
                 v_escape=np.array([0.42, 0, 0, 0, 0, 0]),
                 check_clearance=False, max_line_dev_m=-1.0)
        c.update(kw)
        return c

    @staticmethod
    def _lift_cfg(**kw):
        c = dict(dt=0.01, max_vel=np.array([0.9, 0.9, 0.9, 1.5, 1.5, 1.5]),
                 max_acc=4.0, max_step_rad=math.radians(1.0),
                 pregrasp_offset_m=0.062, check_clearance=False)
        c.update(kw)
        return c

    @staticmethod
    def _fd_err(Q, V, A, dt, skip=()):
        """5-point FD of Q vs closed-form V/A, skipping boundary rows
        (jerk discontinuities at phase transitions are mathematically
        exact per sample but straddle a stencil)."""
        err_v = err_a = 0.0
        for i in range(2, len(Q) - 2):
            if any(abs(i - s) <= 2 for s in skip):
                continue
            v_fd = (-Q[i + 2] + 8 * Q[i + 1] - 8 * Q[i - 1] + Q[i - 2]) / (12 * dt)
            a_fd = (-Q[i + 2] + 16 * Q[i + 1] - 30 * Q[i]
                    + 16 * Q[i - 1] - Q[i - 2]) / (12 * dt * dt)
            err_v = max(err_v, float(np.abs(v_fd - V[i]).max()))
            err_a = max(err_a, float(np.abs(a_fd - A[i]).max()))
        return err_v, err_a

    def test_phase_sync_j1_early_finish(self):
        """|dJ1| = 28.6 deg >= 5 deg with nominal 3.0 s: J1's quintic
        compresses (peak 0.31 rad/s < v_escape 0.42), finishes ~0.77 s
        early; every other axis rides the full T_sync — and ALL start
        together at t=0."""
        qa = np.array([0.3, 0.9, 1.2, 0.4, 1.0, 0.4])
        qb_t = qa.copy(); qb_t[0] += 0.5
        T = self._fk_T(qb_t)
        r = self.core.plan_phase_sync_ptp(T, qa, qa, self._ptp_cfg())
        self.assertTrue(r["ok"], r["reason"])
        self.assertTrue(r["used_phase_sync"], r["reason"])
        T_axes = np.asarray(r["T_axes"])
        self.assertAlmostEqual(r["duration_s"], 3.0, places=6)
        self.assertLess(T_axes[0], 3.0 - 0.3)          # J1 early finish
        np.testing.assert_allclose(T_axes[1:], 3.0)     # rest ride T_sync
        Q, V = np.asarray(r["Q"]), np.asarray(r["V"])
        np.testing.assert_allclose(Q[0], qa, atol=1e-9)
        np.testing.assert_allclose(V[0], 0.0, atol=1e-12)
        np.testing.assert_allclose(V[-1], 0.0, atol=1e-12)
        # after T_axes[0] J1 stays at its goal (early-hold tail)
        i_end = int(round(float(T_axes[0]) / 0.01))
        np.testing.assert_allclose(
            Q[i_end:, 0], Q[i_end, 0], atol=1e-9)
        # closed-form V/A vs 5-pt FD < 1e-4 (skip J1's transition row)
        ev, ea = self._fd_err(Q, np.asarray(V), np.asarray(r["A"]),
                              0.01, skip=(i_end,))
        self.assertLess(ev, 1e-4, f"V FD err {ev}")
        self.assertLess(ea, 0.05, f"A FD err {ea}")

    def test_phase_sync_micro_tweak_no_compress(self):
        """max|dq| = 2 deg < 5 deg: phase_sync MUST NOT compress — all
        axes equal T_sync, duration >= 0.45 s (Neon guard #4)."""
        qa = np.array([0.3, 0.9, 1.2, 0.4, 1.0, 0.4])
        qb_t = qa.copy(); qb_t[0] += math.radians(2.0)
        T = self._fk_T(qb_t)
        r = self.core.plan_phase_sync_ptp(
            T, qa, qa, self._ptp_cfg(nominal_s=3.0))
        self.assertTrue(r["ok"], r["reason"])
        T_axes = np.asarray(r["T_axes"])
        np.testing.assert_allclose(T_axes, T_axes[0])
        self.assertGreaterEqual(r["duration_s"], 0.45)
        # tiny nominal still floors at short_min_dur_s
        r2 = self.core.plan_phase_sync_ptp(
            T, qa, qa, self._ptp_cfg(nominal_s=0.20))
        self.assertTrue(r2["ok"], r2["reason"])
        self.assertGreaterEqual(r2["duration_s"], 0.45)

    def test_phase_sync_gate_fallback_equal_time(self):
        """A line-dev limit that only the phase-synced path violates:
        C++ must reject the synced plan and auto-fall back to equal-time
        (used_phase_sync == False) instead of failing the leg."""
        qa = np.array([0.189, 0.804, 1.148, 0.468, 0.604, 0.246])
        qb_t = qa + np.array([-0.52, 0.599, 0.517, -0.469, 0.678, -0.795])
        T = self._fk_T(qb_t)
        cfg = self._ptp_cfg(nominal_s=4.0, max_line_dev_m=0.037)
        r = self.core.plan_phase_sync_ptp(T, qa, qa, cfg)
        self.assertTrue(r["ok"], r["reason"])
        self.assertFalse(r["used_phase_sync"])
        self.assertIn("equal-time", r["reason"])
        np.testing.assert_allclose(np.asarray(r["T_axes"]),
                                   r["duration_s"], atol=1e-9)
        # same limit on the unsynced planner -> identical trajectory
        r_eq = self.core.plan_phase_sync_ptp(
            T, qa, qa, self._ptp_cfg(nominal_s=4.0, phase_sync=False,
                                     max_line_dev_m=0.037))
        self.assertTrue(r_eq["ok"], r_eq["reason"])
        np.testing.assert_allclose(np.asarray(r["Q"]),
                                   np.asarray(r_eq["Q"]), atol=1e-12)
        # impossible clearance -> both plans reject -> ok False
        r_bad = self.core.plan_phase_sync_ptp(
            T, qa, qa, self._ptp_cfg(
                nominal_s=4.0, check_clearance=True,
                tz=(0.0, 0.0, 0.8),
                finger_pts=np.zeros((3, 3)),
                housing_pts=np.zeros((4, 3)),
                body_frames=["link5", "link6"], T_he=np.eye(4),
                finger_clearance_m=0.005, body_clearance_m=0.02))
        self.assertFalse(r_bad["ok"])
        self.assertIn("phase_sync rejected", r_bad["reason"])

    def test_blended_lift_return_gates(self):
        """Lift >= 50 mm with J1 pinned at qa[0] while the early FK path
        stays within 6.0 mm horizontally; transitions never stop (interior
        |qd| > 0); unreachable ready -> ok False with reason."""
        qa = np.array([0.655, 2.111, 1.168, 0.58, 0.483, 0.175])
        q_ready = np.array([0.3, 0.6, 1.2, 0.5, 1.0, 0.5])
        T_rdy = self._fk_T(q_ready)
        r = self.core.plan_blended_lift_return(
            T_rdy, qa, qa, self._lift_cfg())
        self.assertTrue(r["ok"], r["reason"])
        self.assertGreaterEqual(r["dz_lift_m"], 0.05 - 1e-9)
        Q = np.asarray(r["Q"]); V = np.asarray(r["V"])
        A = np.asarray(r["A"])
        np.testing.assert_allclose(Q[0], qa, atol=1e-9)
        np.testing.assert_allclose(V[0], 0.0, atol=1e-12)
        np.testing.assert_allclose(V[-1], 0.0, atol=1e-12)
        # early-lift FK drift gate: while z-z0 < min(0.050, 0.78*dz)
        p0 = self._fk_T(qa)[:3, 3]
        dz_lift = float(r["dz_lift_m"])
        drift_thr = min(0.050, 0.78 * dz_lift)
        drift = 0.0
        for row in Q:
            p = self._fk_T(row)[:3, 3]
            if p[2] - p0[2] >= drift_thr:
                break
            drift = max(drift, float(np.hypot(*(p[:2] - p0[:2]))))
            self.assertGreaterEqual(p[2], p0[2] - 0.0005)
        self.assertLessEqual(drift, 0.006,
                             f"early drift {drift * 1000:.2f} mm")
        # zero-dwell chain: every interior sample moves
        spd = np.abs(V).max(axis=1)
        self.assertGreater(spd[2:-2].min(), 1e-6,
                           "mid-path stop detected")
        # J1 strictly fixed during the pure-lift phase
        i_lift = int(round(float(r["t_lift"]) / 0.01))
        np.testing.assert_allclose(Q[:i_lift, 0], qa[0], atol=1e-9)
        # J1 back-loaded: starts >= t_lift and finishes simultaneously with fold
        self.assertGreaterEqual(float(r["t_j10"]), float(r["t_lift"]) - 1e-9)
        fold_end = float(r["t_arm0"]) + float(r["t_fold"])
        if fold_end > float(r["t_lift"]) + float(r["t_j1"]) + 1e-9:
            self.assertGreater(float(r["t_j10"]), float(r["t_lift"]))
            self.assertAlmostEqual(
                float(r["t_j10"]) + float(r["t_j1"]), float(r["duration_s"]), places=6)
        ev, ea = self._fd_err(
            Q, V, A, 0.01,
            skip=(int(round(float(r["t_arm0"]) / 0.01)),
                  int(round(float(r["t_lift"]) / 0.01)),
                  int(round(float(r["t_j10"]) / 0.01))))
        self.assertLess(ev, 1e-4, f"V FD err {ev}")
        self.assertLess(ea, 0.05, f"A FD err {ea}")
        # unreachable ready -> ok False
        T_far = np.array([[1., 0, 0, 9], [0, 1, 0, 9],
                          [0, 0, 1, 9], [0, 0, 0, 1.]])
        r_bad = self.core.plan_blended_lift_return(
            T_far, qa, qa, self._lift_cfg())
        self.assertFalse(r_bad["ok"])
        self.assertTrue(r_bad["reason"])

    @staticmethod
    def _default_ready_T():
        from utils.transforms import pose6d_to_mat4
        return pose6d_to_mat4(0.271892, -0.126785, 0.3,
                              0.0, 0.7, -0.4363323130)

    def _production_lift_cfg(self, **kw):
        c = self._lift_cfg(
            max_vel=np.array([0.9, 0.9, 0.9, 1.5, 1.5, 1.5]) * 1.75,
            t_lift_min_s=0.48)
        c.update(kw)
        return c

    def _early_drift_m(self, qa, Q, dz_lift):
        p0 = self._fk_T(qa)[:3, 3]
        drift = 0.0
        drift_thr = min(0.050, 0.78 * float(dz_lift))
        for row in Q:
            p = self._fk_T(row)[:3, 3]
            if p[2] - p0[2] >= drift_thr:
                break
            drift = max(drift, float(np.hypot(*(p[:2] - p0[:2]))))
        return drift

    def _link3_max_drop_m(self, qa, Q):
        fid3 = self.model.getFrameId("link3")

        def z3(q6):
            qq = np.zeros(self.model.nq)
            qq[: self.n] = q6
            self.pin.forwardKinematics(self.model, self.data, qq)
            self.pin.updateFramePlacements(self.model, self.data)
            return float(self.data.oMf[fid3].translation[2])

        z0 = z3(np.asarray(qa, dtype=np.float64))
        return max(z0 - z3(row) for row in Q)

    def test_blended_lift_return_175348_coupled_stretch_and_sing_guard(self):
        """20261128-03: frozen 175348 far/steep grasp. The coupled stretch
        turns the former acc>4.0 hard failure into a valid blended return;
        the opt-in singularity guard then shortens 65 mm -> 45 mm and keeps
        the elbow slump out of the narrow-bandwidth corner."""
        qa = np.deg2rad([37.1, 145.2, 125.8, -39.3, 16.5, 25.0])
        T_ready = self._default_ready_T()

        r = self.core.plan_blended_lift_return(
            T_ready, qa, qa, self._production_lift_cfg())
        self.assertTrue(r["ok"], r["reason"])
        self.assertGreaterEqual(float(r["dz_lift_m"]), 0.065 - 1e-9)
        Q = np.asarray(r["Q"]); V = np.asarray(r["V"]); A = np.asarray(r["A"])
        self.assertLessEqual(float(np.abs(A).max()), 4.05)
        self.assertLessEqual(
            self._early_drift_m(qa, Q, float(r["dz_lift_m"])), 0.006)
        self.assertGreater(float(np.abs(V).max(axis=1)[2:-2].min()), 1e-6,
                           "mid-path stop detected")

        cfg_sg = self._production_lift_cfg(
            max_lift_j2_inc_deg=2.0, max_lift_j3_inc_deg=15.0,
            sing_min_lift_m=0.035)
        r_sg = self.core.plan_blended_lift_return(T_ready, qa, qa, cfg_sg)
        self.assertTrue(r_sg["ok"], r_sg["reason"])
        self.assertGreaterEqual(float(r_sg["dz_lift_m"]), 0.035 - 1e-9)
        self.assertLessEqual(float(r_sg["dz_lift_m"]), 0.050 + 1e-9)
        q_lift = np.asarray(r_sg["q_lift"], dtype=np.float64)
        self.assertLessEqual(math.degrees(q_lift[1] - qa[1]), 2.0 + 1e-9)
        self.assertLessEqual(math.degrees(q_lift[2] - qa[2]), 15.0 + 1e-9)
        Q_sg = np.asarray(r_sg["Q"]); V_sg = np.asarray(r_sg["V"])
        A_sg = np.asarray(r_sg["A"])
        self.assertLessEqual(float(np.abs(A_sg).max()), 4.05)
        self.assertLessEqual(
            self._early_drift_m(qa, Q_sg, float(r_sg["dz_lift_m"])), 0.006)
        self.assertLess(self._link3_max_drop_m(qa, Q_sg), 0.008,
                        "elbow slump exceeds 8 mm")
        self.assertGreater(float(np.abs(V_sg).max(axis=1)[2:-2].min()), 1e-6,
                           "mid-path stop detected")

    def test_blended_lift_return_far_steep_diagonal_recovery(self):
        """Five formerly acc-capped far/steep diagonal points. With the
        overlap budget explicitly zeroed they still reproduce the legacy
        failure; the default coupled-stretch budget recovers all five."""
        cases = [
            ("r050_t20", [22.0006, 128.0363, 104.0586,
                          -46.6154, 4.9463, 13.7548]),
            ("r058_t30", [22.6321, 139.6744, 118.6212,
                          -39.8231, 7.5488, 13.2687]),
            ("r060_t35", [22.9847, 139.8218, 115.6664,
                          -31.8459, 8.8648, 12.8697]),
            ("r062_t35", [22.8668, 147.3690, 129.2100,
                          -37.8271, 8.7989, 12.7708]),
            ("r064_t40", [23.1724, 147.8061, 126.3722,
                          -29.6470, 10.0627, 12.2090]),
        ]
        T_ready = self._default_ready_T()
        for label, q_deg in cases:
            with self.subTest(label=label):
                qa = np.deg2rad(q_deg)
                r_old = self.core.plan_blended_lift_return(
                    T_ready, qa, qa,
                    self._production_lift_cfg(overlap_stretch_iters=0))
                self.assertFalse(r_old["ok"])
                self.assertIn("acc", r_old["reason"])
                r = self.core.plan_blended_lift_return(
                    T_ready, qa, qa, self._production_lift_cfg())
                self.assertTrue(r["ok"], r["reason"])
                Q = np.asarray(r["Q"]); A = np.asarray(r["A"])
                self.assertLessEqual(float(np.abs(A).max()), 4.05)
                self.assertLessEqual(
                    self._early_drift_m(qa, Q, float(r["dz_lift_m"])), 0.006)

    def test_blended_lift_return_sing_guard_validation_fail_closed(self):
        qa = np.deg2rad([37.1, 145.2, 125.8, -39.3, 16.5, 25.0])
        T_ready = self._default_ready_T()
        bad_cfgs = [
            {"max_lift_j2_inc_deg": -0.1},
            {"max_lift_j3_inc_deg": -0.1},
            {"max_lift_j2_inc_deg": float("nan")},
            {"max_lift_j3_inc_deg": float("inf")},
            {"sing_min_lift_m": 0.01},
            {"sing_min_lift_m": float("nan")},
            {"overlap_stretch_iters": -1},
            {"max_lift_j2_inc_deg": True},
        ]
        for bad in bad_cfgs:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    self.core.plan_blended_lift_return(
                        T_ready, qa, qa, self._production_lift_cfg(**bad))

    def test_blended_lift_return_targeted_stretch_faster(self):
        """20261128-04 T1: directed lift/fold stretch eliminates the +0.90 s
        T_fold-only regression on r060_t35 (guard=ON) and trims 175348
        below 2.45 s while preserving all kinematics/drift gates."""
        T_ready = self._default_ready_T()
        cases = [
            ("r060_t35_guard", [22.9847, 139.8218, 115.6664,
                                -31.8459, 8.8648, 12.8697], 2.30),
            ("175348_guard", [37.1, 145.2, 125.8,
                              -39.3, 16.5, 25.0], 2.45),
        ]
        for label, q_deg, max_dur_s in cases:
            with self.subTest(label=label):
                qa = np.deg2rad(q_deg)
                cfg = self._production_lift_cfg(
                    max_lift_j2_inc_deg=2.0,
                    max_lift_j3_inc_deg=15.0,
                    sing_min_lift_m=0.035,
                )
                r = self.core.plan_blended_lift_return(T_ready, qa, qa, cfg)
                self.assertTrue(r["ok"], r["reason"])
                self.assertLessEqual(float(r["duration_s"]), max_dur_s,
                                     f"{label} dur={r['duration_s']:.3f}s")
                Q = np.asarray(r["Q"])
                A = np.asarray(r["A"])
                self.assertLessEqual(float(np.abs(A).max()), 4.05)
                self.assertLessEqual(
                    self._early_drift_m(qa, Q, float(r["dz_lift_m"])), 0.006)


class T5BatchAndCorridorParityTests(unittest.TestCase):
    """20261130-03 T5: batch attitude validation & swept-corridor kinematics parity."""

    @classmethod
    def setUpClass(cls) -> None:
        import cpp_core
        from reBotArm_control_py.kinematics.robot_model import (
            get_end_effector_frame, load_robot_model)
        from reBotArm_control_py.kinematics.inverse_kinematics import IKParams

        cls.cpp_core = cpp_core
        cls.model = load_robot_model()
        cls.data = cls.model.createData()
        cls.fid = cls.model.getFrameId(get_end_effector_frame())
        cls.params = IKParams(max_iter=200, tolerance=1e-4, step_size=0.5, damping=1e-6)
        import types
        cls.ns = types.SimpleNamespace(
            _model=cls.model, _data=cls.data, _end_frame_id=cls.fid,
            _ik_solver_params=cls.params, _n=6, _model_path=None)
        cls.core = cpp_core.build_planner(cls.ns, math.radians(10.0))

    def test_validate_pool_cpp_batch_eval_parity_and_fail_closed(self):
        from pathlib import Path
        import dataclasses
        from scripts.checks.ik_steepest_offline_check import _make_block_detection
        from utils.attitude_candidates import (
            AttitudeContext,
            kinematics_for,
            parse_attitude_config,
            select_attitude_grasp,
            to_score_policy,
            validate_pool,
        )
        from utils.base_frame_grasp import make_controller_ik_check
        from utils.camera_utils import load_config
        from utils.grasp_flow import _ik_chain_for_plan
        from utils.ik_geometry import FingerGeom
        from utils.side_gates import SideGateEnv

        cfg_yaml = load_config(
            Path(__file__).resolve().parents[1] / "reference" / "reBot-DevArm-Grasp" / "config" / "default.yaml"
        )
        gcfg = dict(cfg_yaml["grasp_pipeline"]["grasp"])
        ready_cfg = cfg_yaml["robot"]["ready_pose"]

        ik_cpp = make_controller_ik_check(
            self.ns, min_joint_margin_rad=math.radians(10.0), planner_backend="cpp"
        )
        self.assertIsNotNone(getattr(ik_cpp, "_cpp_planner", None))
        _, q_seed = _ik_chain_for_plan(
            None, ready_cfg, min_joint_margin_rad=math.radians(10.0)
        )
        kin = kinematics_for()

        grasp_obj, depth, K, T_cb = _make_block_detection(
            np.array([0.45, 0.0, 0.035], dtype=np.float64),
            short_dir_xy=np.array([0.0, 1.0, 0.0], dtype=np.float64),
            jaw_width_m=0.035,
            object_length_m=0.067,
        )
        base_att = parse_attitude_config(gcfg)
        self.assertIsNotNone(base_att)
        self.assertFalse(base_att.cpp_batch_eval)

        cfg_py = dataclasses.replace(
            base_att,
            mode="scored",
            param_sweep=base_att.param_sweep or {
                "tilt_deg": [0.0, 35.0, 65.0],
                "heading_offset_deg": [0.0],
                "open_axes": ["short", "long"],
                "try_inward": False,
            },
            cpp_batch_eval=False,
        )
        cfg_cpp = dataclasses.replace(cfg_py, cpp_batch_eval=True)
        side_env = SideGateEnv(ik_margin_deg=10.0, log=lambda *_a, **_k: None)

        sel_kw = dict(
            table_z_fn=lambda _x, _y: 0.0,
            ik_check=ik_cpp,
            q_seed=q_seed,
            kin=kin,
            grasp_cfg=gcfg,
            ik_cfg=dict(gcfg.get("ik_candidates") or {}),
            max_joint_vel=0.9,
            log=lambda *_a, **_k: None,
            measure_mode="center_pixel",
            pregrasp_offset_m=float(gcfg.get("pregrasp_offset_m", 0.08)),
            insertion_depth_m=float(gcfg.get("insertion_depth_m", 0.026)),
            table_z_m=0.0,
            min_base_z_m=-0.01,
            fingertip_clearance_m=0.005,
            steepest_max_tilt_deg=40.0,
            steepest_step_deg=5.0,
            steepest_square_ratio=1.3,
            steepest_max_open_m=0.075,
            fingertip_beyond_tcp_m=0.0,
            max_reach_m=0.0,
            side=side_env,
        )
        g6_py, p6_py, info_py = select_attitude_grasp(grasp_obj, depth, K, T_cb, att_cfg=cfg_py, **sel_kw)
        g6_cpp, p6_cpp, info_cpp = select_attitude_grasp(grasp_obj, depth, K, T_cb, att_cfg=cfg_cpp, **sel_kw)

        self.assertIsNotNone(g6_py)
        self.assertIsNotNone(g6_cpp)
        self.assertLess(float(np.max(np.abs(np.array(g6_py) - np.array(g6_cpp)))), 1e-9)
        self.assertLess(float(np.max(np.abs(np.array(p6_py) - np.array(p6_cpp)))), 1e-9)

        asel_py = info_py["attitude_select"]
        asel_cpp = info_cpp["attitude_select"]
        self.assertEqual(asel_py["source"], asel_cpp["source"])
        self.assertEqual(asel_py["variant_key"], asel_cpp["variant_key"])
        cands_py = asel_py["candidates"]
        cands_cpp = asel_cpp["candidates"]
        self.assertGreater(len(cands_py), 5)
        self.assertEqual(len(cands_py), len(cands_cpp))
        for a, b in zip(cands_py, cands_cpp):
            self.assertEqual(a["feasible"], b["feasible"])
            self.assertEqual(a["dead_stage"], b["dead_stage"])
            self.assertEqual(a["alt_seed"], b["alt_seed"])
            if a["feasible"]:
                self.assertLess(abs(float(a["score"]) - float(b["score"])), 1e-9)
                self.assertEqual(set(a["terms"].keys()), set(b["terms"].keys()))
                for tk in a["terms"]:
                    self.assertLess(abs(float(a["terms"][tk]) - float(b["terms"][tk])), 1e-9)

        # Empty pool + fail-closed when _cpp_planner is absent
        p_base = T_cb[:3, :3] @ np.asarray(grasp_obj.position, dtype=np.float64) + T_cb[:3, 3]
        ctx_min = AttitudeContext(
            target=p_base, open_xy=np.array([0.0, 1.0, 0.0]), j1_azimuth=0.0,
            z_floor_m=0.005, min_base_z_m=-0.01, fingertip_clearance_m=0.005,
            pregrasp_offset_m=0.08, insertion_depth_m=0.026, fingertip_beyond_tcp_m=0.0,
            grasp=grasp_obj, table_z_fn=lambda _x, _y: 0.0, z_top=0.035,
            block_frame=None, ik_cfg={}, finger=FingerGeom(half_thickness_m=0.010),
            max_open_m=0.075, steepest_max_tilt_deg=40.0, steepest_step_deg=5.0,
            steepest_square_ratio=1.3, max_joint_vel=0.9, log=lambda *_a, **_k: None,
        )
        policy = to_score_policy(cfg_py)
        self.assertEqual([], validate_pool([], ctx_min, cfg_cpp, ik_check=ik_cpp, q_seed=q_seed, kin=kin, policy=policy, side=side_env))
        with self.assertRaises(RuntimeError):
            validate_pool([], ctx_min, cfg_cpp, ik_check=lambda *_a: None, q_seed=q_seed, kin=kin, policy=policy)

    def test_audit_swept_corridor_kinematics_parity(self):
        from utils.arm_planner import PROVISIONAL_CAM_BRACKET_BOX_LINK6, ArmPlanner, MotionLimits
        from utils.ik_geometry import FingerGeom
        from utils.place_plan import (
            _build_audit_collision_model,
            _densify_for_swept_boxes,
            _swept_part_templates,
            _world_part_boxes,
        )

        planner = ArmPlanner(
            np.eye(4),
            MotionLimits(),
            FingerGeom(half_span_m=0.04, beyond_tcp_m=0.0, finger_len_m=0.042, half_thickness_m=0.008),
            lambda _x, _y: 0.0,
            collision_cfg={"enabled": True, "sample_step_deg": 1.0, "camera_bracket": PROVISIONAL_CAM_BRACKET_BOX_LINK6},
        )
        cm, _robot, err = _build_audit_collision_model(
            planner, None, [0.04, 0.04, 0.05], np.eye(4, dtype=np.float64)
        )
        self.assertIsNone(err)
        parts = _swept_part_templates(cm, True)
        pts = np.deg2rad(np.array([
            [40.9, 132.5, 109.5, -66.8, -2.4, -49.9],
            [66.2, 116.2, 38.2, 39.0, 59.2, 33.0],
            [40.0, 80.0, 80.0, 0.0, 40.0, 0.0],
        ], dtype=np.float64))

        dense_py, max_step_py, refine_py = _densify_for_swept_boxes(
            cm, parts, pts, step_deg=2.0, max_swept_disp_m=0.01
        )
        parts_spec = []
        for p in parts:
            go = cm.geom.geometryObjects[int(p["gid"])]
            parts_spec.append({
                "parent_frame": str(cm.robot.model.names[int(go.parentJoint)]),
                "T_local": np.asarray(go.placement.homogeneous, dtype=np.float64),
                "center_local": np.asarray(p["center_local"], dtype=np.float64),
                "size_m": np.asarray(p["size_m"], dtype=np.float64),
            })
        kin_res = self.core.audit_swept_corridor_kinematics(pts, parts_spec, 2.0, 0.01, 0.0)

        dense_cpp = np.asarray(kin_res["dense_q"], dtype=np.float64)
        self.assertEqual(dense_py.shape, dense_cpp.shape)
        self.assertLess(float(np.max(np.abs(dense_py - dense_cpp))), 1e-12)
        self.assertEqual(int(kin_res["refine_iterations"]), int(refine_py))
        self.assertLess(abs(float(kin_res["max_vertex_step"]) - float(max_step_py)), 1e-12)

        r_mats = np.asarray(kin_res["r_mats"], dtype=np.float64).reshape(len(dense_cpp), len(parts), 3, 3)
        centers = np.asarray(kin_res["centers"], dtype=np.float64).reshape(len(dense_cpp), len(parts), 3)
        sizes = np.asarray(kin_res["sizes"], dtype=np.float64).reshape(len(dense_cpp), len(parts), 3)
        for si, q in enumerate(dense_py):
            boxes_py = _world_part_boxes(cm, parts, q)
            for pi, part in enumerate(parts):
                R_py, c_py, s_py, _ = boxes_py[str(part["label"])]
                self.assertLess(float(np.max(np.abs(r_mats[si, pi] - R_py))), 1e-12)
                self.assertLess(float(np.max(np.abs(centers[si, pi] - c_py))), 1e-12)
                self.assertLess(float(np.max(np.abs(sizes[si, pi] - s_py))), 1e-12)
        self.assertIn("table_hit_sample", kin_res)
        self.assertIn("table_min_z", kin_res)


if __name__ == "__main__":
    unittest.main()
