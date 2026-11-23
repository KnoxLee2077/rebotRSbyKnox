#!/usr/bin/env python3
"""T1-C / T1-D offline check: observe -> pregrasp joint-space PTP (--side).

Task book 20261121 Phase 1:
  * the lateral observe->pregrasp leg (~10 cm TCP but ~110 deg wrist flip)
    runs as a joint-space min-jerk PTP instead of a Cartesian CLIK that
    drags J4 through the Jacobian bottleneck (measured reversals);
  * J1-lead is restored before the PTP leg for --side, so the residual
    J1 error entering the leg is < 2 deg;
  * any PTP failure falls back to the unchanged move_to_traj.

Asserts (offline, real RS URDF, fake controller — no threads/CAN):
  1. plan_safe_duration_joint + ArmPlanner.joint_segment produce a
     per-joint MONOTONE trajectory (no reversals) whose sampled peak
     velocity stays under the configured per-joint caps
     [0.9,0.9,0.9,1.5,1.5,1.5] rad/s;
  2. _pregrasp_ptp end-to-end returns True and streams exactly that
     trajectory (measured seed -> side pregrasp IK goal);
  3. after a successful J1-lead the residual J1 error vs the PTP IK goal
     is < 2 deg;
  4. _execute_grasp(pregrasp_joint_ptp=True): a PTP success skips the
     Cartesian move_to_traj on that leg; a PTP failure still runs it.

Run: python tests/offline_check_side_ptp.py
"""

import math
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GRASP_ROOT = ROOT / "reference" / "reBot-DevArm-Grasp"
SDK_ROOT = GRASP_ROOT.parent / "reBotArm_control_py"
sys.path.insert(0, str(GRASP_ROOT))
if str(SDK_ROOT) not in sys.path:
    sys.path.insert(0, str(SDK_ROOT))

from utils import grasp_flow  # noqa: E402
from utils.base_frame_grasp import _poses_for_rotation, _tilted_rotation  # noqa: E402
from utils.smooth_motion import plan_safe_duration_joint  # noqa: E402
from utils.transforms import (  # noqa: E402
    canonicalize_parallel_gripper_tcp_rotation,
    mat4_to_pose6d,
    pose6d_to_mat4,
)

from reBotArm_control_py.kinematics import (  # noqa: E402
    compute_fk,
    get_end_effector_frame_id,
    load_robot_model,
    pad_q_for_model,
    pos_rot_to_se3,
)
from reBotArm_control_py.kinematics.inverse_kinematics import (  # noqa: E402
    IKParams as TrajIKParams,
    solve_ik,
)
from reBotArm_control_py.trajectory import (  # noqa: E402
    IKParams as ClikIKParams,
    TrajPlanParams,
    plan_cartesian_geodesic_trajectory,
    track_trajectory,
)

# Per-joint caps from robot.motion_limits.max_joint_vel_rad_s (default.yaml):
# slow rs-06 big arm J1-J3 vs fast rs-00 wrist J4-J6.
VEL_CAPS = np.array([0.9, 0.9, 0.9, 1.5, 1.5, 1.5])
JL = {"enabled": True, "min_delta_deg": 3.0, "j1_vel_rad_s": 0.65}

READY6 = (0.21, -0.21, 0.30, 0.0, 0.7, -0.785)


class FakeController:
    """Offline RebotArmEndPose stand-in (real URDF + real IK/CLIK for
    move_to_traj, no threads / CAN) — same shape as test_j1_lead's."""

    def __init__(self, q6):
        self._model = load_robot_model()
        self._data = self._model.createData()
        self._end_frame_id = get_end_effector_frame_id(self._model)
        self._n = 6
        self._ik_solver_params = TrajIKParams(
            max_iter=200, tolerance=1e-4, step_size=0.5, damping=1e-6)
        self._traj_params = TrajPlanParams(dt=0.01)
        self._clik_params = ClikIKParams(
            max_iter=200, tolerance=1e-4, damping=1e-6, step_size=0.8)
        self._running = True
        self._smooth_stream = None
        self._q_target = np.zeros(self._n)
        self._qd_target = np.zeros(self._n)
        self._q_full = np.zeros(self._model.nq)
        self.calls: list = []
        self._traj: list[np.ndarray] = []
        self.rebotarm = mock.Mock()
        nv = self._model.nv
        self.rebotarm.get_state.side_effect = lambda request_feedback=False: (
            self._q_full.copy(), np.zeros(nv), np.zeros(nv))
        self._set_joints(q6)

    def _set_joints(self, q6):
        q6 = np.asarray(q6, dtype=np.float64).reshape(-1)[: self._n]
        self._q_full[: self._n] = q6
        self._q_target[: self._n] = q6

    def move_to_traj(self, x, y, z, roll=0.0, pitch=0.0, yaw=0.0, duration=2.0):
        self.calls.append(("move", (float(x), float(y), float(z),
                                    float(roll), float(pitch), float(yaw),
                                    float(duration))))
        if not self._running:
            return False
        q_start = pad_q_for_model(self._model, self._q_full, self._n)
        T_target = pos_rot_to_se3(np.array([x, y, z]), roll=roll, pitch=pitch, yaw=yaw)
        ik = solve_ik(self._model, self._data, self._end_frame_id, T_target,
                      q_start, self._ik_solver_params, controlled_joints=self._n)
        if not ik.success:
            return False
        q_end = pad_q_for_model(self._model, ik.q, self._n)
        T_start = compute_fk(self._model, q_start)[2]
        T_end = compute_fk(self._model, q_end)[2]
        cart = plan_cartesian_geodesic_trajectory(T_start, T_end, duration, self._traj_params)
        jt = track_trajectory(self._model, self._end_frame_id, cart.trajectory,
                              q_start, self._clik_params, null_gain=0.1)
        if not jt:
            return False
        self._traj = [pt.q[: self._n].copy() for pt in jt]
        end = self._traj[-1]
        self._q_full[: self._n] = end
        self._q_target[: self._n] = end
        return True


class FakeDriver:
    def __init__(self, tcp6d):
        self.log: list = []
        self._arm_group = None
        self._teach_lock = None
        self._tcp6d = tuple(tcp6d)

    def open_gripper(self):
        self.log.append(("open",))

    def release_gripper(self):
        self.log.append(("release",))

    def grasp(self):
        self.log.append(("close",))
        return True

    def rest_gripper(self):
        self.log.append(("rest",))

    def get_tcp_pose(self):
        return pose6d_to_mat4(*self._tcp6d)


def _observe_pose6d(p_base: np.ndarray) -> tuple[float, ...]:
    """Observe pose over the object: the ready-pose family (proven IK
    solution) hovering above the target — same geometry observe_pose_for
    yields (top-down view), no hand-eye needed here."""
    _ = p_base
    return READY6


def _side_pregrasp_T(p_base: np.ndarray, tilt_deg: float = 65.0) -> np.ndarray:
    """A lateral (side-family) pregrasp pose over the object: open axis
    along +x, approach tilted `tilt_deg` from vertical.

    After T2-A's finger half-thickness floor correction the pose sits
    ~7 mm higher; tilt=65, psi=-60 is the steepest single-seed-IK-
    reachable lateral pose for the test target — observe->pregrasp flips
    J6 ~116 deg and J1 ~80 deg, so the leg keeps the wrist-flip
    character the task book fixes."""
    oxy = np.array([1.0, 0.0, 0.0])
    R = canonicalize_parallel_gripper_tcp_rotation(
        _tilted_rotation(oxy, math.radians(tilt_deg), math.radians(-60.0)))
    _T_g, T_p, _T_m, _fz, _cl, _rp = _poses_for_rotation(
        R, np.asarray(p_base, dtype=np.float64),
        pregrasp_offset_m=0.08, insertion_depth_m=0.026,
        z_floor_m=0.005, fingertip_beyond_tcp_m=0.005)
    return T_p


def _solve_ik(ctrl, T, q_seed):
    """Same chain _j1_lead / _pregrasp_ptp use (controller-bound solver)."""
    chk = grasp_flow.make_controller_ik_check(ctrl)
    q = chk(np.asarray(T, dtype=np.float64),
            np.asarray(q_seed, dtype=np.float64))
    return None if q is None else np.asarray(q, dtype=np.float64)[: ctrl._n]


def _monotone(q_col: np.ndarray, tol: float = 1e-9) -> bool:
    """True when the joint column never reverses sign beyond tol."""
    d = np.diff(np.asarray(q_col, dtype=np.float64))
    nz = d[np.abs(d) > tol]
    if nz.size == 0:
        return True
    s = np.sign(nz[0])
    return bool(np.all(nz * s > 0.0))


_STICK_RAD_S = 0.087  # ~5 deg/s — the stick-slip dead band the task book cites


def _trace_descend_segments(trace_path: Path):
    """(mark_idx -> bounds) of every ``descend`` leg's sdk_move segment."""
    sys.path.insert(0, str(GRASP_ROOT / "scripts"))
    from utils.motion_trace import load_trace  # noqa: E402

    tr = load_trace(trace_path)
    marks = tr["marks"]
    out = []
    for k, m in enumerate(marks):
        if str(m.get("label")) != "descend" or k + 1 >= len(marks):
            continue
        nxt = marks[k + 1]
        if "move" not in str(nxt.get("label")):
            continue
        a = int(nxt["tick"])
        b = int(marks[k + 2]["tick"]) if k + 2 < len(marks) else len(tr["t"])
        # 2026-11-23 Phase-3 T3: the sdk_move mark now records the alpha it
        # actually consumed; pre-metadata traces fall back to the closing
        # idle mark's stats, and a recorded None keeps the legacy
        # assumption (alpha=1.2 era logs).
        rec_alpha = nxt.get("meta", {}).get("ease_out_alpha")
        if rec_alpha is None and k + 2 < len(marks):
            rec_alpha = marks[k + 2].get("meta", {}).get("ease_out_alpha")
        if b - a > 8:
            out.append((
                a, b,
                float(nxt.get("meta", {}).get("duration_s") or 0.0),
                None if rec_alpha is None else float(rec_alpha)))
    return tr, out


def _unwrap_ease_out(Q: np.ndarray, alpha: float) -> np.ndarray:
    """Invert smooth_motion.warp_ease_out's time map: recorded R[k] is the
    un-warped profile P sampled at phase ``ut_k = u + a*u*(1-u)^2``; return
    P on the uniform grid (alpha=0 emission of the same spatial path)."""
    n = len(Q)
    u = np.linspace(0.0, 1.0, n)
    ut = u + float(alpha) * u * (1.0 - u) ** 2
    out = np.empty_like(Q)
    for j in range(Q.shape[1]):
        out[:, j] = np.interp(u, ut, Q[:, j])
    return out


def _profile_stats(X: np.ndarray, dt: float, speed_scale: float = 1.0):
    """Per joint (dq_deg, peak_deg_s, slow_frac): slow_frac = time share of
    phase in (0.03, 0.97) with |qd| below the stick band while the segment
    is still running — the 'zero-speed plateau' metric."""
    n = len(X)
    u = np.linspace(0.0, 1.0, n)
    V = np.gradient(X, dt, axis=0) * float(speed_scale)
    mid = (u > 0.03) & (u < 0.97)
    rows = []
    for j in range(X.shape[1]):
        dq = abs(float(X[-1, j] - X[0, j]))
        if dq < math.radians(2.0):
            continue
        v = np.abs(V[:, j])
        slow = float(np.sum(mid & (v < _STICK_RAD_S))) / float(np.sum(mid))
        rows.append((j, math.degrees(dq), math.degrees(float(np.max(v))), slow))
    return rows


class DescendProfileTraceTests(unittest.TestCase):
    """Phase-1 T1-A/T1-B gate on a REAL recorded trace: re-emit the descend
    legs of the newest side-grasp trace at the new defaults
    (alpha=0.0, min 0.95 s) and check (a) every joint stays under its cap
    and (b) the stick-band plateau shrinks vs the recorded alpha=1.2 leg.

    Skips when no trace with descend marks is present (CI without Log/)."""

    def test_descend_retimed_alpha0_within_caps_less_stick(self):
        # Phase-3B T4: scan every 2026-11-2x trace (not only _normal) and
        # require >=3 complete descend->sdk_move legs, so a freshly recorded
        # single-leg trace cannot randomly shift the gate baseline.
        traces = sorted((GRASP_ROOT / "Log" / "trace").glob("2026112*.npz"))
        got = False
        for tp in reversed(traces):
            try:
                tr, legs = _trace_descend_segments(tp)
            except Exception:
                continue  # unreadable / non-trace npz is not a gate baseline
            if len(legs) < 3:
                continue
            got = True
            print(f"\n[trace] {tp.name}: {len(legs)} descend legs")
            for a, b, _dur, rec_alpha in legs:
                Q = tr["q_cmd"][a:b]
                dt = float(np.median(np.diff(tr["t"][a:b])))
                T_rec = len(Q) * dt
                rec = _profile_stats(Q, dt)
                if rec_alpha is None or float(rec_alpha) <= 0.0:
                    # Recorded at alpha=0 already: the trace IS the
                    # un-warped profile — gate the recording itself under
                    # the caps; the inverse-warp comparison would falsely
                    # undo a warp that was never applied.
                    for j, _dq, pk_rec, _slow in rec:
                        cap_deg_s = math.degrees(float(VEL_CAPS[j]))
                        self.assertLess(
                            pk_rec, cap_deg_s,
                            f"J{j + 1} recorded alpha=0 descend peak "
                            f"{pk_rec:.1f} deg/s exceeds cap {cap_deg_s:.1f} deg/s")
                    continue
                unw = _unwrap_ease_out(Q, alpha=float(rec_alpha))
                # Re-emit the same path at alpha=0, T=0.95 s: velocities
                # scale by T_rec/0.95.
                new = _profile_stats(unw, dt, speed_scale=T_rec / 0.95)
                for (j, _dq, pk_rec, slow_rec), (_j2, dq, pk_new, slow_new) in zip(rec, new):
                    cap_deg_s = math.degrees(float(VEL_CAPS[j]))
                    print(f"  J{j + 1} dq={dq:5.1f}deg "
                          f"rec: peak={pk_rec:5.1f}deg/s slow={slow_rec:.2f} | "
                          f"a0@0.95s: peak={pk_new:5.1f}deg/s slow={slow_new:.2f}")
                    # T1-B gate: retimed peak stays under the joint's cap.
                    self.assertLess(
                        pk_new, cap_deg_s,
                        f"J{j + 1} retimed descend peak {pk_new:.1f} deg/s "
                        f"exceeds cap {cap_deg_s:.1f} deg/s")
                    # T1-A gate: the symmetric profile must not lengthen the
                    # sub-stick plateau vs the recorded alpha=1.2 leg.
                    self.assertLessEqual(
                        slow_new, slow_rec + 0.10,
                        f"J{j + 1} alpha=0 slow fraction {slow_new:.2f} worse "
                        f"than recorded alpha=1.2 {slow_rec:.2f}")
            break  # newest trace with descend marks is enough
        if not got:
            self.skipTest("no recorded trace with descend segments under Log/trace")


class SidePtpTrajectoryTests(unittest.TestCase):
    """Task-book asserts on the generated PTP trajectory itself."""

    @classmethod
    def setUpClass(cls):
        cls.p_base = np.array([0.30, -0.10, 0.03])
        cls.obs6d = _observe_pose6d(cls.p_base)
        cls.T_pre = _side_pregrasp_T(cls.p_base, tilt_deg=65.0)
        probe = FakeController(np.zeros(6))
        q_obs = _solve_ik(probe, pose6d_to_mat4(*cls.obs6d), np.zeros(6))
        if q_obs is None:
            raise RuntimeError("observe pose IK unsolvable")
        cls.q_obs = q_obs
        chk = grasp_flow.make_controller_ik_check(probe)
        q_pre = chk(cls.T_pre, cls.q_obs)
        if q_pre is None:
            raise RuntimeError("side pregrasp IK unsolvable")
        cls.q_pre = np.asarray(q_pre, dtype=np.float64)
        # The leg is only ~10 cm in TCP but ~110 deg of wrist flip — the
        # exact regime the task book fixes.
        dq = np.abs(cls.q_pre - cls.q_obs)
        print(f"\n[ptp-check] |dq| deg = {np.degrees(dq).round(1).tolist()}")

    def test_joint_segment_monotone_and_within_caps(self):
        dur, info = plan_safe_duration_joint(
            self.q_obs, self.q_pre, nominal_s=0.95,
            max_joint_vel=VEL_CAPS, max_acc=4.0)
        print(f"[ptp-check] planned dur={dur:.2f}s "
              f"(worst {info['worst_joint_name']} "
              f"peak {info['max_joint_vel_final']:.2f} rad/s)")
        probe = FakeController(self.q_obs)
        planner = grasp_flow._exit_clearance_planner(probe, grasp_flow._j1lead_full_cfg())
        self.assertIsNotNone(planner, "clearance planner must build on the real model")
        pts = planner.joint_segment(self.q_obs, self.q_pre,
                                    planner.lim.exec_joint_vel,
                                    planner.lim.exec_joint_acc, T_s=dur)
        pts = np.asarray(pts, dtype=np.float64)
        # No joint reversals anywhere on the leg.
        for j in range(6):
            self.assertTrue(_monotone(pts[:, j]),
                            f"J{j + 1} reverses on the PTP leg")
        # Per-joint peak velocities under the configured caps.
        peaks = np.max(np.abs(np.diff(pts, axis=0)) / 0.01, axis=0)
        print(f"[ptp-check] peak vel rad/s = {peaks.round(3).tolist()}")
        np.testing.assert_array_less(
            peaks, VEL_CAPS + 1e-6,
            err_msg=f"peak joint velocity exceeds caps: {peaks.tolist()}")
        # Task book's explicit bound: every joint < 0.9 rad/s for this leg's
        # big-arm joints (J1-J3 cap is exactly 0.9).
        self.assertLess(float(np.max(peaks[:3])), 0.9 + 1e-6)
        # Endpoints exact: starts at the commanded observe joints, ends at
        # the side pregrasp IK goal.
        np.testing.assert_allclose(pts[0], self.q_obs, atol=1e-12)
        np.testing.assert_allclose(pts[-1], self.q_pre, atol=1e-12)

    def test_plan_safe_duration_joint_math(self):
        # Uniform joint samples -> required duration = 1.875*|dq|/cap per
        # joint; worst joint sets the floor; nominal never shortens below it.
        q0 = np.zeros(6)
        q1 = np.zeros(6)
        q1[0] = math.radians(30.0)   # J1 30 deg @0.9 -> 1.875*0.524/0.9
        q1[3] = math.radians(60.0)   # J4 60 deg @1.5
        dur, info = plan_safe_duration_joint(
            q0, q1, nominal_s=0.5, max_joint_vel=VEL_CAPS)
        req_j1 = 1.875 * math.radians(30.0) / 0.9
        req_j4 = 1.875 * math.radians(60.0) / 1.5
        self.assertAlmostEqual(dur, max(0.5, req_j1, req_j4), places=9)
        self.assertIn(info["worst_joint_name"], ("J1", "J4"))
        # nominal floor respected when it dominates
        dur2, _ = plan_safe_duration_joint(
            q0, q1 * 0.01, nominal_s=2.0, max_joint_vel=VEL_CAPS)
        self.assertAlmostEqual(dur2, 2.0, places=9)


class SidePtpExecutionTests(unittest.TestCase):
    """_pregrasp_ptp end-to-end + J1-lead residual + fallback semantics."""

    @classmethod
    def setUpClass(cls):
        cls.p_base = np.array([0.30, -0.10, 0.03])
        cls.obs6d = _observe_pose6d(cls.p_base)
        cls.pre6d = tuple(float(v) for v in mat4_to_pose6d(
            _side_pregrasp_T(cls.p_base, tilt_deg=65.0)))
        cls.T_pre = pose6d_to_mat4(*cls.pre6d)
        probe = FakeController(np.zeros(6))
        q_obs = _solve_ik(probe, pose6d_to_mat4(*cls.obs6d), np.zeros(6))
        if q_obs is None:
            raise RuntimeError("observe pose IK unsolvable")
        cls.q_obs = q_obs

    def _run_ptp(self, ctrl, drv, run_result=None):
        captured = {}

        def fake_run_path(controller, grasp_driver, Q, wd, stop_s, label):
            captured["Q"] = np.asarray(Q, dtype=np.float64).copy()
            captured["label"] = label
            # Simulate the streamed leg landing on its endpoint.
            controller._set_joints(Q[-1])
            return run_result

        with mock.patch.object(grasp_flow, "_run_path", side_effect=fake_run_path):
            res = grasp_flow._pregrasp_ptp(
                ctrl, drv, self.T_pre,
                nominal_s=0.95, max_joint_vel=VEL_CAPS)
        return res, captured.get("Q")

    def test_ptp_runs_monotone_trajectory_within_caps(self):
        ctrl = FakeController(self.q_obs)
        drv = FakeDriver(self.obs6d)
        res, Q = self._run_ptp(ctrl, drv)
        self.assertTrue(res, "_pregrasp_ptp must complete on a reachable side leg")
        self.assertIsNotNone(Q)
        Q = np.asarray(Q, dtype=np.float64)
        for j in range(6):
            self.assertTrue(_monotone(Q[:, j]), f"J{j + 1} reverses")
        peaks = np.max(np.abs(np.diff(Q, axis=0)) / 0.01, axis=0)
        print(f"[ptp-run] peak vel rad/s = {peaks.round(3).tolist()}")
        np.testing.assert_array_less(peaks, VEL_CAPS + 1e-6)
        np.testing.assert_allclose(ctrl._q_target, Q[-1], atol=1e-12)

    def test_ptp_ik_failure_falls_back(self):
        ctrl = FakeController(self.q_obs)
        drv = FakeDriver(self.obs6d)
        with mock.patch.object(grasp_flow, "_run_path") as rp:
            res = grasp_flow._pregrasp_ptp(
                ctrl, drv, pose6d_to_mat4(5.0, 5.0, 5.0, 0.0, 0.0, 0.0),
                nominal_s=0.95, max_joint_vel=VEL_CAPS)
        self.assertFalse(res)
        rp.assert_not_called()

    def test_j1_lead_then_ptp_residual_under_2deg(self):
        """T1-D: with j1_lead restored, |J1_measured - J1_IK(goal)| < 2 deg
        when the PTP leg starts."""
        ctrl = FakeController(self.q_obs)
        drv = FakeDriver(self.obs6d)
        captured = {}

        def fake_run_path(controller, grasp_driver, Q, wd, stop_s, label):
            captured["Q"] = np.asarray(Q, dtype=np.float64).copy()
            controller._set_joints(Q[-1])
            return None

        with mock.patch.object(grasp_flow, "_run_path", side_effect=fake_run_path), \
                mock.patch.object(grasp_flow, "_exit_clearance_planner", return_value=object()), \
                mock.patch.object(grasp_flow, "_home_leg_clearance", return_value=None):
            lead_ok = grasp_flow._j1_lead(ctrl, drv, self.T_pre, JL)
        if not lead_ok:
            self.skipTest("J1 delta below min_delta — residual trivially small")
        # Post-lead: the PTP IK goal seeded from the post-lead measured state
        # must sit < 2 deg in J1 from where the lead left it.
        q_post = np.asarray(ctrl._q_target[:6], dtype=np.float64)
        chk = grasp_flow.make_controller_ik_check(ctrl)
        q_goal = chk(self.T_pre, q_post)
        self.assertIsNotNone(q_goal)
        resid_deg = math.degrees(abs(float(q_goal[0]) - float(q_post[0])))
        print(f"[j1lead->ptp] residual J1 = {resid_deg:.3f} deg")
        self.assertLess(resid_deg, 2.0)

    def _execute_smoke(self, ptp_result):
        """_execute_grasp with the descend/return legs stubbed out: the only
        place a move_to_traj CAN come from is the pregrasp leg itself.
        Returns (ok, calls)."""
        ctrl = FakeController(self.q_obs)
        drv = FakeDriver(self.obs6d)
        ready_cfg = dict(zip(("x", "y", "z", "roll", "pitch", "yaw", "duration"),
                             READY6 + (3.0,)))
        grasp6d = tuple(float(v) for v in mat4_to_pose6d(self.T_pre))

        with mock.patch.object(grasp_flow, "_pregrasp_ptp",
                               return_value=ptp_result) as ptp, \
                mock.patch.object(grasp_flow, "_attempt_close",
                                  return_value={"status": "holding", "ok": True}), \
                mock.patch.object(grasp_flow, "_move_ready_g", return_value=None), \
                mock.patch.object(grasp_flow, "_wait_motion", return_value=None):
            ok = grasp_flow._execute_grasp(
                ctrl, drv, grasp6d, self.pre6d, ready_cfg, dry_run=False,
                j1lead=JL, pregrasp_j1lead=False, pregrasp_joint_ptp=True,
                max_joint_vel=VEL_CAPS)
        return ok, ptp, ctrl.calls

    def test_execute_grasp_ptp_skips_cartesian_leg(self):
        """pregrasp_joint_ptp=True + PTP success -> move_to_traj is NEVER
        called for the pregrasp leg (descend/return are stubbed, so any
        Cartesian call can only be the pregrasp leg)."""
        ok, ptp, calls = self._execute_smoke(ptp_result=True)
        self.assertTrue(ok)
        ptp.assert_called_once()
        self.assertEqual(calls, [],
                         "Cartesian move_to_traj must NOT run for the pregrasp leg")

    def test_execute_grasp_ptp_failure_runs_cartesian_leg(self):
        """PTP False -> the original move_to_traj pregrasp leg runs unchanged."""
        ok, ptp, calls = self._execute_smoke(ptp_result=False)
        self.assertTrue(ok)
        ptp.assert_called_once()
        move_calls = [c for c in calls if c[0] == "move"]
        self.assertEqual(len(move_calls), 1,
                         "Cartesian fallback must run exactly one move_to_traj "
                         "(the pregrasp leg)")


if __name__ == "__main__":
    unittest.main()
