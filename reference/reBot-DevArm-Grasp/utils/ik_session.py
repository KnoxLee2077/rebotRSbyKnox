"""Offline planner construction and verified joint trajectory streaming.

Motion never goes through RebotArmEndPose.move_to_traj here. Every move is
a joint trajectory planned + verified offline by utils.ik_candidates, then
streamed into controller._q_target by TrajectoryRunner at the planner dt.
"""

from __future__ import annotations

import math
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Optional

import numpy as np

from . import ik_candidates as ikc
from .estop import check_active as _estop_check, get_active as _estop_get


def _estop_ctx(text: str) -> None:
    es = _estop_get()
    if es is not None and not es.latched:
        es.context = text


# ---------------------------------------------------------------------------
# Setup helpers
# ---------------------------------------------------------------------------

def build_planner(T_hand_eye, grasp_cfg: dict[str, Any], ik_cfg: dict[str, Any],
                  table_z_fn: Callable[[float, float], float], model: Any = None):
    mcfg = dict(ik_cfg.get("motion") or {})
    lim = ikc.MotionLimits()
    for k, v in mcfg.items():
        if k == "joint_staging":
            lim.joint_staging = str(v or "none")
        elif k == "approach_method":
            lim.approach_method = str(v or "cartesian")
        elif hasattr(lim, k) and v is not None:
            setattr(lim, k, float(v))
    if lim.joint_staging not in ("none", "j1_first"):
        raise ValueError(f"motion.joint_staging must be none|j1_first, got {lim.joint_staging!r}")
    if lim.approach_method not in ("cartesian", "joint_if_straight"):
        raise ValueError(
            f"motion.approach_method must be cartesian|joint_if_straight, got {lim.approach_method!r}")
    center_source = str(ik_cfg.get("center_source") or "top_surface")
    if center_source not in ("top_surface", "ordinary"):
        raise ValueError(
            f"ik_candidates.center_source must be top_surface|ordinary, got {center_source!r}")
    lim.finger_clearance_m = float(grasp_cfg.get("fingertip_clearance_m", lim.finger_clearance_m))
    finger = ikc.FingerGeom(
        half_span_m=float(grasp_cfg.get("finger_half_span_m", 0.04)),
        beyond_tcp_m=float(grasp_cfg.get("fingertip_beyond_tcp_m", 0.0)),
        finger_len_m=float(ik_cfg.get("finger_len_m", 0.042)),
        half_thickness_m=float(ik_cfg.get("finger_half_thickness_m", 0.010)),
    )
    pp = SimpleNamespace(
        pregrasp_offset_m=float(grasp_cfg.get("pregrasp_offset_m", 0.08)),
        demo_raise_m=float(ik_cfg.get("demo_raise_m", 0.05)),
        lift_m=float(ik_cfg.get("lift_m", 0.08)),
        min_lift_m=float(ik_cfg.get("min_lift_m", 0.02)),
        lift_step_m=float(ik_cfg.get("lift_step_m", 0.01)),
        max_raise_m=float(ik_cfg.get("max_finger_raise_m", 0.015)),
        pre_top_clear_m=float(ik_cfg.get("pregrasp_top_clearance_m", 0.008)),
    )
    planner = ikc.ArmPlanner(T_hand_eye, lim, finger, table_z_fn, model=model,
                             collision_cfg=ik_cfg.get("collision"))
    planner.center_source = center_source
    return planner, pp, lim


def ready_q_offline(planner: ikc.ArmPlanner, ready_cfg: dict[str, Any], seed: np.ndarray) -> np.ndarray:
    """Joint config of the ready pose (offline stand-in for the live command)."""
    from reBotArm_control_py.kinematics.inverse_kinematics import pos_rot_to_se3

    T = pos_rot_to_se3(np.array([ready_cfg.get("x", 0.25), ready_cfg.get("y", 0.0), ready_cfg.get("z", 0.35)], dtype=np.float64),
                       roll=float(ready_cfg.get("roll", 0.0)), pitch=float(ready_cfg.get("pitch", 0.7)),
                       yaw=float(ready_cfg.get("yaw", 0.0))).homogeneous
    q, _ = planner.ik(T, [seed, np.zeros(planner.n)], prefer=np.asarray(seed, dtype=np.float64)[: planner.n], margin_deg=0.0)
    if q is None:
        raise RuntimeError("ready pose IK failed")
    return q


# ---------------------------------------------------------------------------
# Trajectory streaming
# ---------------------------------------------------------------------------

class RunResult:
    def __init__(self, status: str, idx: float, q_last: np.ndarray) -> None:
        self.status = status   # done | aborted | preempted
        self.idx = idx         # fractional sample index reached
        self.q_last = q_last


class TrajectoryRunner:
    """Streams a verified joint trajectory into controller._q_target."""

    def __init__(self, controller: Any, dt: float, n: int = 6, stop_time_s: float = 0.4,
                 start_tol_deg: float = 0.5, smooth_cfg: Optional[dict[str, Any]] = None,
                 fk: Optional[Callable[[np.ndarray], np.ndarray]] = None) -> None:
        self.c = controller
        self.dt = float(dt)
        self.n = n
        self.stop_time_s = float(stop_time_s)
        self.start_tol = math.radians(start_tol_deg)
        self._smooth_cfg = smooth_cfg
        self._fk = fk
        self._abort = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._state: dict[str, Any] = {}

    def q_cmd(self) -> np.ndarray:
        return np.array(self.c._q_target[: self.n], dtype=np.float64)

    def q_meas(self) -> np.ndarray:
        return np.asarray(self.c.rebotarm.get_state(request_feedback=False)[0][: self.n], dtype=np.float64)

    def _stop_sdk_thread(self) -> None:
        th = getattr(self.c, "_send_thread", None)
        if th is not None and th.is_alive() and th is not self._thread:
            self.c._stop_send.set()
            th.join(timeout=5.0)
        self.c._stop_send.clear()

    def run(self, pts: np.ndarray, poll: Optional[Callable[[], bool]] = None) -> RunResult:
        _estop_check()   # global Ctrl+Space e-stop latched → never start streaming
        pts = np.asarray(pts, dtype=np.float64)
        q0 = self.q_cmd()
        jump = float(np.max(np.abs(pts[0] - q0)))
        if jump > self.start_tol:
            raise RuntimeError(f"trajectory start is {math.degrees(jump):.2f} deg from the current command — refused")
        self._stop_sdk_thread()
        self._abort.clear()
        self._state = {"status": "running", "idx": 0.0, "q": pts[0].copy()}
        th = threading.Thread(target=self._loop, args=(pts,), daemon=True)
        self._thread = th
        self.c._send_thread = th   # _wait_motion / move_to_traj see and can preempt it
        self.c._moving = True
        th.start()
        while th.is_alive():
            if poll is not None and not self._abort.is_set():
                if poll():
                    self._abort.set()
            else:
                time.sleep(0.01)
            th.join(timeout=0.001)
        self.c._moving = False
        _estop_check()   # e-stop preempted this stream → unwind the session
        return RunResult(self._state["status"], float(self._state["idx"]), np.array(self._state["q"]))

    def request_stop(self) -> None:
        self._abort.set()

    def stop_and_join(self, timeout: float = 3.0) -> None:
        """Smooth stop of a still-running trajectory (exception path)."""
        th = self._thread
        if th is not None and th.is_alive():
            self._abort.set()
            th.join(timeout=timeout)

    def _write(self, q: np.ndarray, idx: float) -> None:
        self.c._q_target[: self.n] = q
        self._state["q"] = q
        self._state["idx"] = idx

    def _loop(self, pts: np.ndarray) -> None:
        st = getattr(self.c, "_smooth_stream", None)
        if st is not None:
            return self._loop_stream(pts, st)
        self._loop_legacy(pts)

    def _loop_stream(self, pts: np.ndarray, st: Any) -> None:
        """Same verified samples and timing, but handed to the control
        thread as one time-stamped trajectory (C1 interpolation at 500 Hz +
        MIT velocity feed-forward) instead of a 100 Hz staircase."""
        from utils.smooth_motion import blend_start, smooth_path
        scfg = self._smooth_cfg or {}
        sig = float(scfg.get("clik_smooth_sigma_s", 0.0)) / self.dt
        Q = pts
        if sig > 0.0 and len(pts) >= 5:
            F = smooth_path(pts, sig)
            ok = True
            dmm, ddeg = 0.0, 0.0
            if self._fk is not None:
                for i in range(0, len(pts), max(1, len(pts) // 40)):
                    Ta, Tb = self._fk(pts[i]), self._fk(F[i])
                    dmm = max(dmm, float(np.linalg.norm(Ta[:3, 3] - Tb[:3, 3])) * 1000.0)
                    cth = (float(np.trace(Ta[:3, :3].T @ Tb[:3, :3])) - 1.0) / 2.0
                    ddeg = max(ddeg, math.degrees(math.acos(max(-1.0, min(1.0, cth)))))
                ok = dmm <= float(scfg["clik_smooth_max_dev_mm"]) and ddeg <= float(scfg["clik_smooth_max_dev_deg"])
            if ok:
                Q = F
            self._state["smooth"] = {"applied": bool(ok), "dev_mm": dmm, "dev_deg": ddeg}
        Q = blend_start(Q, self.q_cmd(), self.dt, 0.2, math.degrees(self.start_tol) + 0.1)
        n_pts = len(Q)
        gen = st.load(Q, self.dt, t0=time.perf_counter() + 0.002)
        t_end = st.end_time()
        while True:
            now = time.perf_counter()
            u = st.index(now) if st.gen == gen else self._state["idx"]
            self._state["idx"] = float(u)
            self._state["q"] = self.q_cmd()
            if self.c._stop_send.is_set():
                if st.gen == gen:
                    st.cut(now, 0.1)
                self._state["status"] = "preempted"
                return
            if st.gen != gen and st.done_gen != gen:
                self._state["status"] = "preempted"   # e-stop / another writer took the arm
                return
            if self._abort.is_set() and u > 0.0:
                N = max(1, int(round(self.stop_time_s / self.dt)))
                last = float(n_pts - 1)
                uu, us = float(u), [float(u)]
                for k in range(1, N + 1):
                    uu = min(uu + (1.0 - k / N), last)
                    us.append(uu)
                    if uu >= last:
                        break
                us = np.asarray(us)
                j = np.minimum(np.floor(us).astype(int), n_pts - 2)
                f = (us - j)[:, None]
                Qd = (1.0 - f) * Q[j] + f * Q[j + 1]
                V = np.gradient(Qd, self.dt, axis=0) if len(Qd) > 1 else np.zeros_like(Qd)
                V[-1] = 0.0
                g2 = st.load(Qd, self.dt, t0=now, V=V, rest_ends=False)
                t2 = st.end_time()
                while (time.perf_counter() < t2 + 0.05 and st.gen == g2 and st.done_gen != g2
                       and not self.c._stop_send.is_set()):
                    st.wait_gen_end(g2, 0.01)
                self._state["idx"] = float(us[-1])
                self._state["q"] = self.q_cmd()
                self._state["status"] = "aborted"
                return
            if now >= t_end or st.done_gen == gen:
                t_lim = now + 0.05
                while st.active and st.gen == gen and time.perf_counter() < t_lim:
                    st.wait_gen_end(gen, 0.002)
                self._state["idx"] = float(n_pts - 1)
                self._state["q"] = self.q_cmd()
                self._state["status"] = "done"
                return
            st.wait_gen_end(gen, 0.01)

    def _loop_legacy(self, pts: np.ndarray) -> None:
        n_pts = len(pts)
        t0 = time.perf_counter()
        i = 0
        while i < n_pts:
            if self.c._stop_send.is_set():
                self._state["status"] = "preempted"
                return
            if self._abort.is_set() and i > 0:
                self._decel(pts, i - 1, t0 + i * self.dt)
                self._state["status"] = "aborted"
                return
            self._write(pts[i].copy(), float(i))
            i += 1
            _sleep_until(t0 + i * self.dt)
        self._state["status"] = "done"

    def _decel(self, pts: np.ndarray, i_last: int, t_next: float) -> None:
        """Keep following the path with the index speed ramping 1 -> 0 over
        stop_time_s (advance = stop_time/2 worth of path): velocity decays
        linearly, no step in the command."""
        N = max(1, int(round(self.stop_time_s / self.dt)))
        u = float(i_last)
        last = len(pts) - 1
        for k in range(1, N + 1):
            u = min(u + (1.0 - k / N), float(last))
            j = int(math.floor(u))
            f = u - j
            q = pts[j] if j >= last else (1.0 - f) * pts[j] + f * pts[j + 1]
            self._write(np.asarray(q, dtype=np.float64).copy(), u)
            _sleep_until(t_next + (k - 1) * self.dt)
            if u >= last:
                break


def _sleep_until(t: float) -> None:
    dt = t - time.perf_counter()
    if dt > 0:
        time.sleep(dt)


def _jsonable(v: Any) -> Any:
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, Path):
        return str(v)
    return v
