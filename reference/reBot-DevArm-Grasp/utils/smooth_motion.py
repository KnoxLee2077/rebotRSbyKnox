"""Smooth joint-setpoint streaming for the reBot arm (no SDK changes).

Why the arm stuttered (see the 20261110 smoothness report):
  * the SDK sender wrote a new position every 10 ms with a *relative*
    ``time.sleep`` (drift + GIL jitter), the 500 Hz MIT loop then held each
    value: a 100 Hz staircase -> kp*dq torque pulses every 10 ms;
  * MIT ``vel`` was always 0, so kd (10 on J2/J3) braked every motion and the
    joints lagged / surged with load;
  * CLIK points carry ~1e-4 rad solver noise -> ~10 rad/s^2 acceleration noise;
  * each move started from the *measured* joints, not the current command ->
    a step in the command at every move start;
  * the 500 Hz loop itself used relative sleeps and was starved by the main
    thread (GIL switch interval 5 ms).

What this module does:
  * ``SetpointStream``: a time-stamped joint trajectory evaluated by the
    CONTROL thread at its actual tick time with C1 cubic Hermite
    interpolation -> continuous position AND a consistent velocity that is
    sent as MIT velocity feed-forward (kd no longer fights the motion).
  * ``smooth_path``: zero-phase Gaussian smoothing of CLIK joint paths (end
    points exact, max Cartesian deviation checked by the caller).
  * ``blend_start``: removes the command step at a move start.
  * ``smooth_send_loop``: drop-in replacement for the SDK sender thread.
  * ``deadline_control_loop``: absolute-deadline 500 Hz loop + GIL tuning.

Speeds are unchanged: the same samples / durations as before are streamed.
"""
from __future__ import annotations

import gc
import math
import os
import sys
import threading
import time
from typing import Any, Callable, Optional, Sequence

import numpy as np

DEFAULTS: dict[str, Any] = {
    "enabled": True,
    "vel_ff_gain": 1.0,          # MIT vel = gain * planned joint velocity
    "vel_ff_max": 1.5,           # rad/s clip of the feed-forward
    "clik_smooth_sigma_s": 0.03, # Gaussian sigma for CLIK joint paths (0 = off)
    "clik_smooth_max_dev_mm": 0.8,
    "clik_smooth_max_dev_deg": 0.5,
    "start_blend_s": 0.3,        # fade-out of the command->plan start offset
    "start_blend_max_deg": 1.5,  # above this a min-jerk transition is prepended
    "stop_decel_s": 0.15,        # preempted SDK stream: decel instead of a hard hold
    "deadline_loop": True,       # absolute-deadline 500 Hz control loop
    "switch_interval_s": 0.001,  # sys.setswitchinterval (CPython default 0.005)
    "gc_freeze": True,           # gc.freeze() after start: fewer long GC pauses
    "rt_priority": 0,            # >0: try SCHED_FIFO for the control thread (needs CAP_SYS_NICE)
}


def _mj(s: np.ndarray) -> np.ndarray:
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


# ---------------------------------------------------------------------------
# ease-out time warp (descend leg: fast far away, gentle near the object)
# ---------------------------------------------------------------------------

# Upper bound for warp_ease_out's alpha: the time map
#   utilde(u) = u + alpha*u*(1-u)^2
# stays strictly increasing on alpha in [0, 2] (min derivative 1 - alpha/3
# at u = 2/3), so alpha <= 2.0 can never reverse the path. Beyond that the
# map folds back on itself — a hard config error, not a silent clamp.
EASE_OUT_MAX_ALPHA = 2.0


def warp_ease_out(Q: np.ndarray, alpha: float) -> np.ndarray:
    """Re-time a sampled joint path into a front-loaded ease-out profile.

    Pure time reparameterization: output row k evaluates the ORIGINAL path
    at fractional index ``utilde_k*(N-1)`` with
    ``utilde(u) = u + alpha*u*(1-u)^2``. The spatial path, the collision
    envelope and both endpoints are unchanged; only the velocity profile
    shifts — its peak moves earlier (open space, away from the object) and
    the final third slows into a long gentle approach. Start/end velocity
    and acceleration stay zero, so the streamed motion still begins and
    ends exactly at rest.

    Resampling uses the same C1 cubic Hermite scheme as SetpointStream.eval
    (central-difference tangents on a unit index grid, zero end tangents),
    so the streamed points interpolate identically downstream.

    ``alpha == 0.0`` or ``len(Q) < 3`` returns a byte-identical copy —
    default-off keeps every existing trajectory untouched. bool, NaN, inf,
    negative and ``alpha > EASE_OUT_MAX_ALPHA`` raise ValueError (the map
    would stop being strictly increasing)."""
    if isinstance(alpha, (bool, np.bool_)) \
            or not isinstance(alpha, (int, float, np.integer, np.floating)) \
            or not math.isfinite(float(alpha)) \
            or float(alpha) < 0.0 or float(alpha) > EASE_OUT_MAX_ALPHA:
        raise ValueError(
            f"ease_out_alpha must be a finite number in "
            f"[0.0, {EASE_OUT_MAX_ALPHA}] (0 = off), got {alpha!r}")
    Q = np.asarray(Q, dtype=np.float64)
    N = len(Q)
    if float(alpha) == 0.0 or N < 3:
        return Q.copy()
    u = np.linspace(0.0, 1.0, N)
    ut = u + float(alpha) * u * (1.0 - u) ** 2
    x = ut * float(N - 1)
    i = np.clip(np.floor(x).astype(np.int64), 0, N - 2)
    s = np.clip(x - i, 0.0, 1.0)
    # C1 Hermite tangents on the unit index grid — identical to the ones
    # SetpointStream.load derives from the samples (dt = 1 index).
    V = np.gradient(Q, 1.0, axis=0)
    V[0] = 0.0
    V[-1] = 0.0
    s2, s3 = s * s, s * s * s
    out = ((2.0 * s3 - 3.0 * s2 + 1.0)[:, None] * Q[i]
           + (s3 - 2.0 * s2 + s)[:, None] * V[i]
           + (-2.0 * s3 + 3.0 * s2)[:, None] * Q[i + 1]
           + (s3 - s2)[:, None] * V[i + 1])
    out[0] = Q[0]
    out[-1] = Q[-1]
    return out


def ease_out_peak_ratio(alpha: float) -> float:
    """Velocity-peak amplification of the composite ease-out profile.

    The warped min-jerk phase is ``s(u) = mj(u + alpha*u*(1-u)^2)``; this
    returns ``max(ds/du)`` divided by the standard quintic peak 1.875 —
    i.e. the factor by which warp_ease_out raises the trajectory's peak
    joint velocity at equal duration (alpha = 1.2 -> ~1.173). Callers
    shrink a joint-velocity budget by this ratio so the WARPED peak still
    fits. ``alpha <= 0`` (off) is exactly 1.0 — unchanged behaviour."""
    a = float(alpha)
    if a <= 0.0:
        return 1.0
    u = np.linspace(0.0, 1.0, 2001)
    ut = u + a * u * (1.0 - u) ** 2
    s = _mj(ut)
    return float(np.max(np.gradient(s, u)) / 1.875)


# ---------------------------------------------------------------------------
# path conditioning
# ---------------------------------------------------------------------------

def smooth_path(Q: np.ndarray, sigma_samples: float) -> np.ndarray:
    """Zero-phase Gaussian smoothing along the path with odd reflection at
    both ends (keeps a rest start / rest end at rest), end points exact."""
    Q = np.asarray(Q, dtype=np.float64)
    N = len(Q)
    if N < 5 or sigma_samples <= 0.0:
        return Q.copy()
    r = int(math.ceil(3.0 * sigma_samples))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma_samples) ** 2)
    k /= k.sum()
    X = np.pad(Q, ((r, r), (0, 0)), mode="reflect", reflect_type="odd")
    F = np.empty_like(Q)
    for j in range(Q.shape[1]):
        F[:, j] = np.convolve(X[:, j], k, mode="valid")
    w = np.linspace(0.0, 1.0, N)[:, None]
    F += (1.0 - w) * (Q[0] - F[0]) + w * (Q[-1] - F[-1])
    return F


def blend_start(Q: np.ndarray, q_cmd: np.ndarray, dt: float, blend_s: float, max_deg: float,
                trans_vel: float = 0.3) -> np.ndarray:
    """Make the stream start exactly at the current command q_cmd. Small
    offsets (<= max_deg) fade out over blend_s with a min-jerk weight; larger
    ones get a prepended rest-to-rest min-jerk transition."""
    Q = np.asarray(Q, dtype=np.float64)
    q_cmd = np.asarray(q_cmd, dtype=np.float64)[: Q.shape[1]]
    off = q_cmd - Q[0]
    big = float(np.max(np.abs(off)))
    if big < 1e-9:
        return Q.copy()
    if big <= math.radians(max_deg):
        m = int(min(len(Q) // 2, max(2, round(blend_s / dt))))
        out = Q.copy()
        if m >= 2:
            s = np.linspace(0.0, 1.0, m)
            out[:m] += off[None, :] * (1.0 - _mj(s))[:, None]
            return out
    T = max(0.2, 1.875 * big / trans_vel)
    n = max(2, int(math.ceil(T / dt)) + 1)
    tr = q_cmd[None, :] - off[None, :] * _mj(np.linspace(0.0, 1.0, n))[:, None]
    return np.vstack([tr[:-1], Q])


def stop_profile(q: np.ndarray, v: np.ndarray, T: float, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Samples of a smooth stop from (q, v): velocity v*(1-3s^2+2s^3)
    (zero jerk start, zero accel end), travel v*T/2."""
    n = max(2, int(math.ceil(T / dt)) + 1)
    s = np.linspace(0.0, 1.0, n)[:, None]
    Q = q[None, :] + v[None, :] * T * (s - s ** 3 + 0.5 * s ** 4)
    V = v[None, :] * (1.0 - 3 * s ** 2 + 2 * s ** 3)
    return Q, V


# ---------------------------------------------------------------------------
# setpoint stream (written by planner threads, read by the control thread)
# ---------------------------------------------------------------------------

class SetpointStream:
    def __init__(self, n: int = 6) -> None:
        self.n = n
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._Q: Optional[np.ndarray] = None
        self._V: Optional[np.ndarray] = None
        self._A: Optional[np.ndarray] = None
        self._t0 = 0.0
        self._dt = 0.01
        self.gen = 0
        self.done_gen = -1      # generation that reached its end normally
        self.last_q: Optional[np.ndarray] = None  # last value written by tick()
        # 2026-11-23 Phase-2 T3: last ANALYTIC joint acceleration tick()
        # emitted (rad/s^2, command trajectory only — never a measured
        # derivative). GraspDriver.inertia_ff reads it each 2 ms frame.
        self.last_qdd: np.ndarray = np.zeros(self.n, dtype=np.float64)

    @property
    def active(self) -> bool:
        return self._Q is not None

    def load(self, Q: np.ndarray, dt: float, t0: Optional[float] = None, V: Optional[np.ndarray] = None,
             rest_ends: bool = True, A: Optional[np.ndarray] = None) -> int:
        Q = np.array(Q, dtype=np.float64)[:, : self.n]
        if len(Q) == 1:
            Q = np.vstack([Q, Q])
        if V is None:
            V = np.gradient(Q, dt, axis=0)
            if rest_ends:
                V[0] = 0.0
                V[-1] = 0.0
        # 2026-11-23 Phase-2 T3: sampling-grid second derivative for the
        # inertia feed-forward — piecewise-linear by eval_acc (strictly C0
        # across the 10 ms nodes, exactly 0 at both boundaries).
        # 20261124-04 T3: when the C++ planner hands down its closed-form
        # V AND A, use both verbatim — no np.gradient on the native path.
        if A is None:
            A = np.gradient(V, dt, axis=0)
            if rest_ends:
                A[0] = 0.0
                A[-1] = 0.0
            else:
                A[-1] = 0.0
        with self._lock:
            self._Q, self._V = Q, np.array(V, dtype=np.float64)[:, : self.n]
            self._A = np.array(A, dtype=np.float64)[:, : self.n]
            self._dt = float(dt)
            self._t0 = time.perf_counter() if t0 is None else float(t0)
            self.gen += 1
            self._cond.notify_all()
            return self.gen

    def clear(self) -> None:
        with self._lock:
            self._Q = self._V = self._A = None
            self.last_q = None
            self.last_qdd[:] = 0.0
            self.gen += 1
            self._cond.notify_all()

    def wait_gen_end(self, gen: int, timeout: float) -> bool:
        """Block until generation ``gen`` is no longer the active one —
        finished normally, dropped by ``clear()``, or replaced by ``load()``
        — or until ``timeout`` expires. The caller still re-checks its own
        stop/abort flags afterwards; this replaces a fixed-rate sleep poll
        with wake-on-event, not the state logic."""
        deadline = time.perf_counter() + timeout
        with self._cond:
            while self.gen == gen:
                rem = deadline - time.perf_counter()
                if rem <= 0.0:
                    return False
                self._cond.wait(rem)
        return True

    def index(self, now: float) -> float:
        with self._lock:
            if self._Q is None:
                return -1.0
            return min(max((now - self._t0) / self._dt, 0.0), float(len(self._Q) - 1))

    def end_time(self) -> float:
        with self._lock:
            return self._t0 + (len(self._Q) - 1) * self._dt if self._Q is not None else 0.0

    def eval(self, now: float) -> Optional[tuple[np.ndarray, np.ndarray, bool, float]]:
        """(q, qd, finished, fractional index) at time `now` (C1 Hermite)."""
        with self._lock:
            Q, V, dt = self._Q, self._V, self._dt
            if Q is None:
                return None
            u = (now - self._t0) / dt
            N = len(Q)
        if u <= 0.0:
            return Q[0].copy(), (V[0].copy() if u > -1e-9 else np.zeros(self.n)), False, 0.0
        if u >= N - 1:
            return Q[-1].copy(), np.zeros(self.n), True, float(N - 1)
        i = int(u)
        s = u - i
        s2, s3 = s * s, s * s * s
        q = ((2 * s3 - 3 * s2 + 1) * Q[i] + (s3 - 2 * s2 + s) * dt * V[i]
             + (-2 * s3 + 3 * s2) * Q[i + 1] + (s3 - s2) * dt * V[i + 1])
        qd = ((6 * s2 - 6 * s) / dt * Q[i] + (3 * s2 - 4 * s + 1) * V[i]
              + (-6 * s2 + 6 * s) / dt * Q[i + 1] + (3 * s2 - 2 * s) * V[i + 1])
        return q, qd, False, u

    def eval_acc(self, now: float) -> np.ndarray:
        """Joint acceleration (rad/s^2) of the loaded path at ``now``.

        Piecewise-LINEAR interpolation of the sampling-grid second
        derivative: strictly C0 across the 10 ms nodes (no cubic
        2nd-derivative staircase), exactly 0 outside the stream and at
        both boundaries (rest ends are zeroed in load()). Command
        trajectory only — this is the analytic qdd_cmd the inertia
        feed-forward is allowed to see; measured velocities are never
        differentiated."""
        with self._lock:
            Q, A, dt = self._Q, self._A, self._dt
            if Q is None or A is None:
                return np.zeros(self.n, dtype=np.float64)
            u = (now - self._t0) / dt
            N = len(Q)
        if u <= 0.0 or u >= N - 1:
            return np.zeros(self.n, dtype=np.float64)
        i = int(u)
        s = u - i
        return (1.0 - s) * A[i] + s * A[i + 1]

    def cut(self, now: float, stop_s: float) -> None:
        """Replace the future with a smooth stop from the current state."""
        r = self.eval(now)
        if r is None:
            return
        q, qd, done, _ = r
        if done or stop_s <= 0.0:
            self.load(np.vstack([q, q]), self._dt, t0=now)
            return
        Q, V = stop_profile(q, qd, stop_s, self._dt)
        self.load(Q, self._dt, t0=now, V=V, rest_ends=False)

    # -- control-thread side ------------------------------------------------
    def tick(self, controller: Any, now: float, gain: float = 1.0, vmax: float = 1.5) -> bool:
        """Write controller._q_target/_qd_target from the stream. Returns
        False (and does nothing) when idle. If some other code wrote
        _q_target since our last tick, that writer owns the arm: the stream
        is dropped and the velocity feed-forward zeroed."""
        if self._Q is None:
            return False
        n = self.n
        qt = controller._q_target
        if self.last_q is not None and float(np.max(np.abs(np.asarray(qt[:n]) - self.last_q))) > 1e-9:
            self.clear()
            self.last_q = None
            self.last_qdd[:] = 0.0
            controller._qd_target[:] = 0.0
            return False
        r = self.eval(now)
        if r is None:
            self.last_qdd[:] = 0.0
            return False
        q, qd, done, _ = r
        qt[:n] = q
        if done:
            controller._qd_target[:] = 0.0
            self.last_qdd[:] = 0.0
            self.done_gen = self.gen
            self.clear()
            return True
        controller._qd_target[:n] = np.clip(gain * qd, -vmax, vmax)
        # Unscaled analytic acceleration (vel_ff_gain belongs to the
        # velocity channel; GraspDriver.inertia_ff.scale owns this one).
        self.last_qdd[:n] = self.eval_acc(now)
        self.last_q = np.array(qt[:n], dtype=np.float64)
        return True


# ---------------------------------------------------------------------------
# SDK sender replacement
# ---------------------------------------------------------------------------

def smooth_send_loop(controller: Any, stream: SetpointStream, duration: float, cfg: dict[str, Any],
                     fk: Optional[Callable[[np.ndarray], np.ndarray]] = None,
                     stats: Optional[dict[str, Any]] = None,
                     ease_out_alpha: float = 0.0) -> None:
    """Drop-in for RebotArmEndPose._send_loop(duration): same samples, same
    duration, but streamed through `stream` (Hermite + velocity FF, exact
    deadlines in the control thread), CLIK noise filtered, start blended.

    ``ease_out_alpha > 0`` re-times the filtered path via warp_ease_out
    BEFORE blend_start — a pure time reparameterization (same spatial
    path, same duration, peak shifted forward, gentle tail). The start
    blend then still runs on the real physical time scale. 0.0 (default)
    is byte-identical to before."""
    c = controller
    pts = np.asarray(c._traj, dtype=np.float64)
    n = len(pts)
    if n == 0:
        c._moving = False
        return
    dt = duration / n if duration > 0 else c._dt
    Q = pts
    sig = float(cfg.get("clik_smooth_sigma_s", 0.0)) / dt
    info: dict[str, Any] = {"n": n, "dt": dt}
    if sig > 0.0 and n >= 5:
        F = smooth_path(pts, sig)
        ok = True
        if fk is not None:
            dmm, ddeg = 0.0, 0.0
            for i in range(0, n, max(1, n // 40)):
                Ta, Tb = fk(pts[i]), fk(F[i])
                dmm = max(dmm, float(np.linalg.norm(Ta[:3, 3] - Tb[:3, 3])) * 1000.0)
                cth = (float(np.trace(Ta[:3, :3].T @ Tb[:3, :3])) - 1.0) / 2.0
                ddeg = max(ddeg, math.degrees(math.acos(max(-1.0, min(1.0, cth)))))
            info.update(smooth_dev_mm=dmm, smooth_dev_deg=ddeg)
            ok = dmm <= float(cfg["clik_smooth_max_dev_mm"]) and ddeg <= float(cfg["clik_smooth_max_dev_deg"])
        if ok:
            Q = F
        info["smoothed"] = ok
    if float(ease_out_alpha) > 0.0:
        Q = warp_ease_out(Q, float(ease_out_alpha))
        info["ease_out_alpha"] = float(ease_out_alpha)
    Q = blend_start(Q, np.asarray(c._q_target, dtype=np.float64), dt, float(cfg["start_blend_s"]),
                    float(cfg["start_blend_max_deg"]))
    gen = stream.load(Q, dt, t0=time.perf_counter() + 0.002)
    if stats is not None:
        stats.update(info)
    t_end = stream.end_time()
    while True:
        if c._stop_send.is_set():
            if stream.gen == gen:
                stream.cut(time.perf_counter(), float(cfg["stop_decel_s"]))
            c._moving = False
            return
        if stream.gen != gen or time.perf_counter() >= t_end:
            break
        stream.wait_gen_end(gen, 0.005)
    c._moving = False


# ---------------------------------------------------------------------------
# control loop
# ---------------------------------------------------------------------------

def tune_runtime(cfg: dict[str, Any]) -> dict[str, Any]:
    out = {}
    si = float(cfg.get("switch_interval_s", 0.0) or 0.0)
    if si > 0.0:
        out["switch_interval_old"] = sys.getswitchinterval()
        sys.setswitchinterval(si)
        out["switch_interval"] = si
    if cfg.get("gc_freeze"):
        gc.collect()
        if hasattr(gc, "freeze"):
            gc.freeze()
            out["gc_freeze"] = True
    return out


def deadline_control_loop(arm: Any, rt_priority: int = 0, stats: Optional[dict[str, Any]] = None) -> None:
    """Replacement for RebotArm._control_loop_impl: absolute deadlines
    (t_k = t0 + k*dt, no drift; resync after an overrun > 3 dt)."""
    dt = 1.0 / arm._ctrl_rate
    if rt_priority > 0 and hasattr(os, "sched_setscheduler"):
        try:
            os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(int(rt_priority)))
            if stats is not None:
                stats["rt"] = True
        except (PermissionError, OSError):
            if stats is not None:
                stats["rt"] = False
    t_next = time.perf_counter()
    t_prev_start = t_next
    while arm._running:
        if stats is not None:
            t_start = time.perf_counter()
            gap = (t_start - t_prev_start) * 1e3
            t_prev_start = t_start
            if gap > float(stats.get("gap_max_ms", 0.0)):
                stats["gap_max_ms"] = gap
            if gap < 2.5:
                stats["gap_lt_2p5ms"] = stats.get("gap_lt_2p5ms", 0) + 1
            elif gap <= 6.0:
                stats["gap_2p5_6ms"] = stats.get("gap_2p5_6ms", 0) + 1
            else:
                stats["gap_gt_6ms"] = stats.get("gap_gt_6ms", 0) + 1
        try:
            arm._ctrl_fn(arm, dt)
        except Exception:
            if arm._running:
                raise
        if stats is not None:
            cb = (time.perf_counter() - t_start) * 1e3
            if cb > float(stats.get("cb_ms_max", 0.0)):
                stats["cb_ms_max"] = cb
            stats["cb_ms_sum"] = float(stats.get("cb_ms_sum", 0.0)) + cb
            stats["cb_n"] = int(stats.get("cb_n", 0)) + 1
        t_next += dt
        now = time.perf_counter()
        if now - t_next > 3 * dt:
            t_next = now  # overrun: resync instead of bursting
            if stats is not None:
                stats["overruns"] = stats.get("overruns", 0) + 1
        rem = t_next - now
        if rem > 0:
            time.sleep(rem)


# ---------------------------------------------------------------------------
# Joint-velocity bounded safe motion duration planning
# ---------------------------------------------------------------------------

def _to_se3_mat4(T: Any) -> np.ndarray:
    if isinstance(T, np.ndarray) and T.shape == (4, 4):
        return np.asarray(T, dtype=np.float64)
    if hasattr(T, "homogeneous"):
        return np.asarray(T.homogeneous, dtype=np.float64)
    if hasattr(T, "__len__") and len(T) == 6:
        from utils.transforms import pose6d_to_mat4
        return np.asarray(pose6d_to_mat4(*T), dtype=np.float64)
    raise ValueError(f"unsupported pose format for plan_safe_duration: {type(T)}")


def _interpolate_se3(T0: np.ndarray, T1: np.ndarray, u: float) -> np.ndarray:
    try:
        import pinocchio as pin
        a = pin.SE3(T0)
        b = pin.SE3(T1)
        return np.asarray((a * pin.exp6(pin.log6(a.inverse() * b) * float(u))).homogeneous, dtype=np.float64)
    except Exception:
        p0 = T0[:3, 3]
        p1 = T1[:3, 3]
        p_u = (1.0 - u) * p0 + u * p1
        R0 = T0[:3, :3]
        R1 = T1[:3, :3]
        R_u = (1.0 - u) * R0 + u * R1
        U, _, Vt = np.linalg.svd(R_u)
        R_ortho = U @ Vt
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = R_ortho
        T[:3, 3] = p_u
        return T


def _as_joint_vel_limits(value: Any, n_joints: int) -> np.ndarray:
    """``max_joint_vel`` as a per-joint limit array: a 1-D sequence/ndarray of
    exactly ``n_joints`` finite positive numbers. Bool elements, non-numerics,
    <=0, NaN/inf, non-sequences and wrong lengths all raise ValueError."""
    try:
        seq = list(value)
    except TypeError as exc:
        raise ValueError(
            f"max_joint_vel 必须是正标量或长度 {n_joints} 的正数序列，got {value!r}"
        ) from exc
    if len(seq) != n_joints:
        raise ValueError(
            f"max_joint_vel 长度 {len(seq)} 与关节数 {n_joints} 不一致: {value!r}")
    out = np.empty(n_joints, dtype=np.float64)
    for i, v in enumerate(seq):
        if not isinstance(v, (int, float, np.integer, np.floating)) \
                or isinstance(v, (bool, np.bool_)):
            raise ValueError(f"max_joint_vel[{i}]={v!r} 必须是正的有限数")
        fv = float(v)
        if not math.isfinite(fv) or fv <= 0.0:
            raise ValueError(f"max_joint_vel[{i}]={v!r} 必须是正的有限数")
        out[i] = fv
    return out


def plan_safe_duration(
    ik_check: Callable[[np.ndarray, np.ndarray], Optional[np.ndarray]],
    q_seed: np.ndarray,
    T_start: Any,
    T_goal: Any,
    nominal_s: float,
    max_joint_vel: float | Sequence[float] | np.ndarray,
    n_samples: int = 20,
) -> tuple[Optional[float], dict[str, Any]]:
    """Determine minimum safe duration (s) along a straight Cartesian move so no
    joint exceeds `max_joint_vel` (rad/s) under a minimum-jerk trajectory.

    `max_joint_vel` may be a positive scalar (legacy uniform limit — result
    bit-identical to before) or a per-joint 1-D sequence/ndarray of length
    n_joints with finite positive entries (e.g. a slower big-arm J1-J3 group
    and a faster wrist J4-J6 group). Illegal arrays raise ValueError.

    Returns (duration_s, info) where duration_s is None if any intermediate
    sample has no IK solution.
    """
    n_samples = max(2, int(n_samples))
    T0 = _to_se3_mat4(T_start)
    T1 = _to_se3_mat4(T_goal)
    nominal_s = float(nominal_s)
    # Scalar (incl. numpy scalar) -> the legacy uniform limit path, unchanged;
    # everything else must be a valid per-joint array (ValueError otherwise).
    scalar_vel = isinstance(max_joint_vel, (int, float, np.integer, np.floating)) \
        and not isinstance(max_joint_vel, (bool, np.bool_))
    vel_lim: Optional[np.ndarray] = None
    if scalar_vel:
        max_joint_vel = float(max_joint_vel)
    else:
        vel_lim = _as_joint_vel_limits(
            max_joint_vel, int(np.asarray(q_seed).reshape(-1).shape[0]))

    q_curr = np.asarray(q_seed, dtype=np.float64).copy()
    q_traj: list[np.ndarray] = []

    for i in range(n_samples):
        u = float(i) / float(n_samples - 1)
        T_u = _interpolate_se3(T0, T1, u)
        q_sol = ik_check(T_u, q_curr)
        if q_sol is None:
            return None, {
                "nominal_duration_s": nominal_s,
                "duration_s": None,
                "sample_idx": i,
                "n_samples": n_samples,
                "error": f"ik_failed_at_sample_{i}",
            }
        q_curr = np.asarray(q_sol, dtype=np.float64).copy()
        q_traj.append(q_curr)

    q_arr = np.array(q_traj)
    diffs = np.abs(np.diff(q_arr, axis=0))
    max_dq_step = np.max(diffs, axis=0)
    n_intervals = n_samples - 1

    vel_factors = 1.875 * max_dq_step * float(n_intervals)
    if vel_lim is not None:
        if vel_lim.shape[0] != q_arr.shape[1]:
            raise ValueError(
                f"max_joint_vel 长度 {vel_lim.shape[0]} 与采样关节数 "
                f"{q_arr.shape[1]} 不一致")
        req_durations = vel_factors / np.maximum(vel_lim, 1e-6)
    else:
        req_durations = vel_factors / max(max_joint_vel, 1e-6)

    worst_joint_idx = int(np.argmax(req_durations))
    min_required_s = float(req_durations[worst_joint_idx])
    final_duration_s = max(nominal_s, min_required_s)

    v_peak_nominal = float(vel_factors[worst_joint_idx] / max(nominal_s, 1e-6))
    v_peak_final = float(vel_factors[worst_joint_idx] / max(final_duration_s, 1e-6))

    info = {
        "nominal_duration_s": nominal_s,
        "duration_s": final_duration_s,
        "min_required_s": min_required_s,
        "max_joint_vel_nominal": v_peak_nominal,
        "max_joint_vel_final": v_peak_final,
        "worst_joint_index": worst_joint_idx,
        "worst_joint_name": f"J{worst_joint_idx + 1}",
        "n_samples": n_samples,
        "extended": bool(final_duration_s > nominal_s + 1e-4),
    }
    return final_duration_s, info


def plan_safe_duration_joint(
    q_start: np.ndarray,
    q_goal: np.ndarray,
    nominal_s: float,
    max_joint_vel: float | Sequence[float] | np.ndarray,
    max_acc: Optional[float] = None,
    n_samples: int = 20,
) -> tuple[float, dict[str, Any]]:
    """Joint-space counterpart of :func:`plan_safe_duration` for a PTP leg.

    Samples the straight joint interpolation ``q(u) = q0 + u*(q1-q0)``
    uniformly — the path is fixed in joint space, no IK is needed and the
    per-sample step is *uniform*, so ``max_dq_step * n_intervals`` equals
    ``|dq|`` exactly and the 1.875 min-jerk peak factor is precise (no CLIK
    non-uniformity inflating the estimate like the SE3-geodesic chain can).

    Returns ``(duration_s, info)``. Never returns None: a joint-space leg
    needs no IK. ``max_acc`` (rad/s^2, peak limit) adds the min-jerk
    acceleration floor ``T >= sqrt(5.774*|dq|/acc)`` — without it a short
    move can plan a duration whose peak acceleration trips verify_traj.
    """
    q0 = np.asarray(q_start, dtype=np.float64).reshape(-1)
    q1 = np.asarray(q_goal, dtype=np.float64).reshape(-1)
    n_samples = max(2, int(n_samples))
    nominal_s = float(nominal_s)
    scalar_vel = isinstance(max_joint_vel, (int, float, np.integer, np.floating)) \
        and not isinstance(max_joint_vel, (bool, np.bool_))
    vel_lim: Optional[np.ndarray] = None
    if scalar_vel:
        max_joint_vel = float(max_joint_vel)
    else:
        vel_lim = _as_joint_vel_limits(max_joint_vel, int(q0.shape[0]))

    u = np.linspace(0.0, 1.0, n_samples)[:, None]
    q_arr = q0[None, :] + (q1 - q0)[None, :] * u
    diffs = np.abs(np.diff(q_arr, axis=0))
    max_dq_step = np.max(diffs, axis=0) if len(diffs) else np.zeros(q0.shape[0])
    n_intervals = n_samples - 1

    vel_factors = 1.875 * max_dq_step * float(n_intervals)
    if vel_lim is not None:
        if vel_lim.shape[0] != q_arr.shape[1]:
            raise ValueError(
                f"max_joint_vel 长度 {vel_lim.shape[0]} 与采样关节数 "
                f"{q_arr.shape[1]} 不一致")
        req_durations = vel_factors / np.maximum(vel_lim, 1e-6)
    else:
        req_durations = vel_factors / max(max_joint_vel, 1e-6)

    worst_joint_idx = int(np.argmax(req_durations))
    min_required_s = float(req_durations[worst_joint_idx])
    if max_acc is not None and float(max_acc) > 0.0:
        dq = np.abs(q1 - q0)
        acc_req = math.sqrt(5.774 * float(np.max(dq)) / float(max_acc)) \
            if float(np.max(dq)) > 0.0 else 0.0
        min_required_s = max(min_required_s, acc_req)
    final_duration_s = max(nominal_s, min_required_s)

    v_peak_nominal = float(vel_factors[worst_joint_idx] / max(nominal_s, 1e-6))
    v_peak_final = float(vel_factors[worst_joint_idx] / max(final_duration_s, 1e-6))

    info = {
        "nominal_duration_s": nominal_s,
        "duration_s": final_duration_s,
        "min_required_s": min_required_s,
        "max_joint_vel_nominal": v_peak_nominal,
        "max_joint_vel_final": v_peak_final,
        "worst_joint_index": worst_joint_idx,
        "worst_joint_name": f"J{worst_joint_idx + 1}",
        "n_samples": n_samples,
        "extended": bool(final_duration_s > nominal_s + 1e-4),
        "space": "joint",
    }
    return final_duration_s, info
