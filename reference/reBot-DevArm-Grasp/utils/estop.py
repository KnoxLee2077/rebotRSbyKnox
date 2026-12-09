"""utils/estop.py — global emergency stop (Ctrl+Space) for every main.py mode.

E-STOP semantics (user spec 2026-11-10, "紧急停止"):
  1. FREEZE   — the very next control tick (≤ 2 ms) stops following whatever
                the rest of the program commands and holds the arm. To avoid a
                velocity step at speed, the last commanded position is
                extrapolated along the current commanded joint velocity with a
                linear deceleration (≤ freeze_max_ramp_s, a = freeze_decel);
                below 0.02 rad/s it is a plain hold of the last command. The
                hold point is the last COMMAND (not the measurement): holding
                the measured pose would itself jump the MIT target by the
                tracking/gravity-sag error. In teach mode the TeachLock's own
                STIFFEN blend (gain ramp at the measured pose) is the freeze.
                The gripper is never opened/closed: a gripper position move in
                progress is frozen where it is; a force close / hold continues
                holding.
  2. RETRACE  — the joint path commanded since the arm last sat still at the
                rest pose (sampled measured joints while the arm was
                hand-guided in teach mode) is played back in reverse, slowly
                (retrace_vel / retrace_acc), split at every original stop and
                sharp corner, each piece min-jerk time-scaled and verified
                (step / vel / acc / joint-limit) before the first sample is
                sent. Ends where the path started: the ready pose
                (robot.ready_pose, "静止位"), or the power-on pose if the
                e-stop came during the very first move to ready.
                Another Ctrl+Space during the retrace = PAUSE (smooth 0.15 s
                slow-down along the path); again = RESUME (0.5 s ramp).
  3. END      — the main thread is unwound with EStopAbort (BaseException, so
                no ``except Exception`` swallows it); main.py waits for the
                retrace, hands the end pose back to the normal controller and
                returns to the live view. Nothing moves until a new key.

Capture: one listener thread per backend, all feeding EStop.trigger():
  * evdev — raw /dev/input/event* keyboards (pure python, no package). Works
            under Wayland/X11 regardless of focus. Needs read access to
            /dev/input (``sudo usermod -aG input $USER`` + log out/in).
  * gnome — fallback when evdev is unavailable: a temporary GNOME custom
            shortcut <Control>space → bash sends a UDP datagram to 127.0.0.1
            (removed again on exit; ``scripts/calib/estop_hotkey.py --uninstall``
            cleans a stale one after a crash). While installed Ctrl+Space
            does not toggle fcitx5.
  * udp   — always on: ``scripts/calib/estop_hotkey.py --send`` triggers from any
            terminal.
  * window key E in the OpenCV window (main.py patches cv2.waitKey) — only
            while a loop polls the window.
"""

from __future__ import annotations

import json
import math
import os
import secrets
import select
import shutil
import socket
import struct
import subprocess
import tempfile
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np


class EStopAbort(BaseException):
    """Raised in the main thread while an e-stop is latched. BaseException on
    purpose: the many ``except Exception`` blocks must not swallow it."""


IDLE, PENDING, FREEZE, HOLD, RETRACE, DONE, FAILED = (
    "IDLE", "PENDING", "FREEZE", "HOLD", "RETRACE", "DONE", "FAILED")

# 20261209-03 T3: C++ native estop_state enum -> python state strings
# (bridge-driven mirror; ES_* ints must match rt_loop_core.hpp).
_NATIVE_STATE_MAP = {0: IDLE, 1: PENDING, 2: FREEZE, 3: HOLD,
                     4: RETRACE, 5: DONE, 6: FAILED}

DEFAULTS: dict[str, Any] = {
    "enabled": True,
    "recovery_mode": "retrace",              # retrace | hold_only
    "backends": ["evdev", "gnome", "udp"],   # gnome only if evdev has no keyboard
    "gnome_shortcut": "auto",                # auto | always | never
    "udp_port": 47811,
    "allow_sim_udp": False,
    "window_key": "e",
    "debounce_s": 0.4,
    "freeze_decel_rad_s2": 20.0,
    "freeze_max_ramp_s": 0.08,
    "retrace_vel": 0.25,                     # rad/s, every joint
    "retrace_acc": 0.5,                      # rad/s^2
    "max_joint_step_deg": 0.5,               # per 10 ms sample (hard check)
    "max_joint_vel": 0.30,                   # hard check
    "max_joint_acc": 1.0,                    # hard check, 50 ms stride
    "pause_ramp_s": 0.15,
    "resume_ramp_s": 0.5,
    "rest_tol_deg": 1.5,
    "rest_still_s": 0.3,
    "corner_deg": 30.0,
    "smooth_window_s": 0.06,
    "max_path_points": 200000,
}

try:
    from utils.lift_path import (
        _DT,
        _corner_cuts,
        _min_jerk_s,
        _resample,
        _time_segment,
        _vel_acc,
    )
except ImportError:  # pragma: no cover - flat import when run from utils/
    from lift_path import (
        _DT,
        _corner_cuts,
        _min_jerk_s,
        _resample,
        _time_segment,
        _vel_acc,
    )

UDP_TOKEN = b"REBOT_ESTOP"
_ACTIVE: Optional["EStop"] = None


def get_active() -> Optional["EStop"]:
    return _ACTIVE


def check_active() -> None:
    """Raise EStopAbort if an e-stop is latched (no-op without an EStop)."""
    es = _ACTIVE
    if es is not None:
        es.check()


# ---------------------------------------------------------------------------
# retrace planning (pure numpy; timing helpers live in L2 utils/lift_path.py)
# ---------------------------------------------------------------------------


def _smooth_runs(P: np.ndarray, T: np.ndarray, meas: np.ndarray, win_s: float) -> np.ndarray:
    """Centered moving average over each run of MEASURED points (teach hand
    path); commanded points and run endpoints are kept exactly."""
    P = P.copy()
    n = len(P)
    i = 0
    while i < n:
        if not meas[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and meas[j + 1]:
            j += 1
        if j - i >= 2:
            seg = P[i:j + 1].copy()
            ts = T[i:j + 1]
            out = seg.copy()
            for k in range(1, len(seg) - 1):
                m = np.abs(ts - ts[k]) <= win_s / 2
                out[k] = seg[m].mean(axis=0)
            P[i + 1:j] = out[1:-1]
        i = j + 1
    return P


def _split_points(P: np.ndarray, T: np.ndarray, v_stop: float = 0.02) -> list[int]:
    """Indices where the ORIGINAL motion stood (nearly) still — the joint
    direction may legally reverse there, so the retrace stops there too."""
    n = len(P)
    if n < 3:
        return [0, n - 1]
    dq = np.max(np.abs(np.diff(P, axis=0)), axis=1)
    dt = np.maximum(np.diff(T), 1e-4)
    v = dq / dt                                    # speed of interval i→i+1
    slow = np.zeros(n, dtype=bool)
    slow[1:-1] = (v[:-1] < v_stop) | (v[1:] < v_stop)
    cuts = [0]
    k = 1
    while k < n - 1:
        if slow[k]:
            j = k
            while j + 1 < n - 1 and slow[j + 1]:
                j += 1
            seg_v = np.minimum(v[k - 1:j], v[k:j + 1])
            cuts.append(k + int(np.argmin(seg_v)))
            k = j + 1
        else:
            k += 1
    cuts.append(n - 1)
    return sorted(set(cuts))


def plan_retrace(
    P: np.ndarray, T: np.ndarray, meas: np.ndarray, q_hold: np.ndarray, *,
    vel: float, acc: float, corner_deg: float, smooth_window_s: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Reverse playback of the recorded path P (oldest→newest, times T) from
    q_hold. Returns (Q at 10 ms, info)."""
    q_hold = np.asarray(q_hold, dtype=np.float64)
    if len(P) == 0:
        return q_hold[None, :].copy(), {"segments": 0, "path_len_rad": 0.0}
    P = _smooth_runs(np.asarray(P, float), np.asarray(T, float), np.asarray(meas, bool), smooth_window_s)
    T = np.asarray(T, float)
    # freeze extension (last command → q_hold) as one extra point
    if np.max(np.abs(P[-1] - q_hold)) > 1e-9:
        P = np.vstack([P, q_hold])
        T = np.concatenate([T, [T[-1] + 1e-3]])
    cuts = _split_points(P, T)
    seg_pieces: list[list[np.ndarray]] = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        seg = P[a:b + 1][::-1]                      # reversed piece (newest -> oldest)
        R = _resample(seg, 0.002)
        sub = [0] + _corner_cuts(R, corner_deg) + [len(R) - 1]
        seg_pieces.append([R[c0:c1 + 1] for c0, c1 in zip(sub[:-1], sub[1:]) if c1 > c0])
    # newest SEGMENT first; inside a segment the corner sub-pieces are
    # already in retrace order (reversing them too made the path jump)
    pieces: list[np.ndarray] = [pc for subs in seg_pieces[::-1] for pc in subs]
    out = [q_hold[None, :]]
    path_len = 0.0
    for R in pieces:
        L = float(np.sum(np.linalg.norm(np.diff(R, axis=0), axis=1)))
        if L < 1e-5:
            continue
        path_len += L
        Q = _time_segment(R, vel, acc)
        out.append(Q[1:] if np.max(np.abs(Q[0] - out[-1][-1])) < 1e-6 else Q)
    Q = np.vstack(out)
    return Q, {"segments": len(pieces), "path_len_rad": path_len,
               "recorded_points": int(len(P)), "stops_in_path": len(cuts) - 2}


def verify_traj(Q: np.ndarray, q_start: np.ndarray, *, max_step_rad: float, max_vel: float,
                max_acc: float, lo: Optional[np.ndarray], hi: Optional[np.ndarray]) -> tuple[bool, str, dict]:
    st: dict[str, Any] = {}
    if np.max(np.abs(Q[0] - q_start)) > 1e-6:
        return False, "trajectory does not start at the frozen command", st
    if not np.all(np.isfinite(Q)):
        return False, "non-finite sample", st
    step = float(np.max(np.abs(np.diff(Q, axis=0)))) if len(Q) > 1 else 0.0
    vpk, apk = _vel_acc(Q)
    st.update(max_step_deg=math.degrees(step), max_vel=vpk, max_acc=apk,
              duration_s=(len(Q) - 1) * _DT, samples=int(len(Q)))
    if step > max_step_rad:
        return False, f"step {math.degrees(step):.2f} deg > limit", st
    if vpk > max_vel:
        return False, f"vel {vpk:.3f} rad/s > limit", st
    if apk > max_acc:
        return False, f"acc {apk:.2f} rad/s^2 > limit", st
    if lo is not None and hi is not None:
        # The recorded path was commanded already. A start / power-on pose
        # can read slightly outside the URDF limit (e.g. J2 = -1 deg from
        # encoder zero): retracing back to it is allowed, up to 5 deg out;
        # nothing may go further out than both ends.
        tol = math.radians(0.5)
        cap = math.radians(5.0)
        lo_e = np.maximum(np.minimum(lo, np.minimum(Q[0], Q[-1])), lo - cap) - tol
        hi_e = np.minimum(np.maximum(hi, np.maximum(Q[0], Q[-1])), hi + cap) + tol
        if np.any(Q < lo_e[None, :]) or np.any(Q > hi_e[None, :]):
            bad = np.maximum(lo_e[None, :] - Q, Q - hi_e[None, :]).max(axis=0)
            j = int(np.argmax(bad))
            return False, f"joint limit J{j+1} ({math.degrees(float(bad[j])):.1f} deg beyond)", st
    return True, "", st


# ---------------------------------------------------------------------------
# recorder + state machine
# ---------------------------------------------------------------------------

class EStop:
    def __init__(self, cfg: Optional[dict[str, Any]] = None, *, n: int = 6,
                 joint_lo: Optional[np.ndarray] = None, joint_hi: Optional[np.ndarray] = None,
                 log_root: Optional[Path] = None, log: Callable[[str], None] = print) -> None:
        self.cfg = {**DEFAULTS, **(cfg or {})}
        mode = str(self.cfg.get("recovery_mode", "retrace")).strip().lower()
        if mode not in ("retrace", "hold_only"):
            raise ValueError(f"estop.recovery_mode must be 'retrace' or 'hold_only', got {mode!r}")
        self.recovery_mode: str = mode
        self.n = n
        self.lo = None if joint_lo is None else np.asarray(joint_lo, float)[:n]
        self.hi = None if joint_hi is None else np.asarray(joint_hi, float)[:n]
        self.log_root = Path(log_root) if log_root else None
        self._log = log
        self._lock = threading.RLock()
        self._state = IDLE
        self._last_trigger_t = -1e9
        # recorder (control thread writes, worker reads only while latched)
        self._P: list[np.ndarray] = []
        self._T: list[float] = []
        self._M: list[bool] = []
        self._ring: deque = deque(maxlen=64)
        self._last_sent: Optional[np.ndarray] = None
        self._still_since = 0.0
        self._rest_checked = False
        self.q_rest: Optional[np.ndarray] = None
        self._eps = 0.0005
        # freeze/retrace (control thread)
        self._q0 = self._v0 = self._q_hold = None
        self._t0 = 0.0
        self._T_ramp = 0.0
        self._plan: Optional[np.ndarray] = None
        self._plan_ready = False
        self._ts = 0.0
        self._scale = 1.0
        self._paused = False
        self._last_tick: Optional[float] = None
        self._q_out: Optional[np.ndarray] = None
        self.qd_out: Optional[np.ndarray] = None   # MIT velocity feed-forward of _q_out
        # 2026-11-23 Phase-2 T4: MIT acceleration channel of _q_out — the
        # FREEZE quartic's analytic qdd so GraspDriver's inertia FF can
        # brake actively; zeros whenever no ramp is running.
        self.qdd_out: Optional[np.ndarray] = None
        self._q_end: Optional[np.ndarray] = None
        self.sent_log: Optional[list] = None   # set to [] in simulations
        self.context = "idle"
        self.report: dict[str, Any] = {}
        self.events: list[dict[str, Any]] = []
        self._hooks: list[Callable[[str], None]] = []
        self._worker: Optional[threading.Thread] = None
        self.backend_status: dict[str, str] = {}
        self._rt_core: Any = None
        self._native_progress = 0.0   # bridged from rt.native_estop_status

    # ---- status -----------------------------------------------------------
    @property
    def state(self) -> str:
        return self._state

    @property
    def latched(self) -> bool:
        return self._state != IDLE

    @property
    def owns_arm(self) -> bool:
        return self._state != IDLE

    @property
    def finished(self) -> bool:
        return self._state in (DONE, FAILED)

    @property
    def paused(self) -> bool:
        return self._paused

    @property
    def native_owned(self) -> bool:
        """20261209-03 T3: True while the C++ zero-GIL engine owns this
        e-stop (rt.native_owned_branch on the attached RtLoopCore)."""
        rt = self._rt_core
        return bool(rt is not None and getattr(rt, "native_owned_branch", False))

    def progress(self) -> float:
        if self.native_owned:
            return float(self._native_progress)
        Q = self._plan
        if self._state == DONE:
            return 1.0
        if Q is None or len(Q) < 2:
            return 0.0
        return float(min(1.0, self._ts / ((len(Q) - 1) * _DT)))

    def status_text(self) -> str:
        s = self._state
        if self.recovery_mode == "hold_only":
            if s in (PENDING, FREEZE, HOLD):
                return "E-STOP: FREEZING (hold_only)"
            if s == DONE:
                return "E-STOP: FROZEN & HOLDING IN PLACE"
            return ""
        if s == RETRACE:
            return f"E-STOP: RETRACING {100 * self.progress():.0f}%" + (" [PAUSED - Ctrl+Space resumes]" if self._paused else " (Ctrl+Space = pause)")
        if s in (PENDING, FREEZE, HOLD):
            return "E-STOP: FROZEN - planning slow retrace"
        if s == DONE:
            return "E-STOP: retrace done"
        if s == FAILED:
            return "E-STOP: RETRACE REJECTED - arm holding: " + str(self.report.get("error", ""))
        return ""

    def check(self) -> None:
        if self._state != IDLE:
            raise EStopAbort(self._state)

    def add_trigger_hook(self, fn: Callable[[str], None]) -> None:
        self._hooks.append(fn)

    def _event(self, kind: str, **kw: Any) -> None:
        e = {"t": time.strftime("%H:%M:%S"), "mono": round(time.monotonic(), 3), "event": kind, **kw}
        self.events.append(e)

    # ---- trigger (any thread) ---------------------------------------------
    def trigger(self, source: str) -> str:
        now = time.monotonic()
        with self._lock:
            if now - self._last_trigger_t < float(self.cfg["debounce_s"]):
                return "debounced"
            self._last_trigger_t = now
            st = self._state
            if st == IDLE:
                self.events = []
                self.report = {"trigger_source": source, "context": self.context,
                               "time": time.strftime("%Y-%m-%d %H:%M:%S")}
                self._plan = None
                self._plan_ready = False
                self._paused = False
                self._state = PENDING
                rt = self._rt_core
                if rt is not None:
                    try:
                        rt.notify_estop()
                    except Exception:
                        pass
                self._event("trigger", source=source, context=self.context)
                action = "estop"
            elif st == RETRACE:
                self._paused = not self._paused
                rt = self._rt_core
                if self.native_owned and rt is not None:
                    try:
                        rt.set_estop_paused(self._paused)
                    except Exception:
                        pass
                self._event("pause" if self._paused else "resume", source=source)
                action = "pause" if self._paused else "resume"
            else:
                self._event("ignored_press", source=source, state=st)
                action = "ignored"
        if action == "estop":
            self._log(f"\n[E-STOP] !!! EMERGENCY STOP ({source}) during {self.context} — freezing arm")
            for h in self._hooks:
                try:
                    h(source)
                except Exception as exc:
                    self._log(f"[E-STOP] hook error: {exc}")
        elif action in ("pause", "resume"):
            self._log(f"[E-STOP] retrace {'PAUSED (Ctrl+Space again resumes)' if action == 'pause' else 'RESUMED'}")
        return action

    # ---- recorder (control thread) ------------------------------------------
    def record(self, q: np.ndarray, t: float, measured: bool = False) -> None:
        if self._state != IDLE:
            return
        q = np.array(q[: self.n], dtype=np.float64)
        self._last_sent = q
        self._ring.append((t, q))
        if self.recovery_mode == "hold_only":
            return
        if not self._P or float(np.max(np.abs(q - self._P[-1]))) > self._eps:
            self._P.append(q)
            self._T.append(t)
            self._M.append(bool(measured))
            self._still_since = t
            self._rest_checked = False
            if len(self._P) > int(self.cfg["max_path_points"]):
                self._P, self._T, self._M = self._P[::2], self._T[::2], self._M[::2]
        elif not self._rest_checked and t - self._still_since >= float(self.cfg["rest_still_s"]):
            self._rest_checked = True
            if self.q_rest is not None and float(np.max(np.abs(q - self.q_rest))) < math.radians(float(self.cfg["rest_tol_deg"])):
                self._reset_path(q, t)

    def _reset_path(self, q: np.ndarray, t: float) -> None:
        self._P, self._T, self._M = [q.copy()], [t], [False]

    def mark_rest(self, q: np.ndarray) -> None:
        """Called (main thread) when a move to the ready pose finished."""
        if self._state != IDLE:
            return
        q = np.array(q[: self.n], dtype=np.float64)
        self.q_rest = q
        with self._lock:
            self._reset_path(q, time.perf_counter())

    def forget_velocity(self) -> None:
        """Teach hand-over: the arm already sits still at the handover pose."""
        self._ring.clear()
        self._last_sent = None
        rt = self._rt_core
        if self.native_owned and rt is not None:
            try:
                rt.forget_native_velocity()
            except Exception:
                pass

    def path_len(self) -> int:
        return len(self._P)

    # ---- control tick (control thread) ----------------------------------------
    def control_tick(self, q_fallback: np.ndarray, now: float) -> np.ndarray:
        st = self._state
        if st == PENDING:
            q0 = self._last_sent if self._last_sent is not None else np.array(q_fallback[: self.n], float)
            v0 = np.zeros(self.n)
            if len(self._ring) >= 2:
                t1, q1 = self._ring[-1]
                for (ta, qa) in reversed(self._ring):
                    if t1 - ta >= 0.03:
                        break
                if t1 - ta > 1e-3:
                    v0 = (q1 - qa) / (t1 - ta)
            vmax = float(np.max(np.abs(v0)))
            if vmax < 0.02:
                Tr = 0.0
            else:
                Tr = min(float(self.cfg["freeze_max_ramp_s"]), vmax / float(self.cfg["freeze_decel_rad_s2"]))
            self._q0, self._v0, self._T_ramp, self._t0 = q0.copy(), v0, Tr, now
            self._q_hold = q0 + v0 * Tr / 2.0
            self.report.update(q_last_cmd=q0.tolist(), v_cmd=v0.tolist(), v_cmd_max=vmax,
                               ramp_s=Tr, ramp_travel_deg=math.degrees(float(np.max(np.abs(v0))) * Tr / 2.0),
                               q_hold=self._q_hold.tolist(), path_points=len(self._P))
            self._state = st = FREEZE
            if self.recovery_mode == "retrace":
                self._worker = threading.Thread(target=self._plan_worker, name="estop-plan", daemon=True)
                self._worker.start()
        qd = None
        qdd = None
        if st == FREEZE:
            tau = now - self._t0
            if tau >= self._T_ramp:
                q = self._q_hold
                if self.recovery_mode == "hold_only":
                    self._q_end = self._q_hold.copy()
                    self._state = DONE
                    self.report.update(
                        end_kind="hold_only",
                        q_end=self._q_end.tolist(),
                        verified=True,
                        error=None,
                    )
                    self._event("hold_done")
                    self._log("[E-STOP] frozen & holding in place (recovery_mode=hold_only — no retrace)")
                else:
                    self._state = HOLD
            else:
                # 2026-11-23 Phase-2 T4: quartic soft-brake (same polynomial
                # as smooth_motion.stop_profile) — q = q0 + v0*T*(s - s^3 +
                # s^4/2). Terminal pose still exactly q0 + v0*T/2 = _q_hold,
                # but qdd(0)=qdd(T)=0: no more ±freeze_decel acceleration
                # step at either end of the ramp. qdd feeds the inertia FF.
                s = tau / self._T_ramp
                s2, s3 = s * s, s * s * s
                q = self._q0 + self._v0 * self._T_ramp * (s - s3 + 0.5 * s2 * s2)
                qd = self._v0 * (1.0 - 3.0 * s2 + 2.0 * s3)
                qdd = (self._v0 / self._T_ramp) * (-6.0 * s + 6.0 * s2)
        elif st == HOLD:
            q = self._q_hold
            if self._plan_ready:
                if self._plan is None:
                    self._state = FAILED
                    self._q_end = self._q_hold
                else:
                    self._state = RETRACE
                    self._ts, self._scale, self._last_tick = 0.0, 1.0, now
        elif st == RETRACE:
            dt = 0.0 if self._last_tick is None else min(max(now - self._last_tick, 0.0), 0.02)
            self._last_tick = now
            if self._paused:
                self._scale = max(0.0, self._scale - dt / float(self.cfg["pause_ramp_s"]))
            else:
                self._scale = min(1.0, self._scale + dt / float(self.cfg["resume_ramp_s"]))
            self._ts += dt * self._scale
            Q = self._plan
            x = self._ts / _DT
            i = int(x)
            if i >= len(Q) - 1:
                q = Q[-1]
                self._q_end = Q[-1].copy()
                self._state = DONE
                self._event("retrace_done")
                self._log("[E-STOP] retrace finished — arm at rest, motion ended")
            else:
                f = x - i
                q = Q[i] + f * (Q[i + 1] - Q[i])
                qd = (Q[i + 1] - Q[i]) / _DT * self._scale
        else:  # DONE / FAILED
            q = self._q_end if self._q_end is not None else self._q_hold
        self._q_out = np.array(q, dtype=np.float64)
        self.qd_out = np.zeros(self.n) if qd is None else np.clip(np.asarray(qd, dtype=np.float64), -1.0, 1.0)
        self.qdd_out = np.zeros(self.n) if qdd is None else np.asarray(qdd, dtype=np.float64)
        if self.sent_log is not None:
            self.sent_log.append((now, self._q_out.copy(), self._state))
        return self._q_out

    # ---- planner worker ---------------------------------------------------------
    def _plan_worker(self) -> None:
        try:
            time.sleep(self._T_ramp + 0.02)
            P = np.array(self._P, dtype=np.float64) if self._P else np.zeros((0, self.n))
            T = np.array(self._T, dtype=np.float64)
            M = np.array(self._M, dtype=bool)
            c = self.cfg
            if self.q_rest is not None and len(P):
                # only the path since the arm was LAST at the rest pose
                near = np.max(np.abs(P - self.q_rest[None, :]), axis=1) < math.radians(float(c["rest_tol_deg"]))
                if np.any(near):
                    k = int(np.nonzero(near)[0][-1])
                    P, T, M = P[k:], T[k:], M[k:]
            Q, info = plan_retrace(P, T, M, self._q_hold, vel=float(c["retrace_vel"]),
                                   acc=float(c["retrace_acc"]), corner_deg=float(c["corner_deg"]),
                                   smooth_window_s=float(c["smooth_window_s"]))
            ok, why, stats = verify_traj(
                Q, self._q_hold, max_step_rad=math.radians(float(c["max_joint_step_deg"])),
                max_vel=float(c["max_joint_vel"]), max_acc=float(c["max_joint_acc"]),
                lo=self.lo, hi=self.hi)
            end = Q[-1]
            if self.q_rest is not None and float(np.max(np.abs(end - self.q_rest))) < math.radians(float(c["rest_tol_deg"])):
                if float(np.max(np.abs(end - self.q_rest))) > 1e-5:
                    # land exactly on the ready joints (short slow joint move)
                    tail = _time_segment(np.vstack([end, self.q_rest]), float(c["retrace_vel"]), float(c["retrace_acc"]))
                    Q = np.vstack([Q, tail[1:]])
                    end = Q[-1]
                end_kind = "ready_pose"
            elif len(P):
                end_kind = "path_start (rest pose not reached yet this run — power-on/start pose)"
            else:
                end_kind = "hold (no recorded motion)"
            self.report.update(plan=info, verify=stats, end_kind=end_kind, q_end=end.tolist(),
                               verified=ok, error=why or None)
            self._recorded = (P, T, M)
            self._retrace = Q
            if ok:
                self._log(f"[E-STOP] retrace planned: {info['segments']} piece(s), "
                          f"{math.degrees(info['path_len_rad']):.0f} deg path, {stats['duration_s']:.1f} s "
                          f"(max {stats['max_vel']:.2f} rad/s, {stats['max_acc']:.2f} rad/s^2) → {end_kind}")
                self._plan = Q
            else:
                self._log(f"[E-STOP] !!! retrace REJECTED ({why}) — arm keeps holding at the freeze pose")
                self._plan = None
        except Exception as exc:  # never die silently
            self.report["error"] = f"planner exception: {exc}"
            self._log(f"[E-STOP] !!! retrace planner failed: {exc} — arm keeps holding")
            self._plan = None
        self._plan_ready = True
        # 20261209-03 T3: native mode uploads the verified plan to the C++
        # engine (load_estop_retrace makes it live at ES_HOLD); the python
        # _plan/_plan_ready flags stay for report/offline parity.
        rt = self._rt_core
        if self.native_owned and rt is not None:
            try:
                Q_send = (self._plan if self._plan is not None
                          else np.zeros((0, self.n), dtype=np.float64))
                rt.load_estop_retrace(np.ascontiguousarray(Q_send, dtype=np.float64),
                                      bool(self._plan is not None))
            except Exception as exc:
                self._log(f"[E-STOP] native retrace upload failed: {exc}")

    # ---- main thread ---------------------------------------------------------------
    def wait_finished(self, poll: Optional[Callable[[], None]] = None, timeout: Optional[float] = None) -> bool:
        t_end = None if timeout is None else time.monotonic() + timeout
        while not self.finished:
            if poll is not None:
                poll()
            else:
                time.sleep(0.02)
            if t_end is not None and time.monotonic() > t_end:
                return False
        return True

    def force_finish(self, reason: str = "operator") -> None:
        """Stop waiting for the retrace: the arm keeps HOLDING the pose it
        is at now (no jump), state -> DONE so release() can unlatch."""
        rt = self._rt_core
        if self.native_owned and rt is not None:
            try:
                rt.force_finish_estop()
            except Exception:
                pass
        with self._lock:
            if self.finished or self._state == IDLE:
                return
            q = self._q_out if self._q_out is not None else self._q_hold
            if q is not None:
                self._q_end = np.array(q, dtype=np.float64)
                self._q_hold = self._q_end.copy()
            self._state = DONE
            self._event("force_finish", reason=reason)
        self._log(f"[E-STOP] retrace abandoned ({reason}) — arm holds where it is")

    def end_pose(self) -> Optional[np.ndarray]:
        return None if self._q_end is None else self._q_end.copy()

    # ---- native (zero-GIL C++) bridge callbacks (20261209-03 T3) -------------
    # Driven by RtEventBridge on the rt event queue + native_estop_status()
    # poll. The C++ engine owns q_out/qd_out/qdd_out and the freeze timing;
    # these methods only mirror state and fire the python-side side effects.

    def on_native_monitor_trigger(self, reason: str) -> None:
        """EV_MONITOR_FIRE in native mode: the C++ monitor_tick already
        latched the e-stop same-tick (notify_estop inside the RT thread) —
        mirror PENDING + fire hooks, never re-trigger the rt core."""
        now = time.monotonic()
        with self._lock:
            if self._state != IDLE:
                return
            self._last_trigger_t = now
            self.events = []
            self.report = {"trigger_source": reason, "context": self.context,
                           "time": time.strftime("%Y-%m-%d %H:%M:%S")}
            self._plan = None
            self._plan_ready = False
            self._paused = False
            self._state = PENDING
            self._event("trigger", source=reason, context=self.context)
        self._log(f"\n[E-STOP] !!! EMERGENCY STOP ({reason}) during {self.context} — freezing arm")
        for h in self._hooks:
            try:
                h(reason)
            except Exception as exc:
                self._log(f"[E-STOP] hook error: {exc}")

    def on_native_frozen(self, q_hold: np.ndarray, Tr: float, vmax: float) -> None:
        """EV_ESTOP_FROZEN: C++ captured the exact freeze state — mirror the
        report fields control_tick would have written and (retrace mode
        only) kick the python-side plan worker off the native q_hold."""
        v0 = None
        rt = self._rt_core
        if rt is not None:
            try:
                v0 = np.asarray(rt.native_estop_status()["v0"], dtype=np.float64)
            except Exception:
                v0 = None
        with self._lock:
            q_h = np.asarray(q_hold, dtype=np.float64)[: self.n]
            self._q_hold = q_h
            self._T_ramp = float(Tr)
            if v0 is None:
                v0 = np.zeros(self.n)
            q0 = q_h - 0.5 * v0 * float(Tr)
            self._q0 = q0
            self._v0 = v0
            self._state = FREEZE
            self.report.update(
                q_last_cmd=q0.tolist(), v_cmd=v0.tolist(),
                v_cmd_max=float(vmax), ramp_s=float(Tr),
                ramp_travel_deg=math.degrees(float(vmax) * float(Tr) / 2.0),
                q_hold=q_h.tolist(), path_points=len(self._P))
            if (self.recovery_mode == "retrace"
                    and (self._worker is None or not self._worker.is_alive())):
                self._worker = threading.Thread(
                    target=self._plan_worker, name="estop-plan", daemon=True)
                self._worker.start()

    def on_native_done(self, q_end: np.ndarray) -> None:
        """EV_ESTOP_DONE: native retrace (or hold_only) finished."""
        with self._lock:
            self._q_end = np.asarray(q_end, dtype=np.float64)[: self.n]
            self._q_hold = self._q_end.copy()
            self._state = DONE
            self._event("retrace_done" if self.recovery_mode != "hold_only"
                        else "hold_done")
        if self.recovery_mode == "hold_only":
            self._log("[E-STOP] frozen & holding in place "
                      "(recovery_mode=hold_only — no retrace)")
        else:
            self._log("[E-STOP] retrace finished — arm at rest, motion ended")

    def on_native_failed(self) -> None:
        """ES_FAILED polled by the bridge: the native retrace plan was
        rejected — the arm keeps holding the freeze pose."""
        with self._lock:
            if self.finished or self._state == IDLE:
                return
            if self._q_end is None and self._q_hold is not None:
                self._q_end = self._q_hold.copy()
            self._state = FAILED
            self._event("retrace_failed")
        self._log("[E-STOP] !!! retrace REJECTED — arm keeps holding at "
                  "the freeze pose")

    def on_native_status(self, st: dict) -> None:
        """Per-poll mirror of rt.native_estop_status(): state int -> string
        and the C++ owned output channels -> python fields (UI/trace)."""
        ns = int(st.get("state", 0))
        with self._lock:
            if ns != 6:
                self._state = _NATIVE_STATE_MAP.get(ns, self._state)
            for key, attr in (("q_out", "_q_out"), ("qd_out", "qd_out"),
                              ("qdd_out", "qdd_out")):
                arr = st.get(key)
                if arr is not None:
                    setattr(self, attr, np.asarray(arr, dtype=np.float64))
            if ns in (5, 6):
                qe = st.get("q_end")
                if qe is not None:
                    self._q_end = np.asarray(qe, dtype=np.float64)
            self._native_progress = float(st.get("progress", 0.0))
        if ns == 6:
            self.on_native_failed()

    def release(self, controller: Any) -> dict[str, Any]:
        """Main thread, after finished: stop every streaming thread, hand the
        end pose to the normal controller, unlatch. Returns the report."""
        if not self.finished:
            raise RuntimeError("e-stop still running")
        q_end = self._q_end if self._q_end is not None else self._q_hold
        ev = getattr(controller, "_stop_send", None)
        if ev is not None:
            ev.set()
        th = getattr(controller, "_send_thread", None)
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=3.0)
        controller._q_target[:] = q_end
        controller._qd_target[:] = 0.0
        if ev is not None:
            ev.clear()
        with self._lock:
            self._reset_path(np.array(q_end, float), time.perf_counter())
            self._ring.clear()
            self._last_sent = np.array(q_end, float)
            self._event("released")
            self.report["events"] = list(self.events)
            self._state = IDLE
            rt = self._rt_core
            if rt is not None:
                try:
                    if self.native_owned:
                        # native: adopt q_end into the shared command AND
                        # clear active/latched/outputs in one call.
                        rt.release_native_estop()
                    else:
                        rt.set_estop_active(False)
                        rt.set_estop_latched(False)
                except Exception:
                    pass
            self._last_trigger_t = time.monotonic()   # a held key won't re-trigger
        self._write_log()
        return self.report

    def _write_log(self) -> None:
        if self.log_root is None:
            return
        try:
            d = self.log_root / time.strftime("%Y%m%d-%H%M%S")
            d.mkdir(parents=True, exist_ok=True)
            (d / "info.json").write_text(json.dumps(self.report, ensure_ascii=False, indent=2, default=float))
            rec = getattr(self, "_recorded", None)
            if rec is not None:
                np.savez_compressed(d / "paths.npz", recorded_q=rec[0], recorded_t=rec[1],
                                    recorded_measured=rec[2], retrace_q=getattr(self, "_retrace", np.zeros((0, self.n))))
            self.report["log_dir"] = str(d)
            self._log(f"[E-STOP] logged -> {d}")
        except Exception as exc:
            self._log(f"[E-STOP] log write failed: {exc}")


# ---------------------------------------------------------------------------
# hotkey backends
# ---------------------------------------------------------------------------

KEY_LEFTCTRL, KEY_RIGHTCTRL, KEY_SPACE = 29, 97, 57
_EV_FMT = "llHHi"
_EV_SIZE = struct.calcsize(_EV_FMT)


def _keyboard_event_nodes() -> list[str]:
    nodes = []
    try:
        text = Path("/proc/bus/input/devices").read_text()
    except Exception:
        return nodes
    for block in text.split("\n\n"):
        handlers = ev = key = ""
        for line in block.splitlines():
            if line.startswith("H: Handlers="):
                handlers = line.split("=", 1)[1]
            elif line.startswith("B: EV="):
                ev = line.split("=", 1)[1].strip()
            elif line.startswith("B: KEY="):
                key = line.split("=", 1)[1].strip()
        if "kbd" not in handlers or not key:
            continue
        try:
            if not (int(ev, 16) & (1 << 1)):
                continue
            words = key.split()
            bits = 0
            for w in words:
                bits = (bits << 64) | int(w, 16)
            if not (bits >> KEY_SPACE) & 1:
                continue
        except ValueError:
            continue
        for h in handlers.split():
            if h.startswith("event"):
                nodes.append("/dev/input/" + h)
    return nodes


def diagnose_evdev_access(nodes: Optional[list[str]] = None) -> tuple[bool, str]:
    """Precise /dev/input access diagnosis for the --side startup gate
    (2026-11-23 Phase-2 T5).

    Returns ``(ok, reason)``:
      * ``(True, "ok")``              — at least one keyboard node is R_OK;
      * ``(False, "no_device")``      — no keyboard nodes at all;
      * ``(False, "relogin_needed")`` — the user IS in /etc/group 'input'
        but this process has not inherited the gid (the usermod landed but
        the session predates it — log out/in once or run via ``sg input -c``);
      * ``(False, "not_in_group")``   — nodes exist but are unreadable and
        the user is not in the input group at all.
    """
    if nodes is None:
        nodes = _keyboard_event_nodes()
    for p in nodes:
        try:
            if os.access(p, os.R_OK):
                return True, "ok"
        except Exception:
            continue
    if not nodes:
        return False, "no_device"
    try:
        import grp
        import pwd
        gr = grp.getgrnam("input")
        pw = pwd.getpwuid(os.getuid())
        in_group = (pw.pw_gid == gr.gr_gid) or (pw.pw_name in gr.gr_mem)
        if in_group and gr.gr_gid not in os.getgroups():
            return False, "relogin_needed"
    except (ImportError, KeyError, OSError):
        pass
    return False, "not_in_group"


class EvdevChord:
    """Ctrl+Space on any raw keyboard device (pure python)."""

    def __init__(self, on_chord: Callable[[str], None], node_fn: Callable[[], list[str]] = _keyboard_event_nodes) -> None:
        self._on = on_chord
        self._node_fn = node_fn
        self._fds: dict[str, int] = {}
        self._ctrl: set[tuple[str, int]] = set()
        self._stop = threading.Event()
        self.denied: list[str] = []
        self._th: Optional[threading.Thread] = None

    def _scan(self) -> None:
        for p in self._node_fn():
            if p in self._fds:
                continue
            try:
                self._fds[p] = os.open(p, os.O_RDONLY | os.O_NONBLOCK)
            except PermissionError:
                if p not in self.denied:
                    self.denied.append(p)
            except OSError:
                pass

    def start(self) -> bool:
        self._scan()
        if not self._fds:
            return False
        self._th = threading.Thread(target=self._run, name="estop-evdev", daemon=True)
        self._th.start()
        return True

    @property
    def devices(self) -> list[str]:
        return list(self._fds)

    def feed(self, dev: str, etype: int, code: int, value: int) -> None:
        if etype != 1:
            return
        if code in (KEY_LEFTCTRL, KEY_RIGHTCTRL):
            if value:
                self._ctrl.add((dev, code))
            else:
                self._ctrl.discard((dev, code))
        elif code == KEY_SPACE and value == 1 and self._ctrl:
            self._on("Ctrl+Space(evdev)")

    def _run(self) -> None:
        last_scan = time.monotonic()
        while not self._stop.is_set():
            fds = dict(self._fds)
            if not fds:
                time.sleep(0.5)
            else:
                try:
                    r, _, _ = select.select(list(fds.values()), [], [], 0.5)
                except (OSError, ValueError):
                    r = []
                inv = {v: k for k, v in fds.items()}
                for fd in r:
                    dev = inv.get(fd, "?")
                    try:
                        data = os.read(fd, _EV_SIZE * 64)
                    except BlockingIOError:
                        continue
                    except OSError:
                        try:
                            os.close(fd)
                        except OSError:
                            pass
                        self._fds.pop(dev, None)
                        self._ctrl = {c for c in self._ctrl if c[0] != dev}
                        continue
                    for k in range(0, len(data) - _EV_SIZE + 1, _EV_SIZE):
                        _s, _us, et, code, val = struct.unpack_from(_EV_FMT, data, k)
                        try:
                            self.feed(dev, et, code, val)
                        except Exception:
                            pass
            if time.monotonic() - last_scan > 2.0:
                last_scan = time.monotonic()
                self._scan()

    def stop(self) -> None:
        self._stop.set()
        for fd in self._fds.values():
            try:
                os.close(fd)
            except OSError:
                pass
        self._fds.clear()


class UdpTrigger:
    def __init__(self, on_trigger: Callable[[str], None], port: int, *,
                 token: Optional[str] = None, allow_sim_udp: bool = False) -> None:
        self._on = on_trigger
        self.port = int(port)
        self.token = token
        self.allow_sim_udp = bool(allow_sim_udp)
        self._sock: Optional[socket.socket] = None
        self._stop = threading.Event()

    def start(self) -> bool:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.bind(("127.0.0.1", self.port))
        self.port = int(s.getsockname()[1])
        s.settimeout(0.5)
        self._sock = s
        self._th = threading.Thread(target=self._run, name="estop-udp", daemon=True)
        self._th.start()
        return True

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                data, _ = self._sock.recvfrom(128)
            except socket.timeout:
                continue
            except OSError:
                return
            raw = data.strip()
            if not raw.startswith(UDP_TOKEN):
                continue
            rest = raw[len(UDP_TOKEN):].decode("ascii", "ignore")
            pkt_token: Optional[str] = None
            if rest.startswith("@"):
                after = rest[1:]
                if ":" in after:
                    pkt_token, src = after.split(":", 1)
                else:
                    pkt_token, src = after, ""
            else:
                src = rest
            src = src.lstrip(": ").strip() or "udp"
            if src.lower().startswith("sim") and not self.allow_sim_udp:
                continue
            if self.token is not None and pkt_token != self.token:
                continue
            self._on(src)

    def stop(self) -> None:
        self._stop.set()
        if self._sock is not None:
            try:
                self._sock.shutdown(socket.SHUT_RDWR)   # wakes a blocked recvfrom
            except OSError:
                pass
            th = getattr(self, "_th", None)
            if th is not None and th is not threading.current_thread():
                th.join(timeout=1.0)
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None


def _udp_token_path(port: int) -> Path:
    return Path(tempfile.gettempdir()) / f"rebot_estop_{int(port)}.token"


def read_udp_token(port: int = DEFAULTS["udp_port"]) -> Optional[str]:
    try:
        tok = _udp_token_path(int(port)).read_text(encoding="ascii").strip()
        return tok or None
    except OSError:
        return None


def send_udp_trigger(port: int = DEFAULTS["udp_port"], source: str = "udp",
                     token: Optional[str] = None) -> None:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    prefix = UDP_TOKEN + (f"@{token}".encode("ascii") if token else b"")
    s.sendto(prefix + b":" + source.encode(), ("127.0.0.1", int(port)))
    s.close()


_GN_SCHEMA = "org.gnome.settings-daemon.plugins.media-keys"
_GN_KEY = "custom-keybindings"
_GN_PATH = "/org/gnome/settings-daemon/plugins/media-keys/custom-keybindings/rebot_estop/"
_GN_REL = "org.gnome.settings-daemon.plugins.media-keys.custom-keybinding:" + _GN_PATH


def _gs(*args: str) -> str:
    r = subprocess.run(["gsettings", *args], capture_output=True, text=True, timeout=5)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip() or "gsettings failed")
    return r.stdout.strip()


def _gn_list() -> list[str]:
    raw = _gs("get", _GN_SCHEMA, _GN_KEY)
    if raw.startswith("@as"):
        raw = raw[3:].strip()
    import ast
    return list(ast.literal_eval(raw)) if raw else []


def gnome_shortcut_install(port: int, token: Optional[str] = None) -> None:
    if shutil.which("gsettings") is None:
        raise RuntimeError("gsettings not found")
    bash = shutil.which("bash") or "/bin/bash"
    tag = f"REBOT_ESTOP@{token}:Ctrl+Space\\(gnome\\)" if token else "REBOT_ESTOP:Ctrl+Space\\(gnome\\)"
    cmd = f"{bash} -c 'printf {tag} > /dev/udp/127.0.0.1/{int(port)}'"
    _gs("set", _GN_REL, "name", "reBot E-STOP (temporary, removed when main.py exits)")
    _gs("set", _GN_REL, "command", cmd)
    _gs("set", _GN_REL, "binding", "<Control>space")
    lst = _gn_list()
    if _GN_PATH not in lst:
        lst.append(_GN_PATH)
        _gs("set", _GN_SCHEMA, _GN_KEY, str(lst))


def gnome_shortcut_uninstall() -> bool:
    if shutil.which("gsettings") is None:
        return False
    lst = _gn_list()
    had = _GN_PATH in lst
    if had:
        _gs("set", _GN_SCHEMA, _GN_KEY, str([p for p in lst if p != _GN_PATH]))
    for k in ("name", "command", "binding"):
        try:
            _gs("reset", _GN_REL, k)
        except RuntimeError:
            pass
    return had


class HotkeyService:
    """Starts the configured backends; .status for the startup banner."""

    def __init__(self, estop: EStop) -> None:
        self.es = estop
        self.evdev: Optional[EvdevChord] = None
        self.udp: Optional[UdpTrigger] = None
        self._token_file: Optional[Path] = None
        self.gnome = False
        self.status: dict[str, str] = {}

    @property
    def global_ok(self) -> bool:
        return self.status.get("evdev", "").startswith("ACTIVE") or self.status.get("gnome", "").startswith("ACTIVE")

    def start(self) -> None:
        c = self.es.cfg
        backends = list(c.get("backends") or [])
        allow_sim = bool(c.get("allow_sim_udp", False))
        udp_token = c.get("udp_token")
        if udp_token is None and not allow_sim:
            udp_token = secrets.token_hex(8)
        if "udp" in backends or "gnome" in backends:
            try:
                self.udp = UdpTrigger(
                    self.es.trigger,
                    int(c["udp_port"]),
                    token=str(udp_token) if udp_token is not None else None,
                    allow_sim_udp=allow_sim,
                )
                self.udp.start()
                c["udp_port"] = int(self.udp.port)
                if self.udp.token is not None and not allow_sim:
                    tf = _udp_token_path(self.udp.port)
                    tf.write_text(self.udp.token, encoding="ascii")
                    os.chmod(tf, 0o600)
                    self._token_file = tf
                self.status["udp"] = f"ACTIVE 127.0.0.1:{self.udp.port}"
            except OSError as exc:
                self.udp = None
                self.status["udp"] = f"FAILED ({exc}) — is another main.py running?"
        if "evdev" in backends:
            self.evdev = EvdevChord(self.es.trigger)
            if self.evdev.start():
                self.status["evdev"] = f"ACTIVE {len(self.evdev.devices)} keyboard device(s)"
            else:
                why = (f"no permission on {', '.join(self.evdev.denied)}" if self.evdev.denied
                       else "no keyboard device found")
                self.status["evdev"] = "UNAVAILABLE: " + why
                self.evdev = None
        mode = str(c.get("gnome_shortcut", "auto")).lower()
        want_gnome = "gnome" in backends and (mode == "always" or (mode == "auto" and self.evdev is None))
        if want_gnome:
            if self.udp is None:
                self.status["gnome"] = "FAILED: needs the udp listener"
            elif "GNOME" not in os.environ.get("XDG_CURRENT_DESKTOP", "").upper():
                self.status["gnome"] = "UNAVAILABLE: not a GNOME session"
            else:
                try:
                    gnome_shortcut_install(int(self.udp.port), token=self.udp.token)
                    self.gnome = True
                    self.status["gnome"] = "ACTIVE temporary GNOME shortcut <Control>space (Ctrl+Space will not toggle fcitx5 until exit)"
                except Exception as exc:
                    self.status["gnome"] = f"FAILED: {exc}"

    def stop(self) -> None:
        if self.evdev is not None:
            self.evdev.stop()
        if self.udp is not None:
            self.udp.stop()
        if self._token_file is not None:
            try:
                self._token_file.unlink(missing_ok=True)
            except OSError:
                pass
            self._token_file = None
        if self.gnome:
            try:
                gnome_shortcut_uninstall()
            except Exception as exc:
                print(f"[E-STOP] could not remove the GNOME shortcut: {exc} — run scripts/calib/estop_hotkey.py --uninstall")
            self.gnome = False

    def banner(self) -> str:
        lines = ["", "=" * 72, " E-STOP  Ctrl+Space = freeze + slow retrace to ready (any window, any mode)"]
        for k, v in self.status.items():
            lines.append(f"   {k:6s}: {v}")
        lines.append(f"   window: '{self.es.cfg['window_key'].upper()}' in the OpenCV window (only while it is polled)")
        if not self.global_ok:
            lines += [
                " !!! GLOBAL Ctrl+Space IS NOT ACTIVE !!!",
                " !!! fix once:  sudo usermod -aG input $USER   then log out and back in",
                " !!! until then: E in the camera window, or  python scripts/calib/estop_hotkey.py --send",
            ]
        lines.append("=" * 72)
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# runtime glue for main.py
# ---------------------------------------------------------------------------

def _guard_controller(es: EStop, controller: Any) -> None:
    """Instance-level wrappers (the SDK itself is untouched). Without an
    e-stop each wrapper is a pass-through; safe_home is the SDK math
    verbatim, only made interruptible."""
    orig_traj = controller.move_to_traj
    orig_ik = controller.move_to_ik

    def move_to_traj(*a: Any, **k: Any) -> bool:
        es.check()
        ok = orig_traj(*a, **k)
        if es.latched:  # triggered while this call was planning
            controller._stop_send.set()
            raise EStopAbort("move_to_traj")
        return ok

    def move_to_ik(*a: Any, **k: Any) -> bool:
        es.check()
        ok = orig_ik(*a, **k)
        es.check()
        return ok

    def safe_home(max_vel: float = 0.25, send_freq: float = 50.0,
                  settle_thresh: float = 0.01, timeout: float = 60.0,
                  home_pos: Optional[np.ndarray] = None) -> None:
        self = controller
        if not self._running:
            return
        es.check()
        q_curr, _, _ = self.rebotarm.get_state()
        q_start = q_curr[: self._n].copy()
        if home_pos is None:
            home_pos = np.zeros(self._n)
        else:
            home_pos = np.asarray(home_pos, dtype=np.float64)[: self._n]
        max_err = float(np.max(np.abs(home_pos - q_start)))
        if max_err < 0.01:
            return
        t_total = (max_err / max_vel) * 2.0
        dt_send = 1.0 / send_freq
        num_steps = max(2, int(t_total / dt_send))
        t = np.linspace(0, t_total, num_steps)
        s = t / t_total
        traj = q_start[None, :] + (home_pos - q_start)[None, :] * (10.0 * s ** 3 - 15.0 * s ** 4 + 6.0 * s ** 5)[:, None]
        interval = t_total / num_steps if num_steps > 0 else dt_send
        deadline = time.monotonic() + timeout
        self._vlim_override = np.full(self._n, max_vel, dtype=np.float64)
        stream = getattr(self, "_smooth_stream", None)
        try:
            if stream is not None:
                # smooth path: same min-jerk samples, interpolated + velocity
                # feed-forward in the control thread (no 50 Hz staircase)
                from utils.smooth_motion import blend_start
                Qs = blend_start(traj, np.asarray(self._q_target, dtype=np.float64), interval, 0.3, 1.5)
                gen = stream.load(Qs, interval, t0=time.perf_counter() + 0.002)
                t_end = stream.end_time()
                while time.perf_counter() < t_end and stream.gen == gen:
                    if time.monotonic() > deadline:
                        print("[safe_home] 轨迹发送超时")
                        break
                    es.check()
                    time.sleep(0.01)
                num_steps = 0
                es.check()
            for i in range(num_steps):
                if time.monotonic() > deadline:
                    print("[safe_home] 轨迹发送超时")
                    break
                es.check()
                self._q_target[:] = traj[i]
                time.sleep(interval)
            es.check()
            self._q_target[:] = home_pos
            settle_deadline = time.monotonic() + 3.0
            while time.monotonic() < settle_deadline:
                es.check()
                q_now, _, _ = self.rebotarm.get_state()
                if np.max(np.abs(q_now[: self._n] - home_pos)) < settle_thresh:
                    break
                time.sleep(self._dt)
        finally:
            self._vlim_override = None

    controller.move_to_traj = move_to_traj
    controller.move_to_ik = move_to_ik
    controller.safe_home = safe_home


def _patch_waitkey(es: EStop) -> None:
    import cv2
    if getattr(cv2.waitKey, "_estop_patched", False):
        return
    orig = cv2.waitKey
    key = str(es.cfg.get("window_key") or "").strip()
    codes = {ord(key.lower()), ord(key.upper())} if len(key) == 1 else set()

    def waitKey(delay: int = 0) -> int:
        k = orig(delay)
        cur = _ACTIVE
        if cur is not None and codes and k != -1 and (k & 0xFF) in codes:
            cur.trigger(f"window key {key.upper()}")
            return -1
        return k

    waitKey._estop_patched = True  # type: ignore[attr-defined]
    cv2.waitKey = waitKey


def install(cfg: Optional[dict[str, Any]], controller: Any, grasp_driver: Any,
            project_root: Path) -> tuple[Optional[EStop], Optional[HotkeyService]]:
    """Create the process e-stop, wire it into the driver/controller and
    start the hotkey backends. Prints a loud banner."""
    global _ACTIVE
    c = {**DEFAULTS, **(cfg or {})}
    if not c.get("enabled", True):
        print("[E-STOP] disabled in config (estop.enabled: false)")
        return None, None
    model = getattr(grasp_driver, "_model", None)
    n = int(controller._n)
    lo = hi = None
    if model is not None:
        lo = np.asarray(model.lowerPositionLimit[:n], dtype=np.float64)
        hi = np.asarray(model.upperPositionLimit[:n], dtype=np.float64)
    es = EStop(c, n=n, joint_lo=lo, joint_hi=hi, log_root=Path(project_root) / "Log" / "estop")
    es.add_trigger_hook(lambda _src: controller._stop_send.set())
    _guard_controller(es, controller)
    grasp_driver.attach_estop(es)
    _patch_waitkey(es)
    hk = HotkeyService(es)
    hk.start()
    es.backend_status = dict(hk.status)
    _ACTIVE = es
    import atexit
    atexit.register(hk.stop)
    print(hk.banner())
    return es, hk
