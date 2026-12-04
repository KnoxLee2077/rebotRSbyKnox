"""MotionTrace: per-tick recorder for the 500 Hz control loop (default off).

Why: ``main.py --IK`` trembles where plain ``main.py`` does not. The offline
MIT replay cannot see the real camera/CAN/dynamics, so this records what the
control loop actually produced — per tick: time, stream generation, callback
cost, commanded q/qd, measured q/v/tau (cached snapshots, NO extra CAN
traffic — same ``_mm[name].get_state()`` reads the teach branch uses), and
the gripper channel. ``mark()`` lets other threads tag segment boundaries.

Constraints (control-thread safe):
  * all state lives in preallocated float32/float64 rings — no per-tick
    allocation beyond attribute reads;
  * measured values come only from cached motor snapshots; a missing one is
    recorded as NaN, never 0.0 (AGENTS.md §4 — no fake pose commands);
  * any exception disables the recorder once and prints why — it can never
    raise into the control loop.

``band_tremor`` is the shared 2-20 Hz tremor metric used by both
``motion_trace_report`` and ``smooth_offline_check`` so online and offline
numbers are directly comparable.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np


def _columns(n: int) -> list[str]:
    cols = ["gen", "cb_ms"]
    for p in ("q_cmd", "qd_cmd", "q_meas", "v_meas", "tau_meas"):
        cols += [f"{p}_{i}" for i in range(n)]
    # J1 friction feedforward actually added to the MIT tau (0 when the
    # switch is off). One column, named, so older npz files still load.
    cols.append("tau_ff_extra_0")
    return cols + ["grip_pos", "grip_target", "grip_state"]


# Stick-slip detector. JointGroup.get_velocities documents that RobStride
# mechVel is not rad/s, so this speed is a smoothed finite difference of
# q_meas — never v_meas.
STICK_VEL_SMOOTH_S = 0.02          # box width; shorter than a stick, longer than one encoder step
STICK_CMD_EPS_RAD_S = 1e-3         # |qd_cmd| at or below this is "command at rest", not a stick
STICK_V_NEAR_ZERO_RAD_S = 0.02     # measured speed below this, while the command moves, is stuck
STICK_V_MOVING_RAD_S = 0.05        # must have been / must return above this to count one stick-slip


def smoothed_velocity(q: np.ndarray, dt: float, smooth_s: float = STICK_VEL_SMOOTH_S) -> np.ndarray:
    """Centered box smooth of dq/dt. Offline analysis only (looks ahead)."""
    q = np.asarray(q, dtype=np.float64)
    if len(q) < 2 or not (dt > 0.0):
        return np.zeros(len(q), dtype=np.float64)
    v = np.empty(len(q), dtype=np.float64)
    v[0] = (q[1] - q[0]) / dt
    v[1:] = np.diff(q) / dt
    w = max(1, int(round(smooth_s / dt)))
    if w % 2 == 0:
        w += 1
    if w <= 1 or len(v) < w:
        return v
    kernel = np.ones(w, dtype=np.float64) / w
    return np.convolve(np.pad(v, w // 2, mode="edge"), kernel, mode="valid")[: len(v)]


def stick_slip_events(q_meas: np.ndarray, qd_cmd: np.ndarray, dt: float) -> list[tuple[int, int]]:
    """(stick_start, recover) index pairs.

    A stick opens when smoothed measured speed falls from
    STICK_V_MOVING_RAD_S to below STICK_V_NEAR_ZERO_RAD_S while |qd_cmd|
    is above STICK_CMD_EPS_RAD_S. It closes when the speed climbs back
    through STICK_V_MOVING_RAD_S with the command still moving. A planned
    stop (|qd_cmd| near 0) resets the state and is not a stick. An event
    that never recovers is not counted.
    """
    q_meas = np.asarray(q_meas, dtype=np.float64)
    qd_cmd = np.asarray(qd_cmd, dtype=np.float64)
    v = smoothed_velocity(q_meas, dt)
    n = min(len(v), len(qd_cmd))
    events: list[tuple[int, int]] = []
    state = "idle"   # idle | moving | stuck
    start = 0
    for i in range(n):
        cmd = abs(float(qd_cmd[i])) > STICK_CMD_EPS_RAD_S
        spd = abs(float(v[i]))
        if not cmd:
            state = "idle"
            continue
        if state == "idle":
            if spd >= STICK_V_MOVING_RAD_S:
                state = "moving"
        elif state == "moving":
            if spd < STICK_V_NEAR_ZERO_RAD_S:
                state = "stuck"
                start = i
        elif state == "stuck":
            if spd >= STICK_V_MOVING_RAD_S:
                events.append((start, i))
                state = "moving"
    return events


class MotionTrace:
    """Preallocated ring written once per control tick from ``_loop_cb``."""

    RATE_HZ = 500.0
    _GRIP_CODES = {"idle": 0.0, "position": 1.0, "closing": 2.0, "holding": 3.0, "teleop_impedance": 4.0}

    def __init__(self, capacity_s: float = 600.0, rate_hz: float = RATE_HZ, n: int = 6) -> None:
        self.n = n
        cap = max(64, int(capacity_s * rate_hz))
        self.cols = _columns(n)
        self._data = np.full((cap, len(self.cols)), np.nan, dtype=np.float32)
        self._t = np.full(cap, np.nan, dtype=np.float64)
        self._i = 0          # next write slot
        self._n = 0          # ticks ever written
        self.enabled = True
        self._lock = threading.Lock()
        self._marks: list[dict[str, Any]] = []
        # attached peers (attach())
        self._ctrl: Any = None
        self._arm_group: Any = None
        self._mm: list[Any] = []
        self._stream: Any = None
        self._grip: Any = None
        # 20261124-01 T7: under rt_backend='cpp' the native RtMotionTrace
        # inside RtLoopCore owns the tick ring — same 36-column layout;
        # mark()/dump() forward so every caller keeps working unchanged.
        self._rt: Any = None
        o = 2
        self._s_cmd = slice(o, o + n); o += n
        self._s_qd = slice(o, o + n); o += n
        self._s_qm = slice(o, o + n); o += n
        self._s_vm = slice(o, o + n); o += n
        self._s_tm = slice(o, o + n); o += n
        self._c_tau_ff = o  # tau_ff_extra_0
        o += 1
        self._c_grip = o  # grip_pos, grip_target, grip_state follow

    # -- wiring ---------------------------------------------------------------
    def attach(self, controller: Any, arm_group: Any, gripper: Any = None) -> None:
        """Wire the recorder. Motors are registered only in RebotArm.connect(),
        which GraspDriver.start() calls after this attach, so a missing name
        is deferred to the first tick instead of raising (KeyError 'joint1'
        when motion_trace.enabled is true)."""
        self._ctrl = controller
        self._arm_group = arm_group
        self._stream = getattr(controller, "_smooth_stream", None)
        self._grip = gripper
        self._resolve_motors()

    def _resolve_motors(self) -> None:
        """Bind cached motor objects once the shared _mm map has every joint.
        The map object is filled in place by connect(); looking up too early
        must not raise and must not invent a 0.0 pose."""
        if self._mm:
            return
        group = self._arm_group
        if group is None:
            return
        mm = getattr(group, "_mm", None)
        jcfgs = list(getattr(group, "_jcfgs", []) or [])[: self.n]
        if not jcfgs or mm is None or any(jc.name not in mm for jc in jcfgs):
            return
        self._mm = [mm[jc.name] for jc in jcfgs]

    def bind_rt(self, rt_core: Any) -> None:
        """rt_backend='cpp': hand the ring to the native recorder.

        After this, tick() is a no-op (the C++ tick owns the buffer),
        mark() forwards to ``rt.trace_mark`` and dump() pulls
        ``rt.trace_dump`` — callers see no signature change."""
        self._rt = rt_core
        rt_core.trace_enable(len(self._data))

    # -- control-thread hot path ----------------------------------------------
    def tick(self, now: float, cb_ms: float) -> None:
        """Record one tick. Runs inside _loop_cb — must stay O(1), alloc-free,
        and never raise (first error disables the recorder)."""
        if self._rt is not None:
            return            # native RtMotionTrace owns the ring
        try:
            if not self._mm:
                self._resolve_motors()
            d, i = self._data, self._i
            self._t[i] = now
            c = self._ctrl
            st_stream = getattr(c, "_smooth_stream", None)
            if st_stream is None:
                st_stream = self._stream      # attach()-time snapshot
            d[i, 0] = float(st_stream.gen) if st_stream is not None else -1.0
            d[i, 1] = cb_ms
            if c is not None:
                d[i, self._s_cmd] = c._q_target[: self.n]
                d[i, self._s_qd] = c._qd_target[: self.n]
            for j, m in enumerate(self._mm):
                st = m.get_state()
                if st is not None:
                    d[i, self._s_qm.start + j] = st.pos
                    d[i, self._s_vm.start + j] = st.vel
                    d[i, self._s_tm.start + j] = st.torq
            g = self._grip
            extra = getattr(g, "_tau_ff_extra", None) if g is not None else None
            if extra is not None and len(extra):
                d[i, self._c_tau_ff] = float(extra[0])
            if g is not None:
                gs = g._last_gripper_state
                o = self._c_grip
                if gs is not None:
                    d[i, o] = gs[0]
                d[i, o + 1] = g._target_pos
                d[i, o + 2] = -1.0 if g._grip_locked is not None else self._GRIP_CODES.get(g._state, 9.0)
            self._i = (i + 1) % len(d)
            self._n += 1
        except Exception as e:   # noqa: BLE001 — never propagate into control
            self.enabled = False
            print(f"[MotionTrace] disabled after error: {e}")

    # -- other threads ----------------------------------------------------------
    def mark(self, seg_name: str, **meta: Any) -> None:
        """Tag a segment boundary; tick index aligns marks with the ring.
        Param is seg_name (not label) so callers may pass label= as meta —
        IKSession._mark does (label=policy)."""
        try:
            if self._rt is not None:
                meta = {k: _jsonable(v) for k, v in meta.items()}
                self._rt.trace_mark(str(seg_name),
                                    json.dumps(meta, ensure_ascii=False),
                                    time.time())
                return
            with self._lock:
                self._marks.append({"tick": self._n, "t_mono": time.monotonic(),
                                    "t_wall": time.time(), "label": str(seg_name),
                                    "meta": {k: _jsonable(v) for k, v in meta.items()}})
        except Exception as e:   # noqa: BLE001
            self.enabled = False
            print(f"[MotionTrace] disabled after mark() error: {e}")

    # -- offline ----------------------------------------------------------------
    def _ordered(self) -> tuple[np.ndarray, np.ndarray]:
        n = min(self._n, len(self._t))
        if self._n <= len(self._t):
            return self._t[:n], self._data[:n]
        k = self._i
        return (np.concatenate([self._t[k:], self._t[:k]]),
                np.concatenate([self._data[k:], self._data[:k]], axis=0))

    def dump(self, path: Any, *, since_t_mono: Optional[float] = None) -> Optional[Path]:
        try:
            p = Path(path)
            p.parent.mkdir(parents=True, exist_ok=True)
            if self._rt is not None:
                res = self._rt.trace_dump()
                if res is None:
                    return None
                t, d, rt_marks = res
                marks = [
                    {"tick": int(m[0]), "t_mono": float(m[1]),
                     "t_wall": float(m[2]), "label": str(m[3]),
                     "meta": json.loads(m[4]) if m[4] else {}}
                    for m in rt_marks
                ]
            else:
                t, d = self._ordered()
                with self._lock:
                    marks = [dict(m) for m in self._marks]
            if since_t_mono is not None:
                cutoff = float(since_t_mono)
                if len(t) > 0:
                    idx = int(np.searchsorted(t, cutoff, side="left"))
                    t = t[idx:]
                    d = d[idx:]
                kept_marks = []
                for m in marks:
                    if float(m["t_mono"]) >= cutoff - 1e-6:
                        mc = dict(m)
                        if len(t) > 0:
                            tk = int(np.searchsorted(t, float(mc["t_mono"]), side="left"))
                            if tk >= len(t):
                                tk = len(t) - 1
                            mc["tick"] = tk
                        else:
                            mc["tick"] = 0
                        kept_marks.append(mc)
                marks = kept_marks
            save_kw: dict[str, Any] = {
                "t": t,
                "data": d,
                "cols": np.asarray(self.cols),
                "marks": np.asarray([json.dumps(marks, ensure_ascii=False)]),
                "rate_hz": np.asarray([self.RATE_HZ]),
            }
            if self._rt is not None:
                save_kw["rt_backend"] = np.asarray(["cpp"])
                save_kw["cb_ms_note"] = np.asarray(
                    ["cpp: normal=no-GIL C++ tick ms; owned=GIL Python branch ms"])
            np.savez_compressed(str(p), **save_kw)
            return p
        except Exception as e:   # noqa: BLE001
            print(f"[MotionTrace] dump failed: {e}")
            return None


def load_trace(path: Any) -> dict[str, Any]:
    z = np.load(str(path), allow_pickle=False)
    marks = json.loads(str(z["marks"][0])) if "marks" in z else []
    cols = [str(c) for c in z["cols"]]
    data = z["data"]
    out = {"t": z["t"], "cols": cols, "marks": marks,
           "rate_hz": float(z["rate_hz"][0]) if "rate_hz" in z else 500.0}
    for i, c in enumerate(cols):
        out[c] = data[:, i].astype(np.float64)
    for p in ("q_cmd", "qd_cmd", "q_meas", "v_meas", "tau_meas"):
        idx = [cols.index(f"{p}_{i}") for i in range(6) if f"{p}_{i}" in cols]
        if idx:
            out[p] = data[:, idx].astype(np.float64)
    return out


def band_component(x: np.ndarray, dt: float, lo: float = 2.0, hi: float = 20.0) -> np.ndarray:
    """Time-domain lo..hi Hz component of x via FFT mask (ideal band split —
    no attenuation inside the band, no leakage from the slow path)."""
    x = np.asarray(x, dtype=np.float64)
    N = len(x)
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(N, dt)
    X[(f < lo) | (f > hi)] = 0.0
    return np.fft.irfft(X, N)


def band_tremor(q: np.ndarray, t: np.ndarray, lo: float = 2.0, hi: float = 20.0) -> dict[str, Any]:
    """Tremor metric shared by the trace report and the offline MIT replay:
    per-joint RMS (mrad) of the lo..hi Hz band of q after removing the slow
    path, plus the band's dominant frequency. Uniform-resamples nothing —
    assumes near-uniform dt (median diff)."""
    q = np.asarray(q, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    out: dict[str, Any] = {"band_hz": [lo, hi]}
    if q.ndim == 1:
        q = q[:, None]
    if len(t) < 32 or q.shape[0] != len(t):
        out.update(rms_mrad=np.zeros(q.shape[1]).tolist(), f_peak_hz=np.zeros(q.shape[1]).tolist())
        return out
    dt = float(np.median(np.diff(t)))
    if not (dt > 0):
        out.update(rms_mrad=np.zeros(q.shape[1]).tolist(), f_peak_hz=np.zeros(q.shape[1]).tolist())
        return out
    N = len(t)
    freqs = np.fft.rfftfreq(N, dt)
    band = (freqs >= lo) & (freqs <= hi)
    rms, fpeak = [], []
    for j in range(q.shape[1]):
        xb = band_component(q[:, j], dt, lo, hi)
        X = np.abs(np.fft.rfft(xb)) * 2.0 / N
        rms.append(float(np.sqrt(np.mean(xb ** 2))) * 1e3)
        b = X[band]
        fpeak.append(float(freqs[band][int(np.argmax(b))]) if b.size else 0.0)
    out.update(rms_mrad=rms, f_peak_hz=fpeak)
    return out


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
    return v
