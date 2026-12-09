"""rt_backend wiring (task book 20261124-01 T6/T7).

Two pieces GraspDriver.start() uses when ``rt_backend == "cpp"``:

  * ``RtStreamFacade`` — a drop-in ``SetpointStream`` whose state lives in
    ``RtLoopCore``'s native ring (the C++ 500 Hz loop evals it lock-free).
    ``load()`` keeps the identical numpy preprocessing (gradient V, A,
    rest-ends zeroing) so the streamed samples are bitwise the same as the
    Python stream's; eval/eval_acc happen in C++.

  * ``RtEventBridge`` — daemon thread draining the loop's SPSC event queue
    (monitor-fire -> ``es.trigger`` with the python-formatted reason,
    ``es.record`` batches in FIFO order) and the latest-wins gripper tick
    slot (calls ``driver.gripper_tick`` at ~500 Hz). It also pushes the
    python-side mode flags into the rt atomics (``es.owns_arm``,
    ``tl.wants_arm``, ``arm._running``), so the C++ tick never needs the
    GIL just to read a flag.

The RT thread itself never acquires the GIL on the normal path; the
estop/teach-owned ticks take the blocking-GIL callback registered via
``rt.set_owned_branch_cb``.
"""
from __future__ import annotations

import threading
import time
from typing import Any, Optional

import numpy as np


class RtStreamFacade:
    """``SetpointStream``-compatible facade over ``RtLoopCore``'s stream."""

    def __init__(self, rt_core: Any, n: int = 6) -> None:
        self._rt = rt_core
        self.n = n
        # Python-visible copy of the loaded samples — only its *length*
        # is read by other code (``_j1_friction_extra`` uses
        # ``len(st._Q)``); the eval buffers live natively.
        self._Q: Optional[np.ndarray] = None

    # -- mirror of SetpointStream state -------------------------------------
    @property
    def gen(self) -> int:
        return int(self._rt.stream_gen())

    @property
    def done_gen(self) -> int:
        return int(self._rt.stream_done_gen())

    @property
    def active(self) -> bool:
        return bool(self._rt.stream_active())

    @property
    def last_q(self) -> Optional[np.ndarray]:
        return self._rt.stream_last_q()

    @property
    def last_qdd(self) -> np.ndarray:
        return self._rt.stream_last_qdd()

    # -- writer side (send thread) ------------------------------------------
    def load(self, Q: np.ndarray, dt: float, t0: Optional[float] = None,
             V: Optional[np.ndarray] = None, rest_ends: bool = True,
             A: Optional[np.ndarray] = None) -> int:
        """Same preprocessing as ``SetpointStream.load`` — identical V/A so
        the native eval is bitwise the same. With the C++ planner's
        closed-form V AND A both given, stream them verbatim (20261124-04
        T3 — no np.gradient on the native path)."""
        Q = np.array(Q, dtype=np.float64)[:, : self.n]
        if len(Q) == 1:
            Q = np.vstack([Q, Q])
        if V is None:
            V = np.gradient(Q, dt, axis=0)
            if rest_ends:
                V[0] = 0.0
                V[-1] = 0.0
        if A is None:
            A = np.gradient(V, dt, axis=0)
            if rest_ends:
                A[0] = 0.0
                A[-1] = 0.0
            else:
                A[-1] = 0.0
        self._Q = Q
        t0v = time.perf_counter() if t0 is None else float(t0)
        return int(self._rt.stream_load(
            np.ascontiguousarray(Q), np.ascontiguousarray(V),
            np.ascontiguousarray(A), float(dt), float(t0v)))

    def clear(self) -> None:
        self._Q = None
        self._rt.stream_clear()

    def wait_gen_end(self, gen: int, timeout: float) -> bool:
        return bool(self._rt.stream_wait_gen_end(int(gen), float(timeout)))

    def index(self, now: float) -> float:
        return float(self._rt.stream_index(float(now)))

    def end_time(self) -> float:
        return float(self._rt.stream_end_time())

    def eval(self, now: float):
        return self._rt.stream_eval(float(now))

    def eval_acc(self, now: float) -> np.ndarray:
        return self._rt.stream_eval_acc(float(now))

    def eval_state_at(self, t_query: float):
        """(q, qd, qdd, gen) of the active native stream at ``t_query``,
        or None outside its analytic time range."""
        return self._rt.stream_eval_state_at(float(t_query))

    def schedule_swap(self, Q: np.ndarray, V: np.ndarray, A: np.ndarray,
                      dt: float, t_swap: float, expected_gen: int,
                      max_late_s: float = 0.015) -> int:
        """Arm a timed atomic native-stream replacement (generation or -1)."""
        return int(self._rt.stream_schedule_swap(
            np.ascontiguousarray(Q, dtype=np.float64),
            np.ascontiguousarray(V, dtype=np.float64),
            np.ascontiguousarray(A, dtype=np.float64),
            float(dt), float(t_swap), int(expected_gen), float(max_late_s)))

    def cancel_pending(self) -> None:
        self._rt.stream_cancel_pending()

    def swap_stats(self) -> tuple[int, int]:
        return tuple(self._rt.stream_swap_stats())

    def cut(self, now: float, stop_s: float) -> None:
        """Same semantics as ``SetpointStream.cut`` — done natively; the
        python-visible ``_Q`` mirror is refreshed with the stop-profile
        sample count so ``len(st._Q)`` users stay consistent."""
        self._rt.stream_cut(float(now), float(stop_s))
        if self.active:
            # Recompute the same stop-profile rows cheaply for the mirror.
            r = self._rt.stream_eval(float(now))
            if r is not None:
                q, qd, done, _u = r
                if done or stop_s <= 0.0:
                    self._Q = np.vstack([q, q])
                else:
                    n_rows = max(2, int(np.ceil(stop_s / 0.01)) + 1)
                    self._Q = np.zeros((n_rows, self.n))
            else:
                self._Q = None
        else:
            self._Q = None

    def tick(self, controller: Any, now: float, gain: float = 1.0,
             vmax: float = 1.5) -> bool:
        """No-op under rt_backend: the C++ loop owns the stream eval. Kept
        for interface parity so a stray python call cannot double-write."""
        return False


class RtEventBridge(threading.Thread):
    """Drains the rt event queue + latest-wins gripper tick, and pushes
    python-side mode flags into the rt atomics every poll."""

    def __init__(self, rt_core: Any, driver: Any,
                 estop: Any = None, teach_lock: Any = None,
                 running_getter: Any = None,
                 poll_s: float = 0.0004) -> None:
        super().__init__(name="rt-event-bridge", daemon=True)
        self._rt = rt_core
        self._driver = driver
        self._es = estop
        self._tl = teach_lock
        self._running_getter = running_getter
        self._poll_s = float(poll_s)
        self._stop_evt = threading.Event()
        self._grip_seq = 0

    def stop(self) -> None:
        self._stop_evt.set()

    def _fmt_reason(self, e: dict, mon_cfg: dict) -> str:
        v = e["v"]
        j, kind = int(v[0]), int(v[4])
        if kind == 0:
            return (f"auto: J{j+1} measured {v[2]:.1f}deg, "
                    f"{v[1]:.1f}deg beyond hard limit and moving outward")
        return (f"auto: J{j+1} tracking error {v[3]:.1f}deg > "
                f"{mon_cfg.get('track_err_deg')}deg")

    def run(self) -> None:
        rt, drv = self._rt, self._driver
        running_getter = self._running_getter
        mon_cfg = getattr(drv, "_mon_cfg", {}) or {}
        # 20261209-03 T2: native branch owns estop_active_/latched_/
        # teach_active_ inside the C++ engine — a 0.4 ms poll must NEVER
        # overwrite them (G3). Only attached + external_running are pushed;
        # all five event kinds are consumed so native callbacks reach the
        # python proxies. native_owned_branch is construction-fixed.
        native_owned = bool(getattr(rt, "native_owned_branch", False))
        while not self._stop_evt.is_set():
            # Dynamic lookup every cycle: main.py calls attach_estop() and
            # attach_teach_lock() AFTER grasp_driver.start() — never cache
            # startup None values in locals.
            es = drv._estop if hasattr(drv, "_estop") else self._es
            tl = drv._teach_lock if hasattr(drv, "_teach_lock") else self._tl
            # ---- push python-side mode flags (atomic shadows) -------------
            try:
                rt.set_estop_attached(es is not None)
                if not native_owned:
                    owns = bool(es.owns_arm) if es is not None else False
                    rt.set_estop_active(owns)
                    rt.set_estop_latched(bool(es.latched) if es is not None else False)
                    wants_attr = getattr(tl, "wants_arm", None) if tl is not None else None
                    wants = (bool(wants_attr() if callable(wants_attr) else
                                  wants_attr) if wants_attr is not None else
                             bool(getattr(tl, "active", False))
                             if tl is not None else False)
                    rt.set_teach_active(wants)
                if callable(running_getter):
                    rt.set_external_running(bool(running_getter()))
            except Exception:
                pass
            # ---- drain the event queue ------------------------------------
            try:
                while True:
                    e = rt.pop_event()
                    if e is None:
                        break
                    et = int(e["type"])
                    if et == 0 and es is not None:      # monitor fire
                        reason = self._fmt_reason(e, mon_cfg)
                        try:
                            drv.monitor_log.append((time.time(), reason))
                        except Exception:
                            pass
                        try:
                            if native_owned and getattr(es, "native_owned", False):
                                # C++ monitor_tick already latched same-tick —
                                # mirror only, never re-trigger the rt core.
                                es.on_native_monitor_trigger(reason)
                            else:
                                es.trigger(reason)
                        except Exception:
                            pass
                    elif et == 1 and es is not None:    # es.record batch
                        try:
                            es.record(np.asarray(e["v"][:6],
                                                 dtype=np.float64),
                                      float(e["t"]))
                        except Exception:
                            pass
                    elif native_owned and et == 3 and es is not None:
                        # EV_ESTOP_FROZEN: v[0..5]=q_hold v[6]=Tr v[7]=vmax
                        try:
                            es.on_native_frozen(
                                np.asarray(e["v"][:6], dtype=np.float64),
                                float(e["v"][6]), float(e["v"][7]))
                        except Exception:
                            pass
                    elif native_owned and et == 4 and es is not None:
                        # EV_ESTOP_DONE: v[0..5]=q_end
                        try:
                            es.on_native_done(
                                np.asarray(e["v"][:6], dtype=np.float64))
                        except Exception:
                            pass
                    elif native_owned and et == 5 and tl is not None:
                        # EV_TEACH_EVENT: v[0]=code v[1..6]=payload
                        try:
                            tl.on_native_event(int(e["v"][0]),
                                               float(e["t"]), e["v"])
                        except Exception:
                            pass
            except Exception:
                pass
            # ---- native status mirrors (state has no EV for SOFTEN/HOLD) --
            # on_native_status also advances ES_FAILED(6) -> on_native_failed
            # so wait_finished() wakes even if the DONE event never fires.
            if native_owned:
                try:
                    if es is not None and getattr(es, "native_owned", False):
                        es.on_native_status(rt.native_estop_status())
                    if tl is not None and getattr(tl, "native_owned", False):
                        tl.on_native_status(rt.native_teach_status())
                except Exception:
                    pass
            # ---- latest-wins gripper tick ---------------------------------
            try:
                self._grip_seq, dt = rt.grip_poll(self._grip_seq)
                if dt is not None:
                    drv.gripper_tick(float(dt))
                    gs = getattr(drv, "_last_gripper_state", None)
                    if gs is not None:
                        st = (_GRIP_CODES.get(getattr(drv, "_state", ""), 9)
                              if getattr(drv, "_grip_locked", None) is None
                              else -1)
                        rt.set_grip(float(gs[0]),
                                    float(getattr(drv, "_target_pos", 0.0)),
                                    int(st))
            except Exception:
                pass
            # ---- exit when the arm's own running flag dropped -----------
            try:
                if callable(running_getter) and not running_getter():
                    break
            except Exception:
                break
            time.sleep(self._poll_s)


_GRIP_CODES = {"idle": 0, "position": 1, "closing": 2, "holding": 3, "teleop_impedance": 4}


def build_rt_loop_core(driver: Any, controller: Any, n: int,
                       config: dict) -> Any:
    """Construct the RtLoopCore bound to the same URDF the driver's model
    uses. Returns the native core (sink is attached by the caller)."""
    from cpp_core import _rebot_cpp_core as C
    from reBotArm_control_py.kinematics.robot_model import (
        _resolve_urdf, get_end_effector_frame)

    urdf_path, _ = _resolve_urdf(getattr(controller, "_model_path", None)
                                 or None)
    model = driver._model
    cfg = dict(config or {})
    cfg.setdefault("lo", np.asarray(model.lowerPositionLimit[:n],
                                  dtype=np.float64))
    cfg.setdefault("hi", np.asarray(model.upperPositionLimit[:n],
                                  dtype=np.float64))
    cfg["n"] = n
    cfg.setdefault("native_owned_branch", bool(cfg.get("native_owned_branch", False)))
    core = C.RtLoopCore(str(urdf_path), str(get_end_effector_frame()), n,
                        cfg)
    spec = getattr(driver, "_payload_spec", None)
    if spec is not None:
        if not hasattr(core, "add_payload"):
            raise RuntimeError(
                "rt_backend='cpp': _rebot_cpp_core 过旧，不支持 add_payload；"
                "请重编 cpp_core")
        core.add_payload(str(spec.parent_joint),
                         float(spec.mass_kg * spec.scale),
                         np.asarray(spec.com, dtype=np.float64),
                         np.asarray(spec.box_m, dtype=np.float64))
    return core


def owned_tick_factory(driver: Any, arm: Any) -> Any:
    """estop/teach-owned tick: the existing python branch, gated so a
    race-cleared flag does not run the python normal branch (which would
    double-send on top of the C++ frame)."""
    def owned_tick(now: float, dt: float) -> None:
        es = driver._estop
        tl = driver._teach_lock
        owns = bool(es.owns_arm) if es is not None else False
        wants = bool(getattr(tl, "wants_arm", getattr(tl, "active", False))) \
            if tl is not None else False
        if owns or wants:
            # _loop_cb (not _loop_cb_impl): keeps the trace-wrapper
            # semantics — tr.tick is a no-op under bind_rt.
            driver._loop_cb(arm, dt)
    return owned_tick
