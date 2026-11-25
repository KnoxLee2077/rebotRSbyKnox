"""`main.py --IK` session: show the IK candidates on the arm, let the
operator pick one with 1/2/3, then grasp with exactly that solution.

Motion never goes through RebotArmEndPose.move_to_traj here. Every move is
a joint trajectory planned + verified offline by utils.ik_candidates, then
streamed into controller._q_target by TrajectoryRunner at the planner dt —
the same mechanism the SDK's own _send_loop uses, so the 500 Hz control
loop (MIT or pos-vel) is untouched.

Safety properties:
  * a trajectory is refused unless it starts exactly at the current
    command (no command jump) and passed ArmPlanner.verify (step, velocity,
    accel, joint margin, finger/camera/wrist clearance);
  * Esc / q / closing the window during motion = smooth stop: the arm keeps
    following the verified path while its speed ramps linearly to zero
    (stop_time_s), never a frozen target mid-motion;
  * after an abort the arm retreats SLOWLY along the path it came by
    (before closing the gripper) or finishes lift + return slowly (after
    closing). A second Esc pauses the retreat; C resumes it.
"""

from __future__ import annotations

import json
import math
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np

from . import ik_candidates as ikc
from .base_frame_grasp import plane_height_at, predict_pixel
from .estop import check_active as _estop_check, get_active as _estop_get


def _estop_ctx(text: str) -> None:
    es = _estop_get()
    if es is not None and not es.latched:
        es.context = text


# ---------------------------------------------------------------------------
# Setup helpers (also used by scripts/checks/ik_offline_check.py)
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
    pp = ikc.PlanParams(
        pregrasp_offset_m=float(grasp_cfg.get("pregrasp_offset_m", 0.08)),
        demo_raise_m=float(ik_cfg.get("demo_raise_m", 0.05)),
        lift_m=float(ik_cfg.get("lift_m", 0.08)),
        min_lift_m=float(ik_cfg.get("min_lift_m", 0.02)),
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
        MIT velocity feed-forward) instead of a 100 Hz staircase. CLIK
        segments get the same solver-noise filter as smooth_send_loop —
        with vel FF on, raw ~1e-4 rad CLIK noise becomes ~1e-2 rad/s of
        _qd_target noise, i.e. kd-driven torque ripple."""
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
                # identical path-following decel as _decel(), as one stream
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
                # let the control tick write the exact final sample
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


# ---------------------------------------------------------------------------
# Session
# ---------------------------------------------------------------------------

_COLORS = [(80, 220, 80), (255, 180, 60), (60, 160, 255), (220, 80, 220)]


def _seg_kind(name: str) -> str:
    """Trajectory generator behind a named segment — demo/to_* are analytic
    min-jerk, descend/approach/lift come from cart_segment (CLIK-tracked),
    retreats are re-timed geometry."""
    if name in ("descend", "approach", "lift"):
        return "cartesian_clik"
    if name.startswith("retreat"):
        return "retime"
    return "joint"


class IKSession:
    def __init__(self, *, cam, controller, grasp_driver, window_name: str, display_scale: float,
                 best, snap_color, snap_depth, snap_display, K, T_cam2base, T_hand_eye,
                 table_z_m: float, table_plane: Optional[dict[str, Any]], grasp_cfg: dict[str, Any],
                 ready_cfg: dict[str, Any], dry_run: bool, project_root: Path,
                 failed_variants: Optional[list[str]] = None,
                 retry_of: Optional[str] = None) -> None:
        self.cam = cam
        self.c = controller
        self.gd = grasp_driver
        self.win = window_name
        self.scale = display_scale
        self.best = best
        self.snap_color = snap_color
        self.snap_depth = snap_depth
        self.snap_display = snap_display
        self.K = np.asarray(K, dtype=np.float64)
        self.T_c2b = np.asarray(T_cam2base, dtype=np.float64)
        self.T_he = np.asarray(T_hand_eye, dtype=np.float64)
        self.gcfg = grasp_cfg
        self.ik_cfg = dict(grasp_cfg.get("ik_candidates") or {})
        self.ready_cfg = ready_cfg
        self.dry_run = dry_run
        self.project_root = Path(project_root)
        if table_plane is not None:
            _pf = table_plane
            self.table_z_fn = lambda x, y: plane_height_at(_pf, x, y)
        else:
            _tz = float(table_z_m)
            self.table_z_fn = lambda x, y: _tz
        self.planner, self.pp, self.lim = build_planner(self.T_he, grasp_cfg, self.ik_cfg, self.table_z_fn)
        self.templates = ikc.load_templates(self.ik_cfg)
        _sc = self.ik_cfg.get("scoring") or {}
        self.scoring = ikc.ScorePolicy.from_dict(_sc) if _sc.get("enabled") else None
        self._source = ikc.TemplateSweepSource(
            self.templates, table_z_fn=self.table_z_fn, finger=self.planner.finger,
            clearance_m=self.lim.finger_clearance_m, max_raise_m=self.pp.max_raise_m)
        self.failed_variants = list(failed_variants or [])
        self.retry_of = retry_of
        self.demo_top_n = max(1, int(self.ik_cfg.get("demo_top_n", 3)))
        # Code default is on, so a config that omits the key still demos.
        # default.yaml sets false: G goes straight to the 1/2/3 prompt.
        self.demo_enabled = bool(self.ik_cfg.get("demo_enabled", True))
        self.runner = TrajectoryRunner(controller, self.lim.dt,
                                       stop_time_s=float(self.ik_cfg.get("stop_time_s", 0.4)),
                                       smooth_cfg=getattr(self.gd, "_smooth_cfg", None),
                                       fk=getattr(self.gd, "_fk_T", None))
        self.demo_hold_s = float(self.ik_cfg.get("demo_hold_s", 2.0))
        self.quit = False
        self.status = ""
        self.hint = ""
        self.hint_until = 0.0
        self.last_frame: Optional[np.ndarray] = None
        self.record: dict[str, Any] = {"mode": "ik", "schema": "ik_attempt/v1", "events": []}
        self.out_dir: Optional[Path] = None
        self.cands: list[dict[str, Any]] = []
        self.q_home: Optional[np.ndarray] = None
        # MotionTrace segment marking + per-segment camera timing (both cheap
        # and harmless when the trace itself is disabled).
        self._seg: Optional[str] = None
        self._seg_t0 = 0.0
        self._seg_stats0: dict[str, Any] = {}
        self._seg_dirty = False
        self._cam_stats: dict[str, list[float]] = {}
        mv = str(self.ik_cfg.get("motion_view", "live"))
        self._motion_view = mv if mv in ("live", "throttled", "static") else "live"
        fps = float(getattr(self.cam, "_fps", getattr(self.cam, "fps", 30.0)) or 30.0)
        self._mv_period = float(self.ik_cfg.get("motion_view_period_s", 3.0 / fps))
        self._live_t = 0.0

    # -- logging -------------------------------------------------------------
    def _event(self, kind: str, **kw: Any) -> None:
        ev = {"t": time.strftime("%H:%M:%S"), "kind": kind, **kw}
        self.record["events"].append(ev)
        self._save()

    def _save(self) -> None:
        if self.out_dir is None:
            return
        self.record["candidates"] = [ikc.jsonable_candidate(c) for c in self.cands]
        self.record["cam_timing"] = {
            seg: {"n": int(v[0]), "frame_ms_mean": v[1] / v[0] if v[0] else 0.0,
                  "frame_ms_max": v[2], "ui_ms_mean": v[3] / v[0] if v[0] else 0.0,
                  "ui_ms_max": v[4]}
            for seg, v in self._cam_stats.items()
        }
        (self.out_dir / "info.json").write_text(json.dumps(_jsonable(self.record), indent=2, ensure_ascii=False),
                                                encoding="utf-8")

    # -- display -------------------------------------------------------------
    def _overlay(self, img: np.ndarray, lines: list[str], live: bool) -> np.ndarray:
        disp = img.copy()
        if not live:
            for c in self.cands:
                if "T_grasp" not in c or "T_pregrasp" not in c:
                    continue
                col = _COLORS[(c["index"] - 1) % len(_COLORS)] if c["feasible"] else (60, 60, 230)
                pg = predict_pixel(np.asarray(c["T_grasp"])[:3, 3], self.T_c2b, self.K)
                pp = predict_pixel(np.asarray(c["T_pregrasp"])[:3, 3], self.T_c2b, self.K)
                if pg is not None and pp is not None:
                    a = (int(pp[0]), int(pp[1]))
                    b = (int(pg[0]), int(pg[1]))
                    cv2.arrowedLine(disp, a, b, col, 3, tipLength=0.25)
                    cv2.putText(disp, str(c["index"]), (a[0] + 6, a[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 1.0, col, 3)
        y = 28
        for text in lines + ([self.hint] if self.hint and time.monotonic() < self.hint_until else []):
            if not text:
                continue
            cv2.putText(disp, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
            cv2.putText(disp, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 215, 255), 2)
            y += 28
        if self.scale != 1.0:
            disp = cv2.resize(disp, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        return disp

    def _cand_lines(self) -> list[str]:
        out = []
        for c in self.cands[:9]:
            if c["feasible"]:
                sc = f" score={c['score']:.2f}" if c.get("score") is not None else ""
                pen = " [failed before]" if c.get("failed_variant") else ""
                out.append(f"{c['index']}: {c['variant_key']}  OK{sc}  dq_taught<={c['dq_branch_max_deg']:.0f}deg{pen}")
            else:
                out.append(f"{c['index']}: {c.get('variant_key', c['name'])}  X  {str(c.get('reason'))[:56]}")
        cm = getattr(self.planner, "_cm", None)
        if cm is not None and cm.missing_geometry:
            out.append("COLLISION UNCHECKED: " + "; ".join(cm.missing_geometry))
        elif self.planner._col_enabled and getattr(self.planner, "_col_error", None):
            out.append("COLLISION UNCHECKED: " + str(self.planner._col_error)[:60])
        return out

    def _key_poll(self) -> int:
        """waitKey + e-stop + window-close check — no camera, no imshow."""
        key = cv2.waitKey(1) & 0xFF
        _estop_check()
        if cv2.getWindowProperty(self.win, cv2.WND_PROP_VISIBLE) < 1:
            self.quit = True
            return 27
        return key

    def _show(self, lines: list[str], live: bool) -> int:
        t0 = time.perf_counter()
        img = None
        if live:
            f, _ = self.cam.get_frame()
            if f is not None:
                self.last_frame = f
            img = self.last_frame
        if img is None:
            img = self.snap_display if self.snap_display is not None else self.snap_color
            live = False
        t1 = time.perf_counter()
        cv2.imshow(self.win, self._overlay(img, lines, live))
        key = self._key_poll()
        t2 = time.perf_counter()
        cs = self._cam_stats.setdefault(self._seg or "idle", [0.0] * 5)
        cs[0] += 1
        cs[1] += (t1 - t0) * 1e3
        cs[2] = max(cs[2], (t1 - t0) * 1e3)
        cs[3] += (t2 - t1) * 1e3
        cs[4] = max(cs[4], (t2 - t1) * 1e3)
        return key

    # -- segment marking (MotionTrace + per-seg stats) -------------------------
    def _mark(self, seg: str, **meta: Any) -> None:
        tr = getattr(self.gd, "_trace", None)
        if tr is not None and tr.enabled:
            tr.mark(seg, **meta)
        self._seg = seg
        self._seg_t0 = time.monotonic()
        self._seg_stats0 = dict(getattr(self.gd, "_smooth_stats", {}) or {})
        self._seg_dirty = True

    def _seg_end(self, name: str, r: Any) -> dict[str, Any]:
        st1 = getattr(self.gd, "_smooth_stats", {}) or {}
        delta = {k: st1.get(k, 0) - v for k, v in self._seg_stats0.items()
                 if isinstance(st1.get(k), (int, float)) and isinstance(v, (int, float))}
        cam = self._cam_stats.get(self._seg or "", [0.0] * 5)
        out: dict[str, Any] = {"seg": self._seg, "name": name,
                               "dur_s": round(time.monotonic() - self._seg_t0, 3),
                               "status": getattr(r, "status", r), "tick_gaps": delta,
                               "cam_n": int(cam[0]), "cam_frame_ms_max": cam[2], "cam_ui_ms_max": cam[4]}
        sm = getattr(self.runner, "_state", {}).get("smooth")
        if sm:
            out["smooth"] = dict(sm)
        return out

    def _poll_motion(self) -> bool:
        mode = self._motion_view
        if mode == "static":
            # One snapshot render per segment (_mark sets _seg_dirty); between
            # renders only the key/e-stop/window poll runs — no camera, no
            # imshow. Esc still reaches the smooth-stop path.
            if self._seg_dirty:
                self._seg_dirty = False
                key = self._show([self.status, "Esc/q = smooth stop + retreat"], live=False)
            else:
                key = self._key_poll()
        elif mode == "throttled":
            if time.monotonic() - self._live_t >= self._mv_period:
                self._live_t = time.monotonic()
                key = self._show([self.status, "Esc/q = smooth stop + retreat"], live=True)
            else:
                key = self._key_poll()
        else:
            key = self._show([self.status, "Esc/q = smooth stop + retreat"], live=True)
        return key in (27, ord("q"), ord("Q")) or self.quit

    def _hint(self, text: str, secs: float = 2.5) -> None:
        print(text)
        self.hint = text
        self.hint_until = time.monotonic() + secs

    # -- motion primitives ---------------------------------------------------
    def _settle(self, tol_deg: float = 1.5, timeout: float = 2.0) -> float:
        self._mark("settle")
        deadline = time.monotonic() + timeout
        err = float("nan")
        while time.monotonic() < deadline:
            err = math.degrees(float(np.max(np.abs(self.runner.q_meas() - self.runner.q_cmd()))))
            if err <= tol_deg:
                break
            self._show([self.status], live=True)
        return err

    def _retime_slow(self, pts: np.ndarray) -> np.ndarray:
        s = self.lim.retreat_scale
        return self.planner.retime(pts, self.lim.exec_joint_vel * s, self.lim.exec_joint_acc * s)

    def _run_pieces_slow(self, pieces: list[np.ndarray], what: str) -> str:
        """Retreat pieces, each re-timed slow from rest to rest. A second
        Esc pauses (smooth stop); C resumes. Returns done|preempted."""
        for geom in pieces:
            geom = np.asarray(geom, dtype=np.float64)
            if len(geom) < 2:
                continue
            remaining = geom
            while True:
                pts = self._retime_slow(np.vstack([self.runner.q_cmd()[None, :], remaining]))
                ok, st = self.planner.verify(pts)
                if not ok and not st.get("reason", "").startswith(("finger", "wrist", "camera")):
                    # geometry came from verified paths; only timing can fail
                    print(f"[IK] retreat timing check: {st.get('reason')} — slowing down")
                    pts = self.planner.retime(pts, self.lim.exec_joint_vel * 0.3, self.lim.exec_joint_acc * 0.3)
                self.status = f"RETREAT ({what}) slow — Esc = pause"
                self._mark(f"retreat_{what}", kind="retime", label=what)
                r = self.runner.run(pts, self._poll_motion)
                self._event("segment", **self._seg_end(f"retreat_{what}", r))
                if r.status == "done":
                    break
                if r.status == "preempted":
                    return "preempted"
                j = int(math.ceil(r.idx))
                remaining = pts[min(j, len(pts) - 1):]
                print("[IK] retreat PAUSED. Press C to continue slowly to ready (or use the E-stop).")
                self._event("retreat_paused", what=what)
                while True:
                    k = self._show(["RETREAT PAUSED — C = continue to ready"], live=True)
                    if k in (ord("c"), ord("C")) or self.quit:
                        break
                    time.sleep(0.02)
        self._settle()
        return "done"

    def _run_sequence(self, segs: list[tuple[str, np.ndarray]], policy: str, label: str) -> dict[str, Any]:
        """policy 'reverse': on abort retrace back to the first segment's start;
        'forward': on abort finish the remaining path slowly.
        Entries may carry a stage list (name, pts, [(sub, start_row)]) — the
        staged_joint_segment output. Multi-stage entries run as consecutive
        sub-segments marked "<name>/<sub>"; each sub-segment starts exactly
        where the previous ended (junction row is shared), so abort retreat
        pieces always split on the at-rest junction, never mid-stage."""
        expanded: list[tuple[str, np.ndarray]] = []
        for item in segs:
            name, pts = item[0], np.asarray(item[1], dtype=np.float64)
            stages = item[2] if len(item) > 2 else None
            if stages and len(stages) > 1:
                bounds = [int(s) for _, s in stages] + [len(pts)]
                for i, (sub, s) in enumerate(stages):
                    expanded.append((f"{name}/{sub}", pts[s: bounds[i + 1] + 1]))
            else:
                expanded.append((name, pts))
        done: list[tuple[str, np.ndarray]] = []
        for k, (name, pts) in enumerate(expanded):
            self.status = f"{label}: {name}"
            _estop_ctx(f"--IK {label}/{name}")
            self._mark(name, label=label, kind=_seg_kind(name))
            r = self.runner.run(pts, self._poll_motion)
            self._event("segment", **self._seg_end(name, r))
            if r.status == "done":
                done.append((name, pts))
                continue
            if r.status == "preempted":
                return {"status": "preempted", "segment": name}
            self._event("abort", segment=name, label=label, idx=r.idx, policy=policy)
            print(f"[IK] ABORT during {label}/{name} — smooth stop done, retreating slowly ({policy})")
            if policy == "reverse":
                j = int(math.floor(r.idx))
                pieces = [pts[: j + 1][::-1]] + [p[::-1] for _, p in reversed(done)]
            else:
                j = int(math.ceil(r.idx))
                pieces = [pts[min(j, len(pts) - 1):]] + [p for _, p in expanded[k + 1:]]
            res = self._run_pieces_slow(pieces, label)
            return {"status": "aborted", "segment": name, "retreat": res}
        self._settle()
        self._mark("idle")
        return {"status": "done"}

    # -- phases ----------------------------------------------------------------
    def _plan(self, q_start: np.ndarray) -> list[dict[str, Any]]:
        frame = self.record["block_frame"]
        recs = ikc.plan_all(self.planner, self.templates, frame, q_start, self.pp,
                            source=self._source, scoring=self.scoring,
                            failed_variants=self.failed_variants)
        # Ranked mode (scoring.enabled) keeps its flat list, including a
        # penalised failed variant. The default mode shows one row per
        # template; the other sweep combos stay under rec["variants"].
        if self.scoring is not None:
            return recs
        policy = ikc.ScorePolicy.from_dict(self.ik_cfg.get("scoring") or {})
        return ikc.collapse_templates(recs, self.planner, policy)

    def _print_candidates(self) -> None:
        print("\n[IK] candidates for this detection (home = current command):")
        for c in self.cands[:9]:
            if c["feasible"]:
                sc = f" score={c['score']:.3f}" if c.get("score") is not None else ""
                jaw = c.get("jaw_sign")
                head = c.get("heading_offset_deg")
                extra = ""
                if jaw is not None or head is not None:
                    extra = f"  jaw={jaw} heading={head}deg"
                nfe = c.get("n_feasible")
                if nfe:
                    extra += f"  ({nfe}/{c.get('n_variants')} feasible)"
                print(f"  {c['index']}) {c['variant_key']}  OK{sc}{extra}   {c['label']}")
                print(f"       grasp xyz={np.round(np.asarray(c['T_grasp'])[:3, 3] * 1000, 1).tolist()} mm  "
                      f"q={np.round(c['q_grasp_deg'], 1).tolist()}  |dq vs taught|max={c['dq_branch_max_deg']:.1f}deg "
                      f"finger raise={c['pose']['raised_m'] * 1000:.1f}mm  lift={c['segments']['lift'].get('kind')}"
                      f" {c['segments']['lift'].get('dz_m', 0) * 100:.0f}cm")
                ap = c["segments"].get("approach") or {}
                trav = ap.get("joint_travel_deg")
                if trav:
                    print(f"       approach J1 {trav[0]:+.1f}  J4 {trav[3]:+.1f}  J6 {trav[5]:+.1f} deg"
                          f"  vs radial {ap.get('approach_vs_radial_deg', float('nan')):.0f} deg"
                          f"  method={ap.get('method')}")
            else:
                print(f"  {c['index']}) {c.get('variant_key', c['name'])}  INFEASIBLE — {c.get('reason')}")

    def _demo(self) -> bool:
        feas = [c for c in self.cands if c["feasible"]][: self.demo_top_n]
        print(f"\n[IK] DEMO: showing top {len(feas)} candidate(s) at the raised pregrasp pose "
              f"(+{self.pp.demo_raise_m * 100:.0f} cm above pregrasp, never at the block). Esc = abort.")
        if not self.dry_run:
            self.gd.open_gripper()
        for i, c in enumerate(feas):
            tr = c["_traj"]
            self._event("demo_start", index=c["index"], name=c["name"],
                        variant_key=c.get("variant_key"))
            print(f"[IK] DEMO {i + 1}/{len(feas)}: candidate {c['index']} = {c['variant_key']} ({c['label']})")
            stg = tr.get("_stages") or {}
            res = self._run_sequence([("to_demo_pose", tr["demo_in"], stg.get("demo_in"))],
                                     "reverse", f"DEMO #{c['index']} {c['variant_key']}")
            if res["status"] != "done":
                self._event("demo_aborted", index=c["index"], result=res)
                return False
            t_end = time.monotonic() + self.demo_hold_s
            aborted = False
            self._mark("demo_hold", index=c["index"], name=c["name"], kind="hold")
            while time.monotonic() < t_end:
                k = self._show([f"DEMO #{c['index']} {c['variant_key']} — holding", "Esc/q = abort"], live=True)
                if k in (27, ord("q"), ord("Q")) or self.quit:
                    aborted = True
                    break
            res = self._run_sequence([("back_home", tr["demo_out"], stg.get("demo_out"))],
                                     "forward", f"DEMO #{c['index']} back")
            if aborted or res["status"] != "done":
                self._event("demo_aborted", index=c["index"], result=res, during_hold=aborted)
                return False
            self._event("demo_done", index=c["index"])
        return True

    def _execute(self, c_demo: dict[str, Any]) -> dict[str, Any]:
        idx = c_demo["index"]
        q_now = self.runner.q_cmd()
        if float(np.max(np.abs(q_now - self.q_home))) > math.radians(1.0):
            return {"status": "refused", "reason": "arm is not at the session home pose"}
        # Reproduce the demonstrated VARIANT (variant_key regenerates the
        # exact pose) and the demonstrated BRANCH (fresh IK seeded by the
        # shown q_grasp, still gated by the 2-deg consistency check).
        vk = c_demo.get("variant_key")
        cand = (ikc.candidate_by_key(self._source, self.record["block_frame"], vk)
                if vk else None)
        if cand is None or cand.T_grasp is None:
            return {"status": "refused", "reason": f"variant {vk} no longer reproducible"}
        q_demo = np.radians(np.asarray(c_demo["q_grasp_deg"], dtype=np.float64))
        q_g, ig = self.planner.ik(cand.T_grasp, [q_demo, cand.prior_q, q_now], prefer=q_demo)
        if q_g is None:
            return {"status": "refused", "reason": f"re-plan grasp IK failed ({','.join(ig['tried'])})"}
        dq = float(np.max(np.abs(q_g - q_demo)))
        if dq > math.radians(2.0):
            return {"status": "refused", "reason": f"re-plan differs from the demonstrated solution by {math.degrees(dq):.1f} deg"}
        c = ikc.plan_candidate(self.planner, cand, self.record["block_frame"], q_now, self.pp,
                               forced_q_g=q_g)
        c["index"] = idx
        if not c["feasible"]:
            return {"status": "refused", "reason": f"re-plan failed: {c.get('reason')}"}
        tr = c["_traj"]
        rec: dict[str, Any] = {"index": idx, "name": c["name"], "variant_key": vk,
                               "branch_key": c_demo.get("branch_key"),
                               "T_grasp": c["T_grasp"], "q_grasp_deg": c["q_grasp_deg"]}
        self.record["execution"] = rec
        print(f"\n[IK] GRASP with candidate {idx} = {c['name']}: open -> raised -> pregrasp -> grasp -> close -> lift -> ready")
        self.gd.open_gripper()
        stg = tr.get("_stages") or {}
        res = self._run_sequence([("to_raised", tr["to_raised"], stg.get("to_raised")),
                                  ("descend", tr["descend"]),
                                  ("approach", tr["approach"])], "reverse", f"GRASP #{idx}")
        rec["approach"] = res
        self._save()
        if res["status"] != "done":
            return {"status": res["status"]}
        T_meas = self.gd.get_tcp_pose()
        e_mm, e_deg = ikc.pose_error(T_meas, np.asarray(c["T_grasp"]))
        rec["tracking_at_grasp"] = {"err_mm": e_mm, "err_deg": e_deg, "T_meas": T_meas}
        print(f"[IK] at grasp pose: measured vs planned {e_mm:.1f} mm / {e_deg:.2f} deg")
        self.status = f"GRASP #{idx}: closing"
        self._show([self.status], live=True)
        ok = bool(self.gd.grasp())
        rec["contact"] = ok
        print("[IK] Holding object" if ok else "[IK] Empty grasp (no contact detected)")
        self._save()
        # post-close: re-plan from the actual command so the start is exact
        q_g = self.runner.q_cmd()
        lift, linfo = ikc.plan_lift(self.planner, q_g, self.pp)
        rec["lift_plan"] = {k: v for k, v in linfo.items() if k != "tried"}
        if lift is None:
            print("[IK] NO feasible lift from here — holding. Move the arm by hand / E-stop; Q quits.")
            self._event("lift_infeasible")
            return {"status": "lift_infeasible"}
        if str(getattr(self.lim, "joint_staging", "none")) == "j1_first":
            home, home_stg = self.planner.staged_joint_segment(
                lift[-1], self.q_home, self.lim.exec_joint_vel, self.lim.exec_joint_acc,
                outbound=False)
        else:
            home, home_stg = self.planner.joint_segment(
                lift[-1], self.q_home, self.lim.exec_joint_vel, self.lim.exec_joint_acc), None
        ok_h, st_h = self.planner.verify(home)
        if not ok_h:
            print(f"[IK] return-to-ready check failed ({st_h.get('reason')}) — lifting only, then holding")
            res = self._run_sequence([("lift", lift)], "forward", f"GRASP #{idx} lift")
            rec["post"] = res
            return {"status": "home_infeasible"}
        res = self._run_sequence([("lift", lift), ("to_ready", home, home_stg)],
                                 "forward", f"GRASP #{idx} lift+ready")
        rec["post"] = res
        self._save()
        return {"status": res["status"], "contact": ok}

    # -- entry -----------------------------------------------------------------
    def run(self) -> dict[str, Any]:
        try:
            return self._run()
        except BaseException as exc:
            # never leave a trajectory thread streaming behind an exception
            self.runner.stop_and_join()
            if type(exc).__name__ == "EStopAbort":
                es = _estop_get()
                self._event("estop", context=None if es is None else es.context,
                            note="global Ctrl+Space e-stop: freeze + slow retrace (utils/estop.py)")
            raise
        finally:
            tr = getattr(self.gd, "_trace", None)
            if tr is not None and tr.enabled:
                tr.mark("idle")
                if self.out_dir is not None:
                    p = tr.dump(self.out_dir / "motion_trace.npz")
                    if p is not None:
                        print(f"[Trace] {p.relative_to(self.project_root)}")
            self._save()

    def _run(self) -> dict[str, Any]:
        n = self.planner.n
        th = getattr(self.c, "_send_thread", None)
        if th is not None and th.is_alive():
            # let a running SDK move (e.g. the ready move) finish — never
            # preempt it mid-path and take a moving pose as home
            th.join(timeout=10.0)
        q_cmd = self.runner.q_cmd()
        try:
            q_meas = self.runner.q_meas()
            dm = math.degrees(float(np.max(np.abs(q_meas - q_cmd))))
        except Exception:
            q_meas, dm = None, float("nan")
        if dm > 3.0:
            print(f"[IK] WARNING: measured joints differ from the command by {dm:.1f} deg")
        self.q_home = q_cmd.copy()
        g = self.gcfg
        frame = ikc.measure_block_frame(self.best, self.snap_depth, self.K, self.T_c2b,
                                        erode_px=int(g.get("mask_erode_px", 3)), band_m=float(g.get("top_band_m", 0.008)),
                                        min_points=int(g.get("min_cloud_points", 30)),
                                        center_source=str(getattr(self.planner, "center_source", "top_surface")))
        stamp = time.strftime("%Y%m%d-%H%M%S")
        cls = str(getattr(self.best, "class_name", "object")).replace(" ", "_")
        self.out_dir = self.project_root / "Log" / "ik" / f"{stamp}_{cls}"
        self.out_dir.mkdir(parents=True, exist_ok=True)
        # Image dumps share the --log switch (robot.motion_trace.enabled):
        # gd._trace is None when it is off, so they are skipped entirely.
        tr = getattr(self.gd, "_trace", None)
        dump_imgs = tr is not None and tr.enabled
        if dump_imgs:
            cv2.imwrite(str(self.out_dir / "snapshot.png"), self.snap_color)
            cv2.imwrite(str(self.out_dir / "depth_mm.png"), self.snap_depth)
            if getattr(self.best, "mask", None) is not None:
                cv2.imwrite(str(self.out_dir / "mask.png"), (np.asarray(self.best.mask) > 0).astype(np.uint8) * 255)
        self.record["retry_of"] = self.retry_of
        self.record.update(time=stamp, class_name=getattr(self.best, "class_name", None),
                           conf=getattr(self.best, "conf", None), K=self.K, T_cam2base=self.T_c2b,
                           T_hand_eye=self.T_he, q_home_rad=self.q_home, q_meas_rad=q_meas,
                           rotation_cam=getattr(self.best, "rotation", None),
                           position_cam_m=getattr(self.best, "position", None),
                           block_frame=frame, motion_limits=vars(self.lim), plan_params=vars(self.pp),
                           templates=[vars(t) for t in self.templates], dry_run=self.dry_run)
        if frame is None:
            print("[IK] block measurement failed (no mask / depth) — nothing to plan")
            self._save()
            return {"quit": False}
        if g.get("pregrasp_adjust", {}).get("enabled"):
            print("[IK] note: pregrasp_adjust is ignored in --IK mode (a side approach would push it along the approach axis)")
        t0 = time.perf_counter()
        self.cands = self._plan(self.q_home)
        self.record["plan_time_s"] = time.perf_counter() - t0
        src = frame.get("center_source", getattr(self.planner, "center_source", "top_surface"))
        extra = f" center_source={src}"
        top_xy, ord_xy = frame.get("center_xy_top_surface"), frame.get("center_xy_ordinary")
        if top_xy is not None and ord_xy is not None:
            d = (np.asarray(top_xy, dtype=np.float64) - np.asarray(ord_xy, dtype=np.float64)) * 1000.0
            extra += f" dxy(top-ord)=({d[0]:+.1f},{d[1]:+.1f})mm"
        print(f"[IK] block centre=({frame['center_xy'][0]:+.3f},{frame['center_xy'][1]:+.3f}) m "
              f"short_az={frame['short_az_deg']:.1f}deg ({frame['axis_source']}){extra}  "
              f"planned in {self.record['plan_time_s']:.2f}s")
        self._print_candidates()
        if dump_imgs:
            cv2.imwrite(str(self.out_dir / "candidates.jpg"), self._overlay(self.snap_display, self._cand_lines(), live=False))
        self._save()
        feas = [c for c in self.cands if c["feasible"]]
        if not feas:
            self._hint("[IK] no feasible candidate — move/rotate the block and press G again", 4.0)
            return {"quit": False}

        demoed = False
        if not self.dry_run and self.demo_enabled:
            demoed = self._demo()
            if self.quit:
                return {"quit": True}
            if not demoed:
                self._hint("[IK] demo aborted — D = replay demo, 1-3 = grasp, R/Esc = cancel", 5.0)
        prompt = "Enter=grasp #1  or " + "/".join(str(c["index"]) for c in feas[:9]) + " to pick  D=demo again  R/Esc=cancel"
        print(f"\n[IK] {prompt}")
        while True:
            self.status = "SELECT"
            key = self._show(self._cand_lines() + [prompt], live=False)
            if self.quit:
                return {"quit": True}
            if key in (27, ord("r"), ord("R"), ord("q"), ord("Q")):
                self._event("cancelled")
                print("[IK] cancelled — arm stays at ready. R = live view, G = new snapshot")
                return {"quit": False}
            if key in (ord("d"), ord("D")) and not self.dry_run:
                demoed = self._demo()
                if self.quit:
                    return {"quit": True}
                continue
            i = 1 if key in (10, 13) else (key - ord("0") if ord("1") <= key <= ord("9") else 0)
            if i:
                cand = next((c for c in self.cands if c["index"] == i), None)
                if cand is None:
                    self._hint(f"[IK] there is no candidate {i}")
                    continue
                if not cand["feasible"]:
                    self._hint(f"[IK] candidate {i} ({cand['name']}) is infeasible: {cand.get('reason')}", 4.0)
                    continue
                self._event("selected", index=i, name=cand["name"],
                            variant_key=cand.get("variant_key"),
                            branch_key=cand.get("branch_key"), demonstrated=demoed)
                self.record["chosen_index"] = i
                self.record["chosen"] = {
                    "index": i, "name": cand["name"],
                    "variant_key": cand.get("variant_key"),
                    "branch_key": cand.get("branch_key"),
                    "score": cand.get("score"),
                    "score_terms": cand.get("score_terms"),
                    "demonstrated": demoed,
                }
                if self.dry_run:
                    print(f"[IK] dry run: would grasp with candidate {i} ({cand['name']}); no motion")
                    return {"quit": False}
                res = self._execute(cand)
                self._event("execute_result", **res)
                self.record["outcome"] = {
                    "status": res.get("status"), "contact": res.get("contact"),
                    "aborted_segment": res.get("segment"), "reason": res.get("reason"),
                    "tracking_at_grasp": self.record.get("execution", {}).get("tracking_at_grasp"),
                    "retry_of": self.retry_of,
                }
                if res.get("status") == "refused":
                    self._hint(f"[IK] grasp refused: {res.get('reason')}", 5.0)
                    continue
                out: dict[str, Any] = {"quit": self.quit}
                # Empty grasp (contact sensor saw nothing): the arm is back
                # at ready — main may take a new snapshot and retry with
                # this variant penalised. Still only on human confirmation.
                if res.get("contact") is False:
                    out.update(retry=True,
                               failed_variants=[cand.get("variant_key")],
                               log_dir=(str(self.out_dir) if self.out_dir else None))
                return out


def run_ik_session(**kw: Any) -> dict[str, Any]:
    return IKSession(**kw).run()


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
