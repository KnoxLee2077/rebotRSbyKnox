"""L4 orchestration for 30 Hz handoff_grasp teleop data collection."""
from __future__ import annotations

import json
import math
from pathlib import Path
import threading
import time
from typing import Any, Optional, Sequence

import numpy as np

try:
    from .camera_utils import compose_cam_to_base_transform
    from .dataset_recorder import DatasetRecorder, read_gripper_telemetry
    from .hand_servo_core import (
        HandServoConfig,
        apply_j1_deadzone,
        plan_hand_servo_quintic_chunk,
        plan_teleop_cruise_brake_chunk,
    )
    from .teleop_bridge import BridgeOutput, JointMapCalibration, TeleopConfig, parse_teleop_config
except ImportError:  # pragma: no cover
    from camera_utils import compose_cam_to_base_transform
    from dataset_recorder import DatasetRecorder, read_gripper_telemetry
    from hand_servo_core import (
        HandServoConfig,
        apply_j1_deadzone,
        plan_hand_servo_quintic_chunk,
        plan_teleop_cruise_brake_chunk,
    )
    from teleop_bridge import BridgeOutput, JointMapCalibration, TeleopConfig, parse_teleop_config


class StartupGateError(RuntimeError):
    """Raised for fail-closed teleop startup validation failures."""


def _find_key(obj: Any, key: str) -> Any:
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for v in obj.values():
            r = _find_key(v, key)
            if r is not None:
                return r
    return None


def validate_teleop_startup(
    cfg: dict[str, Any],
    *,
    live: bool,
    no_estop: bool = False,
    sim_only: bool = False,
    project_root: Path | str,
    require_trace: bool = False,
    grasp_driver: Any = None,
    teleop_backend: str = "python",
) -> list[str]:
    """Pre-power fail-closed gate.  Returns ordered error strings."""
    errors: list[str] = []
    if live and no_estop:
        errors.append("--live and --no-estop are mutually exclusive")
    if live and sim_only:
        errors.append("--live and --sim-only are mutually exclusive")
    if sim_only and str(teleop_backend).lower() == "cpp":
        errors.append("--sim-only and --teleop-backend cpp are mutually exclusive (offline native validation uses --selftest or tests/test_cpp_teleop_core_parity.py)")
    estop_cfg = (cfg.get("estop") or {}) if isinstance(cfg, dict) else {}
    if live and (no_estop or estop_cfg.get("enabled", True) is False):
        errors.append("live teleop requires estop.enabled=true")
    rs = (((cfg.get("robot") or {}).get("rest_settle") or {}) if isinstance(cfg, dict) else {})
    if rs.get("allow_unfolded_poweroff", False) is True:
        errors.append("robot.rest_settle.allow_unfolded_poweroff=true is forbidden")
    teleop_raw = cfg.get("teleop") if isinstance(cfg, dict) else {}
    try:
        tc = TeleopConfig(**{})  # validates defaults structurally
        raw = dict(teleop_raw or {})
        tc = parse_teleop_config(raw)
    except Exception as exc:
        errors.append(f"invalid teleop config: {exc}")
        tc = None
    if tc is not None:
        mp = Path(tc.map_path)
        if not mp.is_absolute():
            mp = Path(project_root) / mp
        if live and not mp.is_file():
            errors.append(f"leader map missing: {mp}")
        elif mp.is_file():
            try:
                JointMapCalibration.load(mp)
            except Exception as exc:
                errors.append(f"leader map invalid: {exc}")
    if live:
        try:
            import motorbridge_smart_servo  # noqa: F401
        except Exception:
            errors.append("motorbridge_smart_servo missing in rebot environment")
        try:
            st = Path("/sys/class/net/can0/operstate").read_text().strip()
            if st not in ("up", "unknown"):
                errors.append(f"can0 is not UP (operstate={st})")
        except Exception:
            errors.append("can0 interface is missing")
    if require_trace and grasp_driver is not None and getattr(grasp_driver, "_trace", None) is None:
        errors.append("500 Hz RtMotionTrace is required but grasp_driver._trace is None")
    return errors


class TeleopCollectSession:
    """Small injectable execution/record orchestrator used by tools/teleop_collect.

    ``stream`` is the already-running RtStreamFacade-like object; ``ik`` needs
    ``lo/hi/fk_tcp``.  Camera preprocessing is deliberately the same L2 helper
    consumed by the LeRobot exporter.
    """

    def __init__(
        self,
        *,
        bridge: Any,
        recorder: DatasetRecorder,
        stream: Any,
        grasp_driver: Any,
        ik: Any,
        teleop_cfg: TeleopConfig,
        hand_cfg: Optional[HandServoConfig] = None,
        max_joint_vel: Optional[Sequence[float]] = None,
        max_joint_acc_vec: Optional[Sequence[float]] = None,
        wrist_target_wh: Optional[tuple[int, int]] = (320, 240),
        global_target_wh: Optional[tuple[int, int]] = None,
        wrist_crop_mode: str = "center",
        global_crop_mode: str = "roi",
        wrist_roi: Optional[tuple[float, float, float, float]] = None,
        global_roi: Optional[tuple[float, float, float, float]] = (0.15, 0.20, 0.85, 0.90),
        lookup_q_fn: Optional[Any] = None,
    ) -> None:
        self.bridge = bridge
        self.recorder = recorder
        self.stream = stream
        self.grasp_driver = grasp_driver
        self.ik = ik
        self.tcfg = teleop_cfg
        self.hcfg = hand_cfg or HandServoConfig()
        cfg_mjv = getattr(teleop_cfg, "max_joint_vel", None)
        if cfg_mjv is not None:
            self.max_joint_vel = [float(v) for v in cfg_mjv]
        else:
            self.max_joint_vel = list(max_joint_vel or [0.9, 0.9, 0.9, 1.5, 1.5, 1.5])
        base_acc = [float(v) for v in (max_joint_acc_vec or [4.0] * 6)]
        acc_arm = float(getattr(teleop_cfg, "max_joint_acc_arm", 0.0))
        acc_wrist = float(getattr(teleop_cfg, "max_joint_acc_wrist", 0.0))
        if acc_arm > 0.0 or acc_wrist > 0.0:
            for j in range(min(3, len(base_acc))):
                if acc_arm > 0.0:
                    base_acc[j] = acc_arm
            for j in range(3, len(base_acc)):
                if acc_wrist > 0.0:
                    base_acc[j] = acc_wrist
        self.max_joint_acc_vec = base_acc
        self.wrist_target_wh = wrist_target_wh
        self.global_target_wh = global_target_wh
        self.wrist_crop_mode = wrist_crop_mode
        self.global_crop_mode = global_crop_mode
        self.wrist_roi = wrist_roi
        self.global_roi = global_roi
        if lookup_q_fn is None and grasp_driver is not None:
            rt_core = getattr(grasp_driver, "_rt_core", None)
            lk = getattr(rt_core, "lookup_q_meas", None)
            if callable(lk):
                lookup_q_fn = lk
        self.lookup_q_fn = lookup_q_fn
        self.episode_id: Optional[str] = None
        self.recording = False
        self.recorded_frames = 0
        self.last_output: Optional[BridgeOutput] = None
        self.last_leader_raw: Optional[np.ndarray] = None
        self._last_q_follower: Optional[np.ndarray] = None
        self._last_record_t = 0.0
        self._episode_start_mono: Optional[float] = None
        self._last_exec_target: Optional[np.ndarray] = None
        self._stream_stopped = False
        self._binary_closed = False
        self._record_lock = threading.RLock()
        self._last_frame_seq: Optional[int] = None
        self._last_cam_exp_mono: Optional[float] = None
        self._next_record_due: Optional[float] = None
        self._last_record_ref: Optional[float] = None
        self.auto_align_active = False
        self._last_align_leader_deg: Optional[np.ndarray] = None
        self._last_align_replan_t = 0.0
        # 20261209-01 T3: clutch pause/event bookkeeping for episode notes.
        # pauses become record-time holes that the exporter re-stamps; events
        # store the per-axis offset so leader_raw<->q_cmd can be reconstructed.
        self._clutch_engaged_last = False
        self._clutch_pauses: list[dict] = []
        self._clutch_events: list[dict] = []
        self._clutch_pause_open: Optional[dict] = None
        self._clutch_brake_since: Optional[float] = None
        self._relative_engaged_at_start = False
        # Pending pre-episode at_start events/flag: the ALIGNING relative
        # takeover happens before start_episode() clears the per-episode
        # lists, so they are staged here and consumed by the next episode.
        self._pending_clutch_events: list[dict] = []
        self._pending_relative_at_start = False
        # 20261209-01 T3: session-level, set once by the pre-loop handoff
        # attempt (teleop_collect._move_to_handoff_or_ready). start_episode
        # must NOT reset it — the fallback marks the start pose of every
        # episode recorded in this session (audit 20261209 fix).
        self._handoff_fallback_to_ready = False
        self._handoff_fallback_reason = ""

    def _cut_stream(self, stop_s: float = 0.25) -> None:
        if self._stream_stopped:
            return
        cut_fn = getattr(self.stream, "cut", None)
        if callable(cut_fn):
            try:
                cut_fn(time.perf_counter(), float(stop_s))
            except TypeError:
                try:
                    cut_fn(float(stop_s))
                except Exception:
                    pass
            except Exception:
                pass
        self._stream_stopped = True

    def start_episode(self, *, placement_slot: str = "", split_tag: str = "train", task_text: str = "grasp the wooden block", is_recovery_demo: bool = False, extra_meta: Optional[dict] = None) -> str:
        with self._record_lock:
            if self.episode_id is not None:
                raise RuntimeError("an episode is already active")
            meta = {
                "episode_scope": self.tcfg.episode_scope,
                "gripper_mode": self.tcfg.gripper_mode,
                "placement_slot": placement_slot,
                "split_tag": split_tag,
                "task_text": task_text,
                "is_recovery_demo": bool(is_recovery_demo),
                "recording_started_from_offset": bool(is_recovery_demo),
                "map_sha256_12": getattr(self.bridge.joint_map, "sha256_12", ""),
            }
            if extra_meta:
                meta.update(extra_meta)
            self._episode_start_mono = time.monotonic()
            self.episode_id = self.recorder.begin_episode(task_mode="teleop", target_class="object", extra_meta=meta)
            self.recording = False
            self.recorded_frames = 0
            self._last_record_t = 0.0
            self._last_frame_seq = None
            self._last_cam_exp_mono = None
            self._next_record_due = None
            self._last_record_ref = None
            self._clutch_engaged_last = False
            self._clutch_pauses = []
            self._clutch_events = list(self._pending_clutch_events)
            self._pending_clutch_events = []
            self._clutch_pause_open = None
            self._clutch_brake_since = None
            self._relative_engaged_at_start = self._pending_relative_at_start
            self._pending_relative_at_start = False
            # _handoff_fallback_* intentionally NOT reset: the note is set once
            # before the episode loop and applies to every episode started in
            # this session (start poses are no longer the uniform handoff).
            return self.episode_id

    def begin_recording(self) -> None:
        with self._record_lock:
            if self.episode_id is None:
                raise RuntimeError("start_episode first")
            if getattr(self.bridge, "state", "") != "ACTIVE":
                raise RuntimeError("ALIGNING/FAULT states must never record; ACTIVE required")
            self.recording = True

    def pause_recording(self) -> None:
        with self._record_lock:
            self.recording = False

    def sync_clutch_state(
        self,
        clutch_engaged: bool,
        pause_start_t: Optional[float],
        offset_rad: Sequence[float],
        now: Optional[float] = None,
        *,
        at_start: bool = False,
    ) -> None:
        """Track clutch HOLD edges once per loop (both backends).

        HOLD entry opens a record-time pause hole (frames stop); the release
        closes it and latches the per-axis offset that re-anchors the 1:1
        coupling. The record throttle is re-armed on both edges so the first
        post-release frame lands on a fresh grid slot.

        ``at_start`` marks the ALIGNING relative takeover (V before ACTIVE):
        no record-time hole exists yet, so the engage is captured as a
        clutch_events entry carrying the 6-axis offset and the
        ``relative_engaged_at_start`` flag instead.
        """
        tnow = time.monotonic() if now is None else float(now)
        with self._record_lock:
            if at_start:
                # ALIGNING relative takeover (V before ACTIVE): the engage does
                # not enter CLUTCH_HOLD (clutch_engaged stays False), so it is
                # invisible to the edge logic below. Capture the re-anchor
                # offset explicitly so the 6-axis leader<->q_cmd mapping stays
                # reconstructable (audit 20261209: was silently dropped). The
                # event is staged because start_episode() clears the list.
                self._pending_relative_at_start = True
                self._relative_engaged_at_start = True
                try:
                    off = np.asarray(offset_rad, dtype=np.float64).reshape(-1)[:6]
                    ev = {
                        "engage_mono": tnow,
                        "offset_rad": [float(v) for v in off],
                        "at_start": True,
                    }
                except Exception:
                    ev = {"engage_mono": tnow, "offset_rad": [], "at_start": True}
                self._clutch_events.append(ev)
                self._pending_clutch_events.append(dict(ev))
            engaged = bool(clutch_engaged)
            if engaged and not self._clutch_engaged_last:
                if self.recording:
                    t0 = tnow if pause_start_t is None else float(pause_start_t)
                    pa = {"pause_start_mono": t0, "pause_end_mono": None}
                    self._clutch_pauses.append(pa)
                    self._clutch_pause_open = pa
                    self._next_record_due = None
                    self._last_record_ref = None
                # else: engage before recording starts — no record-time hole
                # exists to open (the pause list only spans recorded frames).
            elif not engaged and self._clutch_engaged_last:
                if self._clutch_pause_open is not None:
                    self._clutch_pause_open["pause_end_mono"] = tnow
                    self._clutch_pause_open = None
                for pa in reversed(self._clutch_pauses):
                    if pa.get("pause_end_mono") is None:
                        pa["pause_end_mono"] = tnow
                        break
                try:
                    off = np.asarray(offset_rad, dtype=np.float64).reshape(-1)[:6]
                    self._clutch_events.append({
                        "resume_mono": tnow,
                        "offset_rad": [float(v) for v in off],
                    })
                except Exception:
                    self._clutch_events.append({"resume_mono": tnow, "offset_rad": []})
                self._next_record_due = None
                self._last_record_ref = None
            self._clutch_engaged_last = engaged

    def note_handoff_fallback(self, used: bool, *, reason: str = "") -> None:
        """Record that the auto handoff solve failed and the episode start pose
        fell back to ready (non-uniform start poses; export can skip them)."""
        with self._record_lock:
            self._handoff_fallback_to_ready = bool(used)
            if reason:
                self._handoff_fallback_reason = str(reason)

    def python_clutch_press(self, *, now: Optional[float] = None) -> tuple[bool, str]:
        """Python-backend V press: soft-brake the stream, then the session tick
        latches CLUTCH_HOLD once the stream reports a full stop."""
        if getattr(self.bridge, "native_backend", False):
            return False, "native_backend"
        self._cut_stream(0.18)
        self._clutch_brake_since = time.monotonic() if now is None else float(now)
        set_fn = getattr(self.bridge, "set_clutch", None)
        if not callable(set_fn):
            return False, "clutch_unsupported"
        return set_fn(True, now=now)

    def python_clutch_tick(self, *, now: Optional[float] = None) -> bool:
        """Latch CLUTCH_HOLD for the python backend once the stream is settled.

        Mirrors the C++ settle check (max|qd|<1e-4 && max|qdd|<2e-3) with a
        1.2 s failsafe so a stalled stream cannot wedge the clutch state.
        """
        tnow = time.monotonic() if now is None else float(now)
        if getattr(self.bridge, "native_backend", False):
            return False
        if not getattr(self.bridge, "clutch_braking", False):
            return False
        settled = False
        eval_fn = getattr(self.stream, "eval_state_at", None)
        if callable(eval_fn):
            try:
                ev = eval_fn(time.perf_counter())
                if ev is not None and len(ev) >= 3 and ev[1] is not None and ev[2] is not None:
                    qd = np.asarray(ev[1], dtype=np.float64).reshape(-1)[:6]
                    qdd = np.asarray(ev[2], dtype=np.float64).reshape(-1)[:6]
                    if qd.size == 6 and qdd.size == 6 and np.all(np.isfinite(qd)) and np.all(np.isfinite(qdd)):
                        settled = bool(np.all(np.abs(qd) < 1e-4) and np.all(np.abs(qdd) < 2e-3))
            except Exception:
                settled = False
        if not settled and self._clutch_brake_since is not None and tnow - self._clutch_brake_since > 1.2:
            settled = True
        if not settled:
            return False
        # 20261209-01 audit fix: the soft-brake glides the follower ~0.18 rad
        # past the pre-clutch pose. q_safe still holds the stale position, and
        # the release re-anchor (cand = q_safe - last_q_map) would snap the arm
        # back that far. Re-latch q_safe to the settled stream position first.
        try:
            if callable(eval_fn):
                ev0 = eval_fn(time.perf_counter())
                if ev0 is not None and ev0[0] is not None:
                    qs = np.asarray(ev0[0], dtype=np.float64).reshape(-1)[:6]
                    if qs.size == 6 and np.all(np.isfinite(qs)):
                        self.bridge.q_safe = qs.copy()
        except Exception:
            pass
        mark_fn = getattr(self.bridge, "clutch_mark_settled", None)
        ok = bool(mark_fn(now=tnow)) if callable(mark_fn) else False
        if ok:
            self.sync_clutch_state(
                True,
                getattr(self.bridge, "clutch_pause_start_t", None),
                getattr(self.bridge, "clutch_offset_rad", np.zeros(6)),
                tnow,
            )
        return ok

    def enable_auto_align(self, leader_positions_deg: Optional[Sequence[float]] = None) -> bool:
        if getattr(self.bridge, "state", "") != "ALIGNING":
            self.auto_align_active = False
            return False
        self.auto_align_active = True
        if getattr(self.bridge, "native_backend", False):
            start_fn = getattr(self.bridge, "start_auto_align", None)
            if callable(start_fn):
                start_fn()
        self._last_align_replan_t = 0.0
        self._last_align_leader_deg = (
            np.asarray(leader_positions_deg, dtype=np.float64).reshape(7).copy()
            if leader_positions_deg is not None
            else None
        )
        return True

    def cancel_auto_align(self, *, cut_stream: bool = True) -> None:
        was = self.auto_align_active
        self.auto_align_active = False
        self._last_align_leader_deg = None
        if was and getattr(self.bridge, "native_backend", False):
            cancel_fn = getattr(self.bridge, "cancel_auto_align", None)
            if callable(cancel_fn):
                cancel_fn()
        if was and cut_stream:
            self._cut_stream(0.25)

    def step_auto_align(
        self,
        leader_positions_deg: Optional[Sequence[float]],
        q_follower: Sequence[float],
        *,
        now: Optional[float] = None,
    ) -> BridgeOutput:
        """Smooth quintic auto-alignment while in ALIGNING until ACTIVE."""
        tnow = time.monotonic() if now is None else float(now)
        qf = np.asarray(q_follower, dtype=np.float64).reshape(6)
        if np.all(np.isfinite(qf)):
            with self._record_lock:
                self._last_q_follower = qf.copy()
        out = self.bridge.update(leader_positions_deg, qf, now=tnow)
        with self._record_lock:
            self.last_output = out
        if getattr(self.bridge, "native_backend", False):
            if out.state == "ACTIVE":
                self.auto_align_active = False
                self._last_align_leader_deg = None
            return out
        if out.state == "ACTIVE":
            self.auto_align_active = False
            self._last_align_leader_deg = None
            return out
        if not self.auto_align_active or out.state != "ALIGNING" or leader_positions_deg is None:
            self.cancel_auto_align(cut_stream=False)
            return out
        leader_deg = np.asarray(leader_positions_deg, dtype=np.float64).reshape(7)
        if not np.all(np.isfinite(leader_deg)):
            self.cancel_auto_align(cut_stream=True)
            return out
        self.last_leader_raw = leader_deg.copy()
        if self._last_align_leader_deg is None:
            self._last_align_leader_deg = leader_deg.copy()
        elif float(np.max(np.abs(leader_deg - self._last_align_leader_deg))) > 15.0:
            self.cancel_auto_align(cut_stream=True)
            out_mv = BridgeOutput(
                "ALIGNING",
                self.bridge.q_safe.copy() if self.bridge.q_safe is not None else qf.copy(),
                self.bridge.grip_safe,
                "auto_align_leader_moved",
                out.align_err_deg,
                False,
            )
            with self._record_lock:
                self.last_output = out_mv
            return out_mv
        else:
            self._last_align_leader_deg = leader_deg.copy()
        if (tnow - self._last_align_replan_t) < 0.095:
            return out

        try:
            map_fn = getattr(self.bridge, "map_leader_continuous", None)
            if callable(map_fn):
                q_map, _ = map_fn(leader_deg, update_state=False)
            else:
                q_map, _ = self.bridge.joint_map.map_leader(leader_deg)
            if bool(getattr(self.tcfg, "wall_slide_mode", False)):
                margin = math.radians(float(self.tcfg.joint_margin_deg))
                q_map = np.clip(q_map, self.bridge.lo + margin, self.bridge.hi - margin)
            horizon_s = 0.22
            stream_now = time.perf_counter()
            t_swap = stream_now + float(getattr(self.hcfg, "swap_lead_s", 0.018))
            ev = self.stream.eval_state_at(t_swap) if callable(getattr(self.stream, "eval_state_at", None)) else None
            if ev is not None:
                q0, qd0, qdd0, exp_gen = ev
            else:
                q0, qd0, qdd0, exp_gen = qf, np.zeros(6), np.zeros(6), 0
            max_step = float(self.tcfg.align_vel_rad_s) * horizon_s
            q_goal = q0 + np.clip(q_map - q0, -max_step, max_step)
            viol_fn = getattr(self.bridge, "_q_safety_violations", None)
            if callable(viol_fn):
                viols = viol_fn(q_goal, now=tnow)
                if viols:
                    raise RuntimeError(",".join(viols))
            align_scale = min(max(float(self.tcfg.vel_scale), 0.50), max(0.10, float(self.tcfg.align_vel_rad_s) / 0.9))
            tcp_vel_cap = float(getattr(self.tcfg, "max_tcp_vel_m_s", 0.0)) or float(getattr(self.hcfg, "max_tcp_vel_m_s", 0.30))
            ch = plan_hand_servo_quintic_chunk(
                q0, qd0, qdd0, q_goal, dt=0.01, max_joint_vel=self.max_joint_vel,
                max_joint_acc_vec=self.max_joint_acc_vec,
                max_tcp_vel_m_s=tcp_vel_cap,
                fk_fn=self.ik.fk_tcp,
                min_duration_s=0.14, horizon_s=horizon_s,
                vel_scale=align_scale,
                j1_min_active_vel_rad_s=float(self.tcfg.j1_min_active_vel_rad_s),
                joint_lo=self.ik.lo, joint_hi=self.ik.hi,
            )
            if not ch.get("ok", True):
                raise RuntimeError("quintic_limits")
            ok, why = self.bridge.validate_quintic_chunk(ch["Q"], dt=float(ch.get("dt", 0.01)))
            if not ok:
                raise RuntimeError(why)
            if callable(getattr(self.stream, "cancel_pending", None)):
                self.stream.cancel_pending()
            if ev is not None and callable(getattr(self.stream, "schedule_swap", None)):
                gen = int(self.stream.schedule_swap(ch["Q"], ch["V"], ch["A"], float(ch["dt"]), float(t_swap), int(exp_gen), 0.015))
                if gen < 0:
                    return out
            elif callable(getattr(self.stream, "load", None)):
                self.stream.load(ch["Q"], float(ch["dt"]), t0=time.perf_counter() + 0.002, V=ch["V"], A=ch["A"])
            self._stream_stopped = False
            self.bridge.q_safe = q_goal.copy()
            self._last_align_replan_t = tnow
        except Exception as exc:
            self.cancel_auto_align(cut_stream=True)
            out_err = BridgeOutput(
                self.bridge.state,
                self.bridge.q_safe.copy() if self.bridge.q_safe is not None else qf.copy(),
                self.bridge.grip_safe,
                f"auto_align_reject:{exc}",
                out.align_err_deg,
                False,
                (str(exc),),
            )
            with self._record_lock:
                self.last_output = out_err
            return out_err
        return out

    def execute_sample(self, leader_positions_deg: Sequence[float], q_follower: Sequence[float], *, now: Optional[float] = None) -> BridgeOutput:
        tnow = time.monotonic() if now is None else float(now)
        qf = np.asarray(q_follower, dtype=np.float64).reshape(6)
        if np.all(np.isfinite(qf)):
            self._last_q_follower = qf.copy()
        if getattr(self.bridge, "native_backend", False):
            out = self.bridge.execute_sample(
                leader_positions_deg, qf, now=tnow,
                grasp_driver=self.grasp_driver, teleop_cfg=self.tcfg)
            arr = np.asarray(leader_positions_deg, dtype=np.float64).reshape(7)
            self.last_leader_raw = arr.copy()
            self._last_exec_target = np.asarray(out.q_cmd, dtype=np.float64).reshape(6).copy()
            self.last_output = out
            return out
        pre_qsafe = None if self.bridge.q_safe is None else np.asarray(self.bridge.q_safe, dtype=np.float64).copy()
        pre_grip = float(self.bridge.grip_safe)
        pre_state = self.bridge.state
        out = self.bridge.update(leader_positions_deg, qf, now=tnow)
        arr = np.asarray(leader_positions_deg, dtype=np.float64).reshape(7)
        self.last_leader_raw = arr.copy()
        if getattr(self.bridge, "clutch_braking", False) or getattr(self.bridge, "clutch_engaged", False):
            # 20261209-01 T3: during clutch brake/hold the follower is frozen —
            # no new quintic chunk is pushed; the stream cut plays the brake out.
            self.last_output = out
            return out
        if out.state != "ACTIVE" or not out.recording_allowed:
            if out.state in ("FAULT_HOLD", "ESTOP_HOLD") or out.violations:
                self._cut_stream(0.25)
            self.last_output = out
            return out
        # Reuse hand_servo_flow's proven execution contract: eval at swap time,
        # J1 anti-stick deadzone, short quintic chunk, then schedule_swap/load.
        try:
            stream_now = time.perf_counter()
            t_swap = stream_now + float(getattr(self.hcfg, "swap_lead_s", 0.018))
            ev = self.stream.eval_state_at(t_swap) if callable(getattr(self.stream, "eval_state_at", None)) else None
            if ev is not None:
                q0, qd0, qdd0, exp_gen = ev
            else:
                q0, qd0, qdd0, exp_gen = qf, np.zeros(6), np.zeros(6), 0
            qgoal = np.asarray(out.q_cmd, dtype=np.float64).reshape(6).copy()
            j1_moving = ev is not None and abs(float(qd0[0])) >= 0.03
            has_soft_dz = (
                float(getattr(self.tcfg, "leader_deadzone_deg", 0.0)) > 0.0
                and bool(getattr(self.tcfg, "soft_deadzone_enabled", True))
            )
            if not j1_moving and not has_soft_dz:
                qgoal = apply_j1_deadzone(qgoal, q0, self.hcfg)
            min_dur_s = float(getattr(self.tcfg, "chunk_min_duration_s", 0.08))
            hor_s = max(min_dur_s + 0.04, min(0.16, float(getattr(self.hcfg, "chunk_horizon_s", 0.30))))
            tcp_vel_cap = float(getattr(self.tcfg, "max_tcp_vel_m_s", 0.0)) or float(getattr(self.hcfg, "max_tcp_vel_m_s", 0.30))
            if bool(getattr(self.tcfg, "cruise_brake_mode", False)):
                ch = plan_teleop_cruise_brake_chunk(
                    q0, qd0, qdd0, qgoal,
                    qd_goal=getattr(self.bridge, "last_qd_target", None),
                    dt=0.01,
                    max_joint_vel=self.max_joint_vel,
                    max_joint_acc_vec=self.max_joint_acc_vec,
                    max_tcp_vel_m_s=tcp_vel_cap,
                    fk_fn=self.ik.fk_tcp,
                    vel_scale=float(self.tcfg.vel_scale),
                    cruise_s=0.03,
                    look_s=0.04,
                    joint_lo=self.ik.lo,
                    joint_hi=self.ik.hi,
                )
                ok_cb = bool(ch.get("ok", True))
                if ok_cb:
                    ok_cb, why = self.bridge.validate_quintic_chunk(ch["Q"], dt=float(ch.get("dt", 0.01)))
                else:
                    why = "quintic_limits"
                if not ok_cb:
                    # Near virtual floor/walls, fall back to exact endpoint stop
                    # at the already-projected safe qgoal instead of cutting stream.
                    ch = plan_hand_servo_quintic_chunk(
                        q0, qd0, qdd0, qgoal, dt=0.01, max_joint_vel=self.max_joint_vel,
                        max_joint_acc_vec=self.max_joint_acc_vec,
                        max_tcp_vel_m_s=tcp_vel_cap,
                        fk_fn=self.ik.fk_tcp,
                        min_duration_s=min_dur_s,
                        horizon_s=hor_s,
                        vel_scale=float(self.tcfg.vel_scale),
                        j1_min_active_vel_rad_s=float(self.tcfg.j1_min_active_vel_rad_s),
                        joint_lo=self.ik.lo, joint_hi=self.ik.hi,
                        allow_cruise_init=True,
                    )
                    if not ch.get("ok", True):
                        raise RuntimeError("quintic_limits")
                    ok, why = self.bridge.validate_quintic_chunk(ch["Q"], dt=float(ch.get("dt", 0.01)))
                    if not ok:
                        raise RuntimeError(why)
            else:
                ch = plan_hand_servo_quintic_chunk(
                    q0, qd0, qdd0, qgoal, dt=0.01, max_joint_vel=self.max_joint_vel,
                    max_joint_acc_vec=self.max_joint_acc_vec,
                    max_tcp_vel_m_s=tcp_vel_cap,
                    fk_fn=self.ik.fk_tcp,
                    min_duration_s=min_dur_s,
                    horizon_s=hor_s,
                    vel_scale=float(self.tcfg.vel_scale),
                    j1_min_active_vel_rad_s=float(self.tcfg.j1_min_active_vel_rad_s),
                    joint_lo=self.ik.lo, joint_hi=self.ik.hi,
                    allow_cruise_init=True,
                )
                if not ch.get("ok", True):
                    raise RuntimeError("quintic_limits")
                ok, why = self.bridge.validate_quintic_chunk(ch["Q"], dt=float(ch.get("dt", 0.01)))
                if not ok:
                    raise RuntimeError(why)
            if callable(getattr(self.stream, "cancel_pending", None)):
                self.stream.cancel_pending()
            if ev is not None and callable(getattr(self.stream, "schedule_swap", None)):
                gen = int(self.stream.schedule_swap(ch["Q"], ch["V"], ch["A"], float(ch["dt"]), float(t_swap), int(exp_gen), 0.015))
                if gen < 0:
                    # Transient late swap: keep ACTIVE & prior q_safe rather than
                    # dropping the operator out of teleop.
                    self.bridge.q_safe = pre_qsafe if pre_qsafe is not None else qf.copy()
                    self.bridge.grip_safe = pre_grip
                    self.bridge.last_reason = "swap_late"
                    out = BridgeOutput("ACTIVE", self.bridge.q_safe.copy(), self.bridge.grip_safe, "swap_late", out.align_err_deg, True)
                    self.last_output = out
                    return out
            elif callable(getattr(self.stream, "load", None)):
                self.stream.load(ch["Q"], float(ch["dt"]), t0=time.perf_counter() + 0.002, V=ch["V"], A=ch["A"])
            self._stream_stopped = False
            # q_safe recorded downstream is exactly the guard-approved target.
            self._last_exec_target = qgoal.copy()
            if self.tcfg.gripper_mode == "impedance" and self.grasp_driver is not None:
                self.grasp_driver.set_gripper_teleop_angle_async(
                    float(out.grip_rad),
                    move_tau_limit_nm=self.tcfg.gripper_move_tau_limit_nm,
                    hold_tau_limit_nm=self.tcfg.gripper_hold_tau_limit_nm,
                    kp=self.tcfg.gripper_kp,
                    kd=self.tcfg.gripper_kd,
                    hold_err_rad=self.tcfg.gripper_hold_err_rad,
                    open_stall_ticks=self.tcfg.gripper_open_stall_ticks,
                )
            elif self.tcfg.gripper_mode == "binary_grasp" and self.grasp_driver is not None:
                if float(out.grip_rad) < 2.10 and not self._binary_closed:
                    self._binary_closed = bool(self.grasp_driver.grasp())
                elif float(out.grip_rad) > 3.20 and self._binary_closed:
                    self.grasp_driver.open_gripper(wait=False)
                    self._binary_closed = False
        except Exception as exc:
            # Roll back bridge acceptance and soft-brake stream on real rejects.
            self._cut_stream(0.25)
            self.bridge.q_safe = pre_qsafe if pre_qsafe is not None else qf.copy()
            self.bridge.grip_safe = pre_grip
            if bool(getattr(self.tcfg, "wall_slide_mode", False)) and pre_state == "ACTIVE":
                self.bridge.state = "ACTIVE"
            else:
                self.bridge.state = "ALIGNING" if pre_state == "ACTIVE" else pre_state
            self.bridge.last_reason = f"execute_reject:{exc}"
            out = BridgeOutput(self.bridge.state, self.bridge.q_safe.copy(), self.bridge.grip_safe, self.bridge.last_reason, out.align_err_deg, False, (str(exc),))
        self.last_output = out
        return out

    def handle_camera_frame(
        self,
        wrist_bgr: np.ndarray,
        *,
        depth: Optional[np.ndarray] = None,
        global_bgr: Optional[np.ndarray] = None,
        phase: str = "teleop_active",
        t_cam_mono: Optional[float] = None,
        t_q_mono: Optional[float] = None,
        q_meas: Optional[Sequence[float]] = None,
        grip_pos: Optional[float] = None,
        grip_state: Optional[str] = None,
        frame_seq: Optional[int] = None,
        now: Optional[float] = None,
    ) -> bool:
        """Push one throttled raw frame only in ACTIVE recording state.

        Raw camera frames are stored unmodified so ``export_lerobot_dataset.py``
        runs the single canonical ``preprocess_vla_image`` crop/resize pass.
        """
        tnow = time.monotonic() if now is None else float(now)
        ns_live: Optional[dict[str, Any]] = None
        native_snap_fn = getattr(self.bridge, "snapshot", None)
        with self._record_lock:
            if not self.recording or self.episode_id is None or self.last_output is None:
                return False
            if self.last_output.state != "ACTIVE" or not self.last_output.recording_allowed:
                return False
            if callable(native_snap_fn):
                try:
                    ns_live = native_snap_fn()
                except Exception:
                    return False
                if (
                    not isinstance(ns_live, dict)
                    or int(ns_live.get("state", 0)) != 2
                    or not bool(ns_live.get("recording_allowed", False))
                ):
                    return False
            if frame_seq is not None and self._last_frame_seq is not None and int(frame_seq) == int(self._last_frame_seq):
                return False
            if (
                t_cam_mono is not None
                and math.isfinite(float(t_cam_mono))
                and self._last_cam_exp_mono is not None
                and float(t_cam_mono) <= float(self._last_cam_exp_mono) + 1e-6
            ):
                return False
            t_ref = (
                float(t_cam_mono)
                if (t_cam_mono is not None and math.isfinite(float(t_cam_mono)))
                else float(tnow)
            )
            period = 1.0 / float(self.tcfg.record_fps)
            if self._next_record_due is not None and t_ref < self._next_record_due - 0.25 * period:
                return False
            if self._last_record_ref is not None and t_ref < self._last_record_ref + 0.75 * period:
                return False
            if self._next_record_due is None:
                self._next_record_due = t_ref + period
            else:
                self._next_record_due = max(self._next_record_due + period, t_ref + 0.5 * period)
            self._last_record_ref = t_ref
            self._last_record_t = tnow
            if frame_seq is not None:
                self._last_frame_seq = int(frame_seq)
            if t_cam_mono is not None and math.isfinite(float(t_cam_mono)):
                self._last_cam_exp_mono = float(t_cam_mono)

            eid = self.episode_id
            last_out = self.last_output
            last_qf = None if self._last_q_follower is None else self._last_q_follower.copy()
            last_exec = None if self._last_exec_target is None else self._last_exec_target.copy()
            last_leader = None if self.last_leader_raw is None else self.last_leader_raw.copy()

        q_meas_arr: Optional[np.ndarray] = None
        q_ts = t_q_mono
        if q_meas is not None:
            cand = np.asarray(q_meas, dtype=np.float64).reshape(-1)[:6]
            if cand.size == 6 and np.all(np.isfinite(cand)):
                q_meas_arr = cand
        if q_meas_arr is None and callable(self.lookup_q_fn) and t_cam_mono is not None:
            try:
                res = self.lookup_q_fn(float(t_cam_mono))
                if res is not None:
                    cand = np.asarray(res, dtype=np.float64).reshape(-1)[:6]
                    if cand.size == 6 and np.all(np.isfinite(cand)):
                        q_meas_arr = cand
                        if q_ts is None:
                            q_ts = float(t_cam_mono)
            except Exception:
                q_meas_arr = None
        if q_meas_arr is None and last_qf is not None:
            q_meas_arr = last_qf
        if q_meas_arr is None:
            q_meas_arr = np.asarray(last_out.q_cmd, dtype=np.float64).reshape(6)

        tcp_mat4: Optional[np.ndarray] = None
        t_cam2base: Optional[np.ndarray] = None
        qd_meas_arr: Optional[np.ndarray] = None
        fk_fn = getattr(self.ik, "fk_tcp", None)
        if callable(fk_fn):
            try:
                cand_tcp = np.asarray(fk_fn(q_meas_arr), dtype=np.float64).reshape(4, 4)
                if np.all(np.isfinite(cand_tcp)):
                    tcp_mat4 = cand_tcp
                    t_he = getattr(self.bridge, "T_he", None)
                    fcfg = getattr(self.bridge, "full_cfg", None)
                    if t_he is not None:
                        cand_c2b = np.asarray(
                            compose_cam_to_base_transform(tcp_mat4, t_he, fcfg),
                            dtype=np.float64,
                        ).reshape(4, 4)
                        if np.all(np.isfinite(cand_c2b)):
                            t_cam2base = cand_c2b
            except Exception:
                tcp_mat4 = None
                t_cam2base = None
        if isinstance(ns_live, dict):
            try:
                cand_qd = np.asarray(ns_live.get("qd_cmd", ()), dtype=np.float64).reshape(-1)[:6]
                if cand_qd.size == 6 and np.all(np.isfinite(cand_qd)):
                    qd_meas_arr = cand_qd
            except Exception:
                qd_meas_arr = None
        eval_fn = getattr(self.stream, "eval_state_at", None)
        if callable(eval_fn) and qd_meas_arr is None:
            try:
                now_pc = time.perf_counter()
                t_eval = (
                    float(t_cam_mono)
                    if (t_cam_mono is not None and math.isfinite(float(t_cam_mono)) and abs(float(t_cam_mono) - now_pc) < 1.0)
                    else now_pc
                )
                ev_q = eval_fn(t_eval)
                if ev_q is not None and len(ev_q) >= 2 and ev_q[1] is not None:
                    cand_qd = np.asarray(ev_q[1], dtype=np.float64).reshape(-1)[:6]
                    if cand_qd.size == 6 and np.all(np.isfinite(cand_qd)):
                        qd_meas_arr = cand_qd
            except Exception:
                qd_meas_arr = None

        q_cmd_arr = None
        if isinstance(ns_live, dict):
            try:
                cand_qc = np.asarray(ns_live.get("q_cmd", ()), dtype=np.float64).reshape(-1)[:6]
                if cand_qc.size == 6 and np.all(np.isfinite(cand_qc)):
                    q_cmd_arr = cand_qc
            except Exception:
                q_cmd_arr = None
        if q_cmd_arr is None:
            q_cmd_arr = (
                last_exec
                if last_exec is not None
                else np.asarray(last_out.q_cmd, dtype=np.float64).reshape(6)
            )
        g_tgt_val = float(last_out.grip_rad)
        if isinstance(ns_live, dict) and ns_live.get("grip_target") is not None:
            try:
                cand_gt = float(ns_live["grip_target"])
                if math.isfinite(cand_gt):
                    g_tgt_val = cand_gt
            except Exception:
                pass
        g_pos_snap, _gtgt_snap, g_state_snap = read_gripper_telemetry(self.grasp_driver)
        g_pos_val = (
            float(grip_pos)
            if grip_pos is not None
            else (float(g_pos_snap) if g_pos_snap is not None else g_tgt_val)
        )
        g_state_val = str(
            grip_state or g_state_snap or (
                "teleop_impedance" if self.tcfg.gripper_mode == "impedance" else "position"
            )
        )
        ok = bool(self.recorder.push_demo_frame(
            eid,
            q_meas=q_meas_arr,
            q_cmd=q_cmd_arr,
            qd_meas=qd_meas_arr,
            tcp_mat4=tcp_mat4,
            T_cam2base=t_cam2base,
            grip_pos=g_pos_val,
            grip_target=g_tgt_val,
            gripper_open=bool(g_tgt_val > 2.65),
            phase=phase,
            color_bgr=wrist_bgr,
            depth_mm=depth,
            global_bgr=global_bgr,
            grip_state=g_state_val,
            t_cam_mono=t_cam_mono,
            t_q_mono=(tnow if q_ts is None else float(q_ts)),
            leader_raw=last_leader,
        ))
        if ok:
            with self._record_lock:
                self.recorded_frames += 1
        return ok

    def finish_episode(
        self,
        *,
        ok: bool,
        failure_code: Optional[str] = None,
        abort_reason: str = "",
    ) -> None:
        with self._record_lock:
            eid = self.episode_id
            if eid is None:
                return
            since = self._episode_start_mono
            self.episode_id = None
            self.recording = False
            self.recorded_frames = 0
            self._episode_start_mono = None
            self._last_frame_seq = None
            self._last_cam_exp_mono = None
            self._next_record_due = None
            self._last_record_ref = None
        with self._record_lock:
            if self._clutch_pause_open is not None and self._clutch_pause_open.get("pause_end_mono") is None:
                self._clutch_pause_open["pause_end_mono"] = time.monotonic()
            self._clutch_pause_open = None
            notes = {
                "clutch_pauses": [dict(pa) for pa in self._clutch_pauses],
                "clutch_events": [dict(ev) for ev in self._clutch_events],
                "clutch_count": len(self._clutch_pauses),
                "relative_engaged_at_start": bool(self._relative_engaged_at_start),
                "handoff_fallback_to_ready": bool(self._handoff_fallback_to_ready),
                "handoff_fallback_reason": self._handoff_fallback_reason,
            }
        trace_dump_fn = None
        tr = getattr(self.grasp_driver, "_trace", None)
        if tr is not None and callable(getattr(tr, "dump", None)):
            trace_dump_fn = lambda dst, _tr=tr, _s=since: _tr.dump(dst, since_t_mono=_s)
        if hasattr(self.recorder, "end_episode"):
            self.recorder.end_episode(
                eid,
                ok=bool(ok),
                failure_code=(None if ok else failure_code),
                abort_reason=("" if ok else (abort_reason or "operator_discard")),
                trace_dump_fn=trace_dump_fn,
                notes=notes,
            )
        elif hasattr(self.recorder, "push_control"):
            self.recorder.push_control(eid, "end", {"ok": bool(ok), "abort_reason": abort_reason or ""})

    def discard_episode(self) -> None:
        with self._record_lock:
            eid = self.episode_id
            self.episode_id = None
            self.recording = False
            self.recorded_frames = 0
            self._episode_start_mono = None
            self._last_frame_seq = None
            self._last_cam_exp_mono = None
            self._next_record_due = None
            self._last_record_ref = None
        if eid is not None and hasattr(self.recorder, "discard_episode"):
            self.recorder.discard_episode(eid)
        elif eid is not None and hasattr(self.recorder, "push_control"):
            self.recorder.push_control(eid, "end", {"ok": False, "abort_reason": "operator_discard"})
