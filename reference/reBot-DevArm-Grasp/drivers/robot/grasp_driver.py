"""Small grasp-side helper for reBotArm visual grasping.

The SDK owns arm connection, mode switching, Cartesian planning, gravity
compensation, and the control loop. This module provides only the extra
gripper and pose helpers used by the vision workflows.

selected_arm_config(): read the SDK hardware YAML and choose controller mode.

GraspDriver:
  start(): start SDK control and attach gripper tick handling.
  open_gripper(): open to a requested jaw distance.
  grasp(): close with force control and report object contact.
  release_gripper(): open and return the gripper to closed rest.
  get_gripper_state(): return cached position, velocity, and torque.
  get_tcp_pose(): return the current TCP pose as a 4x4 matrix.
"""

from __future__ import annotations

import math
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import yaml


_CAMERAWS_ROOT = Path(__file__).resolve().parents[2]
_REBOT_REPO_NAME = "reBotArm_control_py"
_DEFAULT_REBOT_REPO = _CAMERAWS_ROOT / "sdk" / _REBOT_REPO_NAME

GRIPPER_MAX_DISTANCE_M = 0.09
DEFAULT_GRIPPER_KD_CLOSE = 0.5
# 20261130-04 T1: optional gripper.<arm> motion overrides — every code
# default is the legacy constant so an omitted/null field is bit-identical.
DEFAULT_GRIPPER_MAX_RATE_RAD_S = 3.0
DEFAULT_GRIPPER_KP_MOVE = 5.0
DEFAULT_GRIPPER_KD_MOVE = 1.0
DEFAULT_GRIPPER_ARRIVE_TOL_RAD = 0.12
DEFAULT_GRIPPER_OPEN_VEL_FF = False


def _parse_gripper_kd_close(raw: Any) -> float:
    """Validate optional ``robot.gripper.<arm>.kd_close`` (2026-11-26):
    null/omitted -> 0.5 (legacy viscous damping); finite float in [0.05, 5.0]
    adjusts free-close speed without changing static close_torque / tau_max."""
    if raw is None:
        return DEFAULT_GRIPPER_KD_CLOSE
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(
            f"gripper.kd_close must be null or a finite number in [0.05, 5.0], got {raw!r}"
        )
    f = float(raw)
    if not math.isfinite(f) or not (0.05 <= f <= 5.0):
        raise ValueError(
            f"gripper.kd_close must be null or a finite number in [0.05, 5.0], got {raw!r}"
        )
    return f


def _parse_gripper_float(raw: Any, name: str, default: float,
                         lo: float, hi: float) -> float:
    """Validate optional ``robot.gripper.<arm>.<name>`` float (20261130-04):
    null/omitted -> ``default`` (legacy constant); a finite number in
    [lo, hi] is honored. bool-as-number / non-numeric / NaN/Inf / out of
    range raise ValueError before any motor is powered."""
    if raw is None:
        return float(default)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(
            f"gripper.{name} must be null or a finite number in [{lo}, {hi}], got {raw!r}"
        )
    f = float(raw)
    if not math.isfinite(f) or not (lo <= f <= hi):
        raise ValueError(
            f"gripper.{name} must be null or a finite number in [{lo}, {hi}], got {raw!r}"
        )
    return f


def _parse_gripper_bool(raw: Any, name: str, default: bool) -> bool:
    """Validate optional ``robot.gripper.<arm>.<name>`` switch (20261130-04):
    null/omitted -> ``default``; only a real bool is accepted (0/1/"true"
    refuse at power-up)."""
    if raw is None:
        return bool(default)
    if not isinstance(raw, bool):
        raise ValueError(f"gripper.{name} must be null or a bool, got {raw!r}")
    return bool(raw)


@dataclass(frozen=True)
class SelectedArmConfig:
    arm_type: str
    controller_mode: str


def _is_rebot_repo_root(path: Path) -> bool:
    pkg = path / _REBOT_REPO_NAME
    return (
        path.is_dir()
        and (pkg / "actuator" / "rebotarm.py").is_file()
        and (path / "config" / "rebotarm.yaml").is_file()
    )


def find_rebot_repo_root(hint: Optional[str] = None) -> Path:
    repo = Path(hint).expanduser() if hint else _DEFAULT_REBOT_REPO
    if not repo.is_absolute():
        repo = (_CAMERAWS_ROOT / repo).resolve()
    else:
        repo = repo.resolve()
    if _is_rebot_repo_root(repo):
        return repo
    raise FileNotFoundError(f"reBotArm_control_py repo not found: {repo}")


def ensure_rebot_sdk_in_syspath(hint: Optional[str] = None) -> Path:
    repo = find_rebot_repo_root(hint)
    repo_str = str(repo)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)
    return repo


def _read_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must be a YAML mapping")
    return data


def selected_hardware_yaml(repo_root: Optional[str] = None) -> Path:
    repo = find_rebot_repo_root(repo_root)
    config_dir = repo / "config"
    global_cfg = _read_yaml(config_dir / "rebotarm.yaml")
    hw_yaml = global_cfg.get("hardware_yaml")
    if not hw_yaml:
        raise ValueError(f"{config_dir / 'rebotarm.yaml'} missing hardware_yaml")

    hw_path = Path(str(hw_yaml))
    if not hw_path.is_absolute():
        hw_path = config_dir / hw_path
    hw_path = hw_path.resolve()
    if not hw_path.is_file():
        raise FileNotFoundError(f"Hardware config not found: {hw_path}")
    return hw_path


def selected_arm_config(repo_root: Optional[str] = None) -> SelectedArmConfig:
    """Return the selected arm type and matching SDK controller mode."""
    hw_path = selected_hardware_yaml(repo_root)
    stem = hw_path.stem.lower()
    if stem.endswith("_dm") or stem == "dm":
        return SelectedArmConfig(arm_type="dm", controller_mode="posvel")
    if stem.endswith("_rs") or stem == "rs":
        return SelectedArmConfig(arm_type="rs", controller_mode="mit")
    raise ValueError(f"Cannot infer arm type from hardware config: {hw_path}")


class GraspDriver:
    MAX_DISTANCE_M = GRIPPER_MAX_DISTANCE_M
    _STATE_IDLE = "idle"
    _STATE_POSITION = "position"
    _STATE_CLOSING = "closing"
    _STATE_HOLDING = "holding"
    _STATE_TELEOP_IMPEDANCE = "teleop_impedance"

    def __init__(
        self,
        arm: Any,
        controller: Any,
        gripper_config: Optional[dict] = None,
        repo_root: Optional[str] = None,
        motion_config: Optional[dict] = None,
        monitor_config: Optional[dict] = None,
        gripper_wrap_fix: bool = True,
        trace_config: Optional[dict] = None,
        friction_ff: Optional[dict] = None,
        deep_check_config: Optional[dict] = None,
        inertia_ff: Optional[dict] = None,
        payload: Optional[dict] = None,
        estop_config: Optional[dict] = None,
    ) -> None:
        self._arm = arm
        self._controller = controller
        self._arm_group = arm.groups.get("arm")
        self._gripper_group = arm.groups.get("gripper")
        if self._arm_group is None:
            raise ValueError("Hardware config missing groups.arm")
        if self._gripper_group is None or not arm.has_gripper:
            raise ValueError("Hardware config missing groups.gripper")
        gripper_jcfgs = getattr(self._gripper_group, "_jcfgs", [])
        if not gripper_jcfgs:
            raise ValueError("groups.gripper has no joints")
        self._gripper_name = gripper_jcfgs[0].name
        self._gripper_motor: Any = None
        self._gripper_primed = False

        from reBotArm_control_py.kinematics import compute_fk, load_robot_model, pad_q_for_model

        self._compute_fk = compute_fk
        self._pad_q_for_model = pad_q_for_model
        self._model = load_robot_model()
        self._n = self._arm_group.num_joints
        # 20261125-03: inject unmodeled wrist payload (e.g. camera + bracket)
        # onto link6 inertia before inertia_ff / teach / rt parity checks.
        self._apply_payload(payload, controller)
        # Before any motor call: a half-filled friction config must not start.
        self._parse_friction(friction_ff)
        # 2026-11-23 Phase-2 T3: RNEA inertia feed-forward — same discipline:
        # enabled:true with a null parameter refuses to start.
        self._parse_inertia(inertia_ff)

        selected = selected_arm_config(repo_root)
        defaults = {
            "dm": {"angle_open": 5.0, "counterclockwise": True, "tau_max": 1.5, "close_torque": 1.0, "default_force": 0.30},
            "rs": {"angle_open": 5.0, "counterclockwise": False, "tau_max": 1.5, "close_torque": 1.0, "default_force": 0.30},
        }[selected.arm_type]
        gcfg = {**defaults, **((gripper_config or {}).get(selected.arm_type) or {})}
        motion_sign = 1.0 if bool(gcfg.get("counterclockwise")) else -1.0
        self._angle_open = -motion_sign * abs(float(gcfg["angle_open"]))
        self._tau_max = abs(float(gcfg["tau_max"]))
        self._open_sign = 1.0 if self._angle_open >= 0.0 else -1.0
        self._close_sign = motion_sign
        self._close_torque = self._close_sign * abs(float(gcfg["close_torque"]))
        self._default_force = self._close_sign * abs(float(gcfg["default_force"]))
        self._open_soft_limit = 0.98 * self._angle_open
        self._open_lo = min(self._open_soft_limit, 0.0)
        self._open_hi = max(self._open_soft_limit, 0.0)
        self._hard_stop_angle = self._open_sign * 0.05
        self._arrive_tol = _parse_gripper_float(
            gcfg.get("arrive_tol_rad"), "arrive_tol_rad",
            DEFAULT_GRIPPER_ARRIVE_TOL_RAD, 0.01, 0.30)
        self._kp_move = _parse_gripper_float(
            gcfg.get("kp_move"), "kp_move",
            DEFAULT_GRIPPER_KP_MOVE, 1.0, 15.0)
        self._kd_move = _parse_gripper_float(
            gcfg.get("kd_move"), "kd_move",
            DEFAULT_GRIPPER_KD_MOVE, 0.05, 5.0)
        # 20261130-04 T1: _STATE_HOLDING keeps the legacy 5.0/1.0 gains —
        # faster open-stroke tuning must never change the clamped-hold feel.
        self._kp_hold = DEFAULT_GRIPPER_KP_MOVE
        self._kd_hold = DEFAULT_GRIPPER_KD_MOVE
        self._kd_close = _parse_gripper_kd_close(gcfg.get("kd_close", None))
        self._stall_vel = 0.05
        self._startup_dist = 0.30
        # Contact detection for CLOSING (utils/gripper_contact.py):
        #   off    = official firmware-vel stall rule (byte-identical default);
        #   shadow = old rule decides, estimator logs disagreements
        #            (Layer-0 measurement mode — collect before trusting);
        #   on     = fresh-sample horizon-speed + free-baseline drop decides.
        # An estimator exception prints once and falls back to the old rule —
        # it can never raise into the control loop (MotionTrace contract).
        ccfg = dict(gcfg.get("contact") or {})
        self._contact_mode = str(ccfg.get("mode", "off")).lower()
        self._contact_est: Any = None
        if self._contact_mode in ("shadow", "on"):
            from utils.gripper_contact import GripperContactEstimator
            self._contact_est = GripperContactEstimator(
                horizon_s=float(ccfg.get("horizon_s", 0.10)),
                confirm_s=float(ccfg.get("confirm_s", 0.15)),
                drop_ratio=float(ccfg.get("drop_ratio", 0.25)),
                v_floor_rad_s=float(ccfg.get("v_floor_rad_s", 0.02)),
                arm_vel_rad_s=float(ccfg.get("arm_vel_rad_s", 0.20)),
                transient_s=float(ccfg.get("transient_s", 0.05)),
                eps_pos_rad=float(ccfg.get("eps_pos_rad", 0.01)),
                arm_timeout_s=float(ccfg.get("arm_timeout_s", 0.8)),
                arm_persist_s=float(ccfg.get("arm_persist_s", 0.25)),
                arm_disp_rad=float(ccfg.get("arm_disp_rad", 0.01)),
                close_torque=self._close_torque,
            )
        elif self._contact_mode != "off":
            print(f"[Gripper] unknown contact.mode {self._contact_mode!r}; using 'off'")
            self._contact_mode = "off"
        # NOTE: angle_open must be the MEASURED jaw travel in a frame zeroed
        # at the closed stop (see default.yaml rs comment). Behavior is
        # otherwise the official state machine.
        self._state_lock = threading.Lock()
        self._state = self._STATE_IDLE
        self._target_pos = 0.0
        self._start_pos = 0.0
        self._contact_pos = 0.0
        self._hold_torque = self._default_force
        self._position_reached = True
        self._grasp_result: Optional[bool] = None
        self._last_gripper_state: Optional[tuple[float, float, float]] = None
        # Whether the last _read_gripper_state_cached() call returned a REAL
        # motor read (vs a cached replay). A hint only — the contact
        # estimator's own exact-repeat check is the real freshness test.
        self._gripper_state_fresh = False
        self._gripper_state_seq = 0
        self._empty_grasp_last_seq = -1
        self._slip_last_seq = -1
        # Gripper frame safety (20261110): every command is an ABSOLUTE motor
        # angle, so an encoder that powers up one turn off (-6.255 = -2pi +
        # 0.028) turned "close to 0" into +6.26 rad of OPENING. Feedback and
        # commands now go through a logical frame: logical = raw - offset,
        # offset = k*2pi detected at start; anything else out of range locks
        # the gripper (no motion) instead of moving blindly.
        self._grip_wrap_fix = bool(gripper_wrap_fix)
        self._grip_offset = 0.0
        self._grip_locked: Optional[str] = None
        self._grip_rate = _parse_gripper_float(
            gcfg.get("max_rate_rad_s"), "max_rate_rad_s",
            DEFAULT_GRIPPER_MAX_RATE_RAD_S, 0.5, 12.0)   # position-target slew limit
        self._open_vel_ff = _parse_gripper_bool(
            gcfg.get("open_vel_ff"), "open_vel_ff",
            DEFAULT_GRIPPER_OPEN_VEL_FF)
        self._grip_cmd_pos: Optional[float] = None
        # Teleop impedance defaults (only used by the opt-in teleop bridge;
        # the legacy POSITION/CLOSING/HOLDING state machine is unchanged).
        self._teleop_move_tau_limit_nm = 1.50
        self._teleop_hold_tau_limit_nm = 0.80
        self._teleop_kp = 4.0
        self._teleop_kd = 0.20
        self._teleop_hold_err_rad = 0.15
        self._teleop_open_stall_ticks = 10
        self._teleop_open_stall_count = 0
        # 20261204-01 Rev.1 read-only teleop-hold instrumentation.  These
        # fields never alter the MIT command computation; they only expose
        # dynamic slip/empty-grasp/thermal verdicts to the L4 hybrid flow.
        self._teleop_target_frozen = False
        self._hold_anchor_pos: Optional[float] = None
        self._hold_anchor_target: Optional[float] = None
        self._hold_started_mono: Optional[float] = None
        self._holding_slipped = False
        self._slip_candidate_count = 0
        self._slip_candidate_since_mono: Optional[float] = None
        self._empty_grasp_count = 0
        self._last_gripper_temp_c: tuple[Optional[float], Optional[float]] = (None, None)
        self._grip_win_lo = -0.15
        self._grip_win_hi = abs(self._angle_open) + 0.25
        self._teach_lock: Any = None
        # TeachLock SDO deep check (robot.deep_check): BOTH timeout_ms and
        # period_ticks must be measured+set (sdo_latency_probe.py) — the check
        # runs inside the 500 Hz control tick. null pair = disabled.
        self._deep_check_cfg = dict(deep_check_config or {})
        # E-STOP (utils/estop.py): None = feature off, behaviour unchanged.
        self._estop: Any = None
        self._estop_after_teach = False
        # 20261209-03 T2: the estop yaml dict, injected by main.py /
        # hand_servo_flow.py — the single source for rt.configure_native_estop
        # (no hardcoded decel/ramp numbers in this file).
        self._estop_cfg_src = dict(estop_config or {})
        # Smooth streaming (utils/smooth_motion.py): the SDK sender thread is
        # replaced per instance; the control thread interpolates (C1 Hermite)
        # at its real tick time and sends MIT velocity feed-forward.
        from utils.smooth_motion import DEFAULTS as _SM_DEFAULTS, SetpointStream
        self._smooth_cfg = {**_SM_DEFAULTS, **(motion_config or {})}
        # 20261209-03 T2: the zero-GIL native branch flag rides in
        # motion_config (main.py merges robot.motion_smoothing as-is).
        self._native_owned_branch = bool(
            self._smooth_cfg.get("native_owned_branch", False))
        self._smooth_stats: dict = {}
        self._stream: Any = None
        # One-shot ease-out arming for the NEXT streamed move only:
        # _attempt_close arms it before move_to_traj, _smooth_send_loop
        # consumes + clears it at entry (never leaks into later legs).
        self._ease_out_lock = threading.Lock()
        self._next_ease_out_alpha = 0.0
        if bool(self._smooth_cfg.get("enabled", True)):
            self._stream = SetpointStream(self._n)
            controller._smooth_stream = self._stream
            controller._send_loop = self._smooth_send_loop
        # MotionTrace (utils/motion_trace.py): per-tick recorder for the 500 Hz
        # loop. Disabled by default -> _trace is None and _loop_cb costs zero.
        # attach() must run after the smooth block: it reads _smooth_stream.
        tcfg = dict(trace_config or {})
        self._trace: Any = None
        if bool(tcfg.get("enabled", False)):
            from utils.motion_trace import MotionTrace
            self._trace = MotionTrace(capacity_s=float(tcfg.get("capacity_s", 600.0)),
                                      rate_hz=float(tcfg.get("rate_hz", 500.0)), n=self._n)
            self._trace.attach(controller, self._arm_group, self)
        # Runtime safety monitor (execution-time checks -> automatic e-stop)
        mon = {"enabled": True, "track_err_deg": 12.0, "track_hold_s": 0.25,
               "limit_overshoot_deg": 4.0, "active_tail_s": 0.6}
        mon.update(monitor_config or {})
        self._mon_cfg = mon
        self._mon_lo = np.asarray(self._model.lowerPositionLimit[: self._n], dtype=np.float64)
        self._mon_hi = np.asarray(self._model.upperPositionLimit[: self._n], dtype=np.float64)
        self._mon_bad_since: Optional[float] = None
        self._mon_active_until = 0.0
        self._mon_fired = False
        self._mon_gen = -1
        self._mon_done_gen: Optional[int] = None
        self._mon_viol0 = np.zeros(self._n)
        self.monitor_log: list = []

        # 20261124-01 T7: rt_backend == "cpp" — the 500 Hz loop, the
        # setpoint stream and the monitor move into RtLoopCore; the Python
        # side keeps the send loops (stream.load API), the owned
        # estop/teach branch (GIL callback), the gripper and all business
        # logic. main() resolved+validated the backend before any motor
        # call; "cpp" here means the extension IS importable.
        self._rt_core: Any = None
        self._rt_bridge: Any = None
        self._rt_host: Any = None
        self._abi_so_path: str = ""
        try:
            from utils import cpp_backend as _cppb
            _rt_want = _cppb.active_rt_backend()
        except Exception:
            _rt_want = "python"
        if _rt_want == "cpp":
            if self._stream is None:
                raise ValueError(
                    "rt_backend='cpp' requires robot.motion_smoothing.enabled "
                    "(the C++ loop owns the setpoint stream)")
            if str(getattr(controller, "_arm_control_mode", "mit")) != "mit":
                raise ValueError(
                    "rt_backend='cpp' only supports arm_control_mode='mit'")
            if getattr(self, "_contact_mode", "off") != "off":
                raise ValueError(
                    "rt_backend='cpp' requires gripper contact.mode='off', "
                    f"got {self._contact_mode!r}")
            if (self._deep_check_cfg.get("timeout_ms") is not None
                    or self._deep_check_cfg.get("period_ticks") is not None):
                raise ValueError(
                    "rt_backend='cpp' does not support robot.deep_check "
                    "(non-null timeout_ms/period_ticks)")
            # 20261209-03 T2: explicit estop passthrough — the C++ ctor
            # defaults (20.0 rad/s² / 0.08 s) must never silently diverge
            # from the yaml estop section when the native branch runs.
            # The base table is utils.estop.DEFAULTS (single source of
            # truth) so the rt_cfg below is always fully populated.
            from utils.estop import DEFAULTS as _ES_DEFAULTS
            _es_full = {**_ES_DEFAULTS, **self._estop_cfg_src}
            if self._native_owned_branch:
                _es_req = ("freeze_decel_rad_s2", "freeze_max_ramp_s",
                           "pause_ramp_s", "resume_ramp_s")
                _es_missing = [k for k in _es_req
                               if k not in self._estop_cfg_src]
                if _es_missing:
                    raise ValueError(
                        "native_owned_branch requires explicit estop_config "
                        f"with {', '.join(_es_req)}; "
                        f"missing: {', '.join(_es_missing)}")
            from utils.rt_backend import RtStreamFacade, build_rt_loop_core
            rt_cfg = {
                "dt": 1.0 / float(getattr(controller, "_ctrl_rate", 500.0)),
                "mode": str(getattr(controller, "_arm_control_mode", "mit")),
                "use_gravity_ff": bool(
                    getattr(controller, "_use_gravity_ff", False)),
                "vel_ff_gain": float(self._smooth_cfg.get("vel_ff_gain", 1.0)),
                "vel_ff_max": float(self._smooth_cfg.get("vel_ff_max", 1.5)),
                "rt_priority": int(
                    self._smooth_cfg.get("rt_priority", 0) or 0),
                "n": self._n,
                "lo": self._mon_lo,
                "hi": self._mon_hi,
                "monitor": {
                    "enabled": bool(self._mon_cfg.get("enabled", True)),
                    "track_err_rad": math.radians(
                        float(self._mon_cfg.get("track_err_deg", 12.0))),
                    "track_hold_s": float(
                        self._mon_cfg.get("track_hold_s", 0.25)),
                    "limit_overshoot_rad": math.radians(
                        float(self._mon_cfg.get("limit_overshoot_deg", 4.0))),
                    "active_tail_s": float(
                        self._mon_cfg.get("active_tail_s", 0.6)),
                },
                "friction": {
                    "enabled": bool(self._fric_on),
                    # 20261124-04 T2: full 6-axis table (j2..j6 default
                    # enabled:false/0.0 — structural only). The C++ core
                    # reads this list; flat fields below remain for tools
                    # that introspect the legacy J1 dict.
                    "axes": [
                        {
                            "enabled": bool(ax["enabled"]),
                            "fc_pos": float(ax["fc_pos"]),
                            "fc_neg": float(ax["fc_neg"]),
                            "fs_max": float(ax["fs"]),
                            "v_s": float(ax["vs"]),
                            "scale": float(ax["scale"]),
                            "overshoot_rad": (
                                None if ax["overshoot_rad"] is None
                                else float(ax["overshoot_rad"])),
                            "latch_min_prog": float(ax["latch_min_prog"]),
                            "latch_fade_s": float(ax["latch_fade_s"]),
                        }
                        for ax in self._fric_axes
                    ],
                    "fc_pos": float(self._fric_fc_pos),
                    "fc_neg": float(self._fric_fc_neg),
                    "fs_max": float(self._fric_fs),
                    "v_s": float(self._fric_vs),
                    "scale": float(self._fric_scale),
                    "overshoot_rad": float(self._fric_overshoot_rad or 0.0),
                },
                "inertia": {
                    "enabled": bool(self._iner_on),
                    "scale": float(self._iner_scale),
                    "acc_clip": float(self._iner_acc_clip),
                    "tau_clip": np.asarray(self._iner_tau_clip,
                                           dtype=np.float64),
                },
                "native_owned_branch": bool(self._native_owned_branch),
                # 20261209-03 T2: full yaml-driven estop table — the C++
                # engine only ever sees values the operator configured.
                "estop": {
                    "freeze_decel_rad_s2": float(
                        _es_full["freeze_decel_rad_s2"]),
                    "freeze_max_ramp_s": float(_es_full["freeze_max_ramp_s"]),
                    "pause_ramp_s": float(_es_full["pause_ramp_s"]),
                    "resume_ramp_s": float(_es_full["resume_ramp_s"]),
                    "retrace_dt": 0.01,
                    "hold_only": bool(
                        _es_full.get("recovery_mode") == "hold_only"),
                },
            }
            self._rt_core = build_rt_loop_core(self, controller, self._n,
                                               rt_cfg)
            if (hasattr(self._model, "createData")
                    and int(getattr(self._model, "nq", 0)) >= self._n):
                if int(self._rt_core.n()) != int(self._n):
                    raise RuntimeError(
                        f"rt_backend='cpp' model joint mismatch: "
                        f"rt={self._rt_core.n()} != {self._n}")
                from reBotArm_control_py.dynamics import (
                    compute_generalized_gravity, compute_inverse_dynamics)
                _q_chk = np.linspace(0.05, -0.25, self._n, dtype=np.float64)
                _qd_chk = np.linspace(-0.2, 0.3, self._n, dtype=np.float64)
                _qdd_chk = np.linspace(0.4, -0.5, self._n, dtype=np.float64)
                _qp = self._pad_q_for_model(self._model, _q_chk, self._n)
                _vp = np.zeros(self._model.nv, dtype=np.float64)
                _vp[: self._n] = _qd_chk
                _ap = np.zeros(self._model.nv, dtype=np.float64)
                _ap[: self._n] = _qdd_chk
                _d_chk = self._model.createData()
                _g_py = compute_generalized_gravity(
                    self._model, _qp, _d_chk)[: self._n]
                _r_py = compute_inverse_dynamics(
                    self._model, _qp, _vp, _ap, data=_d_chk)[: self._n]
                _g_err = float(np.max(np.abs(
                    np.asarray(self._rt_core.gravity(_q_chk)) - _g_py)))
                _r_err = float(np.max(np.abs(
                    np.asarray(self._rt_core.rnea(_q_chk, _qd_chk, _qdd_chk))
                    - _r_py)))
                if not (math.isfinite(_g_err) and math.isfinite(_r_err)
                        and _g_err < 1e-9 and _r_err < 1e-9):
                    raise RuntimeError(
                        f"rt_backend='cpp' Pinocchio model mismatch: "
                        f"g_err={_g_err:.2e}, rnea_err={_r_err:.2e}")
            self._stream = RtStreamFacade(self._rt_core, self._n)
            controller._smooth_stream = self._stream
            controller._send_loop = self._smooth_send_loop
            if self._trace is not None:
                self._trace.bind_rt(self._rt_core)

    # -- smooth streaming -----------------------------------------------------
    def _fk_T(self, q: np.ndarray) -> np.ndarray:
        pos, rot, _ = self._compute_fk(self._model, self._pad_q_for_model(self._model, np.asarray(q), self._n))
        T = np.eye(4)
        T[:3, :3] = rot
        T[:3, 3] = pos
        return T

    def arm_next_ease_out(self, alpha: float = 0.0) -> None:
        """Arm a one-shot ease-out time-warp for the next streamed move.

        alpha = 0 (default) just clears a pending value — used to retract
        the arm flag when move_to_traj fails before its send thread could
        consume it. Anything outside [0, EASE_OUT_MAX_ALPHA], bool or
        non-finite is a startup-class config error -> ValueError."""
        from utils.smooth_motion import EASE_OUT_MAX_ALPHA
        if isinstance(alpha, (bool, np.bool_)) \
                or not isinstance(alpha, (int, float, np.integer, np.floating)) \
                or not math.isfinite(float(alpha)) \
                or float(alpha) < 0.0 or float(alpha) > EASE_OUT_MAX_ALPHA:
            raise ValueError(
                f"ease_out_alpha must be a finite number in "
                f"[0.0, {EASE_OUT_MAX_ALPHA}] (0 = off), got {alpha!r}")
        with self._ease_out_lock:
            self._next_ease_out_alpha = float(alpha)

    def _smooth_send_loop(self, duration: float) -> None:
        from utils.smooth_motion import smooth_send_loop
        with self._ease_out_lock:
            ease_out_alpha = self._next_ease_out_alpha
            self._next_ease_out_alpha = 0.0
        if ease_out_alpha <= 0.0:
            # a previous move's value must never surface in this mark
            self._smooth_stats.pop("ease_out_alpha", None)
        tr = self._trace
        if tr is not None and tr.enabled:
            # 2026-11-23 Phase-3 T3: record the alpha actually used by this
            # sdk_move so trace replay can tell alpha=0 (already un-warped)
            # segments from legacy ease-out-warped ones.
            tr.mark("sdk_move", duration_s=duration,
                    ease_out_alpha=float(ease_out_alpha))
        try:
            smooth_send_loop(self._controller, self._stream, duration, self._smooth_cfg,
                             fk=self._fk_T, stats=self._smooth_stats,
                             ease_out_alpha=ease_out_alpha)
        finally:
            if tr is not None and tr.enabled:
                tr.mark("idle", **{k: self._smooth_stats.get(k) for k in
                                   ("n", "dt", "smoothed", "smooth_dev_mm",
                                    "smooth_dev_deg", "ease_out_alpha")})

    def _stream_drop(self) -> None:
        st = self._stream
        if st is not None and st.active:
            st.clear()
            self._controller._qd_target[:] = 0.0

    def set_monitor_enabled(self, on: bool) -> None:
        self._mon_cfg["enabled"] = bool(on)
        self._mon_bad_since = None

    def _monitor_tick(self, now: float) -> None:
        """Execution-time safety -> automatic e-stop, deliberately tolerant:
          * armed ONLY while a smooth-stream motion is executing (+ short
            tail); never in idle, never in teach, never while latched;
          * at most ONE trigger per motion (a new stream load re-arms it);
          * joint limit: only if the MEASURED joint is beyond the URDF limit
            by > limit_overshoot_deg, is >2 deg further out than where this
            motion started AND than the command — i.e. the arm is actively
            running away outward. A start / power-on pose slightly outside
            the limit (J2 = -1 deg) never trips it;
          * tracking: |cmd - meas| > track_err_deg sustained track_hold_s."""
        es, cfg, st = self._estop, self._mon_cfg, self._stream
        if es is None or st is None or not cfg.get("enabled", True) or es.latched:
            self._mon_bad_since = None
            return
        if st.active:
            self._mon_active_until = now + float(cfg["active_tail_s"])
        elif now > self._mon_active_until:
            self._mon_bad_since = None
            return
        ag = self._arm_group
        qm = self._cached_arm_q(poll=True)
        if qm is None:
            # 反馈快照缺失红线（AGENTS §4）：缓存结构在但快照丢帧 ->
            # 立即跳过本 tick，绝不上总线重取/绝不以 0.0 幻影计算限位、
            # 跟踪误差或重力。仅"最小 stub"（无 _mm/_jcfgs 缓存结构）
            # 保留旧 get_positions 回退路径。
            if ag is not None and hasattr(ag, "_mm") and hasattr(ag, "_jcfgs"):
                return
            try:
                qm = np.asarray(ag.get_positions(request_feedback=False)[: self._n], dtype=np.float64)
            except Exception:
                return
        if qm.shape[0] != self._n or not np.all(np.isfinite(qm)):
            return
        lo, hi = self._mon_lo, self._mon_hi
        viol = np.maximum(np.maximum(lo - qm, qm - hi), 0.0)
        if st.gen != self._mon_gen:
            # new motion: re-arm, remember how far outside it started
            self._mon_gen = st.gen
            self._mon_viol0 = viol.copy()
            self._mon_done_gen = None
            self._mon_bad_since = None
        if self._mon_done_gen == self._mon_gen or self._mon_fired:
            return
        qc = np.asarray(self._controller._q_target[: self._n], dtype=np.float64)
        vc = np.maximum(np.maximum(lo - qc, qc - hi), 0.0)
        err = np.abs(qc - qm)
        two = np.radians(2.0)
        run_away = ((viol > np.radians(float(cfg["limit_overshoot_deg"])))
                    & (viol > self._mon_viol0 + two) & (viol > vc + two))
        reason = None
        if np.any(run_away):
            j = int(np.argmax(np.where(run_away, viol, -1.0)))
            reason = f"auto: J{j+1} measured {np.degrees(qm[j]):.1f}deg, {np.degrees(viol[j]):.1f}deg beyond hard limit and moving outward"
        elif float(np.max(err)) > np.radians(float(cfg["track_err_deg"])):
            if self._mon_bad_since is None:
                self._mon_bad_since = now
            elif now - self._mon_bad_since >= float(cfg["track_hold_s"]):
                j = int(np.argmax(err))
                reason = f"auto: J{j+1} tracking error {np.degrees(err[j]):.1f}deg > {cfg['track_err_deg']}deg"
        else:
            self._mon_bad_since = None
        if reason is not None:
            self._mon_fired = True
            self._mon_done_gen = self._mon_gen   # one trigger per motion
            self._mon_bad_since = None
            self.monitor_log.append((time.time(), reason))

            def _fire(msg: str = reason) -> None:
                try:
                    es.trigger(msg)
                finally:
                    self._mon_fired = False
            threading.Thread(target=_fire, name="estop-monitor", daemon=True).start()

    def _cached_arm_q(self, *, poll: bool = False) -> Optional[np.ndarray]:
        """Measured arm joints from the cached motor snapshots — the same
        ``_mm[jc.name].get_state()`` pattern _monitor_tick /
        safe_exit._arm_snaps use.

        ``poll=True`` (control thread only) drains the CAN receive queue
        once via ``_poll_feedback`` — zero frames are SENT. The main/UI
        thread must pass ``poll=False``: ``poll_feedback_once`` there would
        race the 500 Hz loop on the CAN receive queue.

        Returns None unless every joint has a finite cached ``pos`` — a
        missing snapshot is 'unknown', never a synthesized 0.0 (AGENTS §4).
        Upstream ``JointGroup.get_positions`` is NOT used here: it ignores
        ``request_feedback=False`` and always pushes 6 feedback-request
        frames onto the bus (rebotarm.py #L465-L468)."""
        ag = self._arm_group
        n = int(getattr(self, "_n", 0))
        if ag is None or not (hasattr(ag, "_mm") and hasattr(ag, "_jcfgs")):
            return None
        try:
            if poll and hasattr(ag, "_poll_feedback"):
                ag._poll_feedback()
            snaps = [ag._mm[jc.name].get_state() for jc in ag._jcfgs[:n]]
        except Exception:
            return None
        if n <= 0 or len(snaps) != n or any(st is None for st in snaps):
            return None
        try:
            q = np.array([float(st.pos) for st in snaps], dtype=np.float64)
        except Exception:
            return None
        return q if np.all(np.isfinite(q)) else None

    def attach_estop(self, estop: Any) -> None:
        """Route the arm command through ``estop`` while it is latched
        (freeze → slow retrace) and feed it the commanded path otherwise."""
        prev_es = getattr(self, "_estop", None)
        if prev_es is not None and prev_es is not estop:
            try:
                prev_es._rt_core = None
            except Exception:
                pass
        self._estop = estop
        if estop is not None:
            estop.add_trigger_hook(self._estop_freeze_gripper)
        # 20261124-01 T7 / 20261124-02 T2: keep the rt atomics & EStop._rt_core
        # link in sync even when attach_estop runs after start().
        rt = getattr(self, "_rt_core", None)
        if rt is not None:
            if estop is not None:
                try:
                    estop._rt_core = rt
                except Exception:
                    pass
            rt.set_estop_attached(estop is not None)
            if estop is not None:
                if getattr(rt, "native_owned_branch", False):
                    # 20261209-03 T2: the C++ engine owns estop_active_/
                    # latched_ — never write them here. Push the per-instance
                    # yaml config instead so a late attach carries
                    # hold_only/decel exactly (rejected outside ES_IDLE).
                    _ec = getattr(estop, "cfg", {}) or {}
                    rt.configure_native_estop({
                        "freeze_decel_rad_s2": float(
                            _ec["freeze_decel_rad_s2"]),
                        "freeze_max_ramp_s": float(_ec["freeze_max_ramp_s"]),
                        "pause_ramp_s": float(_ec["pause_ramp_s"]),
                        "resume_ramp_s": float(_ec["resume_ramp_s"]),
                        "hold_only": bool(
                            getattr(estop, "recovery_mode", "retrace")
                            == "hold_only"),
                    })
                else:
                    rt.set_estop_active(bool(estop.owns_arm))
                    rt.set_estop_latched(bool(estop.latched))

    def set_hold_fade(self, f: float) -> None:
        """Scale MIT kp/kd/tau in C++ when rt_backend='cpp'."""
        rt = getattr(self, "_rt_core", None)
        if rt is not None:
            rt.set_hold_fade(float(f))

    def stop_rt_strict(self, timeout: float = 0.5) -> None:
        """Stop and join RtLoopCore + host thread + RtEventBridge before
        disconnect() tears down motor/controller handles (UAF guard)."""
        rt = getattr(self, "_rt_core", None)
        if rt is None:
            return
        if getattr(self, "_arm", None) is not None:
            self._arm._running = False
        ok_rt = bool(rt.stop_and_join())
        host = getattr(self, "_rt_host", None)
        if host is not None and host.is_alive():
            host.join(timeout=timeout)
        br = getattr(self, "_rt_bridge", None)
        if br is not None:
            br.stop()
            if br.is_alive():
                br.join(timeout=timeout)
        still_alive = (
            (not ok_rt)
            or bool(rt.is_running)
            or bool(host is not None and host.is_alive())
            or bool(br is not None and br.is_alive())
        )
        if still_alive:
            rt.set_hold_fade(1.0)
            if getattr(self, "_arm", None) is not None:
                self._arm._running = True
            raise RuntimeError(
                "rt_backend='cpp': RT/bridge thread failed to stop; "
                "refusing disconnect to prevent UAF and arm drop")

    def _estop_check(self) -> None:
        es = self._estop
        if es is not None and es.latched:
            from utils.estop import EStopAbort
            raise EStopAbort("gripper command refused: e-stop latched")

    def _estop_freeze_gripper(self, _source: str = "") -> None:
        """E-STOP never opens/closes the jaw: a position move in progress
        stops where it is; a force close / hold keeps holding."""
        st = self._read_gripper_state_cached()
        with self._state_lock:
            if self._state == self._STATE_POSITION and not self._position_reached and st is not None:
                self._target_pos = float(st[0])
                self._position_reached = True
            elif self._state == self._STATE_TELEOP_IMPEDANCE and st is not None:
                if not self._is_teleop_holding_locked(st):
                    # Empty jaw in motion: freeze in place.  A confirmed
                    # impedance-held object intentionally keeps its target and
                    # torque-limited clamp — e-stop must never release mid-air.
                    self._target_pos = float(st[0])
                self._teleop_open_stall_count = 0

    @staticmethod
    def _estop_hold_teach(tl: Any) -> None:
        try:
            if tl.state in ("SOFTEN", "ACTIVE"):
                tl.request_abort("E-STOP")
            with tl._pending_lock:
                tl._pending["begin"] = False
        except Exception:
            pass

    def _parse_friction(self, cfg: Optional[dict]) -> None:
        """Per-axis Coulomb feedforward (20261124-04 T2, 6-axis structure).

        Off unless friction_ff.enabled is true. ``j1`` omits ``enabled``
        -> defaults on (legacy 5-key contract); ``j2..j6`` omit or set
        ``enabled: false`` -> structurally present, numerically 0.0 — the
        identified constants get filled by constant-velocity sweeps in a
        later task (Neon guard #1: never guessed). A null value inside an
        ENABLED axis is a startup error, not a silent 0.

        2026-11-22-06 T5 overshoot latch -> 20261124-04 T2 tail window:
        once measured q_j runs AHEAD of the command past
        overshoot_latch_deg (only past ``latch_min_prog`` of the stream),
        the assist fades LINEARLY to 0 over ``latch_fade_s`` seconds for
        the rest of THIS stream.gen; latch_fade_s == 0.0 reproduces the
        original single-tick hard cut bit-for-bit."""
        cfg = dict(cfg or {})
        self._fric_on = bool(cfg.get("enabled", False))
        self._tau_ff_extra = np.zeros(self._n, dtype=np.float64)
        self._fric_axes: list[dict[str, Any]] = [
            {"enabled": False, "fc_pos": 0.0, "fc_neg": 0.0, "fs": 0.0,
             "vs": 1.0, "scale": 1.0, "overshoot_rad": None,
             "latch_min_prog": 0.5, "latch_fade_s": 0.0,
             "latched_gen": -1, "latch_t0": 0.0}
            for _ in range(self._n)]
        # Legacy J1 scalars kept as aliases of axes[0] — rt_cfg's flat
        # dict and the trace/report paths read them unchanged.
        self._fric_fc_pos = 0.0
        self._fric_fc_neg = 0.0
        self._fric_fs = 0.0
        self._fric_vs = 1.0
        self._fric_scale = 1.0
        self._fric_overshoot_rad: Optional[float] = None
        self._fric_latched_gen: int = -1
        # 20261124-04 T2: J1 tail-window defaults — 0.50/0.0 reproduces
        # the legacy prog>=0.5 single-tick hard cut bit-for-bit.
        self._fric_j1_latch_min_prog = 0.5
        self._fric_j1_latch_fade_s = 0.0
        self._fric_j1_latch_t0 = 0.0
        if not self._fric_on:
            return
        for j in range(self._n):
            spec = cfg.get(f"j{j + 1}")
            if spec is None:
                continue
            spec = dict(spec)
            if not bool(spec.get("enabled", j == 0)):
                continue
            need = ("fc_pos_nm", "fc_neg_nm", "fs_max_nm", "v_s_rad_s", "scale")
            missing = [k for k in need if spec.get(k) is None]
            if missing:
                raise ValueError(
                    f"friction_ff.j{j + 1} is enabled but these values are "
                    "null: " + ", ".join(missing)
                    + ". Fill them from measured identification; null is "
                      "not treated as 0.")
            ax = self._fric_axes[j]
            try:
                fc_pos = float(spec["fc_pos_nm"])
                fc_neg = float(spec["fc_neg_nm"])
                fs = float(spec["fs_max_nm"])
                vs = float(spec["v_s_rad_s"])
                sc = float(spec["scale"])
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"friction_ff.j{j + 1}: non-numeric value — {exc}")
            for k, v in (("fc_pos_nm", fc_pos), ("fc_neg_nm", fc_neg),
                         ("fs_max_nm", fs), ("v_s_rad_s", vs),
                         ("scale", sc)):
                if not math.isfinite(v):
                    raise ValueError(
                        f"friction_ff.j{j + 1}.{k} must be finite, got {v}")
            if not (vs > 0.0):
                raise ValueError(f"friction_ff.j{j + 1}.v_s_rad_s must be > 0")
            if fs < 0.0:
                raise ValueError(f"friction_ff.j{j + 1}.fs_max_nm must be >= 0")
            ax.update(enabled=True, fc_pos=fc_pos, fc_neg=fc_neg,
                      fs=fs, vs=vs, scale=sc)
            ov = spec.get("overshoot_latch_deg")
            if ov is not None:
                if isinstance(ov, bool) or not isinstance(ov, (int, float)):
                    raise ValueError(
                        f"friction_ff.j{j + 1}.overshoot_latch_deg must be "
                        f"a positive finite number or null, got {ov!r}")
                ovf = float(ov)
                if not math.isfinite(ovf) or ovf <= 0.0:
                    raise ValueError(
                        f"friction_ff.j{j + 1}.overshoot_latch_deg must be "
                        f"> 0 (null disables the latch), got {ov!r}")
                ax["overshoot_rad"] = math.radians(ovf)
            mp = spec.get("latch_min_prog", 0.50)
            if isinstance(mp, bool) or not isinstance(mp, (int, float)) \
                    or not math.isfinite(float(mp)) \
                    or not (0.0 < float(mp) <= 1.0):
                raise ValueError(
                    f"friction_ff.j{j + 1}.latch_min_prog must be in "
                    f"(0.0, 1.0], got {mp!r}")
            ax["latch_min_prog"] = float(mp)
            fd = spec.get("latch_fade_s", 0.0)
            if isinstance(fd, bool) or not isinstance(fd, (int, float)) \
                    or not math.isfinite(float(fd)) \
                    or not (0.0 <= float(fd) <= 0.5):
                raise ValueError(
                    f"friction_ff.j{j + 1}.latch_fade_s must be in "
                    f"[0.0, 0.5], got {fd!r}")
            ax["latch_fade_s"] = float(fd)
        a0 = self._fric_axes[0]
        self._fric_fc_pos = a0["fc_pos"]
        self._fric_fc_neg = a0["fc_neg"]
        self._fric_fs = a0["fs"]
        self._fric_vs = a0["vs"]
        self._fric_scale = a0["scale"]
        self._fric_overshoot_rad = a0["overshoot_rad"]
        # 20261124-04 T2 tail-window scalars for the J1 path (defaults
        # reproduce the pre-T2 hardcoded 0.5 / single-tick cut exactly).
        self._fric_j1_latch_min_prog = a0["latch_min_prog"]
        self._fric_j1_latch_fade_s = a0["latch_fade_s"]
        self._fric_j1_latch_t0 = 0.0

    def _parse_inertia(self, cfg: Optional[dict]) -> None:
        """RNEA inertia+Coriolis feedforward (2026-11-23 Phase-2 T3).

        Off unless inertia_ff.enabled is true. A null scale/clip with the
        switch on is a startup error, not a silent 0 — same discipline as
        _parse_friction. The independent model Data buffer keeps the 500 Hz
        computation off controller._data (the gravity FF owns that one)."""
        cfg = dict(cfg or {})
        self._iner_on = bool(cfg.get("enabled", False))
        self._iner_data = None
        self._iner_scale = 1.0
        self._iner_acc_clip = 4.0
        self._iner_tau_clip = np.full(self._n, 1.5, dtype=np.float64)
        if not self._iner_on:
            return
        need = ("scale", "acc_clip_rad_s2", "tau_clip_nm")
        missing = [k for k in need if cfg.get(k) is None]
        if missing:
            raise ValueError(
                "inertia_ff.enabled is true but these values are null: "
                + ", ".join(missing)
                + ". Fill all of them; null is not treated as 0.")
        sv, av = cfg["scale"], cfg["acc_clip_rad_s2"]
        for name, v in (("scale", sv), ("acc_clip_rad_s2", av)):
            if isinstance(v, bool) or not isinstance(v, (int, float)) \
                    or not math.isfinite(float(v)):
                raise ValueError(f"inertia_ff.{name} must be a finite number, got {v!r}")
        if not (0.0 < float(sv) <= 1.0):
            raise ValueError(f"inertia_ff.scale must be in (0, 1.0], got {sv!r}")
        if float(av) <= 0.0:
            raise ValueError(f"inertia_ff.acc_clip_rad_s2 must be > 0, got {av!r}")
        tv = cfg["tau_clip_nm"]
        if isinstance(tv, (int, float)) and not isinstance(tv, bool):
            if not math.isfinite(float(tv)) or float(tv) <= 0.0:
                raise ValueError(f"inertia_ff.tau_clip_nm must be positive finite, got {tv!r}")
            self._iner_tau_clip = np.full(self._n, float(tv), dtype=np.float64)
        else:
            seq = list(tv)
            if len(seq) != self._n:
                raise ValueError(
                    f"inertia_ff.tau_clip_nm 长度 {len(seq)} 与关节数 {self._n} 不一致")
            arr = np.empty(self._n, dtype=np.float64)
            for i, v in enumerate(seq):
                if isinstance(v, bool) or not isinstance(v, (int, float)) \
                        or not math.isfinite(float(v)) or float(v) <= 0.0:
                    raise ValueError(f"inertia_ff.tau_clip_nm[{i}]={v!r} 必须是正的有限数")
                arr[i] = float(v)
            self._iner_tau_clip = arr
        self._iner_scale = float(sv)
        self._iner_acc_clip = float(av)
        # Independent pinocchio Data — NEVER controller._data: the gravity
        # FF reads/writes that same buffer lock-free at 500 Hz. Offline
        # fake models without createData degrade to _iner_data=None -> the
        # compute path self-disables (zero extra torque).
        self._iner_data = (
            self._model.createData() if hasattr(self._model, "createData") else None)

    def _apply_payload(self, payload_cfg: Optional[dict], controller: Any) -> None:
        """20261125-03: inject wrist payload onto self._model and controller._model."""
        from utils.payload import apply_payload, parse_payload

        spec = parse_payload(payload_cfg)
        self._payload_spec = spec
        if spec is None:
            self._payload_info = {"applied": False}
            return
        info = apply_payload(self._model, spec)
        cm = getattr(controller, "_model", None)
        if cm is not None and cm is not self._model and hasattr(cm, "inertias"):
            apply_payload(cm, spec)
        self._payload_info = info
        com_mm = [v * 1000.0 for v in info["com_link6_m"]]
        print(
            f"[payload] {info['parent_joint']} +{spec.mass_kg * 1000.0:.0f} g "
            f"@ ({com_mm[0]:.0f},{com_mm[1]:.0f},{com_mm[2]:.0f}) mm "
            f"scale {info['scale']:.2f}"
        )

    def _compute_inertia_extra(
        self,
        qd_cmd: Optional[np.ndarray],
        qdd_cmd: Optional[np.ndarray],
    ) -> np.ndarray:
        """Inertial+Coriolis torque tau_iner = RNEA(q, qd_cmd, qdd_cmd) - g(q)
        on the MIT tau channel (2026-11-23 Phase-2 T3).

        Inputs are ONLY the SetpointStream's analytic command derivatives —
        differentiating measured pos/vel is forbidden (rs-06 firmware
        velocity quantization noise). Zero vector when the switch/data/
        accel stream is missing, when max|qdd| < 1e-6 (hold & constant-
        velocity segments cost nothing and add zero steady-state torque),
        or when no honest configuration is available — a lost-feedback tick
        falls back to the last commanded _q_target, NEVER a synthesized 0.0
        pose (AGENTS §4)."""
        n = self._n
        if (not getattr(self, "_iner_on", False)
                or getattr(self, "_iner_data", None) is None
                or qdd_cmd is None):
            return np.zeros(n, dtype=np.float64)
        a = np.asarray(qdd_cmd, dtype=np.float64)[:n]
        if a.shape[0] < n or not np.all(np.isfinite(a)) \
                or float(np.max(np.abs(a))) < 1e-6:
            return np.zeros(n, dtype=np.float64)
        c = self._controller
        q_ref = self._cached_arm_q(poll=False)
        if q_ref is None:
            q_ref = np.asarray(c._q_target[:n], dtype=np.float64)
            if q_ref.shape[0] != n or not np.all(np.isfinite(q_ref)):
                return np.zeros(n, dtype=np.float64)
        a_c = np.clip(a, -self._iner_acc_clip, self._iner_acc_clip)
        if qd_cmd is None:
            v = np.zeros(n, dtype=np.float64)
        else:
            v = np.asarray(qd_cmd, dtype=np.float64)[:n]
            if v.shape[0] < n or not np.all(np.isfinite(v)):
                v = np.zeros(n, dtype=np.float64)
            else:
                sm_cfg = getattr(self, "_smooth_cfg", None) or {}
                raw_vclip = sm_cfg.get("vel_ff_max", 1.5)
                try:
                    v_clip = float(raw_vclip)
                except (TypeError, ValueError):
                    v_clip = 1.5
                if not math.isfinite(v_clip) or v_clip <= 0.0:
                    v_clip = 1.5
                v = np.clip(v, -v_clip, v_clip)
        model = self._model
        q_pad = self._pad_q_for_model(model, q_ref, n)
        v_pad = np.zeros(model.nv, dtype=np.float64)
        v_pad[:n] = v
        a_pad = np.zeros(model.nv, dtype=np.float64)
        a_pad[:n] = a_c
        from reBotArm_control_py.dynamics import (
            compute_generalized_gravity, compute_inverse_dynamics)
        tau = (compute_inverse_dynamics(
                   model, q_pad, v_pad, a_pad, data=self._iner_data)[:n]
               - compute_generalized_gravity(
                   model, q_pad, self._iner_data)[:n])
        return np.clip(self._iner_scale * tau,
                       -self._iner_tau_clip, self._iner_tau_clip)

    def _j1_friction_extra(self, now: Optional[float] = None) -> None:
        """Fill _tau_ff_extra. Only J1, only while the smooth stream is
        moving that joint. Command speed 0, an idle stream, e-stop and
        teach never call this. Magnitude is clipped to fs_max.

        2026-11-22-06 T5 overshoot latch: when enabled, only inside the
        deceleration half (prog >= 0.5) does a measured J1 ahead of the
        command by > overshoot_latch_deg latch THIS stream.gen off —
        one-way (never re-arms within the gen, auto-clears on the next
        stream.load), so the assist cannot bounce 0 <-> +fs at 500 Hz."""
        self._tau_ff_extra[:] = 0.0
        st = self._stream
        if st is None or not st.active:
            return
        t_eval = time.perf_counter() if now is None else float(now)
        q_arr = getattr(st, "_Q", None)
        n_intervals = (
            max(len(q_arr) - 1, 1) if q_arr is not None else 1
        )
        prog = float(st.index(t_eval)) / float(n_intervals)
        qm = None
        qm_read = False
        # J1 keeps the legacy scalar path (friction_ff_offline_check sets
        # _fric_fc_pos/_fric_vs/... directly) — 20261124-04 T2 adds only
        # the tail-window latch_min_prog/latch_fade_s, whose defaults
        # (0.50/0.0) are bit-identical to the old hardcoded behaviour.
        qd = float(self._controller._qd_target[0])
        if qd != 0.0:
            w = 1.0
            if self._fric_overshoot_rad is not None:
                fade = float(getattr(self, "_fric_j1_latch_fade_s", 0.0))
                if self._fric_latched_gen == int(st.gen):
                    w = (0.0 if fade <= 0.0 else
                         min(1.0, max(0.0,
                                      1.0 - (t_eval - self._fric_j1_latch_t0) / fade)))
                elif prog >= float(getattr(self, "_fric_j1_latch_min_prog", 0.5)):
                    if not qm_read:
                        qm = self._cached_arm_q(poll=False)
                        qm_read = True
                    if qm is None:
                        pass  # 反馈缺失红线：不锁存、不合成 0.0，继续原前馈
                    else:
                        try:
                            lag_rad = (
                                float(self._controller._q_target[0])
                                - float(qm[0])
                            ) * (1.0 if qd > 0.0 else -1.0)
                        except Exception:
                            lag_rad = 0.0
                        if lag_rad < -float(self._fric_overshoot_rad):
                            self._fric_latched_gen = int(st.gen)
                            self._fric_j1_latch_t0 = float(t_eval)
                            w = 0.0 if fade <= 0.0 else 1.0
            fc = self._fric_fc_pos if qd > 0.0 else self._fric_fc_neg
            raw = self._fric_scale * fc * float(np.tanh(qd / self._fric_vs))
            cap = self._fric_fs
            if raw > cap:
                raw = cap
            elif raw < -cap:
                raw = -cap
            self._tau_ff_extra[0] = raw * w
        # 20261124-04 T2: J2..J6 structural axes (all disabled at merge —
        # identified constants land in a later task). Mirrors
        # RtLoopCore::axis_friction bit-for-bit.
        axes = getattr(self, "_fric_axes", None) or []
        for j in range(1, min(self._n, len(axes))):
            ax = axes[j]
            if not ax["enabled"]:
                continue
            qd = float(self._controller._qd_target[j])
            if qd == 0.0:
                continue
            w = 1.0
            if ax["overshoot_rad"] is not None:
                if ax["latched_gen"] == int(st.gen):
                    fade = float(ax["latch_fade_s"])
                    w = (0.0 if fade <= 0.0 else
                         min(1.0, max(0.0,
                                      1.0 - (t_eval - ax["latch_t0"]) / fade)))
                elif prog >= float(ax["latch_min_prog"]):
                    if not qm_read:
                        qm = self._cached_arm_q(poll=False)
                        qm_read = True
                    if qm is None:
                        pass  # 反馈缺失红线：不锁存、不合成 0.0，继续原前馈
                    else:
                        try:
                            lag_rad = (
                                float(self._controller._q_target[j])
                                - float(qm[j])
                            ) * (1.0 if qd > 0.0 else -1.0)
                        except Exception:
                            lag_rad = 0.0
                        if lag_rad < -float(ax["overshoot_rad"]):
                            ax["latched_gen"] = int(st.gen)
                            ax["latch_t0"] = float(t_eval)
                            w = 0.0 if float(ax["latch_fade_s"]) <= 0.0 else 1.0
            if w <= 0.0:
                continue
            fc = ax["fc_pos"] if qd > 0.0 else ax["fc_neg"]
            raw = ax["scale"] * fc * float(np.tanh(qd / ax["vs"]))
            cap = ax["fs"]
            if raw > cap:
                raw = cap
            elif raw < -cap:
                raw = -cap
            self._tau_ff_extra[j] = raw * w

    def _send_arm_frame(self, q: np.ndarray, qd: Optional[np.ndarray] = None,
                        tau_extra: Optional[np.ndarray] = None) -> None:
        """One MIT / posvel frame, same fields as RebotArmEndPose._loop_cb.

        tau_extra None leaves tau as gravity-only (the e-stop frame, and the
        frame the SDK callback sends). The gripper is not in this frame:
        gripper_tick sends it, and start() sets controller._has_gripper False
        so _loop_cb does not send a second gripper command.
        """
        c = self._controller
        if c._arm_control_mode == "mit":
            tau_ff = np.zeros(c._n)
            if c._use_gravity_ff:
                from reBotArm_control_py.dynamics import compute_generalized_gravity
                # Cached snapshot + one drain of the CAN receive queue —
                # get_positions() would SEND 6 feedback-request frames per
                # 500 Hz tick (it ignores request_feedback=False).
                q_now = self._cached_arm_q(poll=True)
                if q_now is None:
                    # 反馈丢失红线：不回退 0.0、不上总线要反馈——以最后
                    # 有效指令构型 _q_target[:_n] 保持重力前馈；连指令
                    # 快照都坏时直接丢掉本 tick 的前馈项（位置/速度保持
                    # 不受影响），绝不合成零构型重力。
                    q_last = np.asarray(c._q_target[: c._n], dtype=np.float64)
                    if q_last.shape[0] == c._n and np.all(np.isfinite(q_last)):
                        q_now = q_last
                if q_now is not None:
                    q_now = self._pad_q_for_model(c._model, q_now, c._n)
                    tau_ff = compute_generalized_gravity(c._model, q_now, c._data)[: c._n]
            if tau_extra is not None:
                tau_ff = np.asarray(tau_ff, dtype=np.float64) + np.asarray(tau_extra, dtype=np.float64)
            self._arm_group.send_mit(
                q, vel=(np.zeros(c._n) if qd is None else np.asarray(qd, dtype=np.float64)),
                kp=self._arm_group._mit_kp,
                kd=self._arm_group._mit_kd, tau=tau_ff,
            )
        else:
            vlim = c._vlim_override if c._vlim_override is not None else self._arm_group._pv_vlim
            self._arm_group.send_pos_vel(q, vlim=vlim)

    def _send_arm_estop(self, q: np.ndarray, qd: Optional[np.ndarray] = None,
                        qdd: Optional[np.ndarray] = None) -> None:
        """E-stop target, not controller._q_target (other threads may still
        be writing that). No friction term. 2026-11-23 Phase-2 T4: the
        inertia FF DOES pass through — an active braking torque from the
        estop's own analytic decel curve (never a motion assist)."""
        tau_extra = None
        if getattr(self, "_iner_on", False) and qdd is not None:
            tau_extra = self._compute_inertia_extra(qd, qdd)
        self._send_arm_frame(q, qd, tau_extra)

    def attach_teach_lock(self, teach_lock: Any) -> None:
        """Attach/detach a TeachLock session (utils.teach_lock).

        While the session reports ``active``, ``_loop_cb`` sends the session's
        MIT frame instead of the normal controller's; the gripper keeps running
        through ``gripper_tick``. The session is pure math — this method also
        wires the honest-feedback deep check (per-joint SDO 0x7019 cross-check)
        when the motors support it.
        """
        prev_tl = getattr(self, "_teach_lock", None)
        self._teach_lock = teach_lock
        # 20261124-01 T7: rt atomic mirrors wants_arm (the bridge polls it
        # anyway; this removes the lag for attach/detach after start()).
        rt = getattr(self, "_rt_core", None)
        if rt is not None:
            if getattr(rt, "native_owned_branch", False):
                # 20261209-03 T2: the C++ engine owns teach_active_ — never
                # write it here. Link the proxy + push the full per-session
                # config (hot-reconfigure is allowed even while running).
                if prev_tl is not None and prev_tl is not teach_lock:
                    try:
                        prev_tl._rt_core = None
                    except Exception:
                        pass
                if teach_lock is not None:
                    teach_lock._rt_core = rt
                    rt.configure_native_teach({
                        "hold_kp": np.asarray(teach_lock._hold_kp,
                                              dtype=np.float64),
                        "hold_kd": np.asarray(teach_lock._hold_kd,
                                              dtype=np.float64),
                        "comp_kp": np.asarray(teach_lock._comp_kp,
                                              dtype=np.float64),
                        "comp_kd": np.asarray(teach_lock._comp_kd,
                                              dtype=np.float64),
                        "mask": np.asarray(teach_lock._mask, dtype=bool),
                        "tau_scale": np.asarray(teach_lock._tau_scale,
                                                dtype=np.float64),
                        "joint_lo": None if teach_lock._joint_lo is None
                        else np.asarray(teach_lock._joint_lo,
                                        dtype=np.float64),
                        "joint_hi": None if teach_lock._joint_hi is None
                        else np.asarray(teach_lock._joint_hi,
                                        dtype=np.float64),
                        "ki": float(teach_lock._ki),
                        "integral_limit": float(teach_lock._integral_limit),
                        "transition_duration": float(
                            teach_lock._transition_duration),
                        "lin_release": float(teach_lock._lin_release),
                        "ang_release": float(teach_lock._ang_release),
                        "lin_lock": float(teach_lock._lin_lock),
                        "ang_lock": float(teach_lock._ang_lock),
                        "lock_settle_s": float(teach_lock._lock_settle_s),
                        "vel_filter_tau": float(teach_lock._vel_filter_tau),
                        "max_valid_sample_dt": float(teach_lock._max_sample_dt),
                        "integral_clamp_dt": float(
                            teach_lock._integral_clamp_dt),
                        "overspeed_rad_s": float(teach_lock._overspeed_rad_s),
                        "overspeed_sustain_s": float(
                            teach_lock._overspeed_sustain_s),
                        "always_follow": bool(teach_lock._always_follow),
                        "deep_check_period_ticks": int(
                            self._deep_check_cfg.get("period_ticks")
                            or teach_lock._deep_check_period),
                    })
            else:
                rt.set_teach_active(
                    bool(getattr(teach_lock, "wants_arm",
                                 getattr(teach_lock, "active", False)))
                    if teach_lock is not None else False)
        if teach_lock is None:
            return
        motors = [self._arm_group._mm[jc.name] for jc in self._arm_group._jcfgs]
        dc = self._deep_check_cfg
        timeout_ms = dc.get("timeout_ms")
        period = dc.get("period_ticks")
        if (
            timeout_ms is not None
            and period is not None
            and all(hasattr(m, "robstride_get_param_f32") for m in motors)
        ):
            timeout_ms = int(timeout_ms)
            teach_lock.set_deep_check_fn(
                lambda i: float(motors[i].robstride_get_param_f32(0x7019, timeout_ms))
            )
            set_period = getattr(teach_lock, "set_deep_check_period", None)
            if callable(set_period):
                set_period(int(period))
        else:
            teach_lock.set_deep_check_fn(None)

    def start(self) -> None:
        """Start the SDK arm controller and let this driver own the gripper."""
        if getattr(self._controller, "_running", False):
            return

        # Pre-power-on ABI probe: verify libmotor_abi.so + version BEFORE
        # arm.connect() or any enable() can power the motors.
        if self._rt_core is not None:
            from cpp_core import _rebot_cpp_core as C
            self._abi_so_path, _ = C.probe_motor_abi("0.5.6")

        self._controller._has_gripper = False
        self._arm.connect()
        self._gripper_motor = self._gripper_group._mm[self._gripper_name]
        if self._arm_group:
            # 20261124-01 T5: SeqLock proxies must be in place BEFORE
            # mode_mit so its _mit_kp/_mit_kd re-assignment (E3) commits
            # through the cmd slots instead of de-aliasing.
            rt = getattr(self, "_rt_core", None)
            if rt is not None:
                from utils.rt_state_proxy import install_rt_state_proxies
                install_rt_state_proxies(
                    self._arm, self._arm_group, self._controller, rt)
            if self._controller._arm_control_mode == "mit":
                self._arm_group.mode_mit(
                    kp=self._arm_group._mit_kp,
                    kd=self._arm_group._mit_kd,
                )
            else:
                self._arm_group.mode_pos_vel()
            self._arm_group.enable()

        self._gripper_group.mode_mit()
        self._gripper_group.enable()
        self._prime_arm_target()
        self._prime_gripper_state()
        if self._stream is not None:
            from utils.smooth_motion import deadline_control_loop, tune_runtime
            self._smooth_stats.update(tune_runtime(self._smooth_cfg))
            if bool(self._smooth_cfg.get("deadline_loop", True)):
                arm, rt, stats = self._arm, int(self._smooth_cfg.get("rt_priority", 0) or 0), self._smooth_stats
                # instance attribute: start_control_loop() targets self._control_loop_impl
                arm._control_loop_impl = lambda: deadline_control_loop(arm, rt, stats)
        if self._rt_core is not None:
            self._start_rt_loop()
        else:
            self._arm.start_control_loop(self._loop_cb)
        self._controller._running = True

    def _start_rt_loop(self) -> None:
        """rt_backend='cpp': hand the 500 Hz tick to RtLoopCore.

        ``arm._ctrl_thread`` points at the host thread so the upstream
        ``stop_control_loop()`` (``_running=False`` + join) keeps working
        — the bridge pushes the flag into the rt atomics and the native
        loop exits on its next deadline."""
        from cpp_core import _rebot_cpp_core as C
        from utils.rt_backend import RtEventBridge, owned_tick_factory

        rt = self._rt_core
        ag = self._arm_group

        def _ptr(o: Any) -> int:
            p = getattr(o, "_ptr", None)
            p = p.value if hasattr(p, "value") else p
            return int(p or 0)

        ctrls, seen = [], set()
        for jc in ag._jcfgs[: self._n]:
            p = _ptr(ag._cm[jc.vendor])
            if p and p not in seen:
                seen.add(p)
                ctrls.append(p)
        handles = [_ptr(ag._mm[jc.name]) for jc in ag._jcfgs[: self._n]]
        if not ctrls or any(h == 0 for h in handles):
            raise RuntimeError(
                "rt_backend='cpp': arm motor handles are not open yet "
                "(connect() must run before start())")
        rt.set_sink(C.AbiMotorSink(
            ctrls, handles, "0.5.6", getattr(self, "_abi_so_path", "")))
        rt.set_owned_branch_cb(owned_tick_factory(self, self._arm))
        rt.set_estop_attached(self._estop is not None)
        if self._estop is not None:
            try:
                self._estop._rt_core = rt
            except Exception:
                pass
            rt.set_estop_active(bool(self._estop.owns_arm))
            rt.set_estop_latched(bool(self._estop.latched))
        tl = self._teach_lock
        rt.set_teach_active(
            bool(getattr(tl, "wants_arm", getattr(tl, "active", False)))
            if tl is not None else False)
        if not hasattr(self._arm, "_rt_orig_disconnect"):
            orig_disc = getattr(self._arm, "disconnect", None)
            if callable(orig_disc):
                self._arm._rt_orig_disconnect = orig_disc

                def _guarded_disconnect(*a: Any, _drv: Any = self,
                                        _orig: Any = orig_disc, **kw: Any) -> Any:
                    _drv.stop_rt_strict()
                    return _orig(*a, **kw)

                self._arm.disconnect = _guarded_disconnect
        self._arm._running = True
        self._rt_bridge = RtEventBridge(
            rt, self, self._estop, tl,
            running_getter=lambda: self._arm._running)
        self._rt_bridge.start()
        self._rt_host = threading.Thread(target=rt.run_loop,
                                         name="rt-loop-core", daemon=True)
        self._rt_host.start()
        self._arm._ctrl_thread = self._rt_host

    def _loop_cb(self, r: Any, dt: float) -> None:
        tr = self._trace
        t0 = time.perf_counter() if (tr is not None and tr.enabled) else 0.0
        try:
            self._loop_cb_impl(r, dt)
        finally:
            if tr is not None and tr.enabled:
                tr.tick(time.perf_counter(), (time.perf_counter() - t0) * 1e3)

    def _loop_cb_impl(self, r: Any, dt: float) -> None:
        # Cleared every tick so a teach / e-stop sample does not keep the
        # previous motion's feedforward in the trace. Objects built without
        # __init__ (offline fakes) simply have no buffer.
        extra = getattr(self, "_tau_ff_extra", None)
        if extra is not None:
            extra[:] = 0.0
        tl = self._teach_lock
        es = self._estop
        if es is not None and tl is not None and es.latched:
            # E-STOP in teach: the session's own STIFFEN blend is the freeze;
            # no new teach may begin while latched.
            self._estop_hold_teach(tl)
        wants = getattr(tl, "wants_arm", tl.active if tl is not None else False)
        if tl is not None and wants:
            self._stream_drop()
            # Teach session owns the arm MIT frame (task book §1). Feedback is
            # pumped the same cheap way JointGroup.get_positions does it, then
            # the session validates it — it never sees a synthesized 0.0 pose.
            self._arm_group._poll_feedback()
            snaps = [
                self._arm_group._mm[jc.name].get_state()
                for jc in self._arm_group._jcfgs
            ]
            cmd = tl.tick(snaps, time.perf_counter(), dt)
            try:
                if cmd["status"] != "OFF":
                    # An OFF-status frame means the session had no valid
                    # feedback to even begin — sending its (zero) target
                    # mid-air is exactly what §2 forbids. The previous
                    # controller command holds for this 2 ms cycle.
                    self._arm_group.send_mit(
                        pos=cmd["pos"], vel=cmd["vel"],
                        kp=cmd["kp"], kd=cmd["kd"], tau=cmd["tau"],
                    )
            except Exception as e:
                tl.request_abort(f"send_mit 异常: {e}")
            q_hand = tl.take_handover()
            if q_hand is not None:
                # STIFFEN finished → hand the frozen pose back to the normal
                # controller so it holds exactly where the teach left it.
                self._controller._q_target[:] = q_hand[: self._n]
                self._controller._qd_target[:] = 0.0
            if es is not None:
                if es.latched:
                    self._estop_after_teach = True
                elif all(st is not None for st in snaps):
                    # hand-guided path = sampled MEASURED joints
                    es.record(np.array([float(st.pos) for st in snaps]), time.perf_counter(), measured=True)
        elif es is not None and es.owns_arm:
            self._stream_drop()
            if self._estop_after_teach:
                # start the freeze from the teach handover pose, at rest
                self._estop_after_teach = False
                es.forget_velocity()
            q_es = es.control_tick(self._controller._q_target, time.perf_counter())
            self._send_arm_estop(q_es, getattr(es, "qd_out", None),
                                 getattr(es, "qdd_out", None))
        else:
            now = time.perf_counter()
            st = self._stream
            if st is not None:
                st.tick(self._controller, now, float(self._smooth_cfg["vel_ff_gain"]),
                        float(self._smooth_cfg["vel_ff_max"]))
            if getattr(self, "_fric_on", False) or getattr(self, "_iner_on", False):
                c = self._controller
                self._tau_ff_extra[:] = 0.0
                if getattr(self, "_fric_on", False):
                    self._j1_friction_extra(now)
                if getattr(self, "_iner_on", False) and st is not None:
                    # Analytic qdd_cmd from the stream ONLY — never a
                    # measured-velocity derivative (T3 contract).
                    self._tau_ff_extra += self._compute_inertia_extra(
                        c._qd_target, getattr(st, "last_qdd", None))
                self._send_arm_frame(c._q_target, c._qd_target, self._tau_ff_extra)
            else:
                # Switch off: the SDK callback, unchanged.
                self._controller._loop_cb(r, dt)
            self._monitor_tick(now)
            if es is not None:
                es.record(self._controller._q_target, time.perf_counter())
        self.gripper_tick(dt)

    def _ensure_running(self) -> None:
        if not getattr(self._controller, "_running", False):
            raise RuntimeError("GraspDriver is not started; call grasp_driver.start() first")

    def _send_gripper_mit(
        self,
        pos: float,
        vel: float = 0.0,
        kp: float = 0.0,
        kd: float = 0.0,
        tau: float = 0.0,
    ) -> None:
        if self._grip_locked is not None:
            # locked: passive (no stiffness, light damping, no torque)
            pos, vel, kp, kd, tau = 0.0, 0.0, 0.0, min(kd, 0.3) if kd > 0 else 0.3, 0.0
        pos_cmd = float(np.clip(pos, self._open_lo, self._open_hi)) + self._grip_offset
        tau_cmd = float(np.clip(tau, -self._tau_max, self._tau_max))
        self._gripper_group.send_mit(
            np.array([pos_cmd], dtype=np.float64),
            vel=np.array([vel], dtype=np.float64),
            kp=np.array([kp], dtype=np.float64),
            kd=np.array([kd], dtype=np.float64),
            tau=np.array([tau_cmd], dtype=np.float64),
        )

    def _prime_arm_target(self) -> None:
        q_now = self._arm.get_state()[0][: self._n]
        self._stream_drop()
        self._controller._q_target[:] = q_now
        self._controller._qd_target[:] = 0.0

    def _prime_gripper_state(self, timeout: float = 1.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self._gripper_group._request_feedback()
            state = self._read_gripper_state_cached()
            if state is not None:
                pos0 = self._classify_gripper_start(state[0])
                with self._state_lock:
                    self._target_pos = pos0
                    self._contact_pos = pos0
                    self._state = self._STATE_IDLE
                    self._position_reached = True
                    self._grasp_result = None
                self._gripper_primed = True
                return
            time.sleep(0.02)

    def _classify_gripper_start(self, raw: float) -> float:
        """Start-up frame check. Returns the logical position."""
        win_lo, win_hi = self._grip_win_lo, self._grip_win_hi
        sp = self._open_sign * raw
        if win_lo <= sp <= win_hi:
            return raw
        if not self._grip_wrap_fix:
            print(f"[Gripper] !! pos={raw:+.3f} rad outside [0, {self._open_hi:.2f}] (raw frame, no correction)")
            return raw
        two_pi = 2.0 * np.pi
        k = round((raw - self._open_sign * 0.5 * (win_lo + win_hi)) / two_pi)
        res = raw - k * two_pi
        if k != 0 and win_lo <= self._open_sign * res <= win_hi:
            self._grip_offset = k * two_pi
            print(f"[Gripper] !! encoder reads {raw:+.3f} rad = {res:+.3f} rad + {k:+d}x2pi (one-turn wrap). "
                  f"Using {res:+.3f} rad; every command is shifted by {self._grip_offset:+.3f} rad so it "
                  "stays inside the calibrated range. Re-zero at the closed stop when convenient.")
            with self._state_lock:
                self._last_gripper_state = None
            return res
        self._lock_gripper(f"start position {raw:+.3f} rad is outside [0, {self._open_hi:.2f}] and is not a "
                           f"2pi wrap of it (nearest {res:+.3f} rad) — encoder zero drifted")
        return raw

    def _read_gripper_state_cached(self) -> Optional[tuple[float, float, float]]:
        if self._gripper_motor is None:
            self._gripper_state_fresh = False
            return self._last_gripper_state
        st = self._gripper_motor.get_state()
        if st is None:
            self._gripper_state_fresh = False
            return self._last_gripper_state
        pos = float(st.pos) - self._grip_offset
        if (self._grip_wrap_fix and self._grip_locked is None and self._gripper_primed
                and not (self._grip_win_lo - 0.45 <= self._open_sign * pos <= self._grip_win_hi + 0.35)):
            self._lock_gripper(f"gripper reading jumped to {float(st.pos):+.3f} rad raw "
                               f"({pos:+.3f} logical), outside the calibrated range")
        self._last_gripper_state = (pos, float(st.vel), float(st.torq))
        # 20261204-01: cache hardware temperature fields already present in
        # this very same MotorState read (zero extra CAN I/O).  Fake motors
        # without the attributes naturally degrade to None.
        try:
            t_mos = getattr(st, "t_mos", None)
            t_rotor = getattr(st, "t_rotor", None)
            self._last_gripper_temp_c = (
                None if t_mos is None else float(t_mos),
                None if t_rotor is None else float(t_rotor),
            )
        except Exception:
            self._last_gripper_temp_c = (None, None)
        self._gripper_state_fresh = True
        self._gripper_state_seq = int(getattr(self, "_gripper_state_seq", 0)) + 1
        return self._last_gripper_state

    def _lock_gripper(self, why: str) -> None:
        if self._grip_locked is None:
            self._grip_locked = why
            print(f"[Gripper] !!! LOCKED — {why}. The gripper will NOT move (passive). "
                  "Re-zero it at the closed stop with scripts/calib/measure_gripper_limit.py (z), then restart.")
        with self._state_lock:
            self._state = self._STATE_IDLE
            self._position_reached = True
            self._grip_cmd_pos = None

    def _gripper_ready_check(self) -> None:
        if self._grip_locked is not None:
            raise RuntimeError(f"gripper locked: {self._grip_locked}")

    @property
    def gripper_locked(self) -> Optional[str]:
        return self._grip_locked

    def _wait_gripper_state(self, timeout: float = 1.0) -> tuple[float, float, float]:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            state = self._read_gripper_state_cached()
            if state is not None:
                return state
            time.sleep(0.02)
        raise RuntimeError("Gripper feedback is not ready")

    def get_gripper_state(self) -> tuple[float, float, float]:
        state = self._read_gripper_state_cached()
        if state is None:
            raise RuntimeError("Gripper feedback is not ready")
        return state

    def _set_position_target_locked(self, target: float) -> float:
        if self._state != self._STATE_POSITION:
            self._grip_cmd_pos = None   # slew starts at the measured pos
        tgt = float(np.clip(target, self._open_lo, self._open_hi))
        # 20261130-04 T1: a repeat open_gripper(wait=False) for the SAME
        # already-reached target must not blink _position_reached — the
        # 2 ms False window would stall wait_gripper_open needlessly.
        same_arrived = (
            self._state == self._STATE_POSITION
            and abs(tgt - self._target_pos) < 1e-6
            and self._position_reached
        )
        self._target_pos = tgt
        self._state = self._STATE_POSITION
        self._position_reached = bool(same_arrived)
        self._grasp_result = None
        return tgt

    def _set_position_target(self, target: float) -> None:
        self._gripper_ready_check()
        with self._state_lock:
            self._set_position_target_locked(target)

    def _wait_until(self, predicate, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return True
            if self._estop is not None and self._estop.latched:
                break
            time.sleep(0.01)
        return predicate()

    def _position_done(self) -> bool:
        with self._state_lock:
            return self._position_reached

    def _grasp_done(self) -> bool:
        with self._state_lock:
            return self._grasp_result is not None

    def _teleop_angle_to_target(self, angle_rad: float) -> float:
        """Convert nonnegative teleop opening magnitude [0, angle_open] to the
        signed logical motor target used by this rig."""
        if isinstance(angle_rad, bool) or not isinstance(angle_rad, (int, float)) or not math.isfinite(float(angle_rad)):
            raise ValueError(f"teleop gripper angle must be finite, got {angle_rad!r}")
        travel = abs(float(self._angle_open))
        if travel <= 1e-9:
            raise ValueError("teleop gripper requires nonzero angle_open")
        a = float(angle_rad)
        if a < -1e-9 or a > travel + 1e-9:
            raise ValueError(f"teleop gripper angle must be in [0, {travel:.3f}] rad, got {angle_rad!r}")
        a = float(np.clip(a, 0.0, travel))
        target = float(self._angle_open) * (a / travel)
        return float(np.clip(target, self._open_lo, self._open_hi))

    def _is_teleop_holding_locked(self, pos_vel_torq: Optional[tuple[float, float, float]]) -> bool:
        """Lock-held impedance grasp test; caller must hold ``_state_lock``."""
        if self._state != self._STATE_TELEOP_IMPEDANCE or pos_vel_torq is None:
            return False
        try:
            pos = float(pos_vel_torq[0])
            target = float(self._target_pos)
        except Exception:
            return False
        if not (math.isfinite(pos) and math.isfinite(target)):
            return False
        # In opening-positive coordinates, pos-target means the object blocked
        # part of the commanded closing stroke while the impedance target keeps
        # applying a closing force.
        holding = bool(self._open_sign * (pos - target) > float(getattr(self, "_teleop_hold_err_rad", 0.15)))
        if holding and getattr(self, "_hold_anchor_pos", None) is None:
            # First confirmed clamp: anchor both measured position and target
            # so slip can be judged relative to THIS object's actual blocked
            # stroke rather than by a fixed 0.25 rad travel.
            self._hold_anchor_pos = pos
            self._hold_anchor_target = target
            self._hold_started_mono = time.monotonic()
            self._holding_slipped = False
            self._slip_candidate_count = 0
            self._slip_candidate_since_mono = None
        return holding

    def is_teleop_holding(self) -> bool:
        """Read-only True when teleop impedance mode is clamped on an object."""
        with self._state_lock:
            return bool(self._is_teleop_holding_locked(self._last_gripper_state))

    def set_gripper_teleop_angle_async(
        self,
        angle_rad: float,
        *,
        move_tau_limit_nm: float = 1.50,
        hold_tau_limit_nm: float = 0.80,
        kp: float = 4.0,
        kd: float = 0.20,
        hold_err_rad: float = 0.15,
        open_stall_ticks: int = 10,
        allow_release_holding: bool = False,
    ) -> Optional[float]:
        """Update the opt-in torque-limited impedance jaw target.

        Returns the signed logical motor target, or ``None`` when a legacy
        HOLDING/CLOSING grasp is protected.  All torque/gain parameters are
        validated before changing state so bad teleop configuration fails
        closed before powered motion.
        """
        self._ensure_running()
        self._estop_check()
        self._gripper_ready_check()
        vals = (move_tau_limit_nm, hold_tau_limit_nm, kp, kd, hold_err_rad)
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) for v in vals):
            raise ValueError("teleop impedance torque/gain parameters must be finite numbers")
        move_lim = float(move_tau_limit_nm)
        hold_lim = float(hold_tau_limit_nm)
        tau_cap = min(3.50, abs(float(self._tau_max)))
        if not (0.30 <= hold_lim <= move_lim <= tau_cap):
            raise ValueError(
                f"require 0.30 <= hold_tau_limit_nm <= move_tau_limit_nm <= {tau_cap:.2f}, "
                f"got hold={hold_tau_limit_nm!r}, move={move_tau_limit_nm!r}"
            )
        if not (0.1 <= float(kp) <= 15.0):
            raise ValueError(f"teleop gripper kp must be in [0.1, 15.0], got {kp!r}")
        if not (0.0 <= float(kd) <= 2.0):
            raise ValueError(f"teleop gripper kd must be in [0.0, 2.0], got {kd!r}")
        if not (0.01 <= float(hold_err_rad) <= 1.0):
            raise ValueError(f"teleop hold_err_rad must be in [0.01, 1.0], got {hold_err_rad!r}")
        if isinstance(open_stall_ticks, bool) or not isinstance(open_stall_ticks, int) or not (1 <= open_stall_ticks <= 100):
            raise ValueError(f"teleop open_stall_ticks must be int in [1, 100], got {open_stall_ticks!r}")
        target = self._teleop_angle_to_target(angle_rad)
        with self._state_lock:
            if (self._state in (self._STATE_HOLDING, self._STATE_CLOSING)
                    and not bool(allow_release_holding)):
                return None
            if bool(getattr(self, "_teleop_target_frozen", False)):
                # Stage-2 C++ lift owns the gripper.  The frozen target is a
                # hard write lock for stale VLA commands, not merely a hint.
                return None
            old_target = float(self._target_pos) if self._target_pos is not None else None
            self._teleop_move_tau_limit_nm = move_lim
            self._teleop_hold_tau_limit_nm = hold_lim
            self._teleop_kp = float(kp)
            self._teleop_kd = float(kd)
            self._teleop_hold_err_rad = float(hold_err_rad)
            self._teleop_open_stall_ticks = int(open_stall_ticks)
            if (self._state != self._STATE_TELEOP_IMPEDANCE
                    or self._open_sign * (target - float(self._target_pos)) < -1e-3):
                self._teleop_open_stall_count = 0
            if old_target is None or abs(float(target) - old_target) > 1e-9 or self._state != self._STATE_TELEOP_IMPEDANCE:
                self._hold_anchor_pos = None
                self._hold_anchor_target = None
                self._hold_started_mono = None
                self._holding_slipped = False
                self._slip_candidate_count = 0
                self._slip_candidate_since_mono = None
                self._empty_grasp_count = 0
            self._target_pos = target
            self._state = self._STATE_TELEOP_IMPEDANCE
            self._position_reached = False
            self._grasp_result = None
            self._grip_cmd_pos = None
            return float(target)

    def _dynamic_slip_drop_rad_locked(
        self,
        *,
        slip_min_rad: float = 0.06,
        slip_drop_rad_cap: float = 0.25,
        slip_rel_ratio: float = 0.60,
    ) -> float:
        anchor = getattr(self, "_hold_anchor_pos", None)
        anchor_target = getattr(self, "_hold_anchor_target", None)
        if anchor is None or anchor_target is None:
            return float(slip_drop_rad_cap)
        blocked_stroke = max(0.0, float(self._open_sign) * (float(anchor) - float(anchor_target)))
        return float(max(slip_min_rad, min(slip_drop_rad_cap, slip_rel_ratio * blocked_stroke)))

    def _teleop_at_hard_stop_locked(self, pos: float) -> bool:
        hard_stop = getattr(self, "_hard_stop_angle", 0.0)
        return bool(self._open_sign * float(pos) < self._open_sign * float(hard_stop))

    def _update_teleop_slip_locked(self, pos_vel_torq: Optional[tuple[float, float, float]]) -> None:
        """Read-only dynamic slip detector for teleop impedance holding.

        This updates only instrumentation metadata.  It is deliberately not
        part of the MIT torque calculation and never acts on stale feedback.
        """
        if self._state != self._STATE_TELEOP_IMPEDANCE or pos_vel_torq is None:
            return
        # Ensure 500 Hz gripper_tick automatically latches the clamp anchor as
        # soon as holding engages, even if callers do not poll is_teleop_holding().
        self._is_teleop_holding_locked(pos_vel_torq)
        anchor = getattr(self, "_hold_anchor_pos", None)
        if anchor is None or bool(getattr(self, "_holding_slipped", False)):
            return
        if not bool(getattr(self, "_gripper_state_fresh", False)):
            return
        seq = int(getattr(self, "_gripper_state_seq", 0))
        if seq > 0:
            if seq == int(getattr(self, "_slip_last_seq", -1)):
                return
            self._slip_last_seq = seq
        pos = float(pos_vel_torq[0])
        drop = max(0.0, float(self._open_sign) * (float(anchor) - pos))
        eff_drop = self._dynamic_slip_drop_rad_locked()
        at_hard_stop = self._teleop_at_hard_stop_locked(pos)
        if drop >= eff_drop or at_hard_stop:
            self._slip_candidate_count = int(getattr(self, "_slip_candidate_count", 0)) + 1
            now = time.monotonic()
            if getattr(self, "_slip_candidate_since_mono", None) is None:
                self._slip_candidate_since_mono = now
            persistent = (now - float(self._slip_candidate_since_mono)) >= 0.04
            if self._slip_candidate_count >= 3 and persistent:
                self._holding_slipped = True
        else:
            self._slip_candidate_count = 0
            self._slip_candidate_since_mono = None

    def check_holding_slip(self) -> dict[str, Any]:
        """Read-only dynamic slip verdict for the post-lift grasp check.

        Legacy positional HOLDING cannot support this test: with its low clamp
        torque the jaw travels only about 0.06 rad after a drop, far below any
        safe slip threshold.  It therefore reports supported=False instead of
        a misleading slipped=False.
        """
        with self._state_lock:
            pos_vel_torq = self._last_gripper_state
            pos = None if pos_vel_torq is None else float(pos_vel_torq[0])
            at_hard_stop = bool(pos is not None and self._teleop_at_hard_stop_locked(pos))
            if self._state == self._STATE_HOLDING:
                return {
                    "supported": False,
                    "reason": "legacy_holding_low_travel_unsupported",
                    "slipped": None,
                    "at_hard_stop": at_hard_stop,
                    "holding": bool(self._grasp_result),
                    "eff_drop_rad": None,
                }
            if self._state != self._STATE_TELEOP_IMPEDANCE:
                return {
                    "supported": False,
                    "reason": f"state_{self._state}_unsupported",
                    "slipped": None,
                    "at_hard_stop": at_hard_stop,
                    "holding": False,
                    "eff_drop_rad": None,
                }
            anchor = getattr(self, "_hold_anchor_pos", None)
            return {
                "supported": bool(anchor is not None),
                "reason": "ok" if anchor is not None else "no_confirmed_teleop_hold_anchor",
                "slipped": bool(getattr(self, "_holding_slipped", False)),
                "at_hard_stop": at_hard_stop,
                "holding": self._is_teleop_holding_locked(pos_vel_torq),
                "eff_drop_rad": self._dynamic_slip_drop_rad_locked(),
                "anchor_pos": anchor,
                "anchor_target": getattr(self, "_hold_anchor_target", None),
                "candidate_count": int(getattr(self, "_slip_candidate_count", 0)),
            }

    def check_teleop_empty_grasp(self, *, empty_margin_rad: float = 0.12) -> dict[str, Any]:
        """Read-only post-close empty-grasp verdict for impedance mode.

        Empty means the jaw is near the closing hard stop and was not blocked
        by the hold error margin.  The caller may poll this method; only fresh
        feedback increments the three-frame persistence counter.
        """
        if isinstance(empty_margin_rad, bool) or not math.isfinite(float(empty_margin_rad)) or float(empty_margin_rad) <= 0.0:
            raise ValueError("empty_margin_rad must be positive finite")
        with self._state_lock:
            pos_vel_torq = self._last_gripper_state
            if self._state != self._STATE_TELEOP_IMPEDANCE or pos_vel_torq is None:
                self._empty_grasp_count = 0
                return {"empty_grasp": False, "supported": False, "reason": "not_teleop_impedance_or_no_feedback", "count": 0}
            pos = float(pos_vel_torq[0])
            target = float(self._target_pos)
            hard_stop = float(getattr(self, "_hard_stop_angle", 0.0))
            near_stop = bool(self._open_sign * (pos - hard_stop) <= float(empty_margin_rad))
            unblocked = bool(self._open_sign * (pos - target) < float(getattr(self, "_teleop_hold_err_rad", 0.15)))
            fresh = bool(getattr(self, "_gripper_state_fresh", False))
            seq = int(getattr(self, "_gripper_state_seq", 0))
            last_seq = int(getattr(self, "_empty_grasp_last_seq", -1))
            new_frame = fresh and (seq == 0 or seq != last_seq)
            if new_frame:
                if seq > 0:
                    self._empty_grasp_last_seq = seq
                if near_stop and unblocked:
                    self._empty_grasp_count = int(getattr(self, "_empty_grasp_count", 0)) + 1
                else:
                    self._empty_grasp_count = 0
            count = int(getattr(self, "_empty_grasp_count", 0))
            return {
                "empty_grasp": bool(count >= 3),
                "supported": True,
                "near_hard_stop": near_stop,
                "unblocked": unblocked,
                "fresh": fresh,
                "count": count,
                "pos": pos,
                "target": target,
            }

    def freeze_teleop_gripper_target(self, frozen: bool = True) -> Optional[float]:
        """Freeze/unfreeze the teleop impedance target without emitting I/O."""
        with self._state_lock:
            self._teleop_target_frozen = bool(frozen)
            if frozen:
                return None if self._target_pos is None else float(self._target_pos)
            return None

    def get_holding_thermal_status(
        self,
        *,
        warn_c: float = 60.0,
        critical_c: float = 72.0,
        fallback_warn_s: float = 20.0,
        fallback_critical_s: float = 45.0,
    ) -> dict[str, Any]:
        """Hardware-temperature-first gripper thermal protection verdict."""
        vals = (warn_c, critical_c, fallback_warn_s, fallback_critical_s)
        if any(isinstance(v, bool) or not math.isfinite(float(v)) for v in vals):
            raise ValueError("thermal thresholds must be finite numbers")
        if not float(warn_c) < float(critical_c) or not float(fallback_warn_s) < float(fallback_critical_s):
            raise ValueError("thermal warn thresholds must be below critical thresholds")
        with self._state_lock:
            holding = bool(
                self._state == self._STATE_HOLDING
                or (self._state == self._STATE_TELEOP_IMPEDANCE and self._is_teleop_holding_locked(self._last_gripper_state))
            )
            temps = getattr(self, "_last_gripper_temp_c", (None, None))
            t_mos, t_rotor = (temps if isinstance(temps, (tuple, list)) and len(temps) == 2 else (None, None))
            started = getattr(self, "_hold_started_mono", None)
            duration = 0.0 if started is None else max(0.0, time.monotonic() - float(started))
        level = "ok"
        source = "none"
        if t_mos is not None or t_rotor is not None:
            source = "t_mos" if t_mos is not None else "t_rotor"
            worst = max(float(t_mos) if t_mos is not None else -math.inf,
                        float(t_rotor) if t_rotor is not None else -math.inf)
            if worst >= float(critical_c):
                level = "critical"
            elif worst >= float(warn_c):
                level = "warn"
        elif holding:
            source = "duration_fallback"
            if duration >= float(fallback_critical_s):
                level = "critical"
            elif duration >= float(fallback_warn_s):
                level = "warn"
        return {
            "holding": bool(holding),
            "level": level,
            "source": source,
            "t_mos_c": t_mos,
            "t_rotor_c": t_rotor,
            "hold_duration_s": float(duration),
        }

    def gripper_tick(self, dt: float = 0.0) -> None:
        pos_vel_torq = self._read_gripper_state_cached()
        with self._state_lock:
            state = self._state
            target = self._target_pos
            command: Optional[tuple[float, float, float, float, float]] = None
            # Instrumentation-only update; it cannot alter the command tuple
            # selected by the state machine below.
            if state == self._STATE_TELEOP_IMPEDANCE:
                self._update_teleop_slip_locked(pos_vel_torq)

            if state == self._STATE_POSITION:
                tgt = float(np.clip(target, self._open_lo, self._open_hi))
                cp = self._grip_cmd_pos
                if cp is None:
                    cp = float(np.clip(pos_vel_torq[0], self._open_lo, self._open_hi)) if pos_vel_torq is not None else tgt
                dt_eff = max(float(dt), 0.0)
                step = self._grip_rate * dt_eff
                delta = float(np.clip(tgt - cp, -step, step)) if step > 0 else (tgt - cp)
                cp = cp + delta
                # 20261130-04 T1 (open_vel_ff): MIT velocity feed-forward on
                # the ramped position command kills the ~0.6 rad servo lag
                # that stalled early arrivals; the tick the command lands on
                # tgt (or dt==0, or feature off, or a bare __new__ test
                # driver) vel_cmd drops back to 0.0 for a kd-braked stop.
                vel_cmd = 0.0
                if (bool(getattr(self, "_open_vel_ff", False))
                        and dt_eff > 1e-6 and abs(tgt - cp) > 1e-6):
                    vel_cmd = delta / dt_eff
                self._grip_cmd_pos = cp
                command = (cp, vel_cmd, self._kp_move, self._kd_move, 0.0)
                if pos_vel_torq is not None and abs(pos_vel_torq[0] - tgt) < self._arrive_tol:
                    self._position_reached = True

            elif state == self._STATE_CLOSING:
                self._grip_cmd_pos = None
                command = (0.0, 0.0, 0.0, self._kd_close, self._close_torque)
                if pos_vel_torq is not None:
                    pos, vel, torq = pos_vel_torq
                    self._contact_pos = pos
                    moved = abs(pos - self._start_pos) >= self._startup_dist
                    at_hard_stop = self._open_sign * pos < self._open_sign * self._hard_stop_angle
                    if moved and at_hard_stop:
                        # empty grasp keeps FIRST priority — the contact
                        # estimator is not consulted on this branch.
                        self._target_pos = 0.0
                        self._state = self._STATE_POSITION
                        self._position_reached = False
                        self._grasp_result = False
                        command = (0.0, 0.0, self._kp_move, self._kd_move, 0.0)
                    elif self._closing_contact(pos, vel, torq, float(dt), moved):
                        self._target_pos = pos   # latest RAW pos, not a filtered value
                        self._state = self._STATE_HOLDING
                        self._grasp_result = True
                        self._hold_started_mono = time.monotonic()
                        command = (pos, 0.0,
                                   getattr(self, "_kp_hold", self._kp_move),
                                   getattr(self, "_kd_hold", self._kd_move),
                                   self._hold_torque)

            elif state == self._STATE_HOLDING:
                self._grip_cmd_pos = None
                command = (self._target_pos, 0.0,
                           getattr(self, "_kp_hold", self._kp_move),
                           getattr(self, "_kd_hold", self._kd_move),
                           self._hold_torque)

            elif state == self._STATE_TELEOP_IMPEDANCE:
                self._grip_cmd_pos = None
                if pos_vel_torq is None:
                    # No feedback: never synthesize position or torque.  A
                    # light damping-only frame is the least-actuating safe output.
                    command = (0.0, 0.0, 0.0, 0.25, 0.0)
                else:
                    pos, vel, _torq = pos_vel_torq
                    vel_abs = abs(float(vel))
                    tau_lim = (float(getattr(self, "_teleop_move_tau_limit_nm", 1.50))
                               if vel_abs >= 0.25 else
                               float(getattr(self, "_teleop_hold_tau_limit_nm", 0.80)))
                    err = float(target) - float(pos)
                    kp_t = float(getattr(self, "_teleop_kp", 4.0))
                    kd_t = float(getattr(self, "_teleop_kd", 0.20))
                    opening_blocked = bool(
                        self._open_sign * err > float(getattr(self, "_teleop_hold_err_rad", 0.15))
                        and vel_abs < 0.25
                    )
                    if opening_blocked:
                        self._teleop_open_stall_count = int(getattr(self, "_teleop_open_stall_count", 0)) + 1
                    else:
                        self._teleop_open_stall_count = 0
                    tau_raw = kp_t * err - kd_t * float(vel)
                    tau_cmd = float(np.clip(tau_raw, -tau_lim, tau_lim))
                    if self._teleop_open_stall_count >= int(getattr(self, "_teleop_open_stall_ticks", 10)):
                        # Opening against a hard stop: zero opening torque completely.
                        if self._open_sign * tau_cmd > 0.0:
                            tau_cmd = 0.0
                    # Pure Python-side torque-limited impedance (kp=0 on motor so
                    # delivered torque is strictly bounded by tau_lim).
                    command = (0.0, 0.0, 0.0, min(kd_t, 0.25), tau_cmd)
            if self._grip_locked is not None:
                command = (0.0, 0.0, 0.0, 0.3, 0.0)   # passive

        if command is not None:
            pos, vel, kp, kd, tau = command
            self._send_gripper_mit(pos, vel=vel, kp=kp, kd=kd, tau=tau)

    def _closing_contact(self, pos: float, vel: float, torq: float, dt: float, moved: bool) -> bool:
        """CLOSING contact verdict by contact.mode:

        off    — official rule only: moved and |firmware vel| < _stall_vel.
        shadow — old rule decides; the estimator runs beside it and
                 disagreements / stale episodes are printed for the Layer-0
                 log (raw (t,pos,torq) series come from motion_trace).
        on     — GripperContactEstimator decides (fresh-sample horizon
                 speed vs free-close baseline; stall on dead feedback goes
                 "unknown", never "contact").
        An estimator exception prints once and permanently falls back to
        the old rule — it can never raise into the control loop.
        """
        old_hit = bool(moved and abs(vel) < self._stall_vel)
        est = getattr(self, "_contact_est", None)
        if est is None:
            return old_hit
        new_hit = False
        try:
            verdict = est.update(pos, torq, dt, bool(getattr(self, "_gripper_state_fresh", False)))
            new_hit = verdict == "contact"
        except Exception as e:   # noqa: BLE001 — degrade, never raise into the loop
            print(f"[Gripper] contact estimator disabled after error: {e} — using stall-vel rule")
            self._contact_est = None
            return old_hit
        if getattr(self, "_contact_mode", "off") == "on":
            return new_hit
        # shadow: old rule governs; log when the new signal disagrees or
        # reports a bit-frozen episode — that IS the calibration data.
        if new_hit != old_hit or verdict == "unknown":
            print(f"[Gripper] contact shadow: verdict={verdict!r} old_hit={old_hit} "
                  f"t={est.t_accum:.3f}s pos={pos:+.4f} v_h={est.v_rad_s:.4f} "
                  f"v_free={est.v_free_rad_s:.3f} vel={vel:+.4f} torq_ratio={est.torq_ratio:.3f} "
                  f"stale={est.stale_s:.3f}s armed={est.armed_via}")
        return old_hit

    def opening_to_angle(self, distance_m: float) -> float:
        """Map requested jaw opening ``distance_m`` linearly to motor target angle (rad)."""
        d = float(np.clip(distance_m, 0.0, self.MAX_DISTANCE_M))
        raw_target = (d / self.MAX_DISTANCE_M) * self._angle_open
        return float(np.clip(raw_target, self._open_lo, self._open_hi))

    def set_gripper_opening_async(self, distance_m: float, *, allow_release_holding: bool = False) -> Optional[float]:
        """Continuous visual-servo jaw opening write (20261202-03).

        Returns the commanded motor angle, or ``None`` when the safety gate
        refuses the write.  HOLDING/CLOSING is never implicitly converted back
        to POSITION — that would be a mid-air release.
        """
        self._ensure_running()
        self._estop_check()
        self._gripper_ready_check()
        target = self.opening_to_angle(float(distance_m))
        with self._state_lock:
            teleop_locked = self._is_teleop_holding_locked(getattr(self, "_last_gripper_state", None))
            if ((self._state in (self._STATE_HOLDING, self._STATE_CLOSING) or teleop_locked)
                    and not bool(allow_release_holding)):
                return None
            return float(self._set_position_target_locked(target))

    def open_gripper(
        self,
        distance_m: float = GRIPPER_MAX_DISTANCE_M,
        timeout: float = 3.0,
        wait: bool = True,
        *,
        allow_release_teleop_holding: bool = False,
    ) -> None:
        self._ensure_running()
        self._estop_check()
        lock = getattr(self, "_state_lock", None)
        if lock is None:
            teleop_locked = False
        else:
            with lock:
                teleop_locked = self._is_teleop_holding_locked(getattr(self, "_last_gripper_state", None))
        if teleop_locked and not bool(allow_release_teleop_holding):
            raise RuntimeError("refuse to release teleop-impedance held object mid-air")
        d = float(np.clip(distance_m, 0.0, self.MAX_DISTANCE_M))
        target = self.opening_to_angle(d)
        print(
            f"[Gripper] open distance_m={d:.4f} commanded_angle={target:+.4f} rad "
            "(linear approx against angle_open; uncalibrated)"
        )

        lock2 = getattr(self, "_state_lock", None)
        if lock2 is not None:
            with lock2:
                # An explicit open is the sanctioned seated-release path and
                # therefore clears the Stage-2 freeze/write lock.
                self._teleop_target_frozen = False
                self._hold_anchor_pos = None
                self._hold_anchor_target = None
                self._hold_started_mono = None
                self._holding_slipped = False
                self._slip_candidate_count = 0
                self._slip_candidate_since_mono = None
                self._empty_grasp_count = 0
        self._set_position_target(target)
        if wait:
            self._wait_until(self._position_done, timeout)
            self._estop_check()

    def wait_gripper_open(self, timeout: float = 3.0) -> bool:
        """Block until the POSITION-state target is reached (or ``timeout``).

        Companion to ``open_gripper(..., wait=False)`` (20261130-04 T2): the
        caller dispatches the open early, flies the outbound leg in parallel,
        then gates on this before visual servo / close. An already-arrived
        (or non-position) state returns True in ~0 ms; ``False`` means the
        wait timed out — the caller's close path stays protected regardless.
        EStopAbort propagates (latched e-stop also breaks the wait loop).
        """
        self._ensure_running()
        self._estop_check()
        with self._state_lock:
            if self._state != self._STATE_POSITION or self._position_reached:
                return True
        ok = bool(self._wait_until(self._position_done, timeout))
        self._estop_check()
        return ok

    def grasp(self, force: Optional[float] = None, timeout: float = 5.0) -> bool:
        self._ensure_running()
        self._estop_check()
        self._gripper_ready_check()
        start_pos, _, _ = self._wait_gripper_state()
        hold_torque = self._close_sign * float(
            np.clip(abs(force if force is not None else self._default_force), 0.05, self._tau_max)
        )
        with self._state_lock:
            self._start_pos = start_pos
            self._contact_pos = start_pos
            self._target_pos = 0.0
            self._hold_torque = hold_torque
            self._state = self._STATE_CLOSING
            self._position_reached = False
            self._grasp_result = None
            self._teleop_target_frozen = False
            self._hold_anchor_pos = None
            self._hold_anchor_target = None
            self._hold_started_mono = None
            self._holding_slipped = False
            self._slip_candidate_count = 0
            self._slip_candidate_since_mono = None
            self._empty_grasp_count = 0
            est = getattr(self, "_contact_est", None)
            if est is not None:
                try:
                    est.reset(start_pos, self._open_sign, self._hard_stop_angle)
                except Exception as e:   # noqa: BLE001 — same degrade rule as the tick path
                    print(f"[Gripper] contact estimator disabled after reset error: {e} — using stall-vel rule")
                    self._contact_est = None

        if not self._wait_until(self._grasp_done, timeout):
            # e-stop mid-close: keep the force close running (keeps holding)
            self._estop_check()
            with self._state_lock:
                if self._grasp_result is None:
                    self._target_pos = self._contact_pos
                    self._state = self._STATE_POSITION
                    self._position_reached = False
                    self._grasp_result = False

        with self._state_lock:
            return bool(self._grasp_result)

    def release_gripper(self, timeout: float = 4.0) -> None:
        self._ensure_running()
        self._estop_check()
        self.open_gripper(timeout=min(2.0, timeout))
        self._estop_check()
        self._set_position_target(0.0)
        self._wait_until(self._position_done, timeout)
        self._estop_check()

    def rest_gripper(self, timeout: float = 3.0) -> None:
        """Park the jaw closed — called after --stop returns ready so the
        jaw does not hang open (official close-to-rest semantics)."""
        self._ensure_running()
        self._estop_check()
        self._set_position_target(0.0)
        self._wait_until(self._position_done, timeout)
        self._estop_check()

    def get_tcp_pose(self) -> np.ndarray:
        # Main/UI thread path: read the snapshots the 500 Hz loop already
        # pumps — poll=False so this thread never touches the CAN bus.
        # Only a cold cache (control loop not running / minimal stub) falls
        # back to the SDK get_state call.
        q_arm = self._cached_arm_q(poll=False)
        if q_arm is None:
            q_arm = self._arm.get_state(request_feedback=False)[0][: self._n]
        q = self._pad_q_for_model(self._model, q_arm, self._n)
        pos, rot, _ = self._compute_fk(self._model, q)
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = rot
        T[:3, 3] = pos
        return T

    def get_gripper_position(self) -> Optional[float]:
        """Return latest cached jaw position (rad) without CAN I/O, or ``None``."""
        try:
            with self._state_lock:
                gs = self._last_gripper_state
            if gs is not None:
                val = float(gs[0])
                if math.isfinite(val):
                    return val
        except Exception:
            pass
        return None

    def get_gripper_snapshot(self) -> dict[str, Any]:
        """Return read-only cached gripper telemetry with zero CAN bus polling."""
        pos: Optional[float] = None
        vel: Optional[float] = None
        torq: Optional[float] = None
        target_pos: Optional[float] = None
        state = ""
        fresh = False
        try:
            with self._state_lock:
                gs = self._last_gripper_state
                tgt = self._target_pos
                st = self._state
                fr = self._gripper_state_fresh
            if gs is not None:
                p0, v0, t0 = float(gs[0]), float(gs[1]), float(gs[2])
                pos = p0 if math.isfinite(p0) else None
                vel = v0 if math.isfinite(v0) else None
                torq = t0 if math.isfinite(t0) else None
            if tgt is not None:
                tf = float(tgt)
                target_pos = tf if math.isfinite(tf) else None
            state = str(st or "")
            fresh = bool(fr)
        except Exception:
            pass
        return {
            "pos": pos,
            "vel": vel,
            "torq": torq,
            "target_pos": target_pos,
            "state": state,
            "fresh": fresh,
        }
