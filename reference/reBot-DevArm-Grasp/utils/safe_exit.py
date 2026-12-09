"""Shared lift → ready → measured-path → folded-rest → verified poweroff.

Moved from ``scripts/main.py`` (original names stay importable there):
``_wait_motion``, ``_move_ready``, ``_estop_exit_hold``, ``_feasible_lift6d``,
``_lift_ik_check``. ``safe_exit`` is the sequenced wrapper used by the
main/grasp/set/touch scripts. Official ``safe_home`` / ``end`` are not
modified — and are NOT called here: ``end()`` unconditionally disconnects,
which is exactly the mid-air power-cut this module exists to prevent.

Threading contract (hard rule):
  * The 500 Hz control thread is the ONLY writer of ``controller._q_target``
    while ``controller._smooth_stream`` exists. This (exit) thread loads
    trajectories with ``SetpointStream.load`` and waits with
    ``wait_gen_end``; it writes ``_q_target`` directly ONLY when the stream
    is absent (then it is the sole writer) or when holding after the
    stream was cut/cleared.
  * This thread never calls ``request_feedback`` / ``_poll_feedback`` /
    SDO reads — all feedback comes from the cached ``get_state()``
    snapshots the control loop already pumps.

Failure contract: any validation failure holds the arm at the last valid
measured pose and enters ``_wait_operator_poweroff`` — never a blind
power cut, never a synthesized 0.0 target.
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from utils.estop import EStopAbort, check_active as _estop_check, get_active as _estop_get
from utils.lift_path import (
    FADE_S,
    POSITION_LIMIT_RAD,
    TEACH_REST_ZERO_RAD,
    TICK_S,
    dedupe_poses,
    landed_supported,
    load_lift_path,
    plan_fold_descent,
    rest_is_folded,
    segment_duration,
    smooth,
    span,
)
from utils.smooth_motion import _mj


# Tests patch ``scripts.main._wait_motion``. ``_move_ready`` is defined here,
# so main.py binds this hook to a lookup of that name (call-time).
_wait_motion_impl: Optional[Callable[..., None]] = None

# Optional UI keepalive (installed by scripts/main.py only while a G grasp
# is executing — None elsewhere keeps every wait byte-identical). The pump
# throttles its own OpenCV event pumping, so callers can invoke it at every
# 20 ms poll; the stage hook receives _trace_mark segment names. Both stay
# camera-free: nothing here may decode frames or steal the 500 Hz loop's
# GIL mid-motion (cam_gil_probe.py evidence, AGENTS §2).
_ui_pump_hook: Optional[Callable[[], None]] = None
_ui_stage_hook: Optional[Callable[[str], None]] = None


def _pump_ui() -> None:
    if _ui_pump_hook is not None:
        _ui_pump_hook()


def _wait_motion(controller: Any, duration: float, extra: float = 0.6) -> None:
    thread = getattr(controller, "_send_thread", None)
    if _ui_pump_hook is None:
        if thread is not None and thread.is_alive():
            thread.join(timeout=duration + extra + 2.0)
        else:
            time.sleep(duration + extra)
        _estop_check()  # e-stop during the wait → unwind (no-op otherwise)
        return
    # Hooked wait (G in progress): same deadlines, sliced into <=80 ms
    # chunks so the window pump + E-key e-stop stay live — never touches
    # the camera or re-renders.
    _pump_ui()
    if thread is not None and thread.is_alive():
        deadline = time.monotonic() + duration + extra + 2.0
        while thread.is_alive() and time.monotonic() < deadline:
            thread.join(timeout=0.08)
            _estop_check()
            _pump_ui()
    else:
        rem = float(duration) + float(extra)
        while rem > 0.0:
            step = min(0.08, rem)
            t0 = time.monotonic()
            time.sleep(step)
            # monotonic advance also covers a mocked-to-no-op time.sleep —
            # rem always strictly decreases, the wait cannot spin forever.
            rem -= max(step, time.monotonic() - t0)
            _estop_check()
            _pump_ui()
    _estop_check()


def _call_wait_motion(controller: Any, duration: float, extra: float = 0.6) -> None:
    fn = _wait_motion_impl if _wait_motion_impl is not None else _wait_motion
    fn(controller, duration, extra)


def _watched_wait_motion(
    controller: Any,
    duration: float,
    wd: Optional[Callable[[], Optional[str]]],
    stream: Any,
    stop_s: float,
    label: str,
) -> Optional[str]:
    """``_wait_motion`` with the joint-leg watchdog polled during the wait —
    the exit path's move_to_traj legs (lift / ready) used to run completely
    unmonitored (S2). Same gates as ``_make_watchdog``; on failure the
    stream is decelerated and the reason returned. ``wd=None`` keeps the
    legacy plain wait for non-exit callers."""
    if wd is None:
        _call_wait_motion(controller, duration)
        return None
    thread = getattr(controller, "_send_thread", None)
    wait_until = time.monotonic() + float(duration) + 0.6   # _wait_motion's sleep bound
    hard_deadline = wait_until + 2.0                        # same headroom as join(+2.0)
    while True:
        _pump_ui()
        if thread is not None:
            if not thread.is_alive():
                break
        elif time.monotonic() >= wait_until:
            break
        if time.monotonic() >= hard_deadline:
            reason = wd()
            if reason is not None:
                if stream is not None:
                    _cut_and_wait(stream, stop_s)
                return f"{label} {reason}"
            if stream is not None:
                _cut_and_wait(stream, stop_s)
            return f"{label} 超时未完成"
        reason = wd()
        if reason is not None:
            if stream is not None:
                _cut_and_wait(stream, stop_s)
            return f"{label} {reason}"
        _estop_check()  # e-stop during the wait → unwind (no-op otherwise)
        _pump_ui()
        time.sleep(0.02)
    _estop_check()
    return None if wd is None else wd()


def _move_ready(
    controller: Any,
    ready_cfg: dict[str, Any],
    watch: Optional[Callable[[], Optional[str]]] = None,
    stop_s: float = 0.15,
) -> Optional[str]:
    """Cartesian move to ready -> failure reason or None.

    Non-watch callers get the legacy best-effort semantics (a failed
    plan_safe_duration silently keeps the nominal duration, a failed
    move_to_traj only skips the rest-mark). With a watchdog (the shutdown
    path) every failure is returned instead so the caller can hold and ask
    the operator — S3: proceeding to the joint-space home leg from an
    unverified position was the unsafe part, and an uncheckable
    plan_safe_duration is no longer allowed to silently fall back to a
    fixed duration for a far-range exit move."""
    nominal_dur = float(ready_cfg.get("duration", 3.0))
    duration = nominal_dur
    if hasattr(controller, "_model") and getattr(controller, "_running", False):
        calc_failed = None
        try:
            from utils.base_frame_grasp import make_controller_ik_check
            from utils.smooth_motion import plan_safe_duration
            from utils.transforms import pose6d_to_mat4
            from reBotArm_control_py.kinematics.forward_kinematics import compute_fk
            from reBotArm_control_py.kinematics.robot_model import pad_q_for_model

            rebotarm = getattr(controller, "rebotarm", None)
            if rebotarm is not None and hasattr(rebotarm, "get_state"):
                q_seed = np.asarray(rebotarm.get_state(request_feedback=False)[0][: controller._n], dtype=np.float64)
            elif hasattr(controller, "get_joint_positions"):
                q_seed = np.asarray(controller.get_joint_positions(), dtype=np.float64)[: controller._n]
            else:
                q_seed = None

            if q_seed is not None:
                q_padded = pad_q_for_model(controller._model, q_seed, controller._n)
                T_start = compute_fk(controller._model, q_padded)[2]
                rx_goal = float(ready_cfg.get("x", 0.25))
                ry_goal = float(ready_cfg.get("y", 0.0))
                rz_goal = float(ready_cfg.get("z", 0.35))
                rroll_goal = float(ready_cfg.get("roll", 0.0))
                rpitch_goal = float(ready_cfg.get("pitch", 1.2))
                ryaw_goal = float(ready_cfg.get("yaw", 0.0))
                T_goal = pose6d_to_mat4(rx_goal, ry_goal, rz_goal, rroll_goal, rpitch_goal, ryaw_goal)
                # Match _lift_ik_check's 5 deg margin so a post-lift pose in
                # [5, 10) deg margin (e.g. J4=-82.9 deg) never fails sample 0.
                ik_check = make_controller_ik_check(controller, min_joint_margin_rad=math.radians(5.0))
                max_jvel = float(ready_cfg.get("max_joint_vel", 0.9))
                calc_dur, info = plan_safe_duration(ik_check, q_seed, T_start, T_goal, nominal_s=nominal_dur, max_joint_vel=max_jvel)
                if calc_dur is None:
                    calc_failed = "速度校验不可行"
                else:
                    duration = calc_dur
                    if info.get("extended"):
                        print(f"[Motion] 归位移动延长 {info['nominal_duration_s']:.1f}→{info['duration_s']:.1f} s（{info['worst_joint_name']} 预测峰值 {info['max_joint_vel_nominal']:.2f}→{info['max_joint_vel_final']:.2f} rad/s）")
        except Exception as exc:
            calc_failed = f"速度校验异常 {exc}"
        if calc_failed is not None and watch is not None:
            return f"plan_safe_duration 失败（{calc_failed}）"
    ok = controller.move_to_traj(
        x=float(ready_cfg.get("x", 0.25)),
        y=float(ready_cfg.get("y", 0.0)),
        z=float(ready_cfg.get("z", 0.35)),
        roll=float(ready_cfg.get("roll", 0.0)),
        pitch=float(ready_cfg.get("pitch", 1.2)),
        yaw=float(ready_cfg.get("yaw", 0.0)),
        duration=duration,
    )
    if not ok and watch is not None:
        return "move_to_traj 规划 IK 失败"
    if watch is not None:
        reason = _watched_wait_motion(
            controller, duration, watch,
            getattr(controller, "_smooth_stream", None), stop_s, "[ready]",
        )
        if reason is not None:
            return reason
    else:
        _call_wait_motion(controller, duration)
    es = _estop_get()
    th = getattr(controller, "_send_thread", None)
    if es is not None and ok and not (th is not None and th.is_alive()):
        es.mark_rest(controller._q_target)  # 静止位 = ready pose: e-stop retrace target
    return None if ok else "move_to_traj 规划 IK 失败"


def _estop_exit_hold(es: Any, controller: Any, prompt: bool = True) -> bool:
    """E-stop latched while shutting down: wait the retrace out, hand the
    end pose back to the controller, unlatch.

    Returns True when the shutdown may continue (Enter, or ``prompt`` off);
    False when the operator takes over manually (Ctrl-C / EOF / dead
    console) — the caller must then go to ``_wait_operator_poweroff``
    instead of quitting and leaving the arm on motor-timeout protection."""
    print("[E-STOP] during shutdown — waiting for the slow retrace ... (Ctrl-C = stop waiting, hold here)")
    try:
        es.wait_finished()
    except KeyboardInterrupt:
        es.force_finish("Ctrl-C during shutdown")
    stream = getattr(controller, "_smooth_stream", None)
    if stream is not None:
        try:
            # the aborted descent stays loaded while latched (the estop
            # branch owns every frame); drop it before unlatch or the
            # normal branch would resume it for a tick after release.
            stream.clear()
        except Exception:
            pass
    rep = es.release(controller)
    print(f"[E-STOP] arm holding at {rep.get('end_kind')}")
    if not prompt:
        return True
    try:
        input("[E-STOP] Enter=继续正常归位断电；Ctrl-C=我来托住，改走人工确认断电 ")
        return True
    except (EOFError, KeyboardInterrupt):
        print()
        return False


def _feasible_lift6d(
    ik_check: Any,
    q_seed: np.ndarray,
    pose6d: tuple[float, ...],
    max_lift_m: float,
    min_lift_m: float = 0.02,
    step_m: float = 0.01,
    *,
    allow_pullback: bool = False,
    pre6d: Optional[tuple[float, ...]] = None,
    pullback_min_dz_m: float = 0.03,
) -> Optional[tuple[float, ...]]:
    """Straight-up (+base z) lift above pose6d, orientation unchanged. Tries
    dz = max_lift_m down to min_lift_m in step_m decrements and returns the
    first pose ik_check accepts; when ``allow_pullback=True`` and straight-up
    lift fails (e.g. far-reach outer workspace boundary), falls back to a
    small radial-inward pullback + vertical lift or retract along ``pre6d``."""
    from utils.transforms import pose6d_to_mat4

    for i in range(int(round((max_lift_m - min_lift_m) / step_m)) + 1):
        dz = round(max_lift_m - i * step_m, 6)
        T = pose6d_to_mat4(*pose6d)
        T[2, 3] += dz
        if ik_check(T, q_seed) is not None:
            return (pose6d[0], pose6d[1], pose6d[2] + dz, pose6d[3], pose6d[4], pose6d[5])

    if not allow_pullback:
        return None

    def _check_segment(cand6d: tuple[float, ...]) -> bool:
        mid6d = (
            0.5 * (float(pose6d[0]) + float(cand6d[0])),
            0.5 * (float(pose6d[1]) + float(cand6d[1])),
            0.5 * (float(pose6d[2]) + float(cand6d[2])),
            float(pose6d[3]),
            float(pose6d[4]),
            float(pose6d[5]),
        )
        q_mid = ik_check(pose6d_to_mat4(*mid6d), q_seed)
        if q_mid is None:
            return False
        return ik_check(pose6d_to_mat4(*cand6d), q_mid) is not None

    r_xy = math.hypot(float(pose6d[0]), float(pose6d[1]))
    if r_xy > 0.05:
        ux = float(pose6d[0]) / r_xy
        uy = float(pose6d[1]) / r_xy
        dz_cap = max(float(max_lift_m), 0.06)
        for dr_m, dz_m in (
            (0.015, 0.040),
            (0.015, 0.030),
            (0.025, 0.050),
            (0.025, 0.035),
            (0.040, 0.060),
            (0.040, 0.040),
        ):
            dz = min(dz_m, dz_cap)
            if dz < float(pullback_min_dz_m) or dr_m >= r_xy - 0.05:
                continue
            cand = (
                float(pose6d[0]) - dr_m * ux,
                float(pose6d[1]) - dr_m * uy,
                float(pose6d[2]) + dz,
                float(pose6d[3]),
                float(pose6d[4]),
                float(pose6d[5]),
            )
            if _check_segment(cand):
                return cand

    if pre6d is not None and (float(pre6d[2]) - float(pose6d[2])) >= float(pullback_min_dz_m):
        for frac in (0.5, 0.75, 1.0):
            nx = float(pose6d[0]) + frac * (float(pre6d[0]) - float(pose6d[0]))
            ny = float(pose6d[1]) + frac * (float(pre6d[1]) - float(pose6d[1]))
            nz = float(pose6d[2]) + frac * (float(pre6d[2]) - float(pose6d[2]))
            if nz - float(pose6d[2]) < float(pullback_min_dz_m):
                continue
            ori = (float(pre6d[3]), float(pre6d[4]), float(pre6d[5])) if frac >= 1.0 else (
                float(pose6d[3]), float(pose6d[4]), float(pose6d[5])
            )
            cand = (nx, ny, nz, ori[0], ori[1], ori[2])
            if _check_segment(cand):
                return cand

    return None


def _lift_ik_check(controller: Any) -> Optional[tuple[Any, np.ndarray]]:
    """(ik_check, q_now) for straight-up lift feasibility — None on fakes
    without a pinocchio model. The 5° joint-limit margin matches the teach
    guard's 接近限位 <5° warning; the default 10° would cap lifts at ~2 cm."""
    from utils.base_frame_grasp import make_controller_ik_check

    if not hasattr(controller, "_model"):
        return None
    q_now = np.asarray(
        controller.rebotarm.get_state(request_feedback=False)[0][: controller._n],
        dtype=np.float64,
    )
    return make_controller_ik_check(controller, min_joint_margin_rad=math.radians(5.0)), q_now


def _arm_snaps(grasp_driver: Any) -> tuple[Optional[list[Any]], Optional[tuple[str, ...]]]:
    """Cached per-motor states, like GraspDriver._loop_cb_impl reads for
    TeachLock._validate — but WITHOUT ``_poll_feedback()``: this thread must
    not put frames on the CAN bus."""
    group = getattr(grasp_driver, "_arm_group", None)
    if group is None:
        return None, None
    names = tuple(jc.name for jc in group._jcfgs)
    snaps = [group._mm[jc.name].get_state() for jc in group._jcfgs]
    return snaps, names


FEEDBACK_LIMIT_MARGIN_RAD = math.radians(30.0)
"""Slack added around the URDF position limits when sanity-checking
feedback. Same magnitude as the 30 deg no-blind-move gate: a reading past
the physical travel by this much is a decoding fault, not a pose."""


def _joint_feedback_limits(controller: Any, estop: Any) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """Per-joint feedback validity bounds (lo, hi): the estop's URDF limits
    when it carries them, else the controller model's. None → callers fall
    back to the coarse POSITION_LIMIT_RAD garbage bound (offline fakes)."""
    lo = getattr(estop, "lo", None)
    hi = getattr(estop, "hi", None)
    if lo is not None and hi is not None:
        return np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)
    model = getattr(controller, "_model", None)
    if model is not None:
        try:
            n = int(getattr(controller, "_n", 6))
            return (np.asarray(model.lowerPositionLimit[:n], dtype=np.float64),
                    np.asarray(model.upperPositionLimit[:n], dtype=np.float64))
        except Exception:
            pass
    return None


def _pos_in_limits(pos: float, i: int, limits: Optional[tuple[np.ndarray, np.ndarray]]) -> bool:
    if limits is None:
        return abs(pos) <= POSITION_LIMIT_RAD
    lo, hi = limits
    return float(lo[i]) - FEEDBACK_LIMIT_MARGIN_RAD <= pos <= float(hi[i]) + FEEDBACK_LIMIT_MARGIN_RAD


def _measured_q(grasp_driver: Any, estop: Any = None) -> tuple[Optional[np.ndarray], Optional[str]]:
    """Measured arm joints from cached snapshots -> (q, None) or (None, why).

    Rejects everything the tag's ``read_feedback``/TeachLock gates reject:
    missing snapshot, non-finite or out-of-range angle, nonzero status_code.
    NEVER synthesizes a 0.0 pose — a None means 'unknown', not 'at rest'.
    """
    snaps, names = _arm_snaps(grasp_driver)
    if snaps is None:
        return None, "无 arm group（无法读取关节反馈）"
    limits = _joint_feedback_limits(getattr(grasp_driver, "_controller", None), estop)
    for st, nm in zip(snaps, names):
        if st is None:
            return None, f"{nm} 无反馈"
    for i, (st, nm) in enumerate(zip(snaps, names)):
        if int(getattr(st, "status_code", 0)) != 0:
            return None, f"{nm} 故障 0x{int(getattr(st, 'status_code', 0)):X}"
        pos = float(getattr(st, "pos", float("nan")))
        if not math.isfinite(pos) or not _pos_in_limits(pos, i, limits):
            return None, f"{nm} 反馈角度无效"
    return np.array([float(st.pos) for st in snaps], dtype=np.float64), None


def _update_ready_cfg_for_j1(
    j1_rad: float,
    orig_j2_j6: Any,
    model: Any,
    n_joints: int,
    ready_cfg: dict[str, Any],
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """用给定 J1 角度 + 原始 J2-J6 做 FK，更新 ready_cfg 的 xyz/rpy。"""
    from utils.teach_lock import TeachKinematics
    from utils.transforms import rotation_matrix_to_euler_zyx

    orig_arr = np.asarray(orig_j2_j6, dtype=np.float64)
    if len(orig_arr) == 5:
        j2_6 = orig_arr
    elif len(orig_arr) >= 6:
        j2_6 = orig_arr[1:6]
    else:
        raise ValueError(f"orig_j2_j6 must have at least 5 elements, got shape {orig_arr.shape}")

    q_new_ready = np.array([float(j1_rad), j2_6[0], j2_6[1], j2_6[2], j2_6[3], j2_6[4]], dtype=np.float64)
    kin = TeachKinematics.for_arm(model, n_joints)
    p, R = kin.fk(q_new_ready)
    rpy = rotation_matrix_to_euler_zyx(R)
    new_x, new_y, new_z = float(p[0]), float(p[1]), float(p[2])
    new_r, new_p, new_yaw = float(rpy[0]), float(rpy[1]), float(rpy[2])

    ready_cfg.update(
        x=new_x,
        y=new_y,
        z=new_z,
        roll=new_r,
        pitch=new_p,
        yaw=new_yaw,
        j1_rad=float(j1_rad),
    )
    override_data = {
        "xyz": [new_x, new_y, new_z],
        "rpy": [new_r, new_p, new_yaw],
        "j1_rad": float(j1_rad),
        "j1_deg": float(math.degrees(j1_rad)),
        "ready_cfg": dict(ready_cfg),
    }
    log(
        f"[Free-J1] 新 ready 位姿已更新: xyz=({new_x:.4f}, {new_y:.4f}, {new_z:.4f}) m, "
        f"J1={math.degrees(j1_rad):.2f}° ({j1_rad:.4f} rad)"
    )
    return override_data


def _last_valid_q(controller: Any, session: Any = None) -> Optional[np.ndarray]:
    """Last measured/frozen joints — never JointGroup's 0.0 fallback."""
    for obj, attr in (
        (session, "_last_valid_q"),
        (session, "_q_freeze"),
        (controller, "_q_target"),
    ):
        if obj is None:
            continue
        q = getattr(obj, attr, None)
        if q is not None:
            return np.asarray(q, dtype=np.float64).copy()
    return None


def wait_teach_handover(
    session: Any,
    grasp_driver: Any,
    controller: Any,
) -> None:
    """Wait for TeachLock OFF + handover, then detach.

    Same deadline as ``scripts/main.py`` (``transition_duration + 1.5 s``,
    currently the teach ``finally`` around line 1054). On timeout, write the last valid
    measured joints into ``controller._q_target`` before detaching so the
    normal loop cannot chase an old target.
    """
    if session is None or grasp_driver is None:
        return
    if getattr(session, "active", False):
        deadline = time.monotonic() + float(getattr(session, "_transition_duration", 0.5)) + 1.5
        while session.active and time.monotonic() < deadline:
            time.sleep(0.02)
    timed_out = bool(getattr(session, "active", False))
    q_hand = None
    take = getattr(session, "take_handover", None)
    if callable(take):
        q_hand = take()
    n = int(getattr(controller, "_n", 6)) if controller is not None else 6
    if q_hand is not None and controller is not None:
        controller._q_target[:] = np.asarray(q_hand, dtype=np.float64)[:n]
        if getattr(controller, "_qd_target", None) is not None:
            controller._qd_target[:] = 0.0
    elif timed_out and controller is not None:
        q = _last_valid_q(controller, session)
        if q is not None:
            controller._q_target[:] = q[:n]
            if getattr(controller, "_qd_target", None) is not None:
                controller._qd_target[:] = 0.0
            print("[Teach] 交接超时：已把目标设为最后有效实测位姿，不追旧目标")
    grasp_driver.attach_teach_lock(None)


def dump_motion_trace(grasp_driver: Any, path: Any) -> Optional[Path]:
    tr = getattr(grasp_driver, "_trace", None) if grasp_driver is not None else None
    if tr is None or not getattr(tr, "enabled", False):
        return None
    p = tr.dump(path)
    if p is not None:
        tr.mark("idle")
        print(f"[Trace] {p}")
    return p


# ---------------------------------------------------------------------------
# measured-path descent + verified poweroff
# ---------------------------------------------------------------------------

def _lift_path_file(cfg: dict[str, Any]) -> Path:
    """robot.lift_path — resolved relative to default.yaml's directory
    (PROJECT_ROOT/config), with PROJECT_ROOT as fallback."""
    lp = ((cfg or {}).get("robot") or {}).get("lift_path")
    if not lp:
        raise ValueError("robot.lift_path 未配置 —— 拒绝盲动回落")
    p = Path(str(lp)).expanduser()
    if p.is_absolute():
        return p
    root = Path(__file__).resolve().parents[1]
    cand = root / "config" / p
    if cand.is_file():
        return cand
    return root / p


def _load_lift_cfg(cfg: dict[str, Any]) -> tuple[np.ndarray, list, np.ndarray]:
    rest, points, home = load_lift_path(_lift_path_file(cfg))
    return np.asarray(rest, dtype=np.float64), points, np.asarray(home, dtype=np.float64)


def _exit_clearance_planner(controller: Any, cfg: dict[str, Any]) -> Optional[Any]:
    """ArmPlanner on the controller's own pinocchio model for the ready→home
    leg (S4): the ~60° J1 swing is a joint-space interpolation that used to
    run with NO body/table clearance check. Reuses ik_candidates'
    check_points (finger tips, wrist housing, link5/6 — the same frames and
    the same body_clearance_m the grasp planner verifies against).
    None when the model cannot be built — the caller then skips, loudly."""
    model = getattr(controller, "_model", None)
    if model is None:
        return None
    try:
        from utils.ik_candidates import ArmPlanner, FingerGeom, MotionLimits
        from utils.camera_utils import load_hand_eye

        root = Path(__file__).resolve().parents[1]
        gcfg = (((cfg or {}).get("grasp_pipeline") or {}).get("grasp") or {})
        # 2026-11-23 Phase-3 T3: ik_candidates lives UNDER grasp in
        # default.yaml (grasp_pipeline.grasp.ik_candidates); reading the
        # top level always gave {} so half_thickness fell back to 0.010 m
        # instead of the configured 0.008 m (1.82 mm of phantom clearance).
        ikc = dict(
            gcfg.get("ik_candidates")
            or ((cfg or {}).get("grasp_pipeline") or {}).get("ik_candidates")
            or {}
        )
        mcfg = dict(ikc.get("motion") or {})
        lim = MotionLimits()
        for k, v in mcfg.items():
            if hasattr(lim, k) and v is not None and k not in ("joint_staging", "approach_method"):
                setattr(lim, k, float(v))
        lim.finger_clearance_m = float(gcfg.get("fingertip_clearance_m", lim.finger_clearance_m))
        _fht = ikc.get("finger_half_thickness_m")
        if _fht is None:
            _fht = (gcfg.get("attitude_select") or {}).get(
                "finger_half_thickness_m")
        if _fht is None:
            _fht = 0.008
        finger = FingerGeom(
            half_span_m=float(gcfg.get("finger_half_span_m", 0.04)),
            beyond_tcp_m=float(gcfg.get("fingertip_beyond_tcp_m", 0.0)),
            finger_len_m=float(ikc.get("finger_len_m", 0.042)),
            half_thickness_m=float(_fht),
        )
        table_z = float(gcfg.get("table_z_m", 0.0))
        cam_type = str(((cfg or {}).get("camera") or {}).get("type", "")).lower()
        T_he = None
        try:
            T_he, _mode = load_hand_eye(root, cam_type)
        except Exception:
            T_he = None
        return ArmPlanner(T_he, lim, finger, lambda x, y: table_z,
                          model=model, n=int(getattr(controller, "_n", 6)))
    except Exception as exc:
        print(f"[Exit] 间隙校验器构建失败：{exc}——ready→home 将无间隙校验")
        return None


def _home_leg_clearance(
    planner: Any,
    q_from: np.ndarray,
    q_to: np.ndarray,
    *,
    step_rad: float = math.radians(2.0),
) -> Optional[str]:
    """Joint-space sweep check for the ready→home leg: every interpolated
    sample keeps finger tips ≥ finger_clearance_m and wrist/housing/link5-6
    ≥ body_clearance_m above the configured table plane. Returns a failure
    string or None — this is the S4 check the J1 swing never had."""
    q_from = np.asarray(q_from, dtype=np.float64)
    q_to = np.asarray(q_to, dtype=np.float64)
    n_samples = max(2, int(math.ceil(float(np.max(np.abs(q_to - q_from))) / step_rad)) + 1)
    mins: dict[str, float] = {}
    for t in np.linspace(0.0, 1.0, n_samples):
        c = planner.check_points(q_from + (q_to - q_from) * float(t))
        for k, v in c.items():
            mins[k] = min(mins.get(k, float("inf")), float(v))
    lim = planner.lim
    if mins.get("finger", float("inf")) < lim.finger_clearance_m:
        return (f"指尖最低点距桌面 {mins['finger'] * 1000:.1f} mm < "
                f"{lim.finger_clearance_m * 1000:.0f} mm")
    if mins.get("body", float("inf")) < lim.body_clearance_m:
        return (f"腕部/壳体最低点距桌面 {mins['body'] * 1000:.1f} mm < "
                f"{lim.body_clearance_m * 1000:.0f} mm")
    cam = mins.get("camera")
    if cam is not None and cam < lim.body_clearance_m:
        return (f"相机最低点距桌面 {cam * 1000:.1f} mm < "
                f"{lim.body_clearance_m * 1000:.0f} mm")
    return None


def _make_watchdog(
    controller: Any,
    grasp_driver: Any,
    estop: Any,
    track_err_rad: float,
    track_hold_s: float,
    stream: Any = None,
) -> Callable[[], Optional[str]]:
    """Leg watchdog -> failure reason or None. Same reject list as the spec:
    missing/invalid snapshot, nonzero status_code, latched e-stop, TeachLock
    still owning MIT frames, foreign _q_target writer, sustained tracking
    error (estop.monitor.track_err_deg / track_hold_s — same numbers the
    runtime monitor uses)."""
    n = int(getattr(controller, "_n", 6))
    limits = _joint_feedback_limits(controller, estop)
    state: dict[str, Any] = {"bad_since": None}

    def wd() -> Optional[str]:
        if estop is not None and getattr(estop, "latched", False):
            # not a hold-able failure: the estop branch owns every frame and
            # is flying a retrace — unwind so safe_exit can await it and
            # retry/operator-handoff instead of prompting for a mid-air cut.
            raise EStopAbort("急停锁存")
        tl = getattr(grasp_driver, "_teach_lock", None)
        if tl is not None and getattr(tl, "wants_arm", getattr(tl, "active", False)):
            return "TeachLock 仍持有 arm"
        lq = getattr(stream, "last_q", None) if stream is not None else None
        if lq is not None:
            qt = np.asarray(controller._q_target[:n], dtype=np.float64)
            # tick's (qt := q ; last_q := qt) write pair is not atomic — the
            # async reader can see one tick of slew (~vel*dt <= ~1e-3 rad at
            # our speeds). A foreign writer shows up well beyond that, and is
            # also caught by the stream's own last_q divergence check.
            if float(np.max(np.abs(qt - lq))) > 5e-3:
                return "_q_target 被 stream 以外的写者修改"
        snaps, names = _arm_snaps(grasp_driver)
        if snaps is None:
            return None  # no arm group (offline fakes) — feedback gates N/A
        for st, nm in zip(snaps, names):
            if st is None:
                return f"{nm} 无反馈"
        for i, (st, nm) in enumerate(zip(snaps, names)):
            if int(getattr(st, "status_code", 0)) != 0:
                return f"{nm} 故障 0x{int(getattr(st, 'status_code', 0)):X}"
            pos = float(getattr(st, "pos", float("nan")))
            if not math.isfinite(pos) or not _pos_in_limits(pos, i, limits):
                return f"{nm} 反馈角度无效"
        q_meas = np.array([float(st.pos) for st in snaps], dtype=np.float64)
        err = float(np.max(np.abs(np.asarray(controller._q_target[:n], dtype=np.float64) - q_meas[:n])))
        if err > track_err_rad:
            if state["bad_since"] is None:
                state["bad_since"] = time.monotonic()
            elif time.monotonic() - state["bad_since"] >= track_hold_s:
                return f"跟踪误差 {math.degrees(err):.1f}° 超过 {math.degrees(track_err_rad):.0f}° 持续 {track_hold_s:.2f}s"
        else:
            state["bad_since"] = None
        return None

    return wd


def _minjerk_traj(qa: np.ndarray, qb: np.ndarray, dur_s: float, dt: float = 0.01) -> np.ndarray:
    steps = max(2, int(math.ceil(float(dur_s) / dt)) + 1)
    s = np.linspace(0.0, 1.0, steps)
    return qa[None, :] + (qb - qa)[None, :] * _mj(s)[:, None]


def _cut_and_wait(stream: Any, stop_s: float) -> None:
    """Smooth-decel the loaded trajectory, wait for the cut to finish so the
    control thread stops writing _q_target before we touch it."""
    try:
        stream.cut(time.perf_counter(), float(stop_s))
    except Exception:
        return
    try:
        stream.wait_gen_end(stream.gen, float(stop_s) + 1.0)
    except Exception:
        pass


def _stream_path(
    stream: Any,
    Q: np.ndarray,
    wd: Callable[[], Optional[str]],
    stop_s: float,
    label: str,
    V: Optional[np.ndarray] = None,
    A: Optional[np.ndarray] = None,
    gen_update_hook: Optional[Callable[[Any, int], Any]] = None,
) -> Optional[str]:
    """Precomputed trajectory streamed through SetpointStream — the control
    thread writes _q_target; we only wait + watch. Failure → cut → reason.
    ``V``/``A`` carry the C++ planner's closed-form derivatives straight
    into stream.load (20261124-04 T3 — no np.gradient on native paths)."""
    dur_s = (len(Q) - 1) * 0.01
    gen = stream.load(np.asarray(Q, dtype=np.float64), 0.01, t0=time.perf_counter() + 0.002,
                      V=None if V is None else np.asarray(V, dtype=np.float64),
                      A=None if A is None else np.asarray(A, dtype=np.float64))
    deadline = time.monotonic() + float(dur_s) + max(3.0, 0.5 * float(dur_s))
    active_gen = int(gen)
    armed_gen: Optional[int] = None
    follow_swap = False
    while True:
        _pump_ui()
        if gen_update_hook is not None:
            try:
                res_hook = gen_update_hook(stream, active_gen)
                if isinstance(res_hook, bool):
                    follow_swap = follow_swap or res_hook
                elif isinstance(res_hook, (int, np.integer)) and int(res_hook) >= 0:
                    armed_gen = int(res_hook)
                    follow_swap = True
            except Exception:
                pass
        if (follow_swap and int(stream.gen) != active_gen
                and bool(getattr(stream, "active", False))):
            if armed_gen is None or int(stream.gen) == armed_gen:
                active_gen = int(stream.gen)
                rem_s = max(0.0, float(stream.end_time()) - time.perf_counter())
                deadline = max(deadline, time.monotonic() + rem_s + 3.0)
        if stream.wait_gen_end(active_gen, 0.02):
            cur_gen = int(stream.gen)
            cur_done = int(getattr(stream, "done_gen", -2))
            if follow_swap:
                # Timed swap promoted gen2 during wait_gen_end(gen1): adopt
                # gen2 and keep waiting instead of falsely aborting.
                if (cur_gen != active_gen
                        and bool(getattr(stream, "active", False))
                        and (armed_gen is None or cur_gen == armed_gen)):
                    active_gen = cur_gen
                    rem_s = max(0.0, float(stream.end_time()) - time.perf_counter())
                    deadline = max(deadline, time.monotonic() + rem_s + 3.0)
                    continue
                if armed_gen is not None and cur_done == armed_gen:
                    active_gen = armed_gen
            break
        if time.monotonic() > deadline:
            reason = wd()   # an e-stop drops the stream first (driver-side
            if reason is not None:          # _stream_drop) — classify via the
                _cut_and_wait(stream, stop_s)   # watchdog before blaming the leg
                return f"{label} {reason}"
            _cut_and_wait(stream, stop_s)
            return f"{label} 超时未完成"
        reason = wd()
        if reason is not None:
            _cut_and_wait(stream, stop_s)
            return f"{label} {reason}"
        _pump_ui()
    if stream.done_gen != active_gen:
        reason = wd()       # same race: estop latch -> _stream_drop -> gen
        if reason is not None:              # ends before the next 20 ms poll
            return f"{label} {reason}"
        return f"{label} 流被替换或丢弃"
    return None


def _stream_leg(
    controller: Any,
    grasp_driver: Any,
    stream: Any,
    qa: np.ndarray,
    qb: np.ndarray,
    dur_s: float,
    wd: Callable[[], Optional[str]],
    stop_s: float,
    label: str,
) -> Optional[str]:
    """One min-jerk leg streamed through SetpointStream — the control thread
    writes _q_target; we only wait + watch. Failure → cut → reason."""
    Q = _minjerk_traj(
        np.asarray(qa, dtype=np.float64), np.asarray(qb, dtype=np.float64), dur_s)
    return _stream_path(stream, Q, wd, stop_s, label)


def _direct_path(
    controller: Any,
    Q: np.ndarray,
    wd: Callable[[], Optional[str]],
    label: str,
) -> Optional[str]:
    """No smooth stream: this thread is the sole _q_target writer, so a plain
    sampled write is legal (the same fallback the old code used)."""
    Q = np.asarray(Q, dtype=np.float64)
    n = Q.shape[1]
    for i in range(len(Q)):
        reason = wd()
        if reason is not None:
            return f"{label} {reason}"
        controller._q_target[:n] = Q[i]
        time.sleep(0.01)
    return None


def _direct_leg(
    controller: Any,
    qa: np.ndarray,
    qb: np.ndarray,
    dur_s: float,
    wd: Callable[[], Optional[str]],
    label: str,
) -> Optional[str]:
    qa = np.asarray(qa, dtype=np.float64)
    qb = np.asarray(qb, dtype=np.float64)
    return _direct_path(controller, _minjerk_traj(qa, qb, dur_s), wd, label)


def _run_path(
    controller: Any,
    grasp_driver: Any,
    Q: np.ndarray,
    wd: Callable[[], Optional[str]],
    stop_s: float,
    label: str,
    V: Optional[np.ndarray] = None,
    A: Optional[np.ndarray] = None,
    gen_update_hook: Optional[Callable[[Any, int], bool]] = None,
) -> Optional[str]:
    stream = getattr(controller, "_smooth_stream", None)
    if stream is not None:
        return _stream_path(stream, Q, wd, stop_s, label, V=V, A=A,
                            gen_update_hook=gen_update_hook)
    return _direct_path(controller, Q, wd, label)


def _run_leg(
    controller: Any,
    grasp_driver: Any,
    qa: np.ndarray,
    qb: np.ndarray,
    dur_s: float,
    wd: Callable[[], Optional[str]],
    stop_s: float,
    label: str,
) -> Optional[str]:
    stream = getattr(controller, "_smooth_stream", None)
    if stream is not None:
        return _stream_leg(controller, grasp_driver, stream, qa, qb, dur_s, wd, stop_s, label)
    return _direct_leg(controller, qa, qb, dur_s, wd, label)


def _verify_rest_settle(
    grasp_driver: Any,
    rest: np.ndarray,
    window_s: float,
    still_deg: Any,
    n: int,
    estop: Any = None,
) -> tuple[bool, str]:
    """window_s of cached snapshots at the end of the descent.

    Pass needs: every snapshot valid + status_code == 0 + folded +
    supported for the WHOLE window, and per-joint range (max-min) <
    still_deg[j]. still_deg unset/null → fail (nothing to compare the
    range against — operator must confirm instead)."""
    still = None
    if still_deg is not None:
        try:
            arr = np.radians(np.asarray(still_deg, dtype=np.float64).reshape(-1))
            if arr.size == 1:
                arr = np.full(n, float(arr[0]))
            if arr.size == n and np.all(np.isfinite(arr)) and np.all(arr > 0):
                still = arr
        except Exception:
            still = None
    limits = _joint_feedback_limits(getattr(grasp_driver, "_controller", None), estop)
    samples: list[np.ndarray] = []
    t_end = time.monotonic() + max(0.05, float(window_s))
    first = True
    while first or time.monotonic() < t_end:
        first = False
        snaps, names = _arm_snaps(grasp_driver)
        if snaps is None:
            return False, "无 arm group（读不到反馈）"
        for i, (st, nm) in enumerate(zip(snaps, names)):
            if st is None:
                return False, f"窗口内 {nm} 无反馈"
            if int(getattr(st, "status_code", 0)) != 0:
                return False, f"窗口内 {nm} 故障 0x{int(getattr(st, 'status_code', 0)):X}"
            pos = float(getattr(st, "pos", float("nan")))
            if not math.isfinite(pos) or not _pos_in_limits(pos, i, limits):
                return False, f"窗口内 {nm} 反馈角度无效"
        samples.append(np.array([float(st.pos) for st in snaps], dtype=np.float64)[:n])
        time.sleep(0.02)
    if not samples:
        return False, "窗口内无可用快照"
    Q = np.stack(samples)
    rng = Q.max(axis=0) - Q.min(axis=0)
    last = Q[-1]
    err = np.abs(last - np.asarray(rest, dtype=np.float64)[:n])
    folded = all(rest_is_folded(q) and landed_supported(q) for q in samples)
    pos_ok = bool(np.all(err <= TEACH_REST_ZERO_RAD))
    still_ok = still is not None and bool(np.all(rng < still))
    err_s = " ".join(f"j{i+1}={math.degrees(float(e)):.1f}" for i, e in enumerate(err))
    rng_s = " ".join(f"j{i+1}={math.degrees(float(e)):.1f}" for i, e in enumerate(rng))
    parts = [f"末帧误差deg[{err_s}]", f"窗口波动deg[{rng_s}]"]
    if not folded:
        parts.append("未达折叠支撑位")
    if not pos_ok:
        parts.append(f"末帧误差超过{math.degrees(TEACH_REST_ZERO_RAD):.0f}°")
    if still is None:
        parts.append("still_deg 未实测(null)→判为不通过")
    elif not still_ok:
        parts.append("波动超过 still_deg")
    ok = bool(folded and pos_ok and still_ok)
    return ok, "; ".join(parts)


def _fade_and_disable(controller: Any, grasp_driver: Any, check_folded: bool = True,
                      es: Any = None) -> None:
    """Fade MIT gains AND feed-forward torque to zero over FADE_S
    (1 - smooth(k/steps), 10 ms steps — the same curve the tag's
    safety.fade() / gravity_comp.fade_and_disable used), then disconnect.
    The control thread keeps sending MIT frames with whatever
    _mit_kp/_mit_kd currently hold (rebotarm_endpose_controller reads them
    every tick), so mutating the arrays fades stiffness while the loop
    stays alive — no mid-air enable/disable switch.

    tau_ff is faded through an instance-level wrapper on
    ``arm_group.send_mit`` — both senders (the SDK ``_loop_cb`` and
    GraspDriver._send_arm_frame) go through it, so the weight transfers to
    the operator/support smoothly instead of stepping full-tau -> 0 at
    disconnect. (The tag kept tau at full through its fade too, but only
    ever called it at the verified folded rest where tau_ff ~ 0; the
    operator-confirmed non-folded path needs the smooth handoff.)

    ``check_folded`` enforces the measured folded/support posture before
    touching anything — only the automatic power-off path passes True; the
    Enter path already has a human holding the arm. Restores the original
    gains if the fade itself throws — including when an e-stop latches
    mid-fade (``es`` given): gains snap back and EStopAbort propagates so
    the retrace owns the arm again, never a half-faded disconnect."""
    group = getattr(grasp_driver, "_arm_group", None)
    if group is None:
        raise RuntimeError("无 arm group，无法渐松")
    q_meas, why = _measured_q(grasp_driver)
    if check_folded:
        if q_meas is None:
            raise RuntimeError(f"断电前校验读不到关节反馈：{why}")
        if not rest_is_folded(q_meas):
            raise RuntimeError("断电前校验未通过：实测姿态不在折叠支撑位")
    kp0 = np.asarray(group._mit_kp, dtype=np.float64).copy()
    kd0 = np.asarray(group._mit_kd, dtype=np.float64).copy()
    if not (np.all(np.isfinite(kp0)) and np.all(np.isfinite(kd0))):
        raise RuntimeError("断电前校验未通过：增益数组无效")
    steps = max(1, int(round(FADE_S / TICK_S)))
    orig_send = getattr(group, "send_mit", None)
    tau_scale = [1.0]
    # 20261124-02 T4: under rt_backend='cpp', NEVER touch group._mit_kp/_mit_kd
    # or patch group.send_mit; route all kp/kd/tau fade exclusively through
    # set_hold_fade(f) so notify_estop()/monitor can snap all three back to 1.0
    # in a single C++ tick. python mode stays byte-for-byte identical.
    _rt_fade = getattr(grasp_driver, "_rt_core", None)
    patched = False
    if _rt_fade is None and callable(orig_send):
        def _send_scaled(pos: Any, vel: Any = None, kp: Any = None, kd: Any = None,
                         tau: Any = None, _o: Any = orig_send) -> Any:
            if tau is not None:
                tau = np.asarray(tau, dtype=np.float64) * tau_scale[0]
            return _o(pos, vel=vel, kp=kp, kd=kd, tau=tau)
        try:
            group.send_mit = _send_scaled   # instance attr shadows the class method
            patched = True
        except Exception:
            pass
    try:
        for k in range(steps + 1):
            if es is not None and (getattr(es, "latched", False) or getattr(es, "owns_arm", False)):
                raise EStopAbort("e-stop latched during gain fade")
            f = 1.0 - smooth(k / steps)
            if _rt_fade is not None:
                if hasattr(grasp_driver, "set_hold_fade"):
                    grasp_driver.set_hold_fade(f)
                else:
                    _rt_fade.set_hold_fade(f)
            else:
                group._mit_kp[:] = kp0 * f
                group._mit_kd[:] = kd0 * f
                tau_scale[0] = f
            time.sleep(TICK_S)
        if _rt_fade is not None and hasattr(grasp_driver, "stop_rt_strict"):
            grasp_driver.stop_rt_strict()
        rb = getattr(controller, "rebotarm", None)
        if rb is not None:
            rb.disconnect()
        controller._running = False
    except BaseException:
        # BaseException on purpose: EStopAbort mid-fade must also snap the
        # gains back before the retrace owns the arm — never leave it faded.
        if _rt_fade is not None:
            if hasattr(grasp_driver, "set_hold_fade"):
                grasp_driver.set_hold_fade(1.0)
            else:
                _rt_fade.set_hold_fade(1.0)
        else:
            group._mit_kp[:] = kp0
            group._mit_kd[:] = kd0
        raise
    finally:
        if _rt_fade is not None:
            if hasattr(grasp_driver, "set_hold_fade"):
                grasp_driver.set_hold_fade(1.0)
            else:
                _rt_fade.set_hold_fade(1.0)
        if patched:
            try:
                delattr(group, "send_mit")   # drop the instance override
            except Exception:
                try:
                    group.send_mit = orig_send
                except Exception:
                    pass


def _wait_operator_poweroff(
    reason: str,
    controller: Any,
    grasp_driver: Any,
    rest: Optional[np.ndarray] = None,
    es: Any = None,
    allow_unfolded_poweroff: bool = False,
) -> str:
    """Hold the last valid pose rigidly; only an explicit Enter may cut
    power. One Ctrl-C is ignored (the arm stays energized); a second within
    2 s leaves 'held' — the caller must NOT imply the motors stay powered.

    ``es``: the active e-stop, when known — an Enter that lands while the
    e-stop owns the arm is discarded: the retrace is awaited first and the
    prompt shown again (a fade must never run while the retrace moves the
    arm). ``allow_unfolded_poweroff`` (config
    robot.rest_settle.allow_unfolded_poweroff, default False) is the ONLY
    way software powers off from a non-folded pose: without it Enter at a
    non-folded pose offers 'r' re-run the homing or 'h' keep holding —
    AGENTS §4 forbids a mid-air fade+disable unless the operator explicitly
    opted in. Returns "ended" / "held" / "retry" (operator asked to re-run
    the homing sequence — safe_exit counts it against the same retry cap)."""
    stream = getattr(controller, "_smooth_stream", None)
    if stream is not None:
        try:
            stream.clear()   # stop the stream before we hold _q_target
        except Exception:
            pass
    n = int(getattr(controller, "_n", 6))
    q_hold = _last_valid_q(controller, None)
    q_meas_now, _ = _measured_q(grasp_driver)
    if (
        q_meas_now is not None
        and np.all(np.isfinite(q_meas_now[:n]))
        and (
            q_hold is None
            or not np.all(np.isfinite(q_hold[:n]))
            or span(list(q_meas_now[:n]), list(q_hold[:n])) > math.radians(12.0)
        )
    ):
        # Never chase a corrupted/stale/zeroed _q_target when entering safety hold:
        # lock onto the real measured arm pose instead (AGENTS §4).
        q_hold = np.asarray(q_meas_now[:n], dtype=np.float64).copy()
    if q_hold is not None and getattr(controller, "_q_target", None) is not None:
        controller._q_target[:n] = q_hold[:n]
        if getattr(controller, "_qd_target", None) is not None:
            controller._qd_target[:n] = 0.0
    print(reason)
    q_meas, _ = _measured_q(grasp_driver)
    if q_meas is not None:
        ref = rest if rest is not None else q_hold
        if ref is not None:
            err = np.degrees(np.abs(np.asarray(q_meas) - np.asarray(ref, dtype=np.float64)[:len(q_meas)]))
            print("[Exit] 各关节误差 deg: " + " ".join(
                f"j{i+1}={float(e):.1f}" for i, e in enumerate(err)))
    first_int: Optional[float] = None
    while True:
        try:
            input("[Exit] 请先托住机械臂，再按 Enter 断电；紧急情况请按硬件急停 ")
        except KeyboardInterrupt:
            now = time.monotonic()
            if first_int is not None and now - first_int <= 2.0:
                print("[Exit] 程序退出后电机不再收到指令，行为由电机超时保护决定")
                return "held"
            first_int = now
            print("[Exit] 已忽略本次 Ctrl-C——确认托住后按 Enter 断电"
                  "（2 秒内再按 Ctrl-C 直接退出）")
            continue
        except EOFError:
            print("[Exit] 读不到控制台输入——不断电；程序退出后电机不再收到指令，行为由电机超时保护决定")
            return "held"
        # Enter pressed — but NEVER while the e-stop owns the arm: its
        # retrace is moving the joints right now, so this Enter is void.
        # Wait the retrace out, then show the prompt again.
        if es is not None and (getattr(es, "latched", False) or getattr(es, "owns_arm", False)):
            try:
                _estop_exit_hold(es, controller, prompt=False)
            except Exception:
                pass
            print("[Exit] 检测到急停——已等回溯结束，请重新确认")
            first_int = None
            continue
        q_meas, _ = _measured_q(grasp_driver)
        folded = bool(q_meas is not None and rest_is_folded(q_meas))
        if folded or allow_unfolded_poweroff:
            if not folded:
                print("[Exit] 姿态不在折叠支撑位——操作员已确认托住：渐松（kp/kd/tau→0）后断电")
            try:
                _fade_and_disable(controller, grasp_driver,
                                  check_folded=folded, es=es)
            except Exception as exc:
                print(f"[Exit] 渐松断电失败：{exc}——已恢复增益，请重新确认")
                first_int = None
                continue
            return "ended"
        # D1 default: software NEVER powers off away from the folded
        # support pose. The operator may re-run the homing ("r") or keep
        # the rigid hold ("h"); hardware e-stop remains the only power cut.
        print("[Exit] 不在折叠支撑位——软件不断电：r=重新执行归位，h=继续刚性保持"
              "（断电请用硬件急停）")
        try:
            ans = input("[Exit] r/h: ").strip().lower()
        except KeyboardInterrupt:
            now = time.monotonic()
            if first_int is not None and now - first_int <= 2.0:
                print("[Exit] 程序退出后电机不再收到指令，行为由电机超时保护决定")
                return "held"
            first_int = now
            print("[Exit] 已忽略本次 Ctrl-C——确认托住后按 Enter 断电"
                  "（2 秒内再按 Ctrl-C 直接退出）")
            continue
        except EOFError:
            print("[Exit] 读不到控制台输入——保持刚性；退出后电机行为由超时保护决定")
            return "held"
        if ans == "r":
            return "retry"
        print("[Exit] 继续刚性保持")
        first_int = None
        continue


def _detach_teach_lock(session: Any, grasp_driver: Any, controller: Any) -> Optional[str]:
    """request_stiffen → wait_teach_handover; afterwards grasp_driver._teach_lock
    MUST be None (a session still owning MIT frames makes the descent
    trajectory dead code). Returns a failure reason or None."""
    req = getattr(session, "request_stiffen", None)
    if callable(req):
        try:
            req()
        except Exception:
            pass
    wait_teach_handover(session, grasp_driver, controller)
    if getattr(grasp_driver, "_teach_lock", None) is not None:
        return "TeachLock 未能脱离——仍持有 arm"
    return None


def _apply_keep_j1(
    rs: dict[str, Any],
    q_start: np.ndarray,
    rest: np.ndarray,
    points: list,
    home: np.ndarray,
) -> tuple[np.ndarray, list, np.ndarray]:
    """Optionally freeze J1 at ``q_start[0]`` when ``keep_j1_range_deg`` permits."""
    keep_j1 = bool(rs.get("keep_j1", False))
    j1_range = rs.get("keep_j1_range_deg")
    keep_allowed = False
    if keep_j1:
        if j1_range is None:
            print("[Exit] keep_j1_range_deg 未配置(null)——J1 照常回转到示教角度")
        else:
            try:
                lo_d, hi_d = float(j1_range[0]), float(j1_range[1])
                j1_deg = math.degrees(float(q_start[0]))
                keep_allowed = lo_d <= j1_deg <= hi_d
                if not keep_allowed:
                    print(f"[Exit] J1 {j1_deg:.1f}° 不在 keep_j1_range_deg "
                          f"[{lo_d:.1f},{hi_d:.1f}]——照常回转")
            except Exception:
                print("[Exit] keep_j1_range_deg 无效——照常回转")
    if not keep_allowed:
        return rest, points, home
    j1_now = float(q_start[0])
    home_out = home.copy()
    home_out[0] = j1_now
    pts_out = [[j1_now] + list(p[1:]) for p in points]
    rest_out = rest.copy()
    rest_out[0] = j1_now
    print(f"[Exit] keep_j1：J1 保持 {math.degrees(j1_now):.1f}°——跳过 J1 大角度回转")
    return rest_out, pts_out, home_out


def _plan_verified_scurve_legs(
    legs: list[tuple[str, np.ndarray, np.ndarray]],
    planner: Any,
    max_vel: float,
    fold_acc: float,
    scurve_jerk: float,
    escfg: dict[str, Any],
    es: Any,
) -> tuple[Optional[list[tuple[str, np.ndarray, float]]], Optional[str]]:
    """Verify clearance + dynamics for a 1-leg or 2-leg joint-space return."""
    from utils.estop import _time_segment, verify_traj

    planned: list[tuple[str, np.ndarray, float]] = []
    for label, a, b in legs:
        if span(list(a), list(b)) <= 1e-6:
            continue
        if planner is not None:
            why = _home_leg_clearance(planner, a, b)
            if why is not None:
                return None, f"{label} 间隙未过: {why}"
        try:
            Q_seg = _time_segment(
                np.array([a, b], dtype=np.float64),
                max_vel, fold_acc, profile="scurve", jerk=scurve_jerk,
            )
            v_ok, v_why, v_st = verify_traj(
                np.asarray(Q_seg, dtype=np.float64), a,
                max_step_rad=math.radians(float(escfg.get("max_joint_step_deg", 0.5))),
                max_vel=max_vel, max_acc=fold_acc,
                lo=getattr(es, "lo", None), hi=getattr(es, "hi", None),
            )
        except Exception as exc:
            return None, f"{label} 规划异常: {exc}"
        if not v_ok:
            return None, f"{label} 轨迹校验未过: {v_why}"
        planned.append((label, np.asarray(Q_seg, dtype=np.float64), float(v_st.get("duration_s", 0.0))))
    return planned, None


def _try_direct_rest_exit(
    controller: Any,
    grasp_driver: Any,
    es: Any,
    cfg: dict[str, Any],
    rs: dict[str, Any],
    max_vel: float,
    track_err_rad: float,
    wd: Callable[[], Optional[str]],
    stop_s: float,
    mark: Callable[..., None],
    hold_fn: Callable[[str, Any], str],
) -> tuple[str, Any, float, Any, bool, int] | str | None:
    """Attempt nearest joint-space return straight to ``rest`` (skipping ``ready``).

    Tries 1-leg direct ``q_start -> rest`` first; when low-pose clearance fails,
    inserts a J1-preserving lift ``q_lift = [q_start[0], *home[1:]]`` to clear
    the table in joint space before rotating J1 to ``rest``. Returns:
    - ``("ok", rest, window_s, still_deg, confirm, n)`` to jump to Step 5 settle;
    - ``str`` (already handled via ``hold_fn``) on measured-pose or motion failure;
    - ``None`` to fall back cleanly to the standard Step 3 + Step 4 homing path.
    """
    try:
        rest, points, home = _load_lift_cfg(cfg)
    except Exception:
        return None
    n = int(getattr(controller, "_n", 6))
    rest = np.asarray(rest, dtype=np.float64)[:n]
    home = np.asarray(home, dtype=np.float64)[:n]
    window_s = float(rs.get("window_s", 0.5))
    still_deg = rs.get("still_deg")
    confirm = bool(rs.get("confirm_before_poweroff", True))
    q_start = np.asarray(controller._q_target[:n], dtype=np.float64).copy()
    rest, points, home = _apply_keep_j1(rs, q_start, rest, points, home)

    q_meas_pre, why_pre = _measured_q(grasp_driver, es)
    if q_meas_pre is None:
        return hold_fn(f"[Exit] 直接回 rest 起步前{why_pre}——无法确认真实位姿", rest)
    pre_err = span(list(q_meas_pre[:n]), list(q_start))
    if pre_err > track_err_rad:
        return hold_fn(
            f"[Exit] 直接回 rest 起步前实测与指令偏差 {math.degrees(pre_err):.1f}° "
            f"> {math.degrees(track_err_rad):.0f}°——保持构型", rest)

    if span(list(q_start), list(rest)) <= math.radians(1.5) and span(list(q_meas_pre[:n]), list(rest)) <= math.radians(1.5):
        print("[Exit] 已在 rest 附近（<=1.5°）——跳过移动直接校验落座")
        mark("rest_path", mode="direct_to_rest", legs=0, dev_deg=0.0)
        mark("rest_path_done")
        return ("ok", rest, window_s, still_deg, confirm, n)

    planner = _exit_clearance_planner(controller, cfg)
    if planner is None:
        print("[Exit] 无可用模型——无法校验直回 rest 间隙，退回标准抬升/ready 归位流程")
        return None
    fold_acc = float(rs.get("fold_acc_rad_s2", 1.0))
    scurve_jerk = fold_acc / max(
        float((((cfg or {}).get("robot") or {}).get("motion_smoothing") or {}).get("start_blend_s", 0.3)),
        1e-3,
    )
    escfg = (cfg or {}).get("estop") or {}

    planned, why = _plan_verified_scurve_legs(
        [("[direct-rest]", q_start, rest)], planner, max_vel, fold_acc, scurve_jerk, escfg, es,
    )
    if planned is None and len(home) == n:
        q_lift = np.asarray(q_start, dtype=np.float64).copy()
        q_lift[1:n] = home[1:n]
        if span(list(q_start), list(q_lift)) > math.radians(1.0) and span(list(q_lift), list(rest)) > math.radians(1.0):
            planned, why2 = _plan_verified_scurve_legs(
                [("[direct-lift]", q_start, q_lift), ("[direct-rest]", q_lift, rest)],
                planner, max_vel, fold_acc, scurve_jerk, escfg, es,
            )
            if planned is None:
                why = why2

    if planned is None or not planned:
        print(f"[Exit] 当前位姿无法安全直回 rest（{why or 'unplanned'}）——退回标准抬升/ready 归位流程")
        return None

    tot_pts = sum(len(seg[1]) for seg in planned)
    tot_dur = sum(seg[2] for seg in planned)
    mode_tag = "direct_to_rest_2leg" if len(planned) > 1 else "direct_to_rest"
    if len(planned) == 1:
        print(f"[Exit] 就近关节空间直回 rest（跳过 ready 绕路）：{tot_pts} 点 {tot_dur:.1f}s")
    else:
        print(f"[Exit] 先保 J1 抬离再关节空间直回 rest（跳过 ready 绕路）：{len(planned)} 段 共 {tot_pts} 点 {tot_dur:.1f}s")
    mark("rest_path", mode=mode_tag, legs=len(planned), dev_deg=0.0)
    for label, Q_seg, _dur in planned:
        reason = _run_path(controller, grasp_driver, Q_seg, wd, stop_s, label)
        if reason is not None:
            return hold_fn(f"[Exit] 直回 rest 失败（{label}）：{reason}", rest)
    mark("rest_path_done")
    return ("ok", rest, window_s, still_deg, confirm, n)


def safe_exit(
    controller: Any,
    grasp_driver: Any,
    ready_cfg: dict[str, Any],
    estop: Any,
    cfg: dict[str, Any],
    *,
    direct_to_rest: bool = False,
) -> str:
    """Q-exit: lift (if low) → ready → measured lift-path home → descend
    ``reversed(points) + [rest]`` through SetpointStream → verified folded +
    still → smooth gain fade → one disconnect.

    Any failed check holds the arm at the last valid pose and waits for an
    operator decision (``_wait_operator_poweroff``). An e-stop anywhere in
    the sequence unwinds as ``EStopAbort``; the retrace is awaited and the
    arm handed back, then the operator chooses: Enter → the whole sequence
    retries (the retrace ends at ready, so the next attempt is short), or
    Ctrl-C → the manual ``_wait_operator_poweroff`` handoff. Returns
    ``"ended"`` (disconnected after a verified fold, or explicit Enter) or
    ``"held"`` (double Ctrl-C, dead console, no estop to await)."""
    if controller is None or not getattr(controller, "_running", False):
        return "ended"
    es = estop if estop is not None else _estop_get()
    rs0 = (((cfg or {}).get("robot") or {}).get("rest_settle") or {})
    allow_unf = bool(rs0.get("allow_unfolded_poweroff", False))
    tr = getattr(grasp_driver, "_trace", None) if grasp_driver is not None else None
    retries = 0
    try:
        while True:
            res: Optional[str] = None
            try:
                res = _safe_exit_once(
                    controller, grasp_driver, ready_cfg, es, cfg, tr,
                    direct_to_rest=bool(direct_to_rest),
                )
            except EStopAbort:
                retries += 1
                es2 = es if es is not None else _estop_get()
                if es2 is None:
                    # no e-stop object to await — straight to the operator
                    res = _wait_operator_poweroff(
                        "[Exit] 急停中止——操作员接管（无急停对象可等待回溯）",
                        controller, grasp_driver, es=es2,
                        allow_unfolded_poweroff=allow_unf)
                elif retries > 3:
                    # B1: NEVER leave mid-retrace — wait it out first, THEN
                    # hand the decision to the operator.
                    _estop_exit_hold(es2, controller, prompt=False)
                    res = _wait_operator_poweroff(
                        "[Exit] 归位中多次急停——不再重试", controller, grasp_driver,
                        es=es2, allow_unfolded_poweroff=allow_unf)
                elif not _estop_exit_hold(es2, controller):
                    res = _wait_operator_poweroff(
                        "[Exit] 急停解除——操作员接管（不再归位）",
                        controller, grasp_driver, es=es2,
                        allow_unfolded_poweroff=allow_unf)
                elif str((getattr(es2, "cfg", {}) or {}).get("recovery_mode", "retrace")).lower() == "hold_only":
                    rest_hint = None
                    try:
                        rest_hint = _load_lift_cfg(cfg)[0]
                    except Exception:
                        rest_hint = None
                    res = _wait_operator_poweroff(
                        "[Exit] hold_only 急停未回溯——不自动重复抬升（确认机械臂与电机安全可输入 r 重试，或在折叠位按 Enter 断电）",
                        controller, grasp_driver, rest=rest_hint, es=es2,
                        allow_unfolded_poweroff=allow_unf)
                else:
                    print(f"[Exit] 急停解除——重新执行归位（第 {retries} 次中止）")
                    continue
            if res == "retry":
                # operator pressed 'r' at a non-folded hold — re-run the
                # homing against the SAME retry cap as e-stop aborts.
                retries += 1
                if retries > 3:
                    res = _wait_operator_poweroff(
                        "[Exit] 归位重试过多——保持当前构型", controller, grasp_driver,
                        es=es, allow_unfolded_poweroff=allow_unf)
                    if res == "retry":
                        continue
                    return res
                print(f"[Exit] 操作员要求重新归位（第 {retries} 次）")
                continue
            return res
    finally:
        # V1: dump the exit segment so rest-settle stillness can actually be
        # measured — the normal main flow only dumps per-G, so exit marks
        # (rest_path/rest_settle) never reached disk before.
        if tr is not None and getattr(tr, "enabled", False):
            try:
                root = Path(__file__).resolve().parents[1]
                stamp = time.strftime("%Y%m%d-%H%M%S")
                dump_motion_trace(grasp_driver, root / "Log" / "trace" / f"{stamp}_exit.npz")
            except Exception:
                pass


_READY_SKIP_ROT_DEG = 5.0
"""TCP rotation tolerance for skipping the ready move when the arm is
already at the ready pose (position within min_lift_m AND rotation within
this angle)."""


def _safe_exit_via_ready(
    controller: Any,
    grasp_driver: Any,
    ready_cfg: dict[str, Any],
    es: Any,
    cfg: dict[str, Any],
    rs: dict[str, Any],
    max_vel: float,
    track_err_rad: float,
    wd: Callable[[], Optional[str]],
    stop_s: float,
    mark: Callable[..., None],
    hold_fn: Callable[[str, Any], str],
) -> tuple[str, Any, float, Any, bool, int] | str:
    """Standard Step 3 (lift + ready) + Step 4 (home + fold) homing sequence."""
    ready_cfg = dict(ready_cfg or {})
    ready_z = float(ready_cfg.get("z", 0.35))
    ready_x = float(ready_cfg.get("x", 0.25))
    ready_y = float(ready_cfg.get("y", 0.0))
    gcfg = ((cfg or {}).get("grasp_pipeline") or {}).get("grasp") or {}
    max_lift_m = float(gcfg.get("pregrasp_offset_m", 0.08))
    min_lift_m = 0.02

    n_ctrl = int(getattr(controller, "_n", 6))
    q_meas_pre, why_pre = _measured_q(grasp_driver, es)
    if grasp_driver is not None and getattr(grasp_driver, "_arm_group", None) is not None and q_meas_pre is None:
        return hold_fn(f"[Exit] 抬升起步前{why_pre}——无法确认真实位姿", None)
    if q_meas_pre is not None and getattr(controller, "_q_target", None) is not None:
        q_start_pre = np.asarray(controller._q_target[:n_ctrl], dtype=np.float64).copy()
        pre_err = span(list(q_meas_pre[:n_ctrl]), list(q_start_pre))
        rest_eff = None
        try:
            rest_raw, points_raw, home_raw = _load_lift_cfg(cfg)
            rest_eff, _, _ = _apply_keep_j1(
                rs, q_start_pre,
                np.asarray(rest_raw, dtype=np.float64)[:n_ctrl],
                points_raw,
                np.asarray(home_raw, dtype=np.float64)[:n_ctrl],
            )
        except Exception:
            rest_eff = None
        if rest_eff is not None and rest_is_folded(q_meas_pre) and landed_supported(q_meas_pre):
            if pre_err > track_err_rad:
                return hold_fn(
                    f"[Exit] 机械臂已在折叠支撑位但实测与指令偏差 {math.degrees(pre_err):.1f}° "
                    f"> {math.degrees(track_err_rad):.0f}°（可能曾掉电/失能）——跳过抬升",
                    rest_eff,
                )
            if span(list(q_meas_pre[:n_ctrl]), list(rest_eff)) <= math.radians(1.5) and span(list(q_start_pre), list(rest_eff)) <= math.radians(1.5):
                print("[Exit] 已在折叠 rest 位附近（<=1.5°）——跳过抬升与 ready 移动，直接校验落座")
                mark("rest_path", mode="already_at_rest", legs=0, dev_deg=0.0)
                mark("rest_path_done")
                return (
                    "ok", rest_eff, float(rs.get("window_s", 0.5)),
                    rs.get("still_deg"), bool(rs.get("confirm_before_poweroff", True)), n_ctrl,
                )
        elif pre_err > track_err_rad:
            return hold_fn(
                f"[Exit] 抬升起步前实测与指令偏差 {math.degrees(pre_err):.1f}° "
                f"> {math.degrees(track_err_rad):.0f}°——保持构型（禁止盲目抬升）",
                rest_eff,
            )

    pose6d = None
    if grasp_driver is not None and hasattr(grasp_driver, "get_tcp_pose"):
        from utils.transforms import mat4_to_pose6d
        try:
            pose6d = tuple(float(v) for v in mat4_to_pose6d(grasp_driver.get_tcp_pose()))
        except Exception:
            pose6d = None

    need_lift = pose6d is not None and pose6d[2] < ready_z
    if need_lift and pose6d is not None:
        d_xy = math.hypot(pose6d[0] - ready_x, pose6d[1] - ready_y)
        if d_xy < min_lift_m and abs(pose6d[2] - ready_z) < min_lift_m:
            need_lift = False
    if need_lift:
        mark("exit_lift")
        chk = _lift_ik_check(controller)
        lift6d = None
        if chk is not None:
            lift6d = _feasible_lift6d(chk[0], chk[1], pose6d, max_lift_m, allow_pullback=True)
        if lift6d is None:
            return hold_fn("[Exit] 抬升不可行（IK 在最小 2 cm 下仍失败）——保持当前构型", None)
        print(f"[Exit] lift dz=+{(lift6d[2] - pose6d[2]) * 100:.1f} cm")
        if not controller.move_to_traj(*lift6d, duration=1.5):
            return hold_fn("[Exit] 抬升规划 IK 失败——保持当前构型", None)
        reason = _watched_wait_motion(controller, 1.5, wd, getattr(controller, "_smooth_stream", None), stop_s, "[lift]")
        if reason is not None:
            return hold_fn(f"[Exit] 抬升失败：{reason}——保持当前构型", None)

    mark("exit_ready")
    skip_ready = False
    if pose6d is not None and not need_lift:
        from utils.transforms import pose6d_to_mat4
        T_now = pose6d_to_mat4(*pose6d)
        T_rdy = pose6d_to_mat4(
            ready_x, ready_y, ready_z,
            float(ready_cfg.get("roll", 0.0)),
            float(ready_cfg.get("pitch", 1.2)),
            float(ready_cfg.get("yaw", 0.0)))
        d_pos = float(np.linalg.norm(T_now[:3, 3] - T_rdy[:3, 3]))
        c = (float(np.trace(T_now[:3, :3].T @ T_rdy[:3, :3])) - 1.0) / 2.0
        d_rot = math.degrees(math.acos(max(-1.0, min(1.0, c))))
        if d_pos < min_lift_m and d_rot < _READY_SKIP_ROT_DEG:
            skip_ready = True
            print(f"[Exit] 已在 ready 附近（Δp={d_pos * 1000.0:.1f} mm, "
                  f"Δr={d_rot:.1f}°）——跳过 ready 移动")
    if not skip_ready:
        reason = _move_ready(controller, ready_cfg, watch=wd, stop_s=stop_s)
        if reason is not None:
            return hold_fn(f"[Exit] 回 ready 失败：{reason}——保持当前构型", None)

    # ── 4. measured fold path: descend the taught waypoints backwards ──
    try:
        rest, points, home = _load_lift_cfg(cfg)
    except Exception as exc:
        return hold_fn(f"[Exit] 无法加载实测归位路径：{exc}", None)
    n = int(getattr(controller, "_n", 6))
    rest = np.asarray(rest, dtype=np.float64)[:n]
    home = np.asarray(home, dtype=np.float64)[:n]
    window_s = float(rs.get("window_s", 0.5))
    still_deg = rs.get("still_deg")
    confirm = bool(rs.get("confirm_before_poweroff", True))

    q_start = np.asarray(controller._q_target[:n], dtype=np.float64).copy()
    rest, points, home = _apply_keep_j1(rs, q_start, rest, points, home)

    fold_acc = float(rs.get("fold_acc_rad_s2", 1.0))
    scurve_jerk = fold_acc / max(float((((cfg or {}).get("robot") or {})
                                        .get("motion_smoothing") or {})
                                       .get("start_blend_s", 0.3)), 1e-3)
    escfg = (cfg or {}).get("estop") or {}

    rest_via_direct = False
    if str(rs.get("mode", "continuous")) == "direct":
        from utils.estop import _time_segment, verify_traj
        direct_why: Optional[str] = None
        planner = _exit_clearance_planner(controller, cfg)
        if planner is None:
            print("[Exit] 无可用模型——直接回位间隙校验跳过")
        else:
            direct_why = _home_leg_clearance(planner, q_start, rest)
        if direct_why is None:
            q_meas_pre, why_pre = _measured_q(grasp_driver, es)
            if q_meas_pre is None:
                return hold_fn(f"[Exit] 直接回位起步前{why_pre}——无法确认真实位姿", rest)
            pre_err = span(list(q_meas_pre[:n]), list(q_start))
            if pre_err > track_err_rad:
                return hold_fn(
                    f"[Exit] 直接回位起步前实测与指令偏差 {math.degrees(pre_err):.1f}° "
                    f"> {math.degrees(track_err_rad):.0f}°——保持构型", rest)
            Q_direct = None
            v_ok, v_why, v_st = False, "unplanned", {}
            try:
                Q_direct = _time_segment(np.array([q_start, rest], dtype=np.float64),
                                         max_vel, fold_acc,
                                         profile="scurve", jerk=scurve_jerk)
                v_ok, v_why, v_st = verify_traj(
                    np.asarray(Q_direct, dtype=np.float64), q_start,
                    max_step_rad=math.radians(float(escfg.get("max_joint_step_deg", 0.5))),
                    max_vel=max_vel, max_acc=fold_acc,
                    lo=getattr(es, "lo", None), hi=getattr(es, "hi", None),
                )
            except Exception as exc:
                v_why = f"规划异常 {exc}"
            if Q_direct is not None and v_ok:
                print(f"[Exit] 直接回位已验证：{v_st.get('samples')} 点 "
                      f"{v_st.get('duration_s', 0.0):.1f}s")
                mark("rest_path", mode="direct", legs=1, dev_deg=0.0)
                reason = _run_path(controller, grasp_driver, Q_direct, wd, stop_s, "[direct]")
                if reason is not None:
                    return hold_fn(f"[Exit] 直接回位失败：{reason}", rest)
                mark("rest_path_done")
                rest_via_direct = True
            else:
                direct_why = v_why
        if not rest_via_direct:
            print(f"[Exit] 直接回位不可用（{direct_why}）——退回示教走廊")

    if not rest_via_direct:
        planner = _exit_clearance_planner(controller, cfg)
        if planner is None:
            print("[Exit] 无可用模型——ready→home 间隙校验跳过")
        else:
            why = _home_leg_clearance(planner, q_start, home)
            if why is not None:
                return hold_fn(f"[Exit] ready→home 间隙校验未过：{why}", rest)
            print("[Exit] ready→home 间隙校验通过")

        q_meas_pre, why_pre = _measured_q(grasp_driver, es)
        if q_meas_pre is None:
            return hold_fn(f"[Exit] ready→home 起步前{why_pre}——无法确认真实位姿", rest)
        pre_err = span(list(q_meas_pre[:n]), list(q_start))
        if pre_err > track_err_rad:
            return hold_fn(
                f"[Exit] ready→home 起步前实测与指令偏差 {math.degrees(pre_err):.1f}° "
                f"> {math.degrees(track_err_rad):.0f}°——保持构型", rest)

        v_ok, v_why, v_st = False, "unplanned", {}
        Q_home = None
        try:
            from utils.estop import _time_segment, verify_traj
            Q_home = _time_segment(np.array([q_start, home], dtype=np.float64),
                                   max_vel, fold_acc,
                                   profile="scurve", jerk=scurve_jerk)
            v_ok, v_why, v_st = verify_traj(
                np.asarray(Q_home, dtype=np.float64), q_start,
                max_step_rad=math.radians(float(escfg.get("max_joint_step_deg", 0.5))),
                max_vel=max_vel, max_acc=fold_acc,
                lo=getattr(es, "lo", None), hi=getattr(es, "hi", None),
            )
        except Exception as exc:
            print(f"[Exit] home 段 S 曲线规划异常：{exc}——退回 min-jerk")
            Q_home = None
        if Q_home is not None and v_ok:
            print(f"[Exit] home 段 S 曲线已验证：{v_st.get('samples')} 点 "
                  f"{v_st.get('duration_s', 0.0):.1f}s")
            reason = _run_path(controller, grasp_driver, Q_home, wd, stop_s, "[home]")
        else:
            if Q_home is not None:
                print(f"[Exit] home 段 S 曲线校验未过（{v_why}）——退回 min-jerk")
            reason = _run_leg(controller, grasp_driver, q_start, home,
                              segment_duration(q_start, home, max_vel), wd, stop_s, "[home]")
        if reason is not None:
            return hold_fn(f"[Exit] 移到 home 失败：{reason}", rest)
        q_meas, why = _measured_q(grasp_driver, es)
        if q_meas is None:
            return hold_fn(f"[Exit] 到达 home 后{why}——无法确认真实位姿", rest)
        if span(list(q_meas[:n]), list(home)) > math.radians(30.0):
            return hold_fn("[Exit] 实测姿态距 home 超过 30°——拒绝盲动回落", rest)

        q_cur = np.asarray(controller._q_target[:n], dtype=np.float64).copy()
        route = [list(q_cur)] + [list(p) for p in reversed(points)] + [list(rest)]
        route = dedupe_poses(route)
        Q = None
        dev_deg = 0.0
        if str(rs.get("mode", "continuous")) in ("continuous", "direct"):
            max_dev_deg = rs.get("fold_max_dev_deg")
            smooth_w = int(rs.get("fold_smooth_w", 1)) if max_dev_deg is not None else 0
            try:
                Q, dev_deg = plan_fold_descent(
                    route, max_vel, fold_acc,
                    corner_deg=float(rs.get("fold_corner_deg", 20.0)),
                    smooth_w=smooth_w,
                    profile="scurve",
                    jerk=scurve_jerk,
                )
            except Exception as exc:
                print(f"[Exit] 连续回落规划异常：{exc}——退回逐段回放")
                Q = None
            if Q is not None:
                print(f"[Exit] 连续回落路径最大偏差 {dev_deg:.2f}°"
                      + (f"（上限 {float(max_dev_deg):.1f}°）" if max_dev_deg is not None else ""))
                if max_dev_deg is not None and dev_deg > float(max_dev_deg):
                    print("[Exit] 偏差超过 fold_max_dev_deg——退回逐段回放")
                    Q = None
            if Q is not None:
                from utils.estop import verify_traj
                v_ok, v_why, v_st = verify_traj(
                    np.asarray(Q, dtype=np.float64), q_cur,
                    max_step_rad=math.radians(float(escfg.get("max_joint_step_deg", 0.5))),
                    max_vel=max_vel, max_acc=fold_acc,
                    lo=getattr(es, "lo", None), hi=getattr(es, "hi", None),
                )
                if not v_ok:
                    print(f"[Exit] 连续回落校验未过（{v_why}）——退回逐段回放")
                    Q = None
                else:
                    print(f"[Exit] 连续回落已验证：{v_st.get('samples')} 点 "
                          f"{v_st.get('duration_s', 0.0):.1f}s，"
                          f"vel≤{v_st.get('max_vel', 0.0):.2f} acc≤{v_st.get('max_acc', 0.0):.2f}")
        if Q is not None:
            mark("rest_path", mode="continuous", legs=len(route) - 1, dev_deg=round(dev_deg, 3))
            reason = _run_path(controller, grasp_driver, Q, wd, stop_s, "[path]")
            if reason is not None:
                return hold_fn(f"[Exit] 回落段失败：{reason}", rest)
        else:
            mark("rest_path", mode="legs", legs=len(route) - 1)
            for i in range(len(route) - 1):
                a, b = np.asarray(route[i], dtype=np.float64), np.asarray(route[i + 1], dtype=np.float64)
                reason = _run_leg(
                    controller, grasp_driver, a, b,
                    segment_duration(a, b, max_vel), wd, stop_s,
                    f"[path {i + 1}/{len(route) - 1}]",
                )
                if reason is not None:
                    return hold_fn(f"[Exit] 回落段失败：{reason}", rest)
        mark("rest_path_done")
    return ("ok", rest, window_s, still_deg, confirm, n)


def _safe_exit_once(
    controller: Any,
    grasp_driver: Any,
    ready_cfg: dict[str, Any],
    es: Any,
    cfg: dict[str, Any],
    tr: Any,
    *,
    direct_to_rest: bool = False,
) -> str:
    """One attempt of the shutdown sequence — safe_exit() retries it after
    an e-stop the operator dismisses with Enter."""
    session = getattr(grasp_driver, "_teach_lock", None) if grasp_driver is not None else None
    rs = (((cfg or {}).get("robot") or {}).get("rest_settle") or {})
    allow_unf = bool(rs.get("allow_unfolded_poweroff", False))

    def _hold(reason: str, rest_pose: Any = None) -> str:
        # every operator-handoff prompt carries the e-stop + the D1
        # unfolded-poweroff opt-in — one place, no call site can forget.
        return _wait_operator_poweroff(reason, controller, grasp_driver,
                                       rest=rest_pose, es=es,
                                       allow_unfolded_poweroff=allow_unf)

    def mark(label: str, **meta: Any) -> None:
        if tr is not None and getattr(tr, "enabled", False):
            try:
                tr.mark(label, **meta)
            except Exception:
                pass

    try:
        # ── 1. e-stop latch + missing-feedback gates (unchanged rules) ──
        if es is not None and getattr(es, "latched", False):
            if not _estop_exit_hold(es, controller):
                return _hold("[Exit] 急停后操作员接管")
        if grasp_driver is not None and getattr(grasp_driver, "_arm_group", None) is not None:
            q_meas0, why0 = _measured_q(grasp_driver, es)
            if q_meas0 is None:
                return _hold(f"[Exit] {why0}——无法确认真实位姿，拒绝盲动回落")

        # ── 2. TeachLock must hand the arm back before anything moves ──
        if session is not None:
            fail = _detach_teach_lock(session, grasp_driver, controller)
            session = None
            if fail is not None:
                return _hold(f"[Exit] {fail}")

        # monitor config up front (S2): the lift + ready legs used to run
        # with NO watchdog at all — set_monitor_enabled(False) kills the
        # runtime monitor and _make_watchdog only existed for the joint legs.
        max_vel = float(rs.get("max_vel_rad_s", 0.2))
        mon = (((cfg or {}).get("estop") or {}).get("monitor") or {})
        track_err_rad = math.radians(float(mon.get("track_err_deg", 12.0)))
        track_hold_s = float(mon.get("track_hold_s", 0.25))
        stop_s = float((((cfg or {}).get("robot") or {}).get("motion_smoothing") or {}).get("stop_decel_s", 0.15))
        stream = getattr(controller, "_smooth_stream", None)
        wd = _make_watchdog(controller, grasp_driver, es, track_err_rad, track_hold_s, stream)

        rest_done = False
        if direct_to_rest:
            direct_res = _try_direct_rest_exit(
                controller, grasp_driver, es, cfg, rs, max_vel,
                track_err_rad, wd, stop_s, mark, _hold,
            )
            if isinstance(direct_res, str):
                return direct_res
            if isinstance(direct_res, tuple) and direct_res[0] == "ok":
                _, rest, window_s, still_deg, confirm, n = direct_res
                rest_done = True

        if not rest_done:
            homing_res = _safe_exit_via_ready(
                controller, grasp_driver, ready_cfg, es, cfg, rs, max_vel,
                track_err_rad, wd, stop_s, mark, _hold,
            )
            if isinstance(homing_res, str):
                return homing_res
            _, rest, window_s, still_deg, confirm, n = homing_res

        # ── 5. folded + supported + still for the whole window ──
        ok, report = _verify_rest_settle(grasp_driver, rest, window_s, still_deg, n, estop=es)
        print(f"[Exit] 到位验证: {report}")
        mark("rest_settle", ok=bool(ok), report=report)
        if not ok:
            return _hold(f"[Exit] 到位验证未通过——{report}", rest)

        # ── 6. verified fold — confirm, then fade + power off once ──
        if confirm:
            return _hold("[Exit] 已到折叠支撑位（confirm_before_poweroff）", rest)
        try:
            _fade_and_disable(controller, grasp_driver, es=es)
        except Exception as exc:
            print(f"[Exit] 渐松断电异常：{exc}——增益已恢复")
            return _hold(f"[Exit] 渐松断电失败：{exc}", rest)
        mark("exit_end")
        return "ended"
    except Exception as exc:
        # S1: any unexpected failure mid-exit used to escape to main.py's
        # print-and-quit, leaving the arm on motor timeout protection alone.
        # Hold the last valid pose and hand the decision to the operator.
        # EStopAbort is a BaseException — it is NOT caught here; it unwinds
        # to safe_exit's retry loop (the estop branch owns the arm).
        try:
            return _hold(f"[Exit] 归位流程异常：{exc}——保持当前构型，请托住机械臂后处理",
                         locals().get("rest"))
        except Exception:
            print(f"[Exit] {exc}——且操作员等待流程也失败；电机保持最后有效指令")
            return "held"
