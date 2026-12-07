#!/usr/bin/env python3
"""reBot Arm 102 teleop collection entry point (fail-closed before power-up)."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import signal
import sys
import termios
import time
import tty

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEVARM = REPO_ROOT / "reference" / "reBot-DevArm-Grasp"
TOOLS_DIR = REPO_ROOT / "tools"
for _p in (str(DEVARM), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from init_vla_workspace import DEFAULT_MIN_FREE_GB, free_space_gb  # noqa: E402
from utils.ik_geometry import FingerGeom, extract_required_gripper_geom  # noqa: E402
from utils.teleop_bridge import (  # noqa: E402
    JointMapCalibration,
    LeaderArmReader,
    TeleopSafetyBridge,
    parse_teleop_config,
)
from utils.teleop_collect_flow import (  # noqa: E402
    StartupGateError,
    TeleopCollectSession,
    validate_teleop_startup,
)


def load_cfg(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _print_gate_errors(errors: list[str]) -> None:
    for e in errors:
        print(f"[teleop][FATAL] {e}", file=sys.stderr)


def require_gripper_geom(cfg: dict) -> dict[str, float]:
    try:
        return extract_required_gripper_geom(cfg)
    except ValueError as exc:
        raise StartupGateError(f"gripper geometry config gate failed: {exc}") from exc


def apply_workspace_dir(cfg: dict, workspace_dir: str | Path | None) -> Path | None:
    if workspace_dir is None or not str(workspace_dir).strip():
        return None
    ws = Path(workspace_dir).expanduser()
    if not ws.is_dir():
        raise StartupGateError(f"--workspace-dir does not exist: {ws}")
    fg = free_space_gb(ws)
    if fg < DEFAULT_MIN_FREE_GB:
        raise StartupGateError(
            f"--workspace-dir free space {fg:.2f} GB < {DEFAULT_MIN_FREE_GB:.1f} GB: {ws}"
        )
    ep_dir = (ws / "episodes_hot").resolve()
    ep_dir.mkdir(parents=True, exist_ok=True)
    dlog = dict(cfg.get("dataset_log") or {})
    dlog["root_dir"] = str(ep_dir)
    dlog["require_mount_root"] = None
    dlog["min_free_gb"] = max(float(dlog.get("min_free_gb", DEFAULT_MIN_FREE_GB)), DEFAULT_MIN_FREE_GB)
    cfg["dataset_log"] = dlog
    return ws.resolve()


class _NullDetector:
    """Teleop does not use MediaPipe; satisfies LiveHandServoRunner contract."""

    def health(self) -> dict:
        return {"ok": True, "teleop_mode": True}

    def close(self) -> None:
        pass


class _FakeIK:
    lo = np.array([-2.9, -1.9, -1.9, -2.9, -1.9, -2.9]) * 0.8
    hi = -lo

    def fk_tcp(self, q):
        T = np.eye(4)
        T[:3, :3] = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
        T[2, 3] = 0.30
        return T


class _FakeStream:
    def __init__(self):
        self.loaded = []
        self.cuts = []

    def eval_state_at(self, t):
        return (np.zeros(6), np.zeros(6), np.zeros(6), 0)

    def cancel_pending(self):
        pass

    def schedule_swap(self, Q, V, A, dt, t_swap, exp_gen, late_tol):
        self.loaded.append(Q.copy())
        return exp_gen + 1

    def load(self, Q, dt, t0=0.0, V=None, A=None):
        self.loaded.append(Q.copy())
        return 1

    def cut(self, now, stop_s):
        self.cuts.append((float(now), float(stop_s)))


class _FakeTrace:
    def __init__(self):
        self.dumped = []

    def dump(self, dst, since_t_mono=None):
        p = Path(dst)
        np.savez_compressed(str(p), t=np.array([0.0, 0.002]), q_meas_0=np.array([0.0, 0.0]))
        self.dumped.append((p, since_t_mono))
        return p


class _FakeGripper:
    def __init__(self):
        self.targets = []
        self._trace = _FakeTrace()

    def set_gripper_teleop_angle_async(self, angle, **kw):
        self.targets.append((float(angle), dict(kw)))
        return float(angle)

    def is_teleop_holding(self):
        return False

    def get_gripper_snapshot(self):
        return {"pos": 2.5, "target_pos": 2.5, "state": "teleop_impedance"}


class _FakeRecorder:
    def __init__(self):
        self.episodes = []
        self.frames = []
        self.ctrl = []
        self.discarded = []

    def begin_episode(self, **kw):
        self.episodes.append(kw)
        return f"ep_sim_{len(self.episodes):03d}"

    def push_demo_frame(self, episode_id, **kw):
        self.frames.append((episode_id, kw))
        return True

    def end_episode(self, episode_id, **kw):
        self.ctrl.append((episode_id, "end", kw))

    def discard_episode(self, episode_id):
        self.discarded.append(episode_id)
        return True


def _selftest() -> int:
    cfg = yaml.safe_load((DEVARM / "config" / "default.yaml").read_text(encoding="utf-8")) or {}
    assert validate_teleop_startup(cfg, live=True, no_estop=True, project_root=DEVARM)
    assert validate_teleop_startup(cfg, live=True, sim_only=True, project_root=DEVARM)
    bad = json.loads(json.dumps(cfg))
    bad["robot"]["rest_settle"]["allow_unfolded_poweroff"] = True
    assert any("allow_unfolded_poweroff" in e for e in validate_teleop_startup(bad, live=False, project_root=DEVARM))

    class G:
        _trace = None

    assert any("RtMotionTrace" in e for e in validate_teleop_startup(cfg, live=False, project_root=DEVARM, require_trace=True, grasp_driver=G()))
    payload = {
        "schema_version": 1,
        "joints": [
            *[{"leader_id": i, "direction": 1.0, "scale": 1.0, "leader_zero_deg": 0.0, "follower_zero_rad": 0.0, "leader_range_deg": [-120, 120], "follower_limit_rad": [-1, 1]} for i in range(6)],
            {"leader_id": 6, "direction": 1.0, "scale": 1.0, "leader_zero_deg": 5.0, "follower_zero_rad": 0.0, "leader_range_deg": [-10, 70], "follower_limit_rad": [0, 5.3], "leader_closed_deg": 5.0, "leader_open_deg": 50.0},
        ],
    }
    cal = JointMapCalibration(payload)
    assert cal.leader_ids() == [0, 1, 2, 3, 4, 5, 6]
    tc = parse_teleop_config({"enabled": True})
    bridge = TeleopSafetyBridge(tc, cal, joint_lo=_FakeIK.lo, joint_hi=_FakeIK.hi, fk_tcp_fn=_FakeIK().fk_tcp)
    bridge.arm(np.zeros(6))
    stream = _FakeStream()
    grip = _FakeGripper()
    rec = _FakeRecorder()
    sess = TeleopCollectSession(bridge=bridge, recorder=rec, stream=stream, grasp_driver=grip, ik=_FakeIK(), teleop_cfg=tc)
    sess.start_episode(placement_slot="G1")
    out = sess.execute_sample([80, 0, 0, 0, 0, 0, 30], np.zeros(6), now=1.0)
    assert out.state == "ALIGNING" and not sess.handle_camera_frame(np.zeros((480, 848, 3), np.uint8), now=1.01)
    q_meas_in = np.array([0.05, 0.0, 0.0, 0.0, 0.0, 0.0])
    out = sess.execute_sample([4.0, 0, 0, 0, 0, 0, 30], q_meas_in, now=1.04)
    assert out.state == "ACTIVE"
    sess.begin_recording()
    raw_img = np.zeros((480, 848, 3), np.uint8)
    assert sess.handle_camera_frame(raw_img, now=1.10)
    fr = rec.frames[-1][1]
    assert np.allclose(fr["q_meas"], q_meas_in)
    assert np.allclose(fr["q_cmd"], sess._last_exec_target)
    assert fr["color_bgr"].shape == (480, 848, 3)
    assert fr["leader_raw"].shape == (7,)
    sess.finish_episode(ok=True)
    assert rec.ctrl[-1][2]["trace_dump_fn"] is not None
    print("TELEOP_COLLECT_SELFTEST_OK")
    return 0


def run_live(
    args,
    cfg: dict,
    *,
    hw_factories: dict | None = None,
    max_loops: int | None = None,
) -> int:
    """Powered runtime: reuse the already-validated hand-servo hardware boot
    (C++ RtLoopCore, EStop hold_only, safe_exit) with ThreadedWristCamTap,
    ArmPlanner rigid-body self-collision, and optional GlobalCamSession."""
    import select
    from hand_servo_live import _check_can_interface, _open_wrist_camera
    from utils import arm_planner as _ap, cpp_backend as _cppb
    from utils.dataset_recorder import (
        DatasetRecorder,
        ThreadedWristCamTap,
        parse_dataset_log_config,
        read_global_cam_bgr,
    )
    from utils.global_cam_flow import init_global_cam_session
    from utils.hand_servo_core import parse_hand_servo_config
    from utils.hand_servo_flow import LiveHandServoRunner, load_hand_eye
    from utils.safe_exit import _move_ready
    from utils.smolvla_hybrid_flow import move_to_standard_handoff

    hw = dict(hw_factories or {})
    runtime = None
    leader = None
    recorder = None
    cam_raw = None
    camera = None
    global_cam = None
    stdin_fd = None
    orig_term = None
    quit_requested = False

    def _sig_stop(_signum, _frame):
        nonlocal quit_requested
        quit_requested = True

    prev_handlers = {}
    for sig_name in ("SIGINT", "SIGTERM", "SIGHUP"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            prev_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, _sig_stop)

    try:
        geom = require_gripper_geom(cfg)
        apply_workspace_dir(cfg, getattr(args, "workspace_dir", None))
        if "check_can" in hw:
            hw["check_can"]("can0")
        else:
            _check_can_interface("can0")
        if "resolve_backend" in hw:
            hw["resolve_backend"](cfg, "cpp", "rt")
            hw["resolve_backend"](cfg, "cpp", "planner")
        else:
            _cppb.resolve_backend(cfg, "cpp", "rt")
            _cppb.resolve_backend(cfg, "cpp", "planner")
        tc = parse_teleop_config(cfg.get("teleop") or {})
        mp = Path(tc.map_path)
        if not mp.is_absolute():
            mp = DEVARM / mp
        joint_map = JointMapCalibration.load(mp)
        hcfg = parse_hand_servo_config(dict(cfg.get("hand_servo") or {}))
        open_cam_fn = hw.get("open_wrist_camera", _open_wrist_camera)
        cam_raw = open_cam_fn(cfg, required=True, live=True)
        camera = (
            cam_raw
            if isinstance(cam_raw, ThreadedWristCamTap)
            else ThreadedWristCamTap(cam_raw, name="teleop-wrist-cam")
        )
        if callable(getattr(camera, "warm_up", None)):
            camera.warm_up(10)
        T_he = hw.get("load_hand_eye", load_hand_eye)()
        if args.global_cam:
            global_cam = hw.get("init_global_cam_session", init_global_cam_session)(cfg, args, camera, DEVARM)
        runner_cls = hw.get("LiveHandServoRunner", LiveHandServoRunner)
        runtime = runner_cls(
            cfg, hcfg, T_he, camera=camera, detector=_NullDetector(),
            hw_factories=hw.get("runner_hw"), no_estop=False, log_enabled=True,
        )
        runtime.connect_and_ready()
        if getattr(runtime.grasp_driver, "_trace", None) is None:
            raise StartupGateError("500 Hz RtMotionTrace is required but unavailable")

        gcfg = ((cfg.get("grasp_pipeline") or {}).get("grasp") or {})
        ik_cfg = (gcfg.get("ik_candidates") or {})
        tip_beyond = geom["fingertip_beyond_tcp_m"]
        fht_m = geom["finger_half_thickness_m"]
        half_span_m = geom["finger_half_span_m"]
        finger_len_m = geom["finger_len_m"]
        arm_planner = None
        if "ArmPlanner" in hw:
            arm_planner = hw["ArmPlanner"]()
        else:
            try:
                lim = _ap.MotionLimits(
                    finger_clearance_m=float(ik_cfg.get("finger_clearance_m", 0.015)),
                    body_clearance_m=float(ik_cfg.get("body_clearance_m", 0.03)),
                )
                arm_planner = _ap.ArmPlanner(
                    T_he, lim, FingerGeom(
                        half_span_m=half_span_m,
                        beyond_tcp_m=tip_beyond,
                        finger_len_m=finger_len_m,
                        half_thickness_m=fht_m,
                    ),
                    lambda _x, _y: float(tc.table_z_m),
                    model=getattr(runtime.robot, "model", runtime.robot),
                    collision_cfg=ik_cfg.get("collision"),
                )
                if not arm_planner._ensure_collision_model():
                    raise StartupGateError(f"collision model build failed: {getattr(arm_planner, '_col_error', 'unknown')}")
            except Exception as exc:
                raise StartupGateError(f"ArmPlanner rigid-body self-collision init failed: {exc}") from exc

        bridge = TeleopSafetyBridge(
            tc, joint_map, joint_lo=runtime.ik.lo, joint_hi=runtime.ik.hi,
            fk_tcp_fn=runtime.ik.fk_tcp, full_cfg=cfg, T_hand_eye=T_he,
            cpp_planner=getattr(runtime.ik, "_planner", None), arm_planner=arm_planner,
            finger_pts=getattr(runtime.ik, "finger_pts", None), housing_pts=getattr(runtime.ik, "housing_pts", None),
            fingertip_beyond_tcp_m=tip_beyond, finger_half_thickness_m=fht_m, max_joint_vel=runtime._max_jvel,
        )
        q0 = runtime._read_cached_q()
        if q0 is None:
            raise StartupGateError("follower feedback unavailable before arming")
        bridge.arm(q0)
        dcfg = parse_dataset_log_config(
            cfg.get("dataset_log"), cli_enabled=True, cli_stream=True, cli_stream_fps=tc.record_fps,
        )
        recorder = hw.get("DatasetRecorder", DatasetRecorder)(dcfg, project_root=DEVARM, runtime_config=cfg)
        if not recorder.enabled:
            raise StartupGateError(f"dataset recorder disabled: {recorder.disabled_reason}")
        stream = getattr(runtime.controller, "_smooth_stream", None)
        if stream is None:
            raise StartupGateError("RtStreamFacade missing")
        sess = TeleopCollectSession(
            bridge=bridge, recorder=recorder, stream=stream,
            grasp_driver=runtime.grasp_driver, ik=runtime.ik, teleop_cfg=tc,
        )
        leader_cls = hw.get("LeaderArmReader", LeaderArmReader)
        leader = leader_cls(tc.leader_port, tc.leader_baudrate, joint_map.leader_ids())
        leader.connect()

        def _on_wrist_tap(color_bgr, depth_mm, meta, t_arrival):
            if not sess.recording:
                return
            m = meta or {}
            g_bgr = read_global_cam_bgr(global_cam) if global_cam is not None else None
            t_exp = m.get("t_mono_exposure") or m.get("t_mono_arrival") or t_arrival
            sess.handle_camera_frame(
                color_bgr,
                depth=depth_mm,
                global_bgr=g_bgr,
                phase="teleop_active",
                t_cam_mono=t_exp,
                frame_seq=m.get("tap_seq") or m.get("seq"),
            )

        if callable(getattr(camera, "set_tap", None)):
            camera.set_tap(_on_wrist_tap)

        smolvla_raw = dict(cfg.get("smolvla_hybrid") or {})
        handoff_height_m = float(smolvla_raw.get("handoff_height_m", 0.12))
        handoff_mode = str(getattr(args, "handoff_mode", "auto") or "auto")
        target_locator_fn = hw.get("target_locator_fn")

        def _move_to_handoff_or_ready() -> None:
            _move_ready_fn = hw.get("move_ready", _move_ready)
            if tc.episode_scope == "handoff_grasp" and handoff_mode == "auto":
                hres = move_to_standard_handoff(
                    runtime,
                    handoff_height_m=handoff_height_m,
                    table_z_m=tc.table_z_m,
                    vel_scale=tc.vel_scale,
                    target_locator_fn=target_locator_fn,
                    arm_planner=arm_planner,
                )
                if hres.get("ok"):
                    print(
                        f"[teleop] moved to standard {handoff_height_m * 100:.0f}cm handoff pose "
                        f"(tilt={hres.get('info', {}).get('tilt_deg', '?')}deg); align leader to engage",
                        flush=True,
                    )
                    return
                print(
                    f"[teleop][WARN] handoff target unavailable ({hres.get('reason')}); falling back to ready",
                    flush=True,
                )
            _move_ready_fn(runtime.controller, runtime._ready_cfg)
            print("[teleop] moved to ready fallback pose; align leader to engage", flush=True)

        plan_episodes = []
        plan_idx = 0
        if args.plan:
            plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
            plan_episodes = list(plan.get("episodes") or [])
        if sys.stdin.isatty() and "read_key" not in hw:
            stdin_fd = sys.stdin.fileno()
            orig_term = termios.tcgetattr(stdin_fd)
            tty.setcbreak(stdin_fd)

        print(
            "[teleop] LIVE ACTIVE. Keys: H=handoff/ready, A=auto-align toggle, S=start/record, "
            "Y/Enter=save-ok, F=save-fail, X=discard, R=re-align, Space=cancel align, Q=safe-exit. ALIGNING 不录帧。",
            flush=True,
        )
        period = 1.0 / float(tc.poll_hz)
        loop_count = 0
        while not quit_requested and (max_loops is None or loop_count < int(max_loops)):
            loop_count += 1
            t0 = time.monotonic()
            if runtime.estop is not None and getattr(runtime.estop, "latched", False):
                sess.cancel_auto_align(cut_stream=False)
                bridge.estop()
            elif bridge.state == "ESTOP_HOLD":
                bridge.clear_estop()
            sample = leader.read()
            q_follower = runtime._read_cached_q()
            if q_follower is None:
                sess.cancel_auto_align(cut_stream=False)
                bridge.update(None, bridge.q_safe if bridge.q_safe is not None else np.zeros(6))
                sess._cut_stream(0.12)
            elif sess.auto_align_active:
                prev_st = bridge.state
                out_al = sess.step_auto_align(sample.positions_deg if sample.ok else None, q_follower)
                if prev_st != "ACTIVE" and out_al.state == "ACTIVE":
                    print(f"[teleop] auto-align converged -> ACTIVE (err={out_al.align_err_deg:.2f}deg)", flush=True)
            elif sample.ok and sample.positions_deg is not None:
                sess.execute_sample(sample.positions_deg, q_follower)
            else:
                bridge.update(None, q_follower)
                if bridge.state in ("FAULT_HOLD", "ESTOP_HOLD"):
                    sess._cut_stream(0.12)

            try:
                ch = None
                if "read_key" in hw:
                    ch = hw["read_key"](loop_count)
                elif select.select([sys.stdin], [], [], 0.0)[0]:
                    ch = sys.stdin.read(1)
                if ch is not None:
                    ch = str(ch).lower()
                    if ch == " " or ch == "space":
                        sess.cancel_auto_align(cut_stream=True)
                        print("[teleop] auto-align cancelled by operator", flush=True)
                    elif ch == "h" and not sess.recording:
                        sess.cancel_auto_align(cut_stream=False)
                        bridge.disarm()
                        runtime._wait_stream_cut("teleop_handoff", stop_s=0.15, wait_s=0.35)
                        _move_to_handoff_or_ready()
                        q_after = runtime._read_cached_q()
                        if q_after is not None:
                            bridge.arm(q_after)
                    elif ch == "a":
                        if sess.auto_align_active:
                            sess.cancel_auto_align(cut_stream=True)
                            print("[teleop] auto-align paused", flush=True)
                        elif bridge.state == "ALIGNING" and sample.ok and sample.positions_deg is not None:
                            if sess.enable_auto_align(sample.positions_deg):
                                print("[teleop] smooth auto-align started (any Space/A cancels)", flush=True)
                    elif ch == "s" and sess.episode_id is None:
                        meta = plan_episodes[plan_idx] if plan_idx < len(plan_episodes) else {}
                        if meta:
                            print(
                                f"[teleop] plan #{meta.get('episode_seq')} slot={meta.get('placement_slot')} "
                                f"split={meta.get('split_tag')} rec={meta.get('is_recovery_demo')} "
                                f"note={meta.get('operator_note', '')}",
                                flush=True,
                            )
                        sess.start_episode(
                            placement_slot=str(meta.get("placement_slot", "")),
                            split_tag=str(meta.get("split_tag", "train")),
                            task_text=str(meta.get("task_text", "grasp the wooden block")),
                            is_recovery_demo=bool(meta.get("is_recovery_demo", False)),
                        )
                        if bridge.state == "ACTIVE":
                            sess.begin_recording()
                            print(f"[teleop] recording {sess.episode_id}", flush=True)
                        else:
                            print("[teleop] episode created in ALIGNING; recording starts only after ACTIVE + S", flush=True)
                    elif ch == "s" and sess.episode_id is not None and not sess.recording and bridge.state == "ACTIVE":
                        sess.begin_recording()
                        print(f"[teleop] recording {sess.episode_id}", flush=True)
                    elif ch in ("y", "\n", "\r") and sess.episode_id is not None:
                        sess.cancel_auto_align(cut_stream=False)
                        sess.finish_episode(ok=True)
                        plan_idx += 1
                        print("[teleop] episode marked ok", flush=True)
                        if tc.episode_scope == "handoff_grasp":
                            bridge.disarm()
                            runtime._wait_stream_cut("teleop_lift", stop_s=0.15, wait_s=0.35)
                            hw.get("move_ready", _move_ready)(runtime.controller, runtime._ready_cfg)
                            q_after = runtime._read_cached_q()
                            if q_after is not None:
                                bridge.arm(q_after)
                            print("[teleop] C++ lifted held object to ready (no mid-air release); confirm clear before next episode", flush=True)
                    elif ch == "f" and sess.episode_id is not None:
                        sess.cancel_auto_align(cut_stream=False)
                        sess.finish_episode(ok=False, failure_code="operator_failed")
                        plan_idx += 1
                        print("[teleop] episode marked failed", flush=True)
                    elif ch == "x" and sess.episode_id is not None:
                        sess.cancel_auto_align(cut_stream=False)
                        sess.discard_episode()
                        print("[teleop] episode discarded (.partial queued for removal)", flush=True)
                    elif ch == "r":
                        sess.cancel_auto_align(cut_stream=False)
                        bridge.disarm()
                        runtime._wait_stream_cut("teleop_realign", stop_s=0.15, wait_s=0.35)
                        _move_to_handoff_or_ready()
                        q_after = runtime._read_cached_q()
                        bridge.arm(q_after if q_after is not None else bridge.q_safe)
                        print("[teleop] re-positioned & re-armed ALIGNING", flush=True)
                    elif ch == "q":
                        sess.cancel_auto_align(cut_stream=True)
                        quit_requested = True
            except Exception as exc:
                print(f"[teleop][WARN] key action error: {exc}", file=sys.stderr, flush=True)

            rem = period - (time.monotonic() - t0)
            if rem > 0.0 and max_loops is None:
                time.sleep(rem)

        if sess.episode_id is not None:
            sess.finish_episode(ok=False, abort_reason="operator_quit")
        return 0
    except Exception as exc:
        print(f"[teleop][FATAL] live startup/runtime failed: {exc}", file=sys.stderr)
        return 2
    finally:
        if camera is not None and callable(getattr(camera, "set_tap", None)):
            try:
                camera.set_tap(None)
            except Exception:
                pass
        if stdin_fd is not None and orig_term is not None:
            try:
                termios.tcsetattr(stdin_fd, termios.TCSADRAIN, orig_term)
            except Exception:
                pass
        for sig, prev in prev_handlers.items():
            try:
                signal.signal(sig, prev)
            except Exception:
                pass
        if leader is not None:
            leader.close()
        if recorder is not None:
            try:
                recorder.close(timeout_s=5.0)
            except Exception:
                pass
        if global_cam is not None and hasattr(global_cam, "close"):
            try:
                global_cam.close()
            except Exception:
                pass
        if runtime is not None:
            try:
                if getattr(runtime, "grasp_driver", None) is not None and runtime.grasp_driver.is_teleop_holding():
                    print("[teleop][Exit] 夹爪处于阻抗持物状态——携物经 safe_exit 落座支撑位后才允许松爪", file=sys.stderr, flush=True)
                runtime.close()
            except Exception as exc:
                print(f"[teleop][WARN] runtime.close failed: {exc}", file=sys.stderr)
        elif camera is not None and hasattr(camera, "close"):
            try:
                camera.close()
            except Exception:
                pass


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--live", action="store_true", help="powered hardware run (fail-closed startup gates)")
    p.add_argument("--sim-only", action="store_true")
    p.add_argument("--no-estop", action="store_true")
    p.add_argument("--leader-port", default=None)
    p.add_argument("--plan", default=None)
    p.add_argument("--vel-scale", type=float, default=None)
    p.add_argument("--episode-scope", choices=("handoff_grasp", "full_pick_place"), default=None)
    p.add_argument("--gripper-mode", choices=("impedance", "binary_grasp"), default=None)
    p.add_argument("--handoff-mode", choices=("auto", "ready"), default="auto", help="H/R key target pose in handoff_grasp")
    p.add_argument("--global-cam", action="store_true")
    p.add_argument("--workspace-dir", default=None, help="override hot workspace root (writes episodes_hot/ and checks >=8GB free)")
    p.add_argument("--config", default=str(DEVARM / "config" / "default.yaml"))
    p.add_argument("--selftest", action="store_true")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.selftest:
        return _selftest()
    cfg = load_cfg(Path(args.config))
    terr = dict(cfg.get("teleop") or {})
    if args.leader_port:
        terr["leader_port"] = args.leader_port
    if args.vel_scale is not None:
        terr["vel_scale"] = float(args.vel_scale)
    if args.episode_scope is not None:
        terr["episode_scope"] = args.episode_scope
    if args.gripper_mode is not None:
        terr["gripper_mode"] = args.gripper_mode
    cfg["teleop"] = terr
    try:
        apply_workspace_dir(cfg, args.workspace_dir)
        if args.live or args.sim_only:
            require_gripper_geom(cfg)
    except StartupGateError as exc:
        _print_gate_errors([str(exc)])
        return 2
    errors = validate_teleop_startup(
        cfg, live=bool(args.live), no_estop=bool(args.no_estop), sim_only=bool(args.sim_only),
        project_root=DEVARM, require_trace=False,
    )
    if errors:
        _print_gate_errors(errors)
        return 2
    if args.sim_only:
        print("[teleop] sim-only startup gates passed; use --selftest for the offline closed-loop contract")
        return 0
    if args.live:
        return run_live(args, cfg)
    print("teleop_collect: specify --live, --sim-only, or --selftest", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
