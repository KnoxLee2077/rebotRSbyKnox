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
    with_teleop_ready_pose,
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
    from utils.hand_servo_core import parse_hand_servo_config, plan_hand_servo_quintic_chunk
    from utils.hand_servo_flow import LiveHandServoRunner, load_hand_eye, resolve_sim_cam_q
    from utils.live_loop import close_live_ui_servers, start_scene_3d_server
    from utils.live_ui import AsyncRgbdPreview, has_desktop_display
    from utils.safe_exit import _move_ready
    from utils.scene_3d_ref import parse_scene_3d_config
    from utils.smolvla_hybrid_flow import (
        _cpp_ptp_cfg_from_runtime,
        _stream_wait_done,
        move_to_standard_handoff,
    )
    from utils.transforms import pose6d_to_mat4
    from utils.camera_utils import compose_cam_to_base_transform, hand_eye_compensation_matrix
    from utils.base_frame_grasp import PALM_HOUSING_BACK_X_M, PALM_HOUSING_HALF_Z_M

    hw = dict(hw_factories or {})
    runtime = None
    bridge = None
    leader = None
    recorder = None
    cam_raw = None
    camera = None
    global_cam = None
    preview = None
    scene_3d_worker = None
    scene_3d_server = None
    eff_s3d = None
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
        cfg = with_teleop_ready_pose(cfg, tc)
        if tc.ready_pose_j1_deg is not None:
            _rrp = (cfg.get("robot") or {}).get("ready_pose") or {}
            print(
                f"[teleop] ready_pose (teleop-only): J1={float(tc.ready_pose_j1_deg):+.2f} deg "
                f"(x={float(_rrp.get('x', 0.0)):.4f}, y={float(_rrp.get('y', 0.0)):.4f}, "
                f"yaw={math.degrees(float(_rrp.get('yaw', 0.0))):.2f} deg)",
                flush=True,
            )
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
        s3d_cfg = parse_scene_3d_config(cfg)
        if bool(getattr(args, "scene_3d", False)) or s3d_cfg.enabled:
            if bool(getattr(args, "scene_3d_live_map", False)):
                cfg.setdefault("scene_3d", {}).setdefault("persistent_map", {})["enabled"] = True
                s3d_cfg = parse_scene_3d_config(cfg)
            if bool(getattr(args, "scene_3d_cpp", False)):
                cfg.setdefault("scene_3d", {})["cpp_backend"] = True
                s3d_cfg = parse_scene_3d_config(cfg)
            start_s3d_fn = hw.get("start_scene_3d_server", start_scene_3d_server)
            ok_s3d, scene_3d_worker, scene_3d_server, _nbv, eff_s3d = start_s3d_fn(
                argparse.Namespace(
                    scene_3d=bool(getattr(args, "scene_3d", False) or s3d_cfg.enabled),
                    scene_3d_port=getattr(args, "scene_3d_port", None),
                    scene_3d_log=False,
                    dry_run=False,
                ),
                cfg, s3d_cfg, camera, T_he, None,
            )
            if not ok_s3d:
                raise StartupGateError("--scene-3d server startup failed before power-on")
        runner_cls = hw.get("LiveHandServoRunner", LiveHandServoRunner)
        runtime = runner_cls(
            cfg, hcfg, T_he, camera=camera, detector=_NullDetector(),
            hw_factories=hw.get("runner_hw"), no_estop=False, log_enabled=True,
        )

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

        # Pre-power fail-closed config/collision validation runs strictly BEFORE
        # runtime.connect_and_ready() powers motors or creates GraspDriver.
        use_cpp_teleop = str(getattr(args, "teleop_backend", "python")) == "cpp"
        flat_teleop_cfg = None
        cpp_pkg_dirs = None
        if use_cpp_teleop:
            from utils.rs_kinematics.model import resolve_urdf
            from utils.teleop_native import (
                NativeTeleopController,
                build_flat_teleop_config,
                validate_native_teleop_config,
            )

            cbox = ((cfg.get("scene_3d") or {}).get("camera_box_tcp") or {})
            ml = (cfg.get("robot") or {}).get("motion_limits") or {}
            jerk = ml.get("max_joint_jerk_rad_s3")
            if not isinstance(jerk, (list, tuple)) or len(jerk) != 6:
                raise StartupGateError("robot.motion_limits.max_joint_jerk_rad_s3 must be a 6-vector for cpp teleop")
            acc_vec = [float(tc.max_joint_acc_arm)] * 3 + [float(tc.max_joint_acc_wrist)] * 3
            grip_open_max = tc.gripper_open_max_rad
            if grip_open_max is None:
                grip_open_max = float(joint_map.joints[6]["follower_limit_rad"][1])

            class _TCfgView:
                pass

            tcv = _TCfgView()
            tcv.__dict__.update(dict(tc.__dict__))
            tcv.gripper_open_max_rad = float(grip_open_max)
            flat_teleop_cfg = build_flat_teleop_config(
                tc=tcv, joint_map_entries=joint_map.joints,
                joint_lo=runtime.ik.lo, joint_hi=runtime.ik.hi,
                max_joint_vel=tc.max_joint_vel or runtime._max_jvel,
                max_joint_acc=acc_vec, max_joint_jerk=jerk,
                T_hand_eye=T_he, T_he_comp=hand_eye_compensation_matrix(cfg),
                cam_box_size_m=cbox.get("size_m"),
                cam_box_offset_m=cbox.get("center_offset_from_cam_m"),
                fingertip_beyond_tcp_m=tip_beyond,
                finger_half_thickness_m=fht_m,
                palm_half_z_m=PALM_HOUSING_HALF_Z_M,
                palm_back_x_m=PALM_HOUSING_BACK_X_M,
                collision_gripper_q=(0.04, 0.04),
                camera_bracket=None,
            )
            _urdf, cpp_pkg_dirs, _ = resolve_urdf(None)
            try:
                validate_native_teleop_config(
                    flat_teleop_cfg, cpp_pkg_dirs, urdf_path=str(_urdf)
                )
            except Exception as exc:
                raise StartupGateError(f"cpp teleop core preflight failed before power-on: {exc}") from exc
        else:
            bridge = TeleopSafetyBridge(
                tc, joint_map, joint_lo=runtime.ik.lo, joint_hi=runtime.ik.hi,
                fk_tcp_fn=runtime.ik.fk_tcp, full_cfg=cfg, T_hand_eye=T_he,
                cpp_planner=getattr(runtime.ik, "_planner", None), arm_planner=arm_planner,
                finger_pts=getattr(runtime.ik, "finger_pts", None), housing_pts=getattr(runtime.ik, "housing_pts", None),
                fingertip_beyond_tcp_m=tip_beyond, finger_half_thickness_m=fht_m, max_joint_vel=runtime._max_jvel,
            )

        dcfg = parse_dataset_log_config(
            cfg.get("dataset_log"), cli_enabled=True, cli_stream=True, cli_stream_fps=tc.record_fps,
        )
        recorder = hw.get("DatasetRecorder", DatasetRecorder)(dcfg, project_root=DEVARM, runtime_config=cfg)
        if not recorder.enabled:
            raise StartupGateError(f"dataset recorder disabled: {recorder.disabled_reason}")

        # Open and verify the leader arm serial port BEFORE powering on follower
        # motors (runtime.connect_and_ready), so serial glitches fail cold on rest.
        eff_leader_port = str(tc.leader_port)
        leader_cls = hw.get("LeaderArmReader", LeaderArmReader)
        if (
            leader_cls is LeaderArmReader
            and not getattr(args, "leader_port", None)
            and eff_leader_port == "/dev/ttyUSB0"
            and not Path(eff_leader_port).exists()
        ):
            by_id = Path("/dev/serial/by-id")
            cands = sorted(by_id.glob("usb-1a86_USB_Serial*")) if by_id.is_dir() else []
            if len(cands) == 1:
                eff_leader_port = str(cands[0])
                print(
                    f"[teleop][WARN] {tc.leader_port} 不存在，自动改用持久化串口 {eff_leader_port}",
                    flush=True,
                )
        leader = leader_cls(
            eff_leader_port,
            tc.leader_baudrate,
            joint_map.leader_ids(),
            damping_power_mw=tc.leader_damping_power_mw,
        )
        leader.connect()

        # GraspDriver (_trace, _rt_core) is constructed inside connect_and_ready().
        runtime.connect_and_ready()
        if getattr(runtime.grasp_driver, "_trace", None) is None:
            raise StartupGateError("500 Hz RtMotionTrace is required but unavailable")
        if use_cpp_teleop:
            rt_core = getattr(runtime.grasp_driver, "_rt_core", None)
            if rt_core is None or not hasattr(rt_core, "teleop_configure"):
                raise StartupGateError(
                    "--teleop-backend cpp requires a rebuilt RtLoopCore with teleop_configure")
            try:
                bridge = NativeTeleopController(
                    rt_core, flat_teleop_cfg, cpp_pkg_dirs, joint_map=joint_map,
                    full_cfg=cfg, T_he=T_he)
            except Exception as exc:
                raise StartupGateError(f"cpp teleop core init failed before power-on: {exc}") from exc
        q0 = runtime._read_cached_q()
        if q0 is None:
            raise StartupGateError("follower feedback unavailable before arming")
        bridge.arm(q0)
        stream = getattr(runtime.controller, "_smooth_stream", None)
        if stream is None:
            raise StartupGateError("RtStreamFacade missing")
        sess = TeleopCollectSession(
            bridge=bridge, recorder=recorder, stream=stream,
            grasp_driver=runtime.grasp_driver, ik=runtime.ik, teleop_cfg=tc,
        )
        if (
            any(p > 0 for p in tc.leader_damping_power_mw)
            or tc.leader_one_euro_min_cutoff > 0.0
            or tc.leader_filter_alpha < 1.0
            or tc.leader_deadzone_deg > 0.0
        ):
            flt_desc = (
                f"one_euro=(fc={tc.leader_one_euro_min_cutoff:.2f}Hz,beta={tc.leader_one_euro_beta:.2f})"
                if tc.leader_one_euro_min_cutoff > 0.0
                else f"filter_alpha={tc.leader_filter_alpha:.2f}"
            )
            print(
                f"[teleop] leader {flt_desc} deadzone={tc.leader_deadzone_deg:.2f}deg "
                f"vel_scale={tc.vel_scale:.2f} acc=({tc.max_joint_acc_arm:.1f}/{tc.max_joint_acc_wrist:.1f}) "
                f"hover_lock=({tc.hover_lock_arm_deg:.1f}/{tc.hover_lock_wrist_deg:.1f}deg) "
                f"pinch_hold={tc.pinch_hold_s:.2f}s damping_mw={list(tc.leader_damping_power_mw)} "
                f"gripper_open_ratio={tc.gripper_leader_open_ratio:.2f} "
                f"gripper_max_rad={tc.gripper_open_max_rad if tc.gripper_open_max_rad is not None else 'map'}",
                flush=True,
            )
        print(
            f"[teleop] floor_guard: table_z={tc.table_z_m * 1000.0:.1f}mm "
            f"floor_margin={tc.floor_extra_margin_m * 1000.0:.1f}mm wall_slide={bool(tc.wall_slide_mode)}",
            flush=True,
        )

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
                # 20261209-01 T3: record the fallback so export can skip episodes
                # whose start pose is not the uniform handoff pose.
                sess.note_handoff_fallback(True, reason=str(hres.get("reason") or ""))
            _move_ready_fn(runtime.controller, runtime._ready_cfg)
            print("[teleop] moved to ready fallback pose; align leader to engage", flush=True)

        plan_episodes = []
        plan_idx = 0
        plan_top_task_text = ""
        if args.plan:
            plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
            plan_episodes = list(plan.get("episodes") or [])
            plan_top_task_text = str(plan.get("task_text") or "").strip()
        cli_task_text = str(getattr(args, "task_text", None) or "").strip()

        def _resolve_task_text(meta: dict) -> str:
            if cli_task_text:
                return cli_task_text
            meta_txt = str((meta or {}).get("task_text") or "").strip()
            if meta_txt:
                return meta_txt
            if plan_top_task_text:
                return plan_top_task_text
            return "grasp the wooden block"
        if sys.stdin.isatty() and "read_key" not in hw:
            stdin_fd = sys.stdin.fileno()
            orig_term = termios.tcgetattr(stdin_fd)
            tty.setcbreak(stdin_fd)

        def _joint_space_return_to_ready(vel_scale_ret: float = 0.45) -> bool:
            """Safe joint-space return to ready before safe_exit so deep wrist
            poses (J4 near -85 deg) never get stranded by Cartesian lift IK."""
            if "joint_return_ready" in hw:
                return bool(hw["joint_return_ready"]())
            if runtime is None or (runtime.estop is not None and getattr(runtime.estop, "latched", False)):
                return False
            q_cur = runtime._read_cached_q()
            if q_cur is None:
                return False
            q_cur = np.asarray(q_cur, dtype=np.float64).reshape(6)
            rc = dict(getattr(runtime, "_ready_cfg", {}) or {})
            if not rc:
                return False
            T_ready = pose6d_to_mat4(
                float(rc.get("x", 0.27)), float(rc.get("y", -0.12)), float(rc.get("z", 0.30)),
                float(rc.get("roll", 0.0)), float(rc.get("pitch", 1.25)), float(rc.get("yaw", -0.44)),
            )
            planner = getattr(getattr(runtime, "ik", None), "_planner", None)
            q_ready = None
            if planner is not None and callable(getattr(planner, "solve_ik_checked", None)):
                try:
                    q_ik, _ = planner.solve_ik_checked(T_ready, q_cur, math.radians(3.0))
                    if q_ik is not None:
                        cand = np.asarray(q_ik, dtype=np.float64).reshape(6)
                        if np.all(np.isfinite(cand)):
                            q_ready = cand
                except Exception:
                    q_ready = None
            if q_ready is None:
                try:
                    q_ready = resolve_sim_cam_q("ready", cfg=cfg, robot=getattr(runtime, "robot", None))
                except Exception:
                    return False
            if float(np.max(np.abs(q_ready - q_cur))) <= math.radians(3.0):
                return True
            Q = V = A = None
            dur_s = 1.2
            if planner is not None and callable(getattr(planner, "plan_phase_sync_ptp", None)):
                try:
                    pcfg = _cpp_ptp_cfg_from_runtime(runtime, vel_scale=vel_scale_ret, table_z_m=tc.table_z_m)
                    res = planner.plan_phase_sync_ptp(np.asarray(T_ready, dtype=np.float64), q_cur, q_ready, pcfg)
                    if res.get("ok"):
                        Q = np.asarray(res["Q"], dtype=np.float64)
                        V = np.asarray(res["V"], dtype=np.float64)
                        A = np.asarray(res["A"], dtype=np.float64)
                        dur_s = float(res.get("duration_s", max(0.05, len(Q) * 0.01)))
                except Exception:
                    Q = None
            if Q is None:
                try:
                    ch = plan_hand_servo_quintic_chunk(
                        q_cur, np.zeros(6), np.zeros(6), q_ready,
                        dt=0.01,
                        max_joint_vel=getattr(runtime, "_max_jvel", [0.9, 0.9, 0.9, 1.5, 1.5, 1.5]),
                        max_joint_acc_vec=[4.0] * 6,
                        max_tcp_vel_m_s=0.30,
                        fk_fn=getattr(runtime.ik, "fk_tcp", None),
                        min_duration_s=0.80,
                        horizon_s=3.5,
                        vel_scale=float(vel_scale_ret),
                        joint_lo=getattr(runtime.ik, "lo", [-2.9] * 6),
                        joint_hi=getattr(runtime.ik, "hi", [2.9] * 6),
                    )
                    if ch.get("ok", True):
                        Q = np.asarray(ch["Q"], dtype=np.float64)
                        V = np.asarray(ch["V"], dtype=np.float64)
                        A = np.asarray(ch["A"], dtype=np.float64)
                        dur_s = float(ch.get("duration_s", max(0.05, len(Q) * 0.01)))
                except Exception:
                    return False
            if Q is None:
                return False
            if arm_planner is not None:
                try:
                    if hasattr(arm_planner, "check_collision_traj") and bool(getattr(arm_planner, "_col_enabled", False)):
                        ok_c, _ = arm_planner.check_collision_traj(Q, None, block_mode="none", interpolate=False, use_cpp=bool(getattr(arm_planner, "_col_use_cpp", False)))
                        if not ok_c:
                            return False
                    elif hasattr(arm_planner, "_collision_check_q"):
                        for row in Q[::5]:
                            if arm_planner._collision_check_q(row, scene=None, block_mode="none"):
                                return False
                except Exception:
                    return False
            print(f"[teleop][Exit] 关节空间平滑回 ready（约 {dur_s:.1f}s，绕开深弯笛卡尔 IK 死区）...", flush=True)
            runtime._wait_stream_cut("teleop_exit_ready", stop_s=0.15, wait_s=0.30)
            stream.load(Q, 0.01, t0=time.perf_counter() + 0.002, V=V, A=A)
            if hasattr(stream, "active"):
                wres = _stream_wait_done(runtime, duration_s=dur_s)
                return wres == "ok"
            return True

        print(
            "[teleop] 就绪（已冻结保持）。极简操作：Space = 开始控制/录帧 ↔ 再次按 Space = 柔刹冻结；"
            "Q = 保存并安全回位关机。（进阶键：C精调减速挡0.4x / Y保存下一条 / X丢弃 / H交接位 / A自动对齐 / S录帧 / R回位）",
            flush=True,
        )
        is_test_stub = ("read_key" in hw) or (max_loops is not None)
        no_preview = bool(getattr(args, "no_preview", False))
        want_preview = (not no_preview) and (bool(hw.get("open_preview", False)) or not is_test_stub)
        if want_preview:
            if hw.get("cv2_mod") is None and not has_desktop_display():
                print(
                    "[teleop][WARN] 未检测到桌面 DISPLAY/WAYLAND，跳过 OpenCV RGB+RGBD 窗口（可加 --scene-3d 开启网页 3D 查看器）",
                    flush=True,
                )
            else:
                preview = AsyncRgbdPreview(
                    panel_width=int(getattr(args, "preview_width", 560) or 560),
                    mode=str(getattr(args, "preview_mode", "depth") or "depth"),
                    cv2_mod=hw.get("cv2_mod"),
                )
                if preview.start():
                    print(
                        "[teleop] Gemini 305 实时窗口已打开 (RGB | Depth->RGB)："
                        "左键点测三维坐标 / 右键回中 | m=深度/高度 b=RGB叠加 t=锁桌面 e=边缘 | "
                        "V=离合/相对接管 Space=跟手/冻结 Q=退出",
                        flush=True,
                    )
                else:
                    preview = None

        last_announced_state: str | None = bridge.state
        last_announced_key: tuple | None = None
        last_warn_t = 0.0
        last_hud_t = 0.0
        last_tip_z_mm: float | None = None
        last_j4_margin_deg: float | None = None
        last_s3d_t = -float("inf")
        auto_record_on_active = False

        def _announce_state(out_obj, *, leader_err: str = "") -> None:
            nonlocal last_announced_state, last_announced_key, last_warn_t
            if out_obj is None:
                return
            st = str(out_obj.state)
            rsn = str(out_obj.reason or "")
            viols = tuple(getattr(out_obj, "violations", ()) or ())
            err_deg = float(getattr(out_obj, "align_err_deg", 0.0) or 0.0)
            now_m = time.monotonic()
            key = (st, rsn, viols, leader_err if st == "FAULT_HOLD" else "")
            if key == last_announced_key and (not viols or now_m - last_warn_t < 2.0):
                return
            if st == "ACTIVE" and not viols:
                if last_announced_state != "ACTIVE":
                    print(f"[teleop][ACTIVE] 进入实时跟随（主从偏差 {err_deg:.1f}deg）", flush=True)
            elif st == "ACTIVE" and viols:
                print(
                    f"[teleop][WALL] 贴紧虚拟墙滑动（{'+'.join(viols)}）——保持跟手不冻死，往回轻拉即可离开边界",
                    flush=True,
                )
                last_warn_t = now_m
            elif st == "ALIGNING" and (
                last_announced_state in ("ACTIVE", "FAULT_HOLD", "ESTOP_HOLD")
                or rsn.startswith("auto_align_")
            ):
                v_note = f", viol={'+'.join(viols)}" if viols else ""
                print(
                    f"[teleop][PAUSE] 暂停跟随 -> ALIGNING（原因: {rsn}{v_note}, 偏差={err_deg:.1f}deg）——"
                    "机械臂已柔刹保持；按 Space/A 自动对齐继续，按 Q 安全退出",
                    flush=True,
                )
                last_warn_t = now_m
            elif st == "FAULT_HOLD":
                extra_err = f", leader={leader_err}" if leader_err else ""
                print(
                    f"[teleop][HOLD] 进入保护保持 FAULT_HOLD（原因: {rsn}{extra_err}）——"
                    "机械臂原地刚性保持；确认正常后按 Space/A 原地恢复对齐，按 Q 安全折叠退出",
                    flush=True,
                )
                last_warn_t = now_m
            elif st == "ESTOP_HOLD":
                es_obj = runtime.estop
                rec_m = str((getattr(es_obj, "cfg", {}) or {}).get("recovery_mode", "")).lower() if es_obj is not None else ""
                if rec_m == "hold_only":
                    print("[teleop][ESTOP] 急停保持中（hold_only）——确认机械臂与电机安全后按 A 原地解除急停回到 ALIGNING，或按 Q 安全退出", flush=True)
                else:
                    print("[teleop][ESTOP] 急停保持中——请确认安全后按 Q 走安全退出", flush=True)
                last_warn_t = now_m
            last_announced_state = st
            last_announced_key = key

        period = 1.0 / float(tc.poll_hz)
        loop_count = 0
        while not quit_requested and (max_loops is None or loop_count < int(max_loops)):
            loop_count += 1
            t0 = time.monotonic()
            if runtime.estop is not None and getattr(runtime.estop, "latched", False):
                sess.cancel_auto_align(cut_stream=False)
                auto_record_on_active = False
                bridge.estop()
            elif bridge.state == "ESTOP_HOLD":
                bridge.clear_estop()
            sample = leader.read()
            q_follower = runtime._read_cached_q()
            out_loop = None
            leader_err = "" if sample.ok else str(getattr(sample, "error", "") or "leader_read_failed")
            if q_follower is None:
                sess.cancel_auto_align(cut_stream=False)
                out_loop = bridge.update(None, bridge.q_safe if bridge.q_safe is not None else np.zeros(6))
                sess._cut_stream(0.25)
            elif sess.auto_align_active:
                prev_st = bridge.state
                out_loop = sess.step_auto_align(sample.positions_deg if sample.ok else None, q_follower)
                if prev_st != "ACTIVE" and out_loop.state == "ACTIVE":
                    print(f"[teleop] auto-align converged -> ACTIVE (err={out_loop.align_err_deg:.2f}deg)", flush=True)
            elif sample.ok and sample.positions_deg is not None:
                out_loop = sess.execute_sample(sample.positions_deg, q_follower)
            else:
                out_loop = bridge.update(None, q_follower)
                if bridge.state in ("FAULT_HOLD", "ESTOP_HOLD"):
                    sess._cut_stream(0.25)
                elif t0 - last_warn_t >= 1.0:
                    print(f"[teleop][WARN] 主臂读数抖动: {leader_err}", flush=True)
                    last_warn_t = t0

            # 20261209-01 T3: clutch edges tracked every loop for both backends;
            # the python backend also needs the stream-settle latch tick.
            sess.python_clutch_tick(now=t0)
            sess.sync_clutch_state(
                bool(getattr(bridge, "clutch_engaged", False)),
                getattr(bridge, "clutch_pause_start_t", None),
                getattr(bridge, "clutch_offset_rad", np.zeros(6)),
                now=t0,
            )

            if auto_record_on_active and out_loop is not None and out_loop.state == "ACTIVE":
                auto_record_on_active = False
                if sess.episode_id is None:
                    meta = plan_episodes[plan_idx] if plan_idx < len(plan_episodes) else {}
                    if meta:
                        print(
                            f"[teleop] plan #{meta.get('episode_seq')} slot={meta.get('placement_slot')} "
                            f"split={meta.get('split_tag')} rec={meta.get('is_recovery_demo')} "
                            f"note={meta.get('operator_note', '')}",
                            flush=True,
                        )
                    task_text = _resolve_task_text(meta)
                    sess.start_episode(
                        placement_slot=str(meta.get("placement_slot", "")),
                        split_tag=str(meta.get("split_tag", "train")),
                        task_text=task_text,
                        is_recovery_demo=bool(meta.get("is_recovery_demo", False)),
                    )
                if not sess.recording:
                    sess.begin_recording()
                    cur_meta = plan_episodes[plan_idx] if plan_idx < len(plan_episodes) else {}
                    print(
                        f"[teleop][ACTIVE] 已进入跟手控制（正在录制 {sess.episode_id}，"
                        f"scope={tc.episode_scope} task={_resolve_task_text(cur_meta)!r}）"
                        "——再按 Space 冻结，Q 保存并安全退出",
                        flush=True,
                    )

            _announce_state(out_loop, leader_err=leader_err)

            if (
                out_loop is not None
                and q_follower is not None
                and (t0 - last_hud_t >= 1.0 or last_tip_z_mm is None)
            ):
                try:
                    T_now = runtime.ik.fk_tcp(q_follower)
                    last_tip_z_mm = (float(T_now[2, 3]) + float(T_now[2, 0]) * tip_beyond) * 1000.0
                    last_j4_margin_deg = min(
                        math.degrees(float(q_follower[3] - runtime.ik.lo[3])),
                        math.degrees(float(runtime.ik.hi[3] - q_follower[3])),
                    )
                except Exception:
                    pass
                if max_loops is None and t0 - last_hud_t >= 1.0 and bridge.state == "ACTIVE" and last_tip_z_mm is not None and last_j4_margin_deg is not None:
                    last_hud_t = t0
                    wall_s = "+".join(out_loop.violations) if out_loop.violations else "ok"
                    rec_s = f"REC({sess.recorded_frames})" if sess.recording else "LIVE"
                    prec_s = f" [PREC {tc.precision_scale:.2f}x]" if getattr(bridge, "precision_mode", False) else ""
                    clutch_s = (
                        " [CLUTCH-BRAKE]" if getattr(bridge, "clutch_braking", False)
                        else " [CLUTCH-HOLD]" if getattr(bridge, "clutch_engaged", False)
                        else ""
                    )
                    rel_s = ""
                    try:
                        if getattr(bridge, "clutch_offset_active", False):
                            rel_s = f" REL maxΔ={max(abs(math.degrees(float(v))) for v in bridge.clutch_offset_rad):.0f}deg"
                    except Exception:
                        pass
                    print(
                        f"[teleop][HUD] {rec_s}{prec_s}{clutch_s} err={out_loop.align_err_deg:4.1f}deg "
                        f"tip_z={last_tip_z_mm:5.1f}mm J4_margin={last_j4_margin_deg:4.1f}deg wall={wall_s}{rel_s}",
                        flush=True,
                    )

            p_color = p_depth = None
            p_seq = 0
            K_cam = None
            if (preview is not None or scene_3d_worker is not None) and callable(getattr(camera, "peek_latest", None)):
                p_color, p_depth, _p_meta, p_seq = camera.peek_latest()
                if p_color is not None:
                    try:
                        k_raw = getattr(camera, "K", None)
                        if k_raw is not None:
                            K_cam = np.asarray(k_raw, dtype=np.float64)
                    except Exception:
                        K_cam = None

            preview_key = None
            if preview is not None:
                st_str = str(out_loop.state if out_loop is not None else bridge.state)
                rec_tag = f"REC({sess.recorded_frames})" if sess.recording else st_str
                err_val = float(out_loop.align_err_deg) if out_loop is not None else 0.0
                prec_tag = f" PREC({tc.precision_scale:.2f}x)" if getattr(bridge, "precision_mode", False) else ""
                clutch_tag = (
                    " CLUTCH-BRAKE" if getattr(bridge, "clutch_braking", False)
                    else " CLUTCH-HOLD" if getattr(bridge, "clutch_engaged", False)
                    else ""
                )
                rel_tag = ""
                try:
                    if getattr(bridge, "clutch_offset_active", False):
                        rel_tag = f" REL={max(abs(math.degrees(float(v))) for v in bridge.clutch_offset_rad):.0f}deg"
                except Exception:
                    pass
                tip_tag = f" tip_z={last_tip_z_mm:.0f}mm" if last_tip_z_mm is not None else ""
                hud_line = f"{rec_tag}{prec_tag}{clutch_tag} | scale={tc.vel_scale:.2f} err={err_val:.1f}deg{tip_tag}{rel_tag}"
                g_prev = read_global_cam_bgr(global_cam) if global_cam is not None else None
                preview.submit(
                    p_color, p_depth, K=K_cam, global_bgr=g_prev, hud_text=hud_line, cam_seq=p_seq,
                )
                preview_key = preview.pump_window()
                if preview_key == "__close__":
                    sess.cancel_auto_align(cut_stream=True)
                    quit_requested = True
                    preview_key = None
                    print("[teleop] 预览窗口已关闭 -> 正在保存并安全退出", flush=True)

            if (
                scene_3d_worker is not None
                and p_color is not None
                and p_depth is not None
                and K_cam is not None
                and (t0 - last_s3d_t) >= (1.0 / max(1.0, float(getattr(eff_s3d, "target_hz", 8.0))))
            ):
                last_s3d_t = t0
                s3d_Tcb = None
                if T_he is not None and q_follower is not None:
                    try:
                        s3d_Tcb = compose_cam_to_base_transform(runtime.ik.fk_tcp(q_follower), T_he, cfg)
                    except Exception:
                        s3d_Tcb = None
                scene_3d_worker.submit(
                    p_color, p_depth, K_cam, s3d_Tcb, q_follower, T_hand_eye=T_he,
                )

            try:
                ch = None
                if "read_key" in hw:
                    ch = hw["read_key"](loop_count)
                if ch is None and preview_key is not None:
                    ch = preview_key
                elif ch is None and "read_key" not in hw and select.select([sys.stdin], [], [], 0.0)[0]:
                    ch = sys.stdin.read(1)
                if ch is not None:
                    ch = str(ch).lower()
                    if ch == " " or ch == "space":
                        if sess.auto_align_active or bridge.state == "ACTIVE":
                            sess.cancel_auto_align(cut_stream=False)
                            sess._cut_stream(0.20)
                            sess.pause_recording()
                            auto_record_on_active = False
                            if getattr(bridge, "native_backend", False):
                                bridge.freeze()
                                last_announced_state = "ALIGNING"
                            else:
                                if q_follower is not None:
                                    bridge.arm(q_follower)
                                last_announced_state = bridge.state
                            last_announced_key = None
                            print(
                                f"[teleop][FREEZE] 已柔刹冻结保持（已录 {sess.recorded_frames} 帧）——"
                                "再按 Space 继续控制，Y 保存并下一条，X 丢弃，Q 保存并安全退出",
                                flush=True,
                            )
                        elif (
                            bridge.state in ("ALIGNING", "FAULT_HOLD")
                            and not (runtime.estop is not None and getattr(runtime.estop, "latched", False))
                            and q_follower is not None
                            and sample.ok
                            and sample.positions_deg is not None
                        ):
                            if bridge.state == "FAULT_HOLD":
                                bridge.arm(q_follower)
                            last_announced_state = bridge.state
                            last_announced_key = None
                            auto_record_on_active = True
                            if sess.enable_auto_align(sample.positions_deg):
                                print("[teleop] 开始平滑对齐 -> 即将进入跟手控制（随时再按 Space 冻结）", flush=True)
                    elif ch == "c" and bridge.state == "ACTIVE":
                        on = bridge.toggle_precision_mode()
                        if on:
                            print(
                                f"[teleop][PRECISION] 精调减速挡 ON（{tc.precision_scale:.2f}x 缩放，主臂动 10° 从臂细腻动 {10.0 * tc.precision_scale:.1f}°）——再按 C 恢复 1:1",
                                flush=True,
                            )
                        else:
                            print("[teleop][PRECISION] 精调减速挡 OFF（恢复 1:1 平滑跟随）", flush=True)
                    elif ch == "v":
                        # 20261209-01 T3: V = joint-space clutch.  In ALIGNING it
                        # is the alignment-free relative takeover; in ACTIVE it
                        # brakes the follower and decouples the 1:1 coupling.
                        if bridge.state == "ALIGNING":
                            ok_v, msg_v = bridge.engage_relative()
                            if ok_v:
                                sess.sync_clutch_state(
                                    bool(getattr(bridge, "clutch_engaged", False)),
                                    getattr(bridge, "clutch_pause_start_t", None),
                                    getattr(bridge, "clutch_offset_rad", np.zeros(6)),
                                    now=t0,
                                    at_start=True,
                                )
                                last_announced_state = bridge.state
                                last_announced_key = None
                                print(
                                    "[teleop][REL-ENGAGE] 相对接管 -> ACTIVE（跳过大偏差绝对对齐，主臂偏移已按分轴上限重锚）",
                                    flush=True,
                                )
                            else:
                                print(
                                    f"[teleop][REL-ENGAGE] 相对接管被拒绝（{msg_v}）——"
                                    "把主臂对到从臂姿态或用 Space/A 自动对齐",
                                    flush=True,
                                )
                        elif bridge.state == "ACTIVE":
                            if getattr(bridge, "native_backend", False):
                                ok_v, msg_v = bridge.toggle_clutch()
                            elif getattr(bridge, "clutch_braking", False) or getattr(bridge, "clutch_engaged", False):
                                ok_v, msg_v = bridge.set_clutch(False)
                            else:
                                ok_v, msg_v = sess.python_clutch_press(now=t0)
                            if ok_v:
                                engaged_now = bool(
                                    getattr(bridge, "clutch_braking", False) or getattr(bridge, "clutch_engaged", False)
                                )
                                if engaged_now:
                                    print(
                                        "[teleop][CLUTCH] 离合已踩下——跟随脱开，从臂柔刹保持（刹停段继续录制）；"
                                        "松开主臂换手后再按 V 恢复",
                                        flush=True,
                                    )
                                else:
                                    rel_s = ""
                                    try:
                                        off_v = [math.degrees(float(vv)) for vv in bridge.clutch_offset_rad]
                                        rel_s = " offset=[" + ",".join(f"{vv:+.1f}" for vv in off_v) + "]deg"
                                        if max(abs(vv) for vv in off_v) > 35.0:
                                            print(f"[teleop][WARN] 离合偏置较大{rel_s}——注意首次跟手方向", flush=True)
                                    except Exception:
                                        pass
                                    print(f"[teleop][CLUTCH] 离合已松开——恢复 1:1 相对跟随{rel_s}", flush=True)
                            else:
                                print(
                                    f"[teleop][CLUTCH] 离合松开被拒绝（{msg_v}）——把主臂移回从臂附近再按 V",
                                    flush=True,
                                )
                    elif ch == "h" and not sess.recording:
                        sess.cancel_auto_align(cut_stream=False)
                        bridge.disarm()
                        runtime._wait_stream_cut("teleop_handoff", stop_s=0.15, wait_s=0.35)
                        _move_to_handoff_or_ready()
                        q_after = runtime._read_cached_q()
                        if q_after is not None:
                            bridge.arm(q_after)
                            last_announced_state = bridge.state
                            last_announced_key = None
                    elif ch == "a" and (
                        bridge.state == "ESTOP_HOLD"
                        or (runtime.estop is not None and getattr(runtime.estop, "latched", False))
                    ):
                        es_obj = runtime.estop
                        rec_m = str((getattr(es_obj, "cfg", {}) or {}).get("recovery_mode", "retrace")).lower() if es_obj is not None else ""
                        if es_obj is None or not getattr(es_obj, "latched", False):
                            bridge.clear_estop()
                            if q_follower is not None:
                                bridge.arm(q_follower)
                            last_announced_state = bridge.state
                            last_announced_key = None
                            print("[teleop][ESTOP] 已解除急停状态 -> ALIGNING", flush=True)
                        elif rec_m != "hold_only":
                            print(f"[teleop][ESTOP] 当前模式 {rec_m} 不支持原地解除，请按 Q 走安全退出", flush=True)
                        elif not getattr(es_obj, "finished", False):
                            print("[teleop][ESTOP] 急停柔刹尚未完成，请稍候再试", flush=True)
                        elif q_follower is None or not sample.ok or sample.positions_deg is None:
                            print("[teleop][ESTOP] 反馈不完整，拒绝原地解除急停", flush=True)
                        else:
                            from utils.safe_exit import _arm_snaps
                            snaps, jnames = _arm_snaps(runtime.grasp_driver)
                            fault_msgs = []
                            if snaps is not None and jnames is not None:
                                for st_m, nm in zip(snaps, jnames):
                                    if st_m is None:
                                        fault_msgs.append(f"{nm}:无反馈")
                                    elif int(getattr(st_m, "status_code", 0)) != 0:
                                        fault_msgs.append(f"{nm}:0x{int(getattr(st_m, 'status_code', 0)):X}")
                            if fault_msgs:
                                print(f"[teleop][ESTOP] 电机故障（{', '.join(fault_msgs)}），拒绝解除急停——请先排障或按 Q 退出", flush=True)
                            else:
                                es_obj.release(runtime.controller)
                                try:
                                    runtime.controller._q_target[:6] = q_follower
                                    if getattr(runtime.controller, "_qd_target", None) is not None:
                                        runtime.controller._qd_target[:6] = 0.0
                                except Exception:
                                    pass
                                bridge.clear_estop()
                                bridge.arm(q_follower)
                                last_announced_state = bridge.state
                                last_announced_key = None
                                print("[teleop][ESTOP] 已确认安全并原地解除急停 -> ALIGNING（可按 Space/A 自动对齐继续采集）", flush=True)
                    elif ch == "a":
                        if sess.auto_align_active:
                            sess.cancel_auto_align(cut_stream=True)
                            print("[teleop] auto-align paused", flush=True)
                        elif (
                            bridge.state == "FAULT_HOLD"
                            and not (runtime.estop is not None and getattr(runtime.estop, "latched", False))
                            and q_follower is not None
                            and sample.ok
                            and sample.positions_deg is not None
                        ):
                            bridge.arm(q_follower)
                            last_announced_state = bridge.state
                            last_announced_key = None
                            if sess.enable_auto_align(sample.positions_deg):
                                print("[teleop] recovered from FAULT_HOLD -> smooth auto-align started (any Space/A cancels)", flush=True)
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
                        task_text = _resolve_task_text(meta)
                        sess.start_episode(
                            placement_slot=str(meta.get("placement_slot", "")),
                            split_tag=str(meta.get("split_tag", "train")),
                            task_text=task_text,
                            is_recovery_demo=bool(meta.get("is_recovery_demo", False)),
                        )
                        if bridge.state == "ACTIVE":
                            sess.begin_recording()
                            print(
                                f"[teleop] recording {sess.episode_id} "
                                f"(scope={tc.episode_scope} task={task_text!r})",
                                flush=True,
                            )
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
                            if "move_ready" in hw:
                                hw["move_ready"](runtime.controller, runtime._ready_cfg)
                            elif not _joint_space_return_to_ready(vel_scale_ret=0.45):
                                _move_ready(runtime.controller, runtime._ready_cfg)
                            q_after = runtime._read_cached_q()
                            if q_after is not None:
                                bridge.arm(q_after)
                            last_announced_state = bridge.state
                            last_announced_key = None
                            print("[teleop] C++ lifted held object to ready (no mid-air release); confirm clear before next episode", flush=True)
                        elif tc.episode_scope == "full_pick_place":
                            print(
                                "[teleop] episode marked ok (已保存并停录；可先放松主臂，按 R 回 ready 或直接再按 Space/S 开录下一条，按 Q 安全退出)",
                                flush=True,
                            )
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
                        last_announced_state = bridge.state
                        last_announced_key = None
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
            n_frames = int(getattr(sess, "recorded_frames", 0))
            if n_frames > 0:
                sess.finish_episode(ok=True)
                plan_idx += 1
                print(f"[teleop] 已自动保存当前样本（{n_frames} 帧）", flush=True)
            else:
                sess.discard_episode()
                print("[teleop] 当前样本未录帧，已自动丢弃空目录", flush=True)
        if bridge is not None:
            try:
                bridge.disarm()
            except Exception:
                pass
            if callable(getattr(bridge, "close", None)):
                try:
                    bridge.close()
                except Exception:
                    pass
            bridge = None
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
        if bridge is not None:
            try:
                bridge.disarm()
            except Exception:
                pass
            if callable(getattr(bridge, "close", None)):
                try:
                    bridge.close()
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
        if preview is not None:
            try:
                preview.stop_worker()
            except Exception:
                pass
        if scene_3d_server is not None or scene_3d_worker is not None:
            try:
                close_live_ui_servers(scene_3d_server, scene_3d_worker, None, None)
            except Exception:
                pass
        if runtime is not None:
            try:
                if quit_requested and hasattr(signal, "SIGINT"):
                    signal.signal(signal.SIGINT, signal.SIG_IGN)
                if getattr(runtime, "grasp_driver", None) is not None and runtime.grasp_driver.is_teleop_holding():
                    print("[teleop][Exit] 夹爪处于阻抗持物状态——携物经 safe_exit 落座支撑位后才允许松爪", file=sys.stderr, flush=True)
                import inspect  # noqa: PLC0415
                try:
                    sig_c = inspect.signature(runtime.close)
                    supports_dtr = "direct_to_rest" in sig_c.parameters
                except Exception:
                    supports_dtr = False
                if supports_dtr:
                    runtime.close(direct_to_rest=True)
                else:
                    runtime.close()
            except Exception as exc:
                print(f"[teleop][WARN] runtime.close failed: {exc}", file=sys.stderr)
        elif camera is not None and hasattr(camera, "close"):
            try:
                camera.close()
            except Exception:
                pass
        if preview is not None:
            try:
                preview.close()
            except Exception:
                pass
        for sig, prev in prev_handlers.items():
            try:
                signal.signal(sig, prev)
            except Exception:
                pass


def _parse_damping_cli(text: str) -> int | list[int]:
    raw = str(text).strip()
    if not raw:
        raise StartupGateError("--leader-damping-mw must not be empty")
    if "," in raw:
        parts = [p.strip() for p in raw.split(",")]
        if any(not p for p in parts):
            raise StartupGateError(f"invalid --leader-damping-mw: {text!r}")
        try:
            vals = [int(p) for p in parts]
        except ValueError as exc:
            raise StartupGateError(f"invalid --leader-damping-mw: {text!r}") from exc
        if any(v < 0 for v in vals):
            raise StartupGateError(f"--leader-damping-mw values must be >= 0: {text!r}")
        return vals
    try:
        val = int(raw)
    except ValueError as exc:
        raise StartupGateError(f"invalid --leader-damping-mw: {text!r}") from exc
    if val < 0:
        raise StartupGateError(f"--leader-damping-mw must be >= 0: {text!r}")
    return val


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--teleop-backend", choices=("python", "cpp"), default="python", help="teleop execution backend; python remains the production default")
    p.add_argument("--live", action="store_true", help="powered hardware run (fail-closed startup gates)")
    p.add_argument("--sim-only", action="store_true")
    p.add_argument("--no-estop", action="store_true")
    p.add_argument("--leader-port", default=None)
    p.add_argument(
        "--leader-damping-mw",
        default=None,
        help="leader arm FashionStar 0x12 damping power in mW: single int for J1-J6 or 6/7 comma-separated ints; 0=free unlock",
    )
    p.add_argument(
        "--leader-filter-alpha",
        type=float,
        default=None,
        help="EMA smoothing alpha in (0.05, 1.0]; lower=smoother",
    )
    p.add_argument(
        "--leader-deadzone-deg",
        type=float,
        default=None,
        help="per-joint continuous soft deadzone in degrees [0, 5]",
    )
    p.add_argument(
        "--leader-one-euro-cutoff",
        type=float,
        default=None,
        help="One-Euro denoiser min cutoff in Hz [0, 20]; 0 disables One-Euro and uses EMA",
    )
    p.add_argument(
        "--leader-one-euro-beta",
        type=float,
        default=None,
        help="One-Euro denoiser speed slope beta [0, 20]",
    )
    p.add_argument("--plan", default=None)
    p.add_argument("--task-text", default=None, help="override episode task_text written to manifest.json")
    p.add_argument("--map", default=None, help="override teleop map_path JSON")
    p.add_argument("--vel-scale", type=float, default=None)
    p.add_argument("--episode-scope", choices=("handoff_grasp", "full_pick_place"), default=None)
    p.add_argument("--gripper-mode", choices=("impedance", "binary_grasp"), default=None)
    p.add_argument(
        "--gripper-open-ratio",
        type=float,
        default=None,
        help="fraction of leader trigger travel [0.35, 1.0] that maps to full follower open (e.g. 0.65)",
    )
    p.add_argument(
        "--gripper-max-rad",
        type=float,
        default=None,
        help="hard upper cap on follower gripper open angle in rad [0.5, 5.3] (e.g. 4.75)",
    )
    p.add_argument(
        "--table-z-m",
        type=float,
        default=None,
        help="override tabletop Z height in base frame in meters [-0.20, 0.20] (e.g. -0.002)",
    )
    p.add_argument(
        "--floor-margin-mm",
        type=float,
        default=None,
        help="override extra clearance above table floor in mm [0.0, 150.0] (e.g. 0.0)",
    )
    p.add_argument(
        "--ready-j1-deg",
        type=float,
        default=None,
        help="override teleop-only ready pose J1 azimuth in degrees [-165, 165] (e.g. 86.3; robot.ready_pose unchanged)",
    )
    p.add_argument("--handoff-mode", choices=("auto", "ready"), default="auto", help="H/R key target pose in handoff_grasp")
    p.add_argument("--global-cam", action="store_true")
    p.add_argument("--no-preview", action="store_true", help="disable live Gemini 305 RGB + RGB-D desktop preview window")
    p.add_argument("--preview-mode", choices=("depth", "height", "blend"), default="depth", help="initial RGB-D right panel mode")
    p.add_argument("--preview-width", type=int, default=560, help="per-panel preview width in pixels (>= 200)")
    p.add_argument("--scene-3d", action="store_true", help="also launch main.py local WebGL2 3D scene viewer")
    p.add_argument("--scene-3d-cpp", action="store_true", help="enable C++ spatial_3d_core in --scene-3d (requires --scene-3d)")
    p.add_argument("--scene-3d-live-map", action="store_true", help="enable persistent multi-view map in --scene-3d (requires --scene-3d)")
    p.add_argument("--scene-3d-port", type=int, default=None, help="override --scene-3d HTTP port (requires --scene-3d)")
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
    plan_errors: list[str] = []
    if args.plan:
        plan_path = Path(args.plan)
        if not plan_path.is_file():
            plan_errors.append(f"--plan file does not exist: {plan_path}")
        else:
            try:
                plan_obj = json.loads(plan_path.read_text(encoding="utf-8"))
            except Exception as exc:
                plan_errors.append(f"--plan invalid JSON ({plan_path}): {exc}")
                plan_obj = None
            if plan_obj is not None and not isinstance(plan_obj, dict):
                plan_errors.append(f"--plan root must be a JSON object: {plan_path}")
            elif isinstance(plan_obj, dict) and args.episode_scope is None:
                pscope = plan_obj.get("episode_scope")
                if pscope in ("handoff_grasp", "full_pick_place"):
                    terr["episode_scope"] = str(pscope)
    if args.leader_port:
        terr["leader_port"] = args.leader_port
    if getattr(args, "map", None):
        terr["map_path"] = str(args.map)
    if args.vel_scale is not None:
        terr["vel_scale"] = float(args.vel_scale)
    if args.episode_scope is not None:
        terr["episode_scope"] = args.episode_scope
    if args.gripper_mode is not None:
        terr["gripper_mode"] = args.gripper_mode
    try:
        if args.leader_damping_mw is not None:
            terr["leader_damping_power_mw"] = _parse_damping_cli(args.leader_damping_mw)
        if args.leader_filter_alpha is not None:
            terr["leader_filter_alpha"] = float(args.leader_filter_alpha)
        if args.leader_deadzone_deg is not None:
            terr["leader_deadzone_deg"] = float(args.leader_deadzone_deg)
        if args.leader_one_euro_cutoff is not None:
            terr["leader_one_euro_min_cutoff"] = float(args.leader_one_euro_cutoff)
        if args.leader_one_euro_beta is not None:
            terr["leader_one_euro_beta"] = float(args.leader_one_euro_beta)
        if args.gripper_open_ratio is not None:
            terr["gripper_leader_open_ratio"] = float(args.gripper_open_ratio)
        if args.gripper_max_rad is not None:
            terr["gripper_open_max_rad"] = float(args.gripper_max_rad)
        if args.table_z_m is not None:
            tz = float(args.table_z_m)
            if not math.isfinite(tz) or not (-0.20 <= tz <= 0.20):
                raise StartupGateError(f"--table-z-m must be finite and in [-0.20, 0.20], got {args.table_z_m!r}")
            terr["table_z_m"] = tz
        if args.floor_margin_mm is not None:
            fm = float(args.floor_margin_mm)
            if not math.isfinite(fm) or not (0.0 <= fm <= 150.0):
                raise StartupGateError(
                    f"--floor-margin-mm must be finite and in [0.0, 150.0], got {args.floor_margin_mm!r}"
                )
            terr["floor_extra_margin_m"] = fm / 1000.0
        if args.ready_j1_deg is not None:
            rj1 = float(args.ready_j1_deg)
            if not math.isfinite(rj1) or not (-165.0 <= rj1 <= 165.0):
                raise StartupGateError(
                    f"--ready-j1-deg must be finite and in [-165.0, 165.0], got {args.ready_j1_deg!r}"
                )
            terr["ready_pose_j1_deg"] = rj1
    except StartupGateError as exc:
        _print_gate_errors([str(exc)])
        return 2
    cfg["teleop"] = terr
    try:
        apply_workspace_dir(cfg, args.workspace_dir)
        if args.live or args.sim_only:
            require_gripper_geom(cfg)
    except StartupGateError as exc:
        _print_gate_errors([str(exc)])
        return 2
    errors = list(plan_errors) + validate_teleop_startup(
        cfg, live=bool(args.live), no_estop=bool(args.no_estop), sim_only=bool(args.sim_only),
        project_root=DEVARM, require_trace=False,
        teleop_backend=str(args.teleop_backend),
    )
    if int(getattr(args, "preview_width", 560) or 0) < 200:
        errors.append("--preview-width must be >= 200")
    s3d_sub_used = (
        bool(getattr(args, "scene_3d_cpp", False))
        or bool(getattr(args, "scene_3d_live_map", False))
        or getattr(args, "scene_3d_port", None) is not None
    )
    if s3d_sub_used and not bool(getattr(args, "scene_3d", False)):
        errors.append("--scene-3d-cpp / --scene-3d-live-map / --scene-3d-port require --scene-3d")
    if bool(getattr(args, "scene_3d", False)) or bool((cfg.get("scene_3d") or {}).get("enabled", False)):
        try:
            from utils.scene_3d_ref import parse_scene_3d_config
            s3d_cfg = parse_scene_3d_config(cfg)
        except Exception as exc:
            errors.append(f"scene_3d config invalid: {exc}")
            s3d_cfg = None
        if bool(getattr(args, "scene_3d_live_map", False)) or (s3d_cfg is not None and s3d_cfg.persistent_map_enabled):
            if bool(getattr(args, "no_estop", False)):
                errors.append("--scene-3d-live-map cannot run with --no-estop")
        if bool(getattr(args, "scene_3d_cpp", False)) or (s3d_cfg is not None and s3d_cfg.cpp_backend):
            try:
                from utils.cpp_backend import require_cpp_spatial_3d
                require_cpp_spatial_3d()
            except Exception as exc:
                errors.append(f"--scene-3d-cpp unavailable before power-on: {exc}")
    if args.teleop_backend == "cpp":
        try:
            from cpp_core import _rebot_cpp_core as _C
            if not hasattr(_C.RtLoopCore, "teleop_configure"):
                errors.append("--teleop-backend cpp unavailable: RtLoopCore lacks teleop_configure (rebuild cpp_core)")
        except Exception as exc:
            errors.append(f"--teleop-backend cpp unavailable before power-on: {exc}")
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
