#!/usr/bin/env python3
"""1:1 WebGL 3D Teleop Digital Twin backed by C++ 500 Hz RtLoopCore (zero lerobot)."""
from __future__ import annotations

import argparse
import copy
import dataclasses
import http.server
import math
from pathlib import Path
import secrets
import signal
import sys
import threading
import time
from typing import Any, Callable, Optional, Sequence

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEVARM = REPO_ROOT / "reference" / "reBot-DevArm-Grasp"
if str(DEVARM) not in sys.path:
    sys.path.insert(0, str(DEVARM))

from cpp_core import _rebot_cpp_core as C  # noqa: E402
from utils.arm_planner import ArmPlanner, MotionLimits  # noqa: E402
from utils.hand_servo_core import parse_hand_servo_config  # noqa: E402
from utils.hand_servo_flow import (  # noqa: E402
    _RobotIkSafetyChecker,
    get_shared_robot_model,
    load_hand_eye,
    resolve_sim_cam_q,
)
from utils.http_ui_base import (  # noqa: E402
    LocalThreadingHTTPServer,
    is_local_origin,
    load_inlined_html,
    load_web_asset,
    read_json_body,
    send_bytes,
    send_json,
)
from utils.base_frame_grasp import fingertip_floor_drop_m, palm_housing_floor_drop_m  # noqa: E402
from utils.ik_geometry import FingerGeom  # noqa: E402
from utils.rt_backend import RtStreamFacade  # noqa: E402
from utils.scene_3d_ref import Scene3DConfig, _quat_xyzw_from_rot, build_robot_visual_state  # noqa: E402
from utils.teleop_bridge import (  # noqa: E402
    JointMapCalibration,
    LeaderArmReader,
    TeleopSafetyBridge,
    parse_teleop_config,
    with_teleop_ready_pose,
)
from utils.teleop_collect_flow import TeleopCollectSession  # noqa: E402
from utils.urdf_mesh_assets import UrdfMeshAssets  # noqa: E402

DEFAULT_MAP_REL = "config/calibration/teleop/leader_102_map.json"
LEADER_URDF = REPO_ROOT / "hardware" / "leader_arm_102" / "star_arm_102_urdf" / "urdf" / "stararm102_ld_hd_description.urdf"
LEADER_BASE_POS = np.array([-0.04, 0.42, 0.0], dtype=np.float64)
DEFAULT_MIT_KP = np.array([55.0, 180.0, 180.0, 50.0, 50.0, 50.0], dtype=np.float64)
DEFAULT_MIT_KD = np.array([3.0, 10.0, 10.0, 5.0, 4.0, 4.0], dtype=np.float64)
FINRAY_OPEN_SPAN_M = 0.090


def build_teleop_sim_html(token: str) -> str:
    html = load_inlined_html(
        "teleop_sim",
        css_placeholder="/* __INLINE_STYLE__ */",
        js_placeholders={"// __INLINE_SCRIPT__": "app.js"},
    )
    urdf_js = load_web_asset("scene_3d", "urdf_robot.js")
    html = html.replace("// __INLINE_URDF_ROBOT__", urdf_js, 1)
    return html.replace("__TELEOP_SIM_TOKEN__", str(token))


class _NoopRecorder:
    """Satisfies TeleopCollectSession recorder contract in preview simulation."""


class _SimGripperDriver:
    """In-memory impedance gripper mirror bounded by Fin-Ray torque & open limits."""

    def __init__(self, *, open_rad: float = 5.30, move_tau_nm: float = 1.00, hold_tau_nm: float = 0.70) -> None:
        self.open_rad = float(open_rad)
        self.pos_rad = 0.0
        self.target_rad = 0.0
        self.move_tau_limit_nm = float(move_tau_nm)
        self.hold_tau_limit_nm = float(hold_tau_nm)

    def set_gripper_teleop_angle_async(
        self,
        angle_rad: float,
        *,
        move_tau_limit_nm: float = 1.00,
        hold_tau_limit_nm: float = 0.70,
        **_kw: Any,
    ) -> float:
        self.target_rad = float(np.clip(float(angle_rad), 0.0, self.open_rad))
        self.move_tau_limit_nm = float(move_tau_limit_nm)
        self.hold_tau_limit_nm = float(hold_tau_limit_nm)
        return self.target_rad

    def step(self, dt: float) -> float:
        max_step = 6.0 * max(0.002, min(0.10, float(dt)))
        delta = self.target_rad - self.pos_rad
        if abs(delta) <= max_step:
            self.pos_rad = self.target_rad
        else:
            self.pos_rad += math.copysign(max_step, delta)
        return self.pos_rad

    def is_teleop_holding(self) -> bool:
        return False

    def get_gripper_snapshot(self) -> dict[str, Any]:
        return {
            "pos": self.pos_rad,
            "target_pos": self.target_rad,
            "state": "teleop_impedance",
        }


def leader_deg_for_follower_q(
    joint_map: JointMapCalibration,
    q6: Sequence[float],
    grip_rad: float = 0.0,
) -> np.ndarray:
    """Invert JointMapCalibration.map_leader to find neutral leader angles (deg)."""
    q_arr = np.asarray(q6, dtype=np.float64).reshape(6)
    out = np.zeros(7, dtype=np.float64)
    for j in range(6):
        row = joint_map.joints[j]
        denom = float(row["direction"]) * float(row["scale"])
        deg = float(row["leader_zero_deg"]) + math.degrees(float(q_arr[j]) - float(row["follower_zero_rad"])) / denom
        out[j] = float(joint_map.unwrap_deg(deg, row["leader_range_deg"]))
    grow = joint_map.joints[6]
    closed = float(grow.get("leader_closed_deg", grow["leader_range_deg"][0]))
    open_ = float(grow.get("leader_open_deg", grow["leader_range_deg"][1]))
    lo_r, hi_r = min(float(grow["follower_limit_rad"][0]), float(grow["follower_limit_rad"][1])), max(
        float(grow["follower_limit_rad"][0]), float(grow["follower_limit_rad"][1])
    )
    ratio = float(np.clip((float(grip_rad) - lo_r) / max(hi_r - lo_r, 1e-9), 0.0, 1.0))
    out[6] = closed + ratio * (open_ - closed)
    return out


class TeleopCppSimRuntime:
    """Real C++ 500 Hz RtLoopCore + MockMotorAbi + TeleopSafetyBridge twin."""

    def __init__(
        self,
        *,
        cfg: Optional[dict[str, Any]] = None,
        map_path: Optional[Path | str] = None,
        live_leader: bool = False,
        leader_port: Optional[str] = None,
    ) -> None:
        self.cfg = (
            copy.deepcopy(cfg)
            if cfg is not None
            else (yaml.safe_load((DEVARM / "config" / "default.yaml").read_text(encoding="utf-8")) or {})
        )
        self.tcfg = parse_teleop_config(dict(self.cfg.get("teleop") or {}))
        self.cfg = with_teleop_ready_pose(self.cfg, self.tcfg)
        self.hcfg = parse_hand_servo_config(dict(self.cfg.get("hand_servo") or {}))

        mp = Path(map_path or self.tcfg.map_path or DEFAULT_MAP_REL)
        if not mp.is_absolute():
            mp = DEVARM / mp
        self._base_map = JointMapCalibration.load(mp)
        self.joint_map = JointMapCalibration(copy.deepcopy(self._base_map.payload), source_path=mp)
        self.j1_zero_mode = "rest"

        self.robot = get_shared_robot_model()
        self.T_he = load_hand_eye()
        self.ik = _RobotIkSafetyChecker(self.robot, self.cfg, self.hcfg, self.T_he)
        self.urdf_assets = UrdfMeshAssets(self.robot.urdf_path)
        self.leader_urdf_assets: Optional[UrdfMeshAssets] = None
        self._leader_model: Any = None
        self._leader_data: Any = None
        self._leader_link_names = (
            "base_link", "link1", "link2", "link3", "link4", "link5", "link6", "link7_left", "link7_right",
        )
        if LEADER_URDF.is_file():
            self.leader_urdf_assets = UrdfMeshAssets(LEADER_URDF, use_soft_gripper=False)
            self._leader_model = self.robot.pin.buildModelFromUrdf(str(LEADER_URDF))
            self._leader_data = self._leader_model.createData()
        self.q_ready = resolve_sim_cam_q("ready", cfg=self.cfg, robot=self.robot)

        gcfg = (self.cfg.get("grasp_pipeline") or {}).get("grasp") or {}
        att_cfg = gcfg.get("attitude_select") or {}
        ik_cfg = gcfg.get("ik_candidates") or {}
        self.tip_beyond_m = float(gcfg.get("fingertip_beyond_tcp_m", 0.029))
        fht_raw = att_cfg.get("finger_half_thickness_m")
        if fht_raw is None:
            fht_raw = ik_cfg.get("finger_half_thickness_m")
        self.finger_half_thickness_m = float(fht_raw) if fht_raw is not None else 0.008
        half_span_m = float(gcfg.get("finger_half_span_m", 0.045) or 0.045)
        finger_len_m = float(ik_cfg.get("finger_len_m", 0.088) or 0.088)

        self.arm_planner = ArmPlanner(
            self.T_he,
            MotionLimits(
                finger_clearance_m=float(ik_cfg.get("finger_clearance_m", 0.015)),
                body_clearance_m=float(ik_cfg.get("body_clearance_m", 0.03)),
            ),
            FingerGeom(
                half_span_m=half_span_m,
                beyond_tcp_m=self.tip_beyond_m,
                finger_len_m=finger_len_m,
                half_thickness_m=self.finger_half_thickness_m,
            ),
            lambda _x, _y: float(self.tcfg.table_z_m),
            model=self.robot.model,
            collision_cfg=ik_cfg.get("collision"),
        )
        self.arm_planner._ensure_collision_model()

        # Boot real C++ 500 Hz RtLoopCore + MockMotorAbi (no GIL on control tick).
        rt_cfg = dict(
            dt=0.002,
            mode="mit",
            use_gravity_ff=False,
            vel_ff_gain=1.0,
            vel_ff_max=2.5,
            lo=self.ik.lo,
            hi=self.ik.hi,
            monitor=dict(
                enabled=True,
                track_err_rad=math.radians(28.0),
                track_hold_s=0.5,
                limit_overshoot_rad=math.radians(4.0),
                active_tail_s=0.6,
            ),
        )
        self.rt = C.RtLoopCore(str(self.robot.urdf_path), "gripper_end", 6, rt_cfg)
        self._mock = C.MockMotorAbi(6)
        self.rt.set_sink(self._mock.make_sink())
        for i in range(6):
            self._mock.set_state(i, float(self.q_ready[i]), 0.0, 0.0)
            self._mock.set_plant(i, 9.0, 0.8, 0.12)
        sh = self.rt.shared
        sh.commit("q_target", self.q_ready)
        sh.commit("qd_target", np.zeros(6, dtype=np.float64))
        sh.commit("mit_kp", DEFAULT_MIT_KP)
        sh.commit("mit_kd", DEFAULT_MIT_KD)
        sh.sync_baseline()
        self.stream = RtStreamFacade(self.rt, 6)

        self.bridge = TeleopSafetyBridge(
            self.tcfg,
            self.joint_map,
            joint_lo=self.ik.lo,
            joint_hi=self.ik.hi,
            fk_tcp_fn=self.ik.fk_tcp,
            full_cfg=self.cfg,
            T_hand_eye=self.T_he,
            cpp_planner=self.ik._planner,
            arm_planner=self.arm_planner,
            finger_pts=self.ik.finger_pts,
            housing_pts=self.ik.housing_pts,
            fingertip_beyond_tcp_m=self.tip_beyond_m,
            finger_half_thickness_m=self.finger_half_thickness_m,
        )
        self._last_validate_ms = 0.0
        _orig_val = self.bridge.validate_quintic_chunk

        def _timed_val(Q: np.ndarray, *, dt: float = 0.01) -> tuple[bool, str]:
            tv0 = time.perf_counter()
            res = _orig_val(Q, dt=dt)
            self._last_validate_ms = (time.perf_counter() - tv0) * 1000.0
            return res

        self.bridge.validate_quintic_chunk = _timed_val  # type: ignore[method-assign]
        self.bridge.arm(self.q_ready)

        self.gripper = _SimGripperDriver(
            open_rad=float(self.joint_map.joints[6]["follower_limit_rad"][1]),
            move_tau_nm=self.tcfg.gripper_move_tau_limit_nm,
            hold_tau_nm=self.tcfg.gripper_hold_tau_limit_nm,
        )
        self.sess = TeleopCollectSession(
            bridge=self.bridge,
            recorder=_NoopRecorder(),  # type: ignore[arg-type]
            stream=self.stream,
            grasp_driver=self.gripper,
            ik=self.ik,
            teleop_cfg=self.tcfg,
            hand_cfg=self.hcfg,
        )

        self._leader: Optional[LeaderArmReader] = None
        self.live_leader = False
        if live_leader:
            port = leader_port or self.tcfg.leader_port
            ldr = LeaderArmReader(port, self.tcfg.leader_baudrate, self.joint_map.leader_ids())
            ldr.connect()
            self._leader = ldr
            self.live_leader = True

        self._lock = threading.RLock()
        self._closed = False
        self._stop = threading.Event()
        self._rt_thread = threading.Thread(target=self.rt.run_loop, name="teleop-sim-cpp-rt", daemon=True)
        self._rt_thread.start()
        self._ctl_thread: Optional[threading.Thread] = None

        self._mode = "manual"
        self._mode_t0 = time.monotonic()
        self._leader_deg = leader_deg_for_follower_q(self.joint_map, self.q_ready, 0.0)
        self._last_q_meas = self.q_ready.copy()
        self._last_step_t = time.monotonic()
        self._step_idx = 0
        self._hz_samples: list[float] = []
        self._caught_violation = ""
        self._table_dip_start_q = self.q_ready.copy()
        self._state: dict[str, Any] = {
            "state": "ALIGNING",
            "reason": "boot",
            "live_leader": self.live_leader,
            "loop_hz": 0.0,
            "overruns": 0,
            "gil_acquires": 0,
            "rt_ticks": 0,
            "swaps": [0, 0],
            "j1_zero_mode": self.j1_zero_mode,
            "vel_scale": self.tcfg.vel_scale,
            "min_chunk_duration_s": self.hcfg.min_chunk_duration_s,
            "link_poses": {},
            "leader_link_poses": {},
            "leader_base_pos": LEADER_BASE_POS.tolist(),
        }
        # Let 500 Hz RT loop emit a few baseline frames before returning.
        time.sleep(0.03)
        self.step_once()

    def _compute_leader_link_poses(self, leader_deg: Sequence[float]) -> dict[str, list[float]]:
        if self._leader_model is None or self._leader_data is None:
            return {}
        pin = self.robot.pin
        q_ld = pin.neutral(self._leader_model).copy()
        arr = np.asarray(leader_deg, dtype=np.float64).reshape(-1)
        if arr.shape[0] >= 7 and np.all(np.isfinite(arr[:7])):
            for j in range(6):
                row = self.joint_map.joints[j]
                a = JointMapCalibration.unwrap_deg(float(arr[j]), row["leader_range_deg"])
                q_ld[j] = math.radians(a - float(row["leader_zero_deg"]))
            grow = self.joint_map.joints[6]
            closed = float(grow.get("leader_closed_deg", grow["leader_range_deg"][0]))
            open_ = float(grow.get("leader_open_deg", grow["leader_range_deg"][1]))
            ratio = float(np.clip((float(arr[6]) - closed) / max(open_ - closed, 1e-6), 0.0, 1.0))
            q7 = ratio * 0.65
            q_ld[6] = +q7
            q_ld[7] = -q7
        pin.forwardKinematics(self._leader_model, self._leader_data, q_ld)
        pin.updateFramePlacements(self._leader_model, self._leader_data)
        phi = -float(self.joint_map.joints[0]["follower_zero_rad"])
        c_phi, s_phi = math.cos(phi), math.sin(phi)
        T_world = np.eye(4, dtype=np.float64)
        T_world[:3, :3] = np.array([[c_phi, -s_phi, 0.0], [s_phi, c_phi, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        T_world[:3, 3] = LEADER_BASE_POS
        out: dict[str, list[float]] = {}
        for name in self._leader_link_names:
            if not self._leader_model.existFrame(name):
                continue
            M = T_world @ self._leader_data.oMf[self._leader_model.getFrameId(name)].homogeneous
            p = M[:3, 3]
            out[name] = [float(p[0]), float(p[1]), float(p[2])] + _quat_xyzw_from_rot(M[:3, :3])
        return out

    def _read_q_meas(self) -> np.ndarray:
        q = self.rt.lookup_q_meas(time.monotonic() - 0.006)
        if q is not None:
            arr = np.asarray(q, dtype=np.float64).reshape(6)
            if np.all(np.isfinite(arr)):
                self._last_q_meas = arr
                return arr
        return self._last_q_meas.copy()

    def _compute_leader_for_mode(self, now: float) -> Optional[np.ndarray]:
        if self.live_leader and self._leader is not None:
            sm = self._leader.read()
            if sm.ok and sm.positions_deg is not None:
                self._leader_deg = sm.positions_deg.copy()
                return self._leader_deg.copy()
            return None
        if self._mode == "demo":
            tau = max(0.0, now - self._mode_t0)
            base = leader_deg_for_follower_q(self.joint_map, self.q_ready, 0.0)
            # Small joint-space sinusoidal motion keeping every axis well inside margins.
            deltas = np.array([
                14.0 * math.sin(0.9 * tau),
                7.0 * math.sin(1.2 * tau),
                8.0 * math.sin(1.1 * tau + 0.6),
                10.0 * math.sin(1.3 * tau + 0.3),
                15.0 * math.sin(1.0 * tau),
                20.0 * math.sin(1.4 * tau),
            ], dtype=np.float64)
            out = base.copy()
            for j in range(6):
                row = self.joint_map.joints[j]
                out[j] = base[j] + deltas[j] / (float(row["direction"]) * float(row["scale"]))
            grow = self.joint_map.joints[6]
            cdeg = float(grow.get("leader_closed_deg", 0.1))
            odeg = float(grow.get("leader_open_deg", 54.0))
            out[6] = cdeg + 0.5 * (1.0 - math.cos(1.1 * tau)) * (odeg - cdeg)
            self._leader_deg = out
            return out.copy()
        if self._mode == "test_table_hit":
            alpha = min(1.0, max(0.0, (now - self._mode_t0) / 0.7))
            q_low = self.q_ready + np.array([0.0, 1.10, -0.12, 0.85, 0.0, 0.0], dtype=np.float64)
            q_cmd = self._table_dip_start_q + alpha * (q_low - self._table_dip_start_q)
            self._leader_deg = leader_deg_for_follower_q(self.joint_map, q_cmd, 0.0)
            return self._leader_deg.copy()
        if self._mode == "test_disconnect":
            return None
        return self._leader_deg.copy()

    def step_once(self) -> dict[str, Any]:
        with self._lock:
            if self._closed:
                return dict(self._state)
            t_start = time.perf_counter()
            now = time.monotonic()
            dt = max(0.002, now - self._last_step_t)
            self._last_step_t = now
            self._step_idx += 1
            if self._step_idx % 50 == 0:
                self._mock.clear_frames()

            q_meas = self._read_q_meas()
            leader_in = self._compute_leader_for_mode(now)

            self._last_validate_ms = 0.0
            t_exec0 = time.perf_counter()
            if self.sess.auto_align_active:
                out = self.sess.step_auto_align(leader_in, q_meas, now=now)
            elif leader_in is not None:
                out = self.sess.execute_sample(leader_in, q_meas, now=now)
            else:
                out = self.bridge.update(None, q_meas, now=now)
                if out.state in ("FAULT_HOLD", "ESTOP_HOLD"):
                    self.sess._cut_stream(0.12)
            exec_ms = (time.perf_counter() - t_exec0) * 1000.0
            plan_ms = max(0.0, exec_ms - self._last_validate_ms)

            if out.violations:
                self._caught_violation = "+".join(out.violations)
            elif out.state == "ACTIVE" and not out.violations and self._mode != "test_table_hit":
                self._caught_violation = ""

            grip_pos_rad = self.gripper.step(dt)
            grip_open_ratio = float(np.clip(grip_pos_rad / max(self.gripper.open_rad, 1e-6), 0.0, 1.0))
            grip_open_m = grip_open_ratio * FINRAY_OPEN_SPAN_M

            q_meas_now = self._read_q_meas()
            T_tcp_meas = self.ik.fk_tcp(q_meas_now)
            T_tcp_tgt = self.ik.fk_tcp(out.q_cmd)
            tip_tgt = T_tcp_tgt[:3, 3] + T_tcp_tgt[:3, 0] * float(self.tip_beyond_m)
            tx_m = T_tcp_meas[:3, 0]
            tilt_deg = math.degrees(math.acos(float(np.clip(-tx_m[2] / max(np.linalg.norm(tx_m), 1e-12), -1.0, 1.0))))
            R_m = T_tcp_meas[:3, :3]
            drop_m = max(
                float(fingertip_floor_drop_m(
                    R_m,
                    fingertip_beyond_tcp_m=self.tip_beyond_m,
                    finger_half_thickness_m=self.finger_half_thickness_m,
                )),
                float(palm_housing_floor_drop_m(R_m)),
            )
            z_floor_m = float(self.tcfg.table_z_m) + drop_m + float(self.tcfg.floor_extra_margin_m)

            q_map_deg = [0.0] * 6
            try:
                q_map, g_tgt = self.joint_map.map_leader(self._leader_deg)
                q_map_deg = [math.degrees(float(v)) for v in q_map]
            except Exception:
                g_tgt = float(out.grip_rad)

            try:
                grav = [float(v) for v in np.asarray(self.rt.gravity(q_meas_now), dtype=np.float64).reshape(-1)[:6]]
            except Exception:
                grav = [0.0] * 6

            vs = build_robot_visual_state(
                q6=q_meas_now,
                T_hand_eye=self.T_he,
                T_cam2base_corr=np.eye(4),
                K_full=None,
                image_shape=None,
                cfg=Scene3DConfig(),
                robot_model=self.robot,
                gripper_open_m=grip_open_m,
                include_link_poses=True,
            )
            leader_poses = self._compute_leader_link_poses(self._leader_deg)

            step_s = max(time.perf_counter() - t_start, 1e-5)
            self._hz_samples.append(min(float(self.tcfg.poll_hz) * 1.5, 1.0 / step_s) if self._ctl_thread is None else 1.0 / max(dt, 1e-4))
            self._hz_samples = self._hz_samples[-30:]
            sw_app, sw_miss = self.stream.swap_stats()
            ov = int(self.rt.overruns)
            gil = int(self.rt.gil_acquires())
            ticks = int(self.rt.ticks())

            warn = ""
            if out.state == "ESTOP_HOLD":
                warn = "ESTOP 已急刹冻结在原地：确认安全后点击「解除急停」"
            elif out.state == "FAULT_HOLD":
                warn = f"FAULT_HOLD 安全保持（{out.reason}）：主臂断线 >100 ms，已切断流式跟踪，点击「恢复主臂」继续"
            elif self._caught_violation:
                warn = f"安全拦截已生效 [{self._caught_violation}]：已冻结最后安全位 q_safe（state={out.state}），绝不撞桌/越界"
            elif out.state == "ALIGNING":
                warn = f"ALIGNING 未接入：最大偏差 {out.align_err_deg:.1f}° > {self.tcfg.engage_tol_deg:.1f}°，请点「对齐 Ready 接入」或「自动对齐 (A)」"

            self._state = {
                "state": out.state,
                "reason": out.reason,
                "violations": list(out.violations),
                "caught_violation": self._caught_violation,
                "warning": warn,
                "live_leader": self.live_leader,
                "mode": self._mode,
                "j1_zero_mode": self.j1_zero_mode,
                "vel_scale": float(self.tcfg.vel_scale),
                "min_chunk_duration_s": float(self.hcfg.min_chunk_duration_s),
                "align_err_deg": float(out.align_err_deg),
                "leader_deg": [float(v) for v in self._leader_deg],
                "q_map_deg": q_map_deg,
                "q_cmd_deg": [math.degrees(float(v)) for v in out.q_cmd],
                "q_meas_deg": [math.degrees(float(v)) for v in q_meas_now],
                "q_meas": [float(v) for v in q_meas_now],
                "tcp_meas_pos": [float(v) for v in T_tcp_meas[:3, 3]],
                "tcp_target_pos": [float(v) for v in T_tcp_tgt[:3, 3]],
                "tip_target_pos": [float(v) for v in tip_tgt],
                "tilt_deg": float(tilt_deg),
                "z_floor_m": float(z_floor_m),
                "gravity_nm": grav,
                "grip_target_rad": float(g_tgt),
                "grip_pos_rad": float(grip_pos_rad),
                "gripper_open_mm": float(grip_open_m * 1000.0),
                "gripper_move_tau_nm": float(self.tcfg.gripper_move_tau_limit_nm),
                "gripper_hold_tau_nm": float(self.tcfg.gripper_hold_tau_limit_nm),
                "rt_ticks": ticks,
                "overruns": ov,
                "gil_acquires": gil,
                "swaps": [int(sw_app), int(sw_miss)],
                "plan_ms": float(plan_ms),
                "validate_ms": float(self._last_validate_ms),
                "loop_hz": float(sum(self._hz_samples) / max(len(self._hz_samples), 1)),
                "link_poses": vs.get("link_poses", {}),
                "leader_link_poses": leader_poses,
                "leader_base_pos": LEADER_BASE_POS.tolist(),
            }
            return dict(self._state)

    def handle_control(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        action = str(body.get("action") or "").strip()
        with self._lock:
            q_now = self._read_q_meas()
            if action == "align_ready":
                self._mode = "manual"
                self._caught_violation = ""
                if self.bridge.state == "ESTOP_HOLD":
                    self.bridge.clear_estop()
                self.sess.cancel_auto_align(cut_stream=False)
                self.bridge.arm(q_now)
                self._leader_deg = leader_deg_for_follower_q(self.joint_map, q_now, float(self.gripper.pos_rad))
            elif action == "go_ready":
                self._mode = "manual"
                self._caught_violation = ""
                if self.bridge.state == "ESTOP_HOLD":
                    self.bridge.clear_estop()
                self.sess.cancel_auto_align(cut_stream=False)
                self._leader_deg = leader_deg_for_follower_q(self.joint_map, self.q_ready, 0.0)
                self.bridge.arm(q_now)
                self.sess.enable_auto_align(self._leader_deg)
            elif action == "start_demo":
                if self.bridge.state == "ESTOP_HOLD":
                    self.bridge.clear_estop()
                self.sess.cancel_auto_align(cut_stream=False)
                if self.bridge.state != "ACTIVE":
                    self.bridge.arm(q_now)
                    self._leader_deg = leader_deg_for_follower_q(self.joint_map, q_now, 0.0)
                    self.sess.execute_sample(self._leader_deg, q_now, now=time.monotonic())
                self._caught_violation = ""
                self._mode = "demo"
                self._mode_t0 = time.monotonic()
            elif action == "stop_demo":
                self._mode = "manual"
            elif action == "auto_align":
                if self.bridge.state in ("FAULT_HOLD", "DISARMED"):
                    self.bridge.arm(q_now)
                if not self.sess.enable_auto_align(self._leader_deg):
                    return 200, {"ok": True, "note": "already ACTIVE or not ALIGNING", "state": self.bridge.state}
            elif action == "estop":
                self._mode = "manual"
                self.sess.cancel_auto_align(cut_stream=True)
                self.bridge.estop()
            elif action == "clear_estop":
                self._caught_violation = ""
                self.bridge.clear_estop()
            elif action == "test_table_hit":
                if self.bridge.state == "ESTOP_HOLD":
                    self.bridge.clear_estop()
                self.sess.cancel_auto_align(cut_stream=False)
                self._caught_violation = ""
                self._table_dip_start_q = q_now.copy()
                if self.bridge.state != "ACTIVE":
                    self.bridge.arm(q_now)
                    self._leader_deg = leader_deg_for_follower_q(self.joint_map, q_now, 0.0)
                    self.sess.execute_sample(self._leader_deg, q_now, now=time.monotonic())
                self._mode = "test_table_hit"
                self._mode_t0 = time.monotonic()
            elif action == "test_disconnect":
                self._caught_violation = ""
                self._mode = "test_disconnect"
                self._mode_t0 = time.monotonic()
            elif action == "recover":
                self._mode = "manual"
                self._caught_violation = ""
                self.sess.cancel_auto_align(cut_stream=False)
                if self.bridge.state == "ESTOP_HOLD":
                    self.bridge.clear_estop()
                self.bridge.arm(q_now)
                self._leader_deg = leader_deg_for_follower_q(self.joint_map, q_now, float(self.gripper.pos_rad))
            elif action == "set_leader":
                vals = body.get("leader_deg")
                if not isinstance(vals, list) or len(vals) != 7:
                    return 400, {"error": "leader_deg must be length-7 list"}
                arr = np.asarray(vals, dtype=np.float64)
                if not np.all(np.isfinite(arr)):
                    return 400, {"error": "leader_deg must be finite"}
                self._mode = "manual"
                self._leader_deg = arr
            elif action == "set_params":
                changed_zero = False
                if "j1_zero_mode" in body and body["j1_zero_mode"] is not None:
                    jm = str(body["j1_zero_mode"])
                    if jm not in ("rest", "table"):
                        return 400, {"error": f"invalid j1_zero_mode: {jm!r}"}
                    if jm != self.j1_zero_mode:
                        self.j1_zero_mode = jm
                        payload = copy.deepcopy(self._base_map.payload)
                        if jm == "table":
                            payload["joints"][0]["follower_zero_rad"] = 0.0
                        self.joint_map = JointMapCalibration(payload, source_path=self._base_map.source_path)
                        self.bridge.joint_map = self.joint_map
                        self.sess.cancel_auto_align(cut_stream=False)
                        self.bridge.arm(q_now)
                        changed_zero = True
                if "vel_scale" in body and body["vel_scale"] is not None:
                    vs = float(body["vel_scale"])
                    if not (0.20 <= vs <= 0.80):
                        return 400, {"error": "vel_scale must be in [0.20, 0.80]"}
                    self.tcfg = dataclasses.replace(self.tcfg, vel_scale=vs)
                    self.bridge.cfg = self.tcfg
                    self.sess.tcfg = self.tcfg
                if "min_chunk_duration_s" in body and body["min_chunk_duration_s"] is not None:
                    md = float(body["min_chunk_duration_s"])
                    if not (0.10 <= md <= 0.30):
                        return 400, {"error": "min_chunk_duration_s must be in [0.10, 0.30]"}
                    self.hcfg = dataclasses.replace(self.hcfg, min_chunk_duration_s=md)
                    self.sess.hcfg = self.hcfg
                if changed_zero:
                    self._mode = "manual"
            else:
                return 400, {"error": f"unknown action: {action!r}"}
        return 200, {"ok": True, "state": self.step_once()}

    def state(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._state)

    def start(self) -> None:
        if self._ctl_thread is not None:
            return
        self._stop.clear()

        def _loop() -> None:
            period = 1.0 / float(self.tcfg.poll_hz)
            while not self._stop.is_set():
                t0 = time.monotonic()
                try:
                    self.step_once()
                except Exception as exc:
                    print(f"[teleop-sim][WARN] step error: {exc}", file=sys.stderr, flush=True)
                rem = period - (time.monotonic() - t0)
                if rem > 0.0:
                    self._stop.wait(rem)

        self._ctl_thread = threading.Thread(target=_loop, name="teleop-sim-ctl", daemon=True)
        self._ctl_thread.start()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._stop.set()
        if self._ctl_thread is not None:
            self._ctl_thread.join(timeout=2.0)
            self._ctl_thread = None
        # Stop 500 Hz C++ RtLoopCore before releasing _mock!
        try:
            self.rt.request_stop()
            self.rt.stop_and_join()
        except Exception:
            pass
        if self._rt_thread.is_alive():
            self._rt_thread.join(timeout=2.0)
        if self._leader is not None:
            self._leader.close()
            self._leader = None


class TeleopSimUIServer:
    """Strict-loopback HTTP UI/API server for 3D teleop twin."""

    def __init__(
        self,
        *,
        host: str,
        port: int,
        state_provider: Callable[[], dict[str, Any]],
        control_handler: Callable[[dict[str, Any]], tuple[int, dict[str, Any]]],
        urdf_assets: UrdfMeshAssets,
        leader_urdf_assets: Optional[UrdfMeshAssets] = None,
    ) -> None:
        if host not in ("127.0.0.1", "localhost"):
            raise ValueError("teleop sim UI is loopback-only")
        self.host, self.port = host, int(port)
        self.state_provider = state_provider
        self.control_handler = control_handler
        self.urdf_assets = urdf_assets
        self.leader_urdf_assets = leader_urdf_assets
        self.token = secrets.token_hex(20)
        self._html = build_teleop_sim_html(self.token).encode("utf-8")
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def _serve_stl(self, assets: Optional[UrdfMeshAssets], mid: str) -> None:
                if assets is None:
                    send_json(self, {"error": "urdf assets unavailable"}, 404)
                    return
                try:
                    data = assets.mesh_bytes(mid)
                except KeyError:
                    send_json(self, {"error": "unknown mesh"}, 404)
                else:
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Cache-Control", "max-age=86400")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)

            def do_GET(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]
                try:
                    if path == "/":
                        send_bytes(self, outer._html, "text/html; charset=utf-8")
                    elif path == "/api/state":
                        send_json(self, outer.state_provider(), allow_nan=False)
                    elif path == "/api/urdf_manifest":
                        send_json(self, outer.urdf_assets.manifest, allow_nan=False)
                    elif path == "/api/leader_urdf_manifest":
                        if outer.leader_urdf_assets is None:
                            send_json(self, {"error": "leader urdf assets unavailable"}, 404)
                        else:
                            send_json(self, outer.leader_urdf_assets.manifest, allow_nan=False)
                    elif path.startswith("/api/stl/"):
                        self._serve_stl(outer.urdf_assets, path.rsplit("/", 1)[-1])
                    elif path.startswith("/api/leader_stl/"):
                        self._serve_stl(outer.leader_urdf_assets, path.rsplit("/", 1)[-1])
                    else:
                        send_json(self, {"error": "not found"}, 404)
                except (BrokenPipeError, ConnectionResetError):
                    pass
                except Exception as exc:
                    try:
                        send_json(self, {"error": str(exc)}, 500)
                    except Exception:
                        pass

            def _drain_body(self) -> None:
                try:
                    n = int(self.headers.get("Content-Length") or 0)
                except ValueError:
                    n = 0
                if 0 < n <= 65536:
                    try:
                        self.rfile.read(n)
                    except Exception:
                        pass

            def do_POST(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]
                if path != "/api/control":
                    self._drain_body()
                    send_json(self, {"error": "not found"}, 404)
                    return
                if not is_local_origin(self.headers.get("Origin"), outer.port):
                    self._drain_body()
                    send_json(self, {"error": "bad origin"}, 403)
                    return
                if self.headers.get("X-Token") != outer.token:
                    self._drain_body()
                    send_json(self, {"error": "bad token"}, 403)
                    return
                body = read_json_body(self, max_bytes=16384)
                if body is None or not isinstance(body.get("action"), str):
                    send_json(self, {"error": "bad json"}, 400)
                    return
                try:
                    status, payload = outer.control_handler(body)
                    send_json(self, payload, int(status), allow_nan=False)
                except Exception as exc:
                    send_json(self, {"error": str(exc)}, 500)

        self._server = LocalThreadingHTTPServer((self.host, self.port), Handler)
        self.port = int(self._server.server_address[1])
        self._thread: Optional[threading.Thread] = None

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.15},
                                        name="teleop-sim-ui", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None

    def __enter__(self) -> "TeleopSimUIServer":
        self.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def _selftest() -> int:
    rt = TeleopCppSimRuntime()
    try:
        # 1) Align to ready -> ACTIVE, 0 overruns, 0 GIL
        rt.handle_control({"action": "align_ready"})
        st = rt.step_once()
        assert st["state"] == "ACTIVE", st
        assert st["overruns"] == 0 and st["gil_acquires"] == 0, st

        # 2) Move virtual leader J1 +10 deg, J2 +5 deg, J5 +12 deg (J5 dir=-1 -> -12 deg), trigger 54 deg
        q0 = np.asarray(st["q_meas"], dtype=np.float64)
        ld = np.asarray(st["leader_deg"], dtype=np.float64)
        ld[0] += 10.0
        ld[1] += 5.0
        ld[4] += 12.0
        ld[6] = float(rt.joint_map.joints[6]["leader_open_deg"])
        rt.handle_control({"action": "set_leader", "leader_deg": ld.tolist()})
        for _ in range(48):
            st = rt.step_once()
            time.sleep(0.02)
        q1 = np.asarray(st["q_meas"], dtype=np.float64)
        assert (q1[0] - q0[0]) > math.radians(6.0), (q0, q1)
        assert (q1[1] - q0[1]) > math.radians(3.0), (q0, q1)
        assert (q1[4] - q0[4]) < -math.radians(7.0), f"J5 must follow -1.0 sign: q0={q0[4]} q1={q1[4]}"
        assert st["grip_pos_rad"] > 5.0, st["grip_pos_rad"]
        assert st["overruns"] == 0 and st["gil_acquires"] == 0, st

        # 3) Table hit safety intercept
        rt.handle_control({"action": "align_ready"})
        rt.step_once()
        rt.handle_control({"action": "test_table_hit"})
        caught = ""
        for _ in range(95):
            st = rt.step_once()
            if st.get("caught_violation"):
                caught = st["caught_violation"]
                break
            time.sleep(0.02)
        assert "z_floor" in caught, f"expected z_floor interception, got caught={caught!r}, state={st}"

        # 4) Leader disconnect fault hold
        rt.handle_control({"action": "recover"})
        rt.step_once()
        rt.handle_control({"action": "test_disconnect"})
        for _ in range(15):
            st = rt.step_once()
            if st["state"] == "FAULT_HOLD":
                break
            time.sleep(0.02)
        assert st["state"] == "FAULT_HOLD", st
        print("TELEOP_SIM_WEB_SELFTEST_OK")
        return 0
    finally:
        rt.close()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8771)
    p.add_argument("--map", default=None, help="override teleop leader_102_map.json path")
    p.add_argument("--live-leader", action="store_true", help="read live physical reBot Arm 102 over USB")
    p.add_argument("--leader-port", default=None)
    p.add_argument("--selftest", action="store_true")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.selftest:
        return _selftest()
    rt = TeleopCppSimRuntime(map_path=args.map, live_leader=bool(args.live_leader), leader_port=args.leader_port)
    stop_evt = threading.Event()

    def _sig(_signum: int, _frame: Any) -> None:
        stop_evt.set()

    for sname in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, sname, None)
        if sig is not None:
            signal.signal(sig, _sig)

    try:
        with TeleopSimUIServer(
            host=args.host,
            port=args.port,
            state_provider=rt.state,
            control_handler=rt.handle_control,
            urdf_assets=rt.urdf_assets,
            leader_urdf_assets=rt.leader_urdf_assets,
        ) as srv:
            rt.start()
            print(f"[teleop-sim] 3D WebGL UI running at {srv.url} (C++ 500 Hz RtLoopCore active)", flush=True)
            while not stop_evt.is_set():
                stop_evt.wait(0.25)
        return 0
    finally:
        rt.close()


if __name__ == "__main__":
    raise SystemExit(main())
