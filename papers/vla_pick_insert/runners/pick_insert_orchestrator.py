"""Algorithm 1 Dual-Handoff Pick-and-Insert Orchestrator (paper Section III).

Integrates:
  - Stage 0 standard 12 cm TCP pickup handoff -> asynchronous 30 Hz-grid VLA
    handoff_grasp (H_exec=8 slicing + optional temporal ensembling);
  - Deterministic mid-phase C++ lift, 90-deg upright reorientation, and coarse
    transport (pre_insert_transit_fn) to pre-insert handoff with jaw frozen;
  - Asynchronous 30 Hz-grid VLA handoff_insert guarded by Stage-1 whole-chunk
    analytical floor & kinematic safety shield (atomic reject, never clamping);
  - Stage-2 same-camera-frame in-hand tip extraction + locked-radius Huber-IRLS
    rim alignment gating only jaw release (utils.container_place);
  - Active observation-pose partial-retreat recovery (PartialRetreatController)
    and baseline comparators (BlindRollbackController, home_reset, none).

Never imports torch, lerobot, or transformers.
"""
from __future__ import annotations

import dataclasses
import math
from pathlib import Path
import sys
import time
from typing import Any, Callable, Optional, Sequence

import numpy as np

_REPO = Path(__file__).resolve().parents[3]
_DEVARM = _REPO / "reference" / "reBot-DevArm-Grasp"
for _p in (str(_REPO), str(_DEVARM), str(_DEVARM / "utils")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from utils.camera_utils import compose_cam_to_base_transform  # noqa: E402
from utils.container_place import (  # noqa: E402
    ContainerPlaceConfig,
    CylinderRimEstimate,
    InHandObjectEstimate,
    build_container_drop_poses,
    compute_same_frame_alignment,
    fit_rim_locked_radius,
    inspect_in_hand_object,
)
from utils.estop import EStopAbort  # noqa: E402
from utils.scene_3d_ref import backproject_pixels  # noqa: E402
from utils.smolvla_client import (  # noqa: E402
    CameraFreezeMonitor,
    SmolVlaHybridConfig,
    TemporalActionEnsembler,
)
from utils.smolvla_hybrid_flow import (  # noqa: E402
    SmolVlaSafetyShield,
    _cut_runtime_stream,
    _read_wrist_frame,
    build_vla_horizon_trajectory,
    eval_stream_state_or_current,
    move_to_standard_handoff,
)

from papers.vla_pick_insert.policies.blind_rollback import BlindRollbackController  # noqa: E402
from papers.vla_pick_insert.policies.partial_retreat import (  # noqa: E402
    PartialRetreatConfig,
    PartialRetreatController,
)


@dataclasses.dataclass(frozen=True)
class MethodConfig:
    name: str = "ours_full"
    policy_type: str = "smolvla"
    temporal_ensemble: bool = True
    stage1_floor_shield: bool = True
    stage2_rim_gate: bool = True
    recovery_mode: str = "partial_retreat"  # "none" | "blind_rollback" | "home_reset" | "partial_retreat"
    exec_steps: int = 8
    stage2_trigger_cam_z_m: float = 0.24

    @classmethod
    def from_spec(cls, spec: dict[str, Any], *, exec_steps: int = 8, stage2_trigger_cam_z_m: float = 0.24) -> "MethodConfig":
        return cls(
            name=str(spec["name"]),
            policy_type=str(spec.get("policy_type", "smolvla")),
            temporal_ensemble=bool(spec.get("temporal_ensemble", True)),
            stage1_floor_shield=bool(spec.get("stage1_floor_shield", True)),
            stage2_rim_gate=bool(spec.get("stage2_rim_gate", True)),
            recovery_mode=str(spec.get("recovery_mode", "partial_retreat")),
            exec_steps=int(exec_steps),
            stage2_trigger_cam_z_m=float(stage2_trigger_cam_z_m),
        )


def _read_jaw_gap_m(runtime: Any, fallback_m: float = 0.030) -> float:
    gd = getattr(runtime, "grasp_driver", None)
    q_grip: Optional[float] = None
    if gd is not None:
        getter = getattr(gd, "get_gripper_position", None)
        if callable(getter):
            try:
                val = getter()
                if val is not None and math.isfinite(float(val)):
                    q_grip = float(val)
            except Exception:
                q_grip = None
        if q_grip is None:
            raw = getattr(gd, "_last_gripper_pos", None)
            if raw is not None and math.isfinite(float(raw)):
                q_grip = float(raw)
    if q_grip is not None:
        angle_open = float(getattr(gd, "_angle_open", 5.408) or 5.408)
        return float(max(0.0, min(0.090, 0.090 * (q_grip / max(1e-3, angle_open)))))
    return float(max(0.0, min(0.090, fallback_m)))


def _backproject_rim_band(
    depth_mm: np.ndarray,
    K: np.ndarray,
    T_cam2base: np.ndarray,
    depth_range_m: tuple[float, float],
) -> np.ndarray:
    depth = np.asarray(depth_mm, dtype=np.float32)
    if depth.ndim != 2 or depth.size == 0:
        return np.zeros((0, 3), dtype=np.float64)
    z_m = depth.astype(np.float64) * 0.001
    lo, hi = float(depth_range_m[0]), float(depth_range_m[1])
    valid = np.isfinite(z_m) & (z_m >= lo) & (z_m <= hi)
    if not np.any(valid):
        return np.zeros((0, 3), dtype=np.float64)
    vs, us = np.nonzero(valid)
    return backproject_pixels(vs, us, z_m[vs, us], np.asarray(K, dtype=np.float64), np.asarray(T_cam2base, dtype=np.float64))


class PickAndInsertOrchestrator:
    """End-to-end Algorithm 1 controller supporting baselines, ablations, and synthetic tests."""

    def __init__(
        self,
        *,
        runtime: Any,
        client: Any,
        scfg: SmolVlaHybridConfig,
        shield: SmolVlaSafetyShield,
        method: MethodConfig,
        container_cfg: Optional[ContainerPlaceConfig] = None,
        rim_prior_xy_m: tuple[float, float] = (0.35, 0.0),
        rim_radius_m: float = 0.043,
        rim_height_m: float = 0.098,
        camera: Any = None,
        global_cam: Any = None,
        arm_planner: Any = None,
        corridor_grid: Any = None,
        target_locator_fn: Any = None,
        vision_monitor_fn: Any = None,
        global_hint_fn: Any = None,
        move_to_q_fn: Optional[Callable[[np.ndarray], None]] = None,
        dls_ik_fn: Optional[Callable[[np.ndarray, np.ndarray], Optional[np.ndarray]]] = None,
        unshielded_release_eval_fn: Optional[Callable[[np.ndarray, float], dict[str, Any]]] = None,
        pre_insert_transit_fn: Optional[Callable[[], dict[str, Any]]] = None,
        use_stage0_handoff: bool = True,
        max_pick_steps: int = 45,
        max_insert_steps: int = 45,
        swap_lead_s: float = 0.018,
        clock_fn: Callable[[], float] = time.monotonic,
        perf_fn: Callable[[], float] = time.perf_counter,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.runtime = runtime
        self.client = client
        self.scfg = scfg
        self.shield = shield
        self.method = method
        self.container_cfg = container_cfg or ContainerPlaceConfig()
        self.rim_prior_xy_m = (float(rim_prior_xy_m[0]), float(rim_prior_xy_m[1]))
        self.rim_radius_m = float(rim_radius_m)
        self.rim_height_m = float(rim_height_m)
        self.camera = camera if camera is not None else getattr(runtime, "camera", None)
        self.global_cam = global_cam
        self.arm_planner = arm_planner if arm_planner is not None else shield.arm_planner
        self.corridor_grid = corridor_grid if corridor_grid is not None else shield.corridor_grid
        self.target_locator_fn = target_locator_fn
        self.vision_monitor_fn = vision_monitor_fn
        self.global_hint_fn = global_hint_fn
        self.move_to_q_fn = move_to_q_fn
        self.dls_ik_fn = dls_ik_fn
        self.unshielded_release_eval_fn = unshielded_release_eval_fn
        self.pre_insert_transit_fn = pre_insert_transit_fn
        self.use_stage0_handoff = bool(use_stage0_handoff)
        self.max_pick_steps = max(1, int(max_pick_steps))
        self.max_insert_steps = max(1, int(max_insert_steps))
        self.swap_lead_s = float(swap_lead_s)
        self.clock_fn = clock_fn
        self.perf_fn = perf_fn
        self.sleep_fn = sleep_fn

        rcfg = dict(getattr(runtime, "_ready_cfg", None) or {})
        self._ready_cfg = rcfg
        q_ready = rcfg.get("q_rad") or rcfg.get("joints_rad")
        if q_ready is not None and len(q_ready) >= 6:
            self.ready_q = np.asarray(q_ready, dtype=np.float64)[:6]
        else:
            q0 = self._read_q_meas(None)
            self.ready_q = np.zeros(6, dtype=np.float64) if q0 is None else q0

        # When stage1_floor_shield is ablated off, keep hardware joint/velocity limits
        # strictly active while disabling floor/corridor/clearance checks.
        if self.method.stage1_floor_shield:
            self._active_shield = self.shield
        else:
            self._active_shield = SmolVlaSafetyShield(
                self.scfg,
                max_joint_vel=self.shield.max_joint_vel,
                joint_lo=self.shield.joint_lo,
                joint_hi=self.shield.joint_hi,
                fk_tcp_fn=None,
                T_hand_eye=self.shield.T_hand_eye,
                cpp_planner=None,
                arm_planner=None,
                corridor_grid=None,
                table_z_m=self.shield.table_z_m,
                dt_stream=self.shield.dt_stream,
            )

        self.partial_retreat = PartialRetreatController(
            PartialRetreatConfig(
                retreat_obs_dist_m=float(self.scfg.retreat_obs_dist_m),
                joint_margin_deg=max(5.0, float(self.scfg.joint_margin_deg)),
                floor_extra_margin_m=float(self.scfg.floor_extra_margin_m),
                camera_min_z_m=float(self.scfg.camera_min_z_m),
            )
        )
        self.rollback_ctrl = BlindRollbackController()

    def _read_q_meas(self, t_exp: Optional[float]) -> Optional[np.ndarray]:
        gd = getattr(self.runtime, "grasp_driver", None)
        rt_core = getattr(gd, "_rt_core", None) if gd is not None else None
        lk = getattr(rt_core, "lookup_q_meas", None) if rt_core is not None else None
        if callable(lk) and t_exp is not None:
            try:
                res = lk(float(t_exp))
                if res is not None:
                    arr = np.asarray(res, dtype=np.float64).reshape(-1)[:6]
                    if arr.size == 6 and np.all(np.isfinite(arr)):
                        return arr
            except Exception:
                pass
        rc = getattr(self.runtime, "_read_cached_q", None)
        if callable(rc):
            got = rc()
            if got is not None:
                arr = np.asarray(got, dtype=np.float64).reshape(-1)[:6]
                if arr.size == 6 and np.all(np.isfinite(arr)):
                    return arr
        return None

    def _read_grip_pos(self, fallback: float = 5.30) -> float:
        gd = getattr(self.runtime, "grasp_driver", None)
        if gd is not None:
            getter = getattr(gd, "get_gripper_position", None)
            if callable(getter):
                try:
                    val = getter()
                    if val is not None and math.isfinite(float(val)):
                        return float(val)
                except Exception:
                    pass
        return float(fallback)

    def _check_estop(self) -> None:
        estop = getattr(self.runtime, "estop", None)
        if estop is not None and getattr(estop, "latched", False):
            raise EStopAbort("estop latched")

    def _move_to_q(self, q_target: np.ndarray) -> None:
        self._check_estop()
        qt = np.asarray(q_target, dtype=np.float64).reshape(6)
        if self.move_to_q_fn is not None:
            self.move_to_q_fn(qt)
            return
        ctrl = getattr(self.runtime, "controller", None)
        stream = getattr(ctrl, "_smooth_stream", None) if ctrl is not None else None
        q_cur = self._read_q_meas(None)
        if stream is not None and q_cur is not None:
            Q = np.linspace(q_cur, qt, 20)
            V = np.zeros_like(Q)
            A = np.zeros_like(Q)
            _cut_runtime_stream(self.runtime, "paper_move_q", stop_s=0.10)
            stream.load(Q, 0.01, t0=float(self.perf_fn()) + 0.002, V=V, A=A)

    def _move_to_ready_safe(self) -> None:
        self._check_estop()
        _cut_runtime_stream(self.runtime, "paper_to_ready", stop_s=0.12)
        hw = getattr(self.runtime, "_hw", None)
        if isinstance(hw, dict) and callable(hw.get("move_ready")):
            err = hw["move_ready"](getattr(self.runtime, "controller", None), self._ready_cfg)
            if err:
                raise RuntimeError(str(err))
            return
        self._move_to_q(self.ready_q)

    def _solve_dls_ik(self, T_goal: np.ndarray, q_seed: np.ndarray) -> Optional[np.ndarray]:
        if self.dls_ik_fn is not None:
            return self.dls_ik_fn(T_goal, q_seed)
        ik = getattr(self.runtime, "ik", None)
        planner = getattr(ik, "_planner", None) if ik is not None else None
        if planner is not None and callable(getattr(planner, "solve_ik_checked", None)):
            q_sol, _reason = planner.solve_ik_checked(
                T_goal, np.asarray(q_seed, dtype=np.float64), math.radians(float(self.scfg.joint_margin_deg)),
            )
            return None if q_sol is None else np.asarray(q_sol, dtype=np.float64).reshape(6)
        return None

    def _redetect_target(self) -> Any:
        if self.target_locator_fn is not None:
            return self.target_locator_fn(self.runtime)
        _c, depth, _m, _s = _read_wrist_frame(self.camera)
        K = getattr(self.camera, "K", None)
        q_now = self._read_q_meas(None)
        ik = getattr(self.runtime, "ik", None)
        if depth is None or K is None or q_now is None or ik is None:
            return None
        from utils.base_frame_grasp import locate_tabletop_protrusion_base
        T_cam2base = compose_cam_to_base_transform(ik.fk_tcp(q_now), getattr(self.runtime, "T_he", np.eye(4)), {})
        return locate_tabletop_protrusion_base(depth, K, T_cam2base, table_z_m=float(self.scfg.table_z_m))

    def _trigger_recovery(
        self,
        fault: str,
        retry_index: int,
        *,
        holding_object: bool,
    ) -> tuple[bool, float, str]:
        """Run the configured recovery policy without releasing held objects."""
        t0 = float(self.perf_fn())
        mode = self.method.recovery_mode
        if mode == "none":
            return False, 0.0, "recovery_disabled"

        q_cur = self._read_q_meas(None)
        if q_cur is None:
            q_cur = self.ready_q.copy()

        if mode == "blind_rollback":
            rb = self.rollback_ctrl.rollback(
                current_q=q_cur,
                move_to_q_fn=self._move_to_q,
                estop_check_fn=self._check_estop,
                clock_fn=self.perf_fn,
            )
            return bool(rb.ok), max(0.0, float(self.perf_fn()) - t0), rb.detail

        if mode == "home_reset":
            try:
                self._move_to_ready_safe()
                if not holding_object:
                    det = self._redetect_target()
                    if not det:
                        return False, max(0.0, float(self.perf_fn()) - t0), "target_not_redetected"
                    if self.use_stage0_handoff:
                        h2 = move_to_standard_handoff(
                            self.runtime,
                            handoff_height_m=self.scfg.handoff_height_m,
                            table_z_m=self.scfg.table_z_m,
                            vel_scale=self.scfg.vel_scale,
                            target_locator_fn=(lambda _rt, _d=det: _d),
                            arm_planner=self.arm_planner,
                            corridor_grid=self.corridor_grid,
                            joint_margin_deg=self.scfg.joint_margin_deg,
                            floor_extra_margin_m=self.scfg.floor_extra_margin_m,
                            camera_min_z_m=self.scfg.camera_min_z_m,
                            perf_fn=self.perf_fn,
                            sleep_fn=self.sleep_fn,
                        )
                        if not h2.get("ok"):
                            return False, max(0.0, float(self.perf_fn()) - t0), str(h2.get("reason", "rehandoff_failed"))
                return True, max(0.0, float(self.perf_fn()) - t0), "ok"
            except EStopAbort:
                raise
            except Exception as exc:
                return False, max(0.0, float(self.perf_fn()) - t0), f"home_reset_failed:{exc}"

        if mode == "partial_retreat":
            ik = getattr(self.runtime, "ik", None)
            planner = getattr(ik, "_planner", None) if ik is not None else None
            fk_fn = getattr(ik, "fk_tcp", None) if ik is not None else None
            T_he = getattr(self.runtime, "T_he", np.eye(4))

            def _handoff_cb(det_obj: Any) -> np.ndarray:
                if not self.use_stage0_handoff:
                    q_fb = self._read_q_meas(None)
                    return q_cur if q_fb is None else q_fb
                h2 = move_to_standard_handoff(
                    self.runtime,
                    handoff_height_m=self.scfg.handoff_height_m,
                    table_z_m=self.scfg.table_z_m,
                    vel_scale=self.scfg.vel_scale,
                    target_locator_fn=(lambda _rt, _d=det_obj: _d),
                    arm_planner=self.arm_planner,
                    corridor_grid=self.corridor_grid,
                    joint_margin_deg=self.scfg.joint_margin_deg,
                    floor_extra_margin_m=self.scfg.floor_extra_margin_m,
                    camera_min_z_m=self.scfg.camera_min_z_m,
                    perf_fn=self.perf_fn,
                    sleep_fn=self.sleep_fn,
                )
                if not h2.get("ok") or h2.get("q_handoff") is None:
                    raise RuntimeError(str(h2.get("reason", "rehandoff_failed")))
                return np.asarray(h2["q_handoff"], dtype=np.float64)

            res = self.partial_retreat.execute_recovery(
                fault,
                retry_index,
                current_q=q_cur,
                cpp_planner=planner,
                T_hand_eye=T_he,
                fk_tcp_fn=fk_fn,
                move_to_q_fn=self._move_to_q,
                wrist_redetect_fn=(lambda: {"rim": True}) if holding_object else self._redetect_target,
                global_hint_fn=None if holding_object else self.global_hint_fn,
                handoff_q_fn=None if holding_object else _handoff_cb,
                table_z_m=float(self.scfg.table_z_m),
                finger_pts=getattr(ik, "finger_pts", None),
                housing_pts=getattr(ik, "housing_pts", None),
                clock_fn=self.perf_fn,
            )
            return bool(res.ok), float(res.elapsed_s), str(res.detail)

        return False, 0.0, f"unknown_recovery_mode:{mode}"

    def _run_vla_step_loop(
        self,
        *,
        prompt: str,
        phase: str,
        max_steps: int,
        gd: Any,
        stream: Any,
        freeze_mon: CameraFreezeMonitor,
        ensembler: TemporalActionEnsembler,
        stats: dict[str, Any],
    ) -> dict[str, Any]:
        """Run VLA prediction, ensembling, Stage-1 whole-chunk validation, and stream swap."""
        hold_streak = 0
        for cycle in range(max_steps):
            self._check_estop()
            wrist_bgr, depth_mm, meta, _seq = _read_wrist_frame(self.camera)
            now_m = float(self.clock_fn())
            if wrist_bgr is None:
                _cut_runtime_stream(self.runtime, "wrist_frame_missing", stop_s=0.12)
                return {"status": "fault", "fault": "camera_frozen", "fatal": True}
            t_exp = meta.get("t_mono_exposure") or meta.get("t_mono_arrival") or now_m
            fz = freeze_mon.update(wrist_bgr, float(t_exp), now_mono=now_m)
            if fz.get("frozen"):
                _cut_runtime_stream(self.runtime, "camera_frozen", stop_s=0.12)
                return {"status": "fault", "fault": "camera_frozen", "fatal": True}

            if self.vision_monitor_fn is not None:
                vrep = self.vision_monitor_fn(wrist_bgr, meta, phase)
                if isinstance(vrep, dict) and vrep.get("lost"):
                    _cut_runtime_stream(self.runtime, "target_lost", stop_s=0.12)
                    return {"status": "fault", "fault": "TARGET_LOST", "fatal": False}

            q_meas = self._read_q_meas(float(t_exp))
            if q_meas is None:
                _cut_runtime_stream(self.runtime, "q_meas_missing", stop_s=0.12)
                return {"status": "fault", "fault": "follower_feedback_missing", "fatal": True}
            grip_pos = self._read_grip_pos(float(getattr(gd, "_angle_open", 5.30)))
            state7 = np.concatenate([q_meas, [grip_pos]]).astype(np.float64)

            try:
                pred = self.client.predict_chunk(
                    wrist_bgr, state7, global_bgr=None,
                    task=prompt, reset_queue=(cycle == 0),
                )
                actions = np.asarray(pred["actions_array"], dtype=np.float64)
            except Exception as exc:
                _cut_runtime_stream(self.runtime, "predict_failed", stop_s=0.12)
                return {"status": "fault", "fault": f"server_predict_failed:{exc}", "fatal": True}

            step_idx = int(stats["step_idx"])
            if self.method.temporal_ensemble:
                ensembler.add_chunk(step_idx, actions)
                horizon = ensembler.query_horizon(step_idx, min(self.method.exec_steps, len(actions)))
            else:
                horizon = actions[: min(self.method.exec_steps, len(actions))].copy()

            t_swap = float(self.perf_fn()) + self.swap_lead_s
            ev = stream.eval_state_at(t_swap) if callable(getattr(stream, "eval_state_at", None)) else None
            q0, qd0, qdd0 = eval_stream_state_or_current(stream, t_swap, q_meas)
            Q, V, A = build_vla_horizon_trajectory(horizon, q0, qd0, qdd0, control_hz=self.scfg.control_hz)

            verdict = self._active_shield.validate_chunk(
                Q, V, A, actions7=horizon, q_start=q0, gripper_seq=horizon[:, 6],
            )
            if not verdict.accepted:
                stats["chunks_rejected"] += 1
                _cut_runtime_stream(self.runtime, f"shield_{verdict.reason}", stop_s=0.12)
                if self._active_shield.consecutive_rejects >= int(self.scfg.max_consecutive_rejects):
                    return {"status": "fault", "fault": f"shield_reject:{verdict.reason}", "fatal": False}
            else:
                stats["chunks_accepted"] += 1
                self.rollback_ctrl.record(q_meas, grip_pos, t_mono=now_m)
                if callable(getattr(stream, "cancel_pending", None)):
                    stream.cancel_pending()
                if ev is not None and callable(getattr(stream, "schedule_swap", None)):
                    exp_gen = int(ev[3]) if len(ev) >= 4 else 0
                    gen = int(stream.schedule_swap(Q, V, A, 0.01, t_swap, exp_gen, 0.020))
                    if gen < 0:
                        stream.load(Q, 0.01, t0=float(self.perf_fn()) + 0.002, V=V, A=A)
                else:
                    stream.load(Q, 0.01, t0=float(self.perf_fn()) + 0.002, V=V, A=A)

                g_idx = min(len(horizon) - 1, max(0, int(self.scfg.replan_steps) - 1))
                g_tgt = float(horizon[g_idx, 6])
                if phase == "PICK" and gd is not None and callable(getattr(gd, "set_gripper_teleop_angle_async", None)):
                    gd.set_gripper_teleop_angle_async(g_tgt)

                if phase == "INSERT":
                    # Trigger Stage-2 when policy commands release OR when the TCP
                    # is horizontally within 2.5 cm of the container, settled, and
                    # camera height above the rim is within the Stage-2 window.
                    ik = getattr(self.runtime, "ik", None)
                    near_rim = False
                    if ik is not None and callable(getattr(ik, "fk_tcp", None)):
                        T_tcp = np.asarray(ik.fk_tcp(q_meas), dtype=np.float64)
                        T_cam = compose_cam_to_base_transform(T_tcp, getattr(self.runtime, "T_he", np.eye(4)), {})
                        cam_above_rim_m = float(T_cam[2, 3]) - (float(self.scfg.table_z_m) + float(self.rim_height_m))
                        xy_dist_m = math.hypot(
                            float(T_tcp[0, 3]) - float(self.rim_prior_xy_m[0]),
                            float(T_tcp[1, 3]) - float(self.rim_prior_xy_m[1]),
                        )
                        settled_over_rim = float(np.max(np.abs(horizon[-1, :6] - q_meas))) < 0.005
                        near_rim = (
                            (xy_dist_m <= 0.025)
                            and settled_over_rim
                            and (cam_above_rim_m <= float(self.method.stage2_trigger_cam_z_m))
                        )
                    if near_rim or g_tgt > 2.65:
                        return {"status": "ready_to_insert", "q_now": q_meas, "g_tgt": g_tgt}

            if phase == "PICK":
                if gd is not None and callable(getattr(gd, "is_teleop_holding", None)) and gd.is_teleop_holding():
                    hold_streak += 1
                    if hold_streak >= 2:
                        return {"status": "holding"}
                else:
                    hold_streak = 0
                    if gd is not None and callable(getattr(gd, "check_teleop_empty_grasp", None)):
                        emp = gd.check_teleop_empty_grasp(empty_margin_rad=self.scfg.empty_grasp_margin_rad)
                        if emp.get("empty_grasp"):
                            _cut_runtime_stream(self.runtime, "empty_grasp", stop_s=0.12)
                            return {"status": "fault", "fault": "empty_grasp", "fatal": False}
            else:
                if gd is not None and callable(getattr(gd, "check_holding_slip", None)):
                    slp = gd.check_holding_slip()
                    if slp.get("supported") and slp.get("slipped"):
                        _cut_runtime_stream(self.runtime, "slip_during_insert", stop_s=0.12)
                        return {"status": "fault", "fault": "slip_during_insert", "fatal": False}

            stats["step_idx"] += int(self.scfg.replan_steps)
            self.sleep_fn(float(self.scfg.replan_steps) / float(self.scfg.control_hz))

        return {"status": "ready_to_insert" if phase == "INSERT" else "fault", "fault": "max_pick_steps", "fatal": False}

    def _run_stage2_gate(self, gd: Any) -> dict[str, Any]:
        """Execute Stage-2 same-camera-frame tip + locked-radius Huber-IRLS rim gate."""
        K = getattr(self.camera, "K", None)
        ik = getattr(self.runtime, "ik", None)
        T_he = np.asarray(getattr(self.runtime, "T_he", np.eye(4)), dtype=np.float64)
        if K is None or ik is None or not callable(getattr(ik, "fk_tcp", None)):
            return {"ok": False, "action": "abort_no_release", "reason": "missing_camera_K_or_ik"}

        K_arr = np.asarray(K, dtype=np.float64)
        R_inner = max(0.020, float(self.rim_radius_m) - 0.002)
        z_rim_hint = float(self.scfg.table_z_m) + float(self.rim_height_m)
        last_err_mm = math.nan
        rim_cur: Optional[CylinderRimEstimate] = None
        obj_cur: Optional[InHandObjectEstimate] = None

        for iter_idx in range(int(self.container_cfg.max_refine_iters) + 1):
            self._check_estop()
            _c, depth_mm, _m, _s = _read_wrist_frame(self.camera)
            if depth_mm is None:
                return {"ok": False, "action": "abort_no_release", "reason": "observe_depth_invalid", "lateral_err_mm": last_err_mm}
            q_now = self._read_q_meas(None)
            if q_now is None:
                return {"ok": False, "action": "abort_no_release", "reason": "q_meas_missing", "lateral_err_mm": last_err_mm}
            T_tcp = np.asarray(ik.fk_tcp(q_now), dtype=np.float64)
            T_cam2base = compose_cam_to_base_transform(T_tcp, T_he, {})
            jaw_gap = _read_jaw_gap_m(self.runtime)

            obj_est = inspect_in_hand_object(
                depth_mm, K_arr, T_he, jaw_gap, self.container_cfg, R_inner_m=R_inner,
            )
            pts_rim = _backproject_rim_band(depth_mm, K_arr, T_cam2base, self.container_cfg.rim_depth_range_m)
            rim_live = fit_rim_locked_radius(
                pts_rim, self.rim_prior_xy_m, self.rim_radius_m, z_rim_hint, self.container_cfg,
            )
            decision = compute_same_frame_alignment(
                obj_est, rim_live, T_cam2base, self.container_cfg, iter_idx=iter_idx,
            )
            if math.isfinite(decision.step_norm_m):
                last_err_mm = float(decision.step_norm_m) * 1000.0
            obj_cur = obj_est
            rim_cur = rim_live

            if decision.action == "converged":
                break
            if decision.action == "abort_no_release":
                return {
                    "ok": False,
                    "action": "abort_no_release",
                    "reason": str(decision.reason),
                    "lateral_err_mm": last_err_mm,
                }
            # Single XY DLS-IK visual correction without modifying safe height.
            T_corr = T_tcp.copy()
            T_corr[0, 3] += float(decision.delta_xy_base_m[0])
            T_corr[1, 3] += float(decision.delta_xy_base_m[1])
            q_corr = self._solve_dls_ik(T_corr, q_now)
            if q_corr is None:
                return {
                    "ok": False,
                    "action": "abort_no_release",
                    "reason": "refine_dls_ik_failed",
                    "lateral_err_mm": last_err_mm,
                }
            self._move_to_q(q_corr)

        if rim_cur is None or obj_cur is None:
            return {"ok": False, "action": "abort_no_release", "reason": "no_stage2_estimate", "lateral_err_mm": last_err_mm}

        q_cur = self._read_q_meas(None)
        plan = build_container_drop_poses(
            rim_cur,
            obj_cur,
            float(self.scfg.table_z_m),
            self.container_cfg,
            target_tilt_deg=20.0,
            ik_check=self._solve_dls_ik,
            q_seed=q_cur,
        )
        if not plan.ok or plan.q_release is None or plan.q_exit is None:
            return {
                "ok": False,
                "action": "abort_no_release",
                "reason": f"drop_plan_{plan.reason}",
                "lateral_err_mm": last_err_mm,
            }

        self._move_to_q(plan.q_release)
        if gd is not None and callable(getattr(gd, "freeze_teleop_gripper_target", None)):
            gd.freeze_teleop_gripper_target(False)
        if gd is not None and callable(getattr(gd, "open_gripper", None)):
            gd.open_gripper(wait=True)
        self._move_to_q(plan.q_exit)
        return {
            "ok": True,
            "action": "converged",
            "reason": "ok",
            "lateral_err_mm": last_err_mm,
        }

    def run_episode(
        self,
        *,
        task_name: str = "task1_pen_grid",
        split: str = "eval",
        cell_id: str = "C5",
        trial_idx: int = 0,
        prompt: str = "pick up the pen and insert it into the pen holder",
        clearance_mm: Optional[float] = None,
    ) -> dict[str, Any]:
        t_start = float(self.perf_fn())
        gd = getattr(self.runtime, "grasp_driver", None)
        ctrl = getattr(self.runtime, "controller", None)
        stream = getattr(ctrl, "_smooth_stream", None) if ctrl is not None else None
        self.rollback_ctrl.reset()
        self._active_shield.reset_rejects()
        self._active_shield.total_rejects = 0

        stats: dict[str, Any] = {
            "step_idx": 0,
            "chunks_accepted": 0,
            "chunks_rejected": 0,
            "retries_used": 0,
            "recovery_time_s": 0.0,
        }

        def _make_record(
            *,
            ok: bool,
            failure_reason: str = "",
            stage2_gate_action: str = "none",
            lateral_err_mm: float = math.nan,
            collision_count: int = 0,
            table_collision: bool = False,
            rim_collision: bool = False,
            settled_ok: bool = True,
            mid_air_drop: bool = False,
        ) -> dict[str, Any]:
            total_chunks = int(stats["chunks_accepted"]) + int(stats["chunks_rejected"])
            intercept_rate = (float(stats["chunks_rejected"]) / float(total_chunks)) if total_chunks > 0 else 0.0
            return {
                "method": self.method.name,
                "task": str(task_name),
                "split": str(split),
                "cell_id": str(cell_id),
                "clearance_mm": clearance_mm,
                "trial_idx": int(trial_idx),
                "prompt": str(prompt),
                "success": bool(ok),
                "collision_count": int(collision_count),
                "table_collision": bool(table_collision),
                "rim_collision": bool(rim_collision),
                "lateral_err_mm": (None if not math.isfinite(float(lateral_err_mm)) else float(lateral_err_mm)),
                "cycle_time_s": max(0.0, float(self.perf_fn()) - t_start),
                "recovery_time_s": float(stats["recovery_time_s"]),
                "retries_used": int(stats["retries_used"]),
                "chunks_accepted": int(stats["chunks_accepted"]),
                "chunks_rejected": int(stats["chunks_rejected"]),
                "shield_intercept_rate": float(intercept_rate),
                "stage2_gate_action": str(stage2_gate_action),
                "failure_reason": str(failure_reason),
                "settled_ok": bool(settled_ok),
                "mid_air_drop": bool(mid_air_drop),
                "torque_violation": False,
                "bystander_moved": False,
            }

        if stream is None:
            return _make_record(ok=False, failure_reason="no_smooth_stream", settled_ok=False)

        try:
            self._check_estop()
            if gd is not None and callable(getattr(gd, "freeze_teleop_gripper_target", None)):
                gd.freeze_teleop_gripper_target(False)

            already_holding = bool(
                gd is not None and callable(getattr(gd, "is_teleop_holding", None)) and gd.is_teleop_holding()
            )
            if not already_holding:
                if gd is not None and callable(getattr(gd, "open_gripper", None)):
                    gd.open_gripper(wait=False)
                if self.use_stage0_handoff:
                    hres = move_to_standard_handoff(
                        self.runtime,
                        handoff_height_m=self.scfg.handoff_height_m,
                        table_z_m=self.scfg.table_z_m,
                        vel_scale=self.scfg.vel_scale,
                        target_locator_fn=self.target_locator_fn,
                        arm_planner=self.arm_planner,
                        corridor_grid=self.corridor_grid,
                        joint_margin_deg=self.scfg.joint_margin_deg,
                        floor_extra_margin_m=self.scfg.floor_extra_margin_m,
                        camera_min_z_m=self.scfg.camera_min_z_m,
                        perf_fn=self.perf_fn,
                        sleep_fn=self.sleep_fn,
                    )
                    if not hres.get("ok"):
                        return _make_record(ok=False, failure_reason=str(hres.get("reason", "stage0_handoff_failed")))

            # Phase 1: PICK
            phase = "INSERT" if already_holding else "PICK"
            while phase == "PICK":
                ensembler = TemporalActionEnsembler(decay_m=self.scfg.ensemble_decay_m)
                freeze_mon = CameraFreezeMonitor(
                    max_repeat_frames=self.scfg.freeze_max_repeat_frames,
                    max_ts_stall_s=self.scfg.freeze_max_ts_stall_s,
                )
                self._active_shield.reset_rejects()
                res = self._run_vla_step_loop(
                    prompt=prompt, phase="PICK", max_steps=self.max_pick_steps,
                    gd=gd, stream=stream, freeze_mon=freeze_mon, ensembler=ensembler, stats=stats,
                )
                if res["status"] == "holding" or (
                    gd is not None and callable(getattr(gd, "is_teleop_holding", None)) and gd.is_teleop_holding()
                ):
                    if gd is not None and callable(getattr(gd, "freeze_teleop_gripper_target", None)):
                        gd.freeze_teleop_gripper_target(True)
                    if self.pre_insert_transit_fn is not None:
                        tres = dict(self.pre_insert_transit_fn() or {})
                        if not tres.get("ok", False):
                            self._move_to_ready_safe()
                            return _make_record(
                                ok=False,
                                failure_reason=str(tres.get("reason", "pre_insert_transit_failed")),
                                mid_air_drop=False,
                            )
                    phase = "INSERT"
                    break
                fault = str(res.get("fault", "pick_failed"))
                if res.get("fatal") or stats["retries_used"] >= int(self.scfg.max_retries):
                    self._move_to_ready_safe()
                    return _make_record(ok=False, failure_reason=fault)
                stats["retries_used"] += 1
                if gd is not None and callable(getattr(gd, "open_gripper", None)):
                    gd.open_gripper(wait=False)
                rec_ok, rec_dt, rec_detail = self._trigger_recovery(
                    fault, stats["retries_used"], holding_object=False,
                )
                stats["recovery_time_s"] += rec_dt
                if not rec_ok:
                    self._move_to_ready_safe()
                    return _make_record(ok=False, failure_reason=f"{fault}:{rec_detail}")

            # Phase 2: INSERT
            while phase == "INSERT":
                ensembler = TemporalActionEnsembler(decay_m=self.scfg.ensemble_decay_m)
                freeze_mon = CameraFreezeMonitor(
                    max_repeat_frames=self.scfg.freeze_max_repeat_frames,
                    max_ts_stall_s=self.scfg.freeze_max_ts_stall_s,
                )
                self._active_shield.reset_rejects()
                res = self._run_vla_step_loop(
                    prompt=prompt, phase="INSERT", max_steps=self.max_insert_steps,
                    gd=gd, stream=stream, freeze_mon=freeze_mon, ensembler=ensembler, stats=stats,
                )
                if res["status"] == "fault":
                    fault = str(res.get("fault", "insert_failed"))
                    if res.get("fatal") or stats["retries_used"] >= int(self.scfg.max_retries):
                        self._move_to_ready_safe()
                        return _make_record(ok=False, failure_reason=fault)
                    stats["retries_used"] += 1
                    rec_ok, rec_dt, rec_detail = self._trigger_recovery(
                        fault, stats["retries_used"], holding_object=True,
                    )
                    stats["recovery_time_s"] += rec_dt
                    if not rec_ok:
                        self._move_to_ready_safe()
                        return _make_record(ok=False, failure_reason=f"{fault}:{rec_detail}")
                    continue

                # Arrived near container: Stage-2 gated release or unshielded release.
                if not self.method.stage2_rim_gate:
                    q_fb = self._read_q_meas(None)
                    q_fallback = self.ready_q if q_fb is None else q_fb
                    q_rel = np.asarray(res.get("q_now", q_fallback), dtype=np.float64)
                    if gd is not None and callable(getattr(gd, "freeze_teleop_gripper_target", None)):
                        gd.freeze_teleop_gripper_target(False)
                    if gd is not None and callable(getattr(gd, "open_gripper", None)):
                        gd.open_gripper(wait=True)
                    if self.unshielded_release_eval_fn is not None:
                        ev = self.unshielded_release_eval_fn(q_rel, float(self.rim_radius_m))
                        return _make_record(
                            ok=bool(ev.get("ok", False)),
                            failure_reason=str(ev.get("reason", "")),
                            stage2_gate_action="bypassed",
                            lateral_err_mm=float(ev.get("lateral_err_mm", math.nan)),
                            collision_count=int(ev.get("collision_count", 0)),
                            rim_collision=bool(ev.get("rim_collision", False)),
                            table_collision=bool(ev.get("table_collision", False)),
                            mid_air_drop=bool(ev.get("mid_air_drop", False)),
                        )
                    return _make_record(ok=True, stage2_gate_action="bypassed")

                g2 = self._run_stage2_gate(gd)
                if g2.get("ok"):
                    return _make_record(
                        ok=True,
                        stage2_gate_action="converged",
                        lateral_err_mm=float(g2.get("lateral_err_mm", math.nan)),
                    )

                # Stage-2 rejected release -> gripper stays FROZEN CLOSED; attempt recovery if budgeted.
                reason2 = str(g2.get("reason", "abort_no_release"))
                err2 = float(g2.get("lateral_err_mm", math.nan))
                if stats["retries_used"] >= int(self.scfg.max_retries) or self.method.recovery_mode == "none":
                    self._move_to_ready_safe()
                    return _make_record(
                        ok=False,
                        failure_reason=reason2,
                        stage2_gate_action="abort_no_release",
                        lateral_err_mm=err2,
                        mid_air_drop=False,
                    )
                stats["retries_used"] += 1
                rec_ok, rec_dt, rec_detail = self._trigger_recovery(
                    "abort_no_release", stats["retries_used"], holding_object=True,
                )
                stats["recovery_time_s"] += rec_dt
                if not rec_ok:
                    self._move_to_ready_safe()
                    return _make_record(
                        ok=False,
                        failure_reason=f"abort_no_release:{rec_detail}",
                        stage2_gate_action="abort_no_release",
                        lateral_err_mm=err2,
                        mid_air_drop=False,
                    )

        except EStopAbort as exc:
            # Hardware safety invariant: cut stream and NEVER open gripper on estop!
            _cut_runtime_stream(self.runtime, "paper_estop", stop_s=0.12)
            return _make_record(
                ok=False,
                failure_reason=f"estop:{exc}" if str(exc) else "estop",
                stage2_gate_action="estop_hold",
                settled_ok=False,
                mid_air_drop=False,
            )
