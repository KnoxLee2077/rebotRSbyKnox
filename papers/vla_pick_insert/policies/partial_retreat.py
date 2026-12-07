"""Active observation-pose partial-retreat recovery state machine (paper Section III-C).

Re-aims the wrist camera optical axis through the target anchor at standoff
``d_obs = 0.30 m`` via L3 ``utils.base_frame_grasp.plan_optical_axis_retreat_pose``
(with ``azimuth_blend=0.0``) and orchestrates wrist re-acquisition plus global-camera
``Delta q1`` yaw hint. Never imports torch, lerobot, or transformers.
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

from utils.base_frame_grasp import j1_needed_rad, plan_optical_axis_retreat_pose  # noqa: E402
from utils.global_cam_bridge import ray_plane_xy_base  # noqa: E402
from utils.smolvla_hybrid_flow import plan_cpp_recovery_rehandoff  # noqa: E402


@dataclasses.dataclass(frozen=True)
class PartialRetreatConfig:
    retreat_obs_dist_m: float = 0.30
    tilt_candidates_deg: tuple[float, ...] = (35.0, 25.0, 15.0, 0.0)
    joint_margin_deg: float = 8.0
    min_sv: float = 0.025
    floor_extra_margin_m: float = 0.04
    camera_min_z_m: float = 0.08
    j1_hint_min_delta_deg: float = 5.0
    j1_limits_rad: tuple[float, float] = (-2.6, 2.6)


@dataclasses.dataclass
class PartialRetreatResult:
    ok: bool
    fault: str
    retry_index: int
    used_global_yaw: bool = False
    retreat_q: Optional[np.ndarray] = None
    yaw_q: Optional[np.ndarray] = None
    handoff_q: Optional[np.ndarray] = None
    detection: Any = None
    elapsed_s: float = 0.0
    detail: str = ""


def compute_global_j1_hint(
    pixel_uv: Sequence[float],
    global_intr: Any,
    T_global2base: np.ndarray,
    *,
    table_z_m: float = 0.0,
    current_j1_rad: float = 0.0,
    j1_limits_rad: tuple[float, float] = (-2.6, 2.6),
    reach_range_m: tuple[float, float] = (0.12, 0.65),
) -> dict[str, Any]:
    """Backproject a global-camera target pixel onto the table plane and return J1 yaw hint."""
    uv = np.asarray(pixel_uv, dtype=np.float64).reshape(-1)
    if uv.shape != (2,) or not np.all(np.isfinite(uv)):
        return {"ok": False, "reason": "invalid_pixel_uv"}
    xy = ray_plane_xy_base(float(uv[0]), float(uv[1]), global_intr, T_global2base, float(table_z_m))
    if xy is None:
        return {"ok": False, "reason": "no_ray_table_intersection"}
    reach = math.hypot(float(xy[0]), float(xy[1]))
    r_lo, r_hi = float(reach_range_m[0]), float(reach_range_m[1])
    if not (r_lo <= reach <= r_hi):
        return {"ok": False, "reason": f"reach_out_of_range({reach:.3f}m)", "target_xy_base": [float(xy[0]), float(xy[1])]}
    j1_target = float(j1_needed_rad(xy))
    j1_lo, j1_hi = float(j1_limits_rad[0]), float(j1_limits_rad[1])
    if not (j1_lo <= j1_target <= j1_hi):
        return {"ok": False, "reason": "j1_limit_exceeded", "j1_target_rad": j1_target, "target_xy_base": [float(xy[0]), float(xy[1])]}
    delta = float(j1_target - float(current_j1_rad))
    return {
        "ok": True,
        "reason": "ok",
        "target_xy_base": [float(xy[0]), float(xy[1])],
        "reach_m": reach,
        "j1_target_rad": j1_target,
        "delta_j1_rad": delta,
    }


class PartialRetreatController:
    """Observation-pose partial-retreat recovery with optional global-camera yaw re-centering."""

    def __init__(self, cfg: Optional[PartialRetreatConfig] = None) -> None:
        self.cfg = cfg or PartialRetreatConfig()

    def plan_retreat(
        self,
        q_cur: Sequence[float],
        *,
        cpp_planner: Any,
        T_hand_eye: np.ndarray,
        fk_tcp_fn: Any = None,
        target_base: Optional[Sequence[float]] = None,
        table_z_m: float = 0.0,
        finger_pts: Optional[np.ndarray] = None,
        housing_pts: Optional[np.ndarray] = None,
        corridor_check_fn: Any = None,
    ) -> tuple[Optional[np.ndarray], Optional[np.ndarray], dict[str, Any]]:
        return plan_optical_axis_retreat_pose(
            q_cur,
            cpp_planner=cpp_planner,
            T_hand_eye=T_hand_eye,
            fk_tcp_fn=fk_tcp_fn,
            target_base=target_base,
            retreat_obs_dist_m=self.cfg.retreat_obs_dist_m,
            table_z_m=table_z_m,
            tilt_candidates_deg=self.cfg.tilt_candidates_deg,
            finger_pts=finger_pts,
            housing_pts=housing_pts,
            joint_margin_deg=self.cfg.joint_margin_deg,
            min_sv=self.cfg.min_sv,
            floor_extra_margin_m=self.cfg.floor_extra_margin_m,
            camera_min_z_m=self.cfg.camera_min_z_m,
            corridor_check_fn=corridor_check_fn,
        )

    def make_retreat_q_fn(
        self,
        *,
        cpp_planner: Any,
        T_hand_eye: np.ndarray,
        fk_tcp_fn: Any = None,
        move_to_q_fn: Optional[Callable[[np.ndarray], None]] = None,
        target_base_fn: Optional[Callable[[np.ndarray], Optional[Sequence[float]]]] = None,
        table_z_m: float = 0.0,
        finger_pts: Optional[np.ndarray] = None,
        housing_pts: Optional[np.ndarray] = None,
        corridor_check_fn: Any = None,
    ) -> Callable[[np.ndarray], np.ndarray]:
        """Return a ``retreat_q_fn`` pluggable into ``plan_cpp_recovery_rehandoff``."""

        def _retreat_q(q_cur: np.ndarray) -> np.ndarray:
            tgt = target_base_fn(q_cur) if target_base_fn is not None else None
            _T, q_ret, info = self.plan_retreat(
                q_cur,
                cpp_planner=cpp_planner,
                T_hand_eye=T_hand_eye,
                fk_tcp_fn=fk_tcp_fn,
                target_base=tgt,
                table_z_m=table_z_m,
                finger_pts=finger_pts,
                housing_pts=housing_pts,
                corridor_check_fn=corridor_check_fn,
            )
            if q_ret is None:
                raise RuntimeError(str(info.get("reason", "partial_retreat_ik_failed")))
            if move_to_q_fn is not None:
                move_to_q_fn(q_ret)
            return q_ret

        return _retreat_q

    def execute_recovery(
        self,
        fault: str,
        retry_index: int,
        *,
        current_q: Sequence[float],
        cpp_planner: Any,
        T_hand_eye: np.ndarray,
        fk_tcp_fn: Any,
        move_to_q_fn: Callable[[np.ndarray], None],
        wrist_redetect_fn: Callable[[], Any],
        global_hint_fn: Optional[Callable[[np.ndarray], Optional[dict[str, Any]]]] = None,
        handoff_q_fn: Optional[Callable[[Any], np.ndarray]] = None,
        table_z_m: float = 0.0,
        finger_pts: Optional[np.ndarray] = None,
        housing_pts: Optional[np.ndarray] = None,
        corridor_check_fn: Any = None,
        clock_fn: Callable[[], float] = time.perf_counter,
    ) -> PartialRetreatResult:
        """Execute optical-axis retreat -> wrist re-acquire (+ optional global J1 hint)."""
        t0 = float(clock_fn())
        q_cur = np.asarray(current_q, dtype=np.float64).reshape(6)

        if handoff_q_fn is not None and global_hint_fn is None:
            retreat_cb = self.make_retreat_q_fn(
                cpp_planner=cpp_planner,
                T_hand_eye=T_hand_eye,
                fk_tcp_fn=fk_tcp_fn,
                move_to_q_fn=move_to_q_fn,
                table_z_m=table_z_m,
                finger_pts=finger_pts,
                housing_pts=housing_pts,
                corridor_check_fn=corridor_check_fn,
            )
            rplan = plan_cpp_recovery_rehandoff(
                fault,
                retry_index,
                current_q=q_cur,
                retreat_q_fn=retreat_cb,
                redetect_fn=wrist_redetect_fn,
                handoff_q_fn=handoff_q_fn,
                corridor_check_fn=corridor_check_fn,
            )
            return PartialRetreatResult(
                ok=(rplan.detail == "ok"),
                fault=str(fault),
                retry_index=int(retry_index),
                used_global_yaw=False,
                retreat_q=rplan.observation_q,
                handoff_q=rplan.handoff_q,
                elapsed_s=max(0.0, float(clock_fn()) - t0),
                detail=str(rplan.detail),
            )

        _T_ret, q_ret, info = self.plan_retreat(
            q_cur,
            cpp_planner=cpp_planner,
            T_hand_eye=T_hand_eye,
            fk_tcp_fn=fk_tcp_fn,
            table_z_m=table_z_m,
            finger_pts=finger_pts,
            housing_pts=housing_pts,
            corridor_check_fn=corridor_check_fn,
        )
        if q_ret is None:
            return PartialRetreatResult(
                ok=False,
                fault=str(fault),
                retry_index=int(retry_index),
                elapsed_s=max(0.0, float(clock_fn()) - t0),
                detail=f"retreat_plan_failed:{info.get('reason', 'unknown')}",
            )
        move_to_q_fn(q_ret)
        detection = wrist_redetect_fn()
        used_global = False
        q_yaw: Optional[np.ndarray] = None

        if not detection and global_hint_fn is not None:
            hint = global_hint_fn(q_ret)
            if isinstance(hint, dict) and hint.get("ok"):
                j1_tgt = float(hint["j1_target_rad"])
                j1_lo, j1_hi = self.cfg.j1_limits_rad
                if j1_lo <= j1_tgt <= j1_hi:
                    delta_deg = math.degrees(abs(j1_tgt - float(q_ret[0])))
                    cand_yaw = q_ret.copy()
                    cand_yaw[0] = j1_tgt
                    if delta_deg >= float(self.cfg.j1_hint_min_delta_deg):
                        if corridor_check_fn is not None and not bool(corridor_check_fn(q_ret, cand_yaw)):
                            return PartialRetreatResult(
                                ok=False,
                                fault=str(fault),
                                retry_index=int(retry_index),
                                used_global_yaw=True,
                                retreat_q=q_ret,
                                elapsed_s=max(0.0, float(clock_fn()) - t0),
                                detail="global_yaw_corridor_blocked",
                            )
                        move_to_q_fn(cand_yaw)
                        q_yaw = cand_yaw
                        used_global = True
                    txy = hint.get("target_xy_base")
                    if txy is not None and len(txy) >= 2:
                        t_base = [float(txy[0]), float(txy[1]), float(table_z_m)]
                        seed_after = q_yaw if q_yaw is not None else q_ret
                        _T2, q_ret2, _i2 = self.plan_retreat(
                            seed_after,
                            cpp_planner=cpp_planner,
                            T_hand_eye=T_hand_eye,
                            fk_tcp_fn=fk_tcp_fn,
                            target_base=t_base,
                            table_z_m=table_z_m,
                            finger_pts=finger_pts,
                            housing_pts=housing_pts,
                            corridor_check_fn=corridor_check_fn,
                        )
                        if q_ret2 is not None:
                            move_to_q_fn(q_ret2)
                            q_ret = q_ret2
                            used_global = True
                    detection = wrist_redetect_fn()

        if not detection:
            return PartialRetreatResult(
                ok=False,
                fault=str(fault),
                retry_index=int(retry_index),
                used_global_yaw=used_global,
                retreat_q=q_ret,
                yaw_q=q_yaw,
                elapsed_s=max(0.0, float(clock_fn()) - t0),
                detail="target_not_redetected",
            )

        q_handoff: Optional[np.ndarray] = None
        if handoff_q_fn is not None:
            try:
                q_handoff = np.asarray(handoff_q_fn(detection), dtype=np.float64).reshape(6)
            except Exception as exc:
                return PartialRetreatResult(
                    ok=False,
                    fault=str(fault),
                    retry_index=int(retry_index),
                    used_global_yaw=used_global,
                    retreat_q=q_ret,
                    yaw_q=q_yaw,
                    detection=detection,
                    elapsed_s=max(0.0, float(clock_fn()) - t0),
                    detail=f"handoff_plan_failed:{exc}",
                )
            if corridor_check_fn is not None and not bool(corridor_check_fn(q_ret, q_handoff)):
                return PartialRetreatResult(
                    ok=False,
                    fault=str(fault),
                    retry_index=int(retry_index),
                    used_global_yaw=used_global,
                    retreat_q=q_ret,
                    yaw_q=q_yaw,
                    detection=detection,
                    elapsed_s=max(0.0, float(clock_fn()) - t0),
                    detail="handoff_path_blocked",
                )

        return PartialRetreatResult(
            ok=True,
            fault=str(fault),
            retry_index=int(retry_index),
            used_global_yaw=used_global,
            retreat_q=q_ret,
            yaw_q=q_yaw,
            handoff_q=q_handoff,
            detection=detection,
            elapsed_s=max(0.0, float(clock_fn()) - t0),
            detail="ok",
        )
