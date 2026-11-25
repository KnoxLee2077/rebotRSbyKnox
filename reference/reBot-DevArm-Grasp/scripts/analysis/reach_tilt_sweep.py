#!/usr/bin/env python3
"""Offline reach-vs-tilt sweep for approach_mode='steepest' (G1).

Pure offline: no hardware, no camera, no UDP — a standalone pinocchio model is
seeded at the ready-pose IK exactly like scripts/main.py:_ik_chain_for_plan
does without a connected arm, then build_base_frame_grasp is asked for the
minimal reachable tilt under each cap (steepest_fallback='reject', so no
camera_ray fallback masks an unreachable cell).

Sweeps base-frame reach r in 0.45..0.75 m (plus the 0.62/0.64/0.66 margin
probe rows), azimuth in {-60,-25,0,+25,+60} deg, tilt cap in {40,50,60}
deg, for both lying orientations (short axis tangential / radial). Prints
one table per orientation: each cell is the required tilt in degrees, or
'--' when the execution IK chain (pregrasp -> midpoint -> grasp,
single-seeded like move_to_traj) cannot reach it inside the cap.

Two seed modes (R2 — the runtime IK seed is the reobserve pose, not ready):
  --seed ready     ready-pose IK solution (the original sweep).
  --seed reobserve per-cell IK of observe_pose_for(object, cam_dist_m,
                   T_hand_eye) — the pose the arm actually holds after G2
                   re-observation. Numbers shift; this is the honest one.

Usage: python scripts/analysis/reach_tilt_sweep.py [--seed ready|reobserve]
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SDK_ROOT = PROJECT_ROOT.parent / "reBotArm_control_py"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if SDK_ROOT.is_dir() and str(SDK_ROOT) not in sys.path:
    sys.path.insert(0, str(SDK_ROOT))

from scripts.checks.ik_steepest_offline_check import _make_block_detection  # noqa: E402
from scripts.main import _ik_chain_for_plan  # noqa: E402
from utils.base_frame_grasp import build_base_frame_grasp, j1_needed_rad, observe_pose_for  # noqa: E402
from utils.camera_utils import load_config, load_hand_eye  # noqa: E402

REACHES_M = sorted(
    [round(0.45 + 0.05 * i, 2) for i in range(7)]  # 0.45..0.75
    + [0.62, 0.64, 0.66]                            # R2 margin probes
)
AZIMUTHS_DEG = [-60.0, -25.0, 0.0, 25.0, 60.0]
TILT_CAPS_DEG = [40.0, 50.0, 60.0]
# Lying orientations: which way the block's short (gripper-open) axis points.
ORIENTATIONS = ("tangential", "radial")
BLOCK_Z_M = 0.035
JAW_WIDTH_M = 0.035
OBJECT_LENGTH_M = 0.067


def _reobserve_seed(p_base: np.ndarray, cam_dist_m: float, T_he: np.ndarray,
                    model: object, data: object, fid: object, params: object) -> np.ndarray | None:
    """IK solution for the reobserve pose over this object — the joints the
    arm actually holds when the runtime grasp IK starts (R2)."""
    from reBotArm_control_py.kinematics.inverse_kinematics import solve_ik
    from utils.transforms import pose6d_to_mat4

    obs6d = observe_pose_for(p_base, cam_dist_m, T_he)
    r = solve_ik(model, data, fid, pose6d_to_mat4(*obs6d), np.zeros(6), params,
                 controlled_joints=6)
    return np.asarray(r.q[:6], dtype=np.float64) if r.success else None


def required_tilt_deg(
    reach_m: float,
    azimuth_deg: float,
    tilt_cap_deg: float,
    orientation: str,
    *,
    ik_check: object,
    q_seed: np.ndarray,
    gcfg: dict,
) -> tuple[float | None, dict]:
    """Minimal reachable tilt (deg) at one cell, or None when unreachable."""
    az = math.radians(azimuth_deg)
    p_base = np.array([reach_m * math.cos(az), reach_m * math.sin(az), BLOCK_Z_M])
    if orientation == "tangential":
        short_xy = np.array([-math.sin(az), math.cos(az), 0.0])
    else:
        short_xy = np.array([math.cos(az), math.sin(az), 0.0])
    grasp, depth_mm, K, T_cb = _make_block_detection(
        p_base, short_dir_xy=short_xy, jaw_width_m=JAW_WIDTH_M, object_length_m=OBJECT_LENGTH_M
    )
    g6d, _p6d, info = build_base_frame_grasp(
        grasp,
        depth_mm,
        K,
        T_cb,
        approach_mode="steepest",
        measure_mode="center_pixel",
        pregrasp_offset_m=float(gcfg.get("pregrasp_offset_m", 0.08)),
        insertion_depth_m=float(gcfg.get("insertion_depth_m", 0.026)),
        table_z_m=float(gcfg.get("table_z_m", 0.0)),
        min_base_z_m=float(gcfg.get("min_base_z_m", -0.01)),
        fingertip_clearance_m=float(gcfg.get("fingertip_clearance_m", 0.005)),
        ik_check=ik_check,
        q_seed=q_seed,
        steepest_max_tilt_deg=float(tilt_cap_deg),
        steepest_step_deg=float(gcfg.get("steepest_step_deg", 5.0)),
        steepest_square_ratio=float(gcfg.get("steepest_square_ratio", 1.3)),
        steepest_max_open_m=float(gcfg.get("steepest_max_open_m", 0.075)),
        steepest_fallback="reject",
        fingertip_beyond_tcp_m=float(gcfg.get("fingertip_beyond_tcp_m", 0.0)),
        max_reach_m=0.0,  # sweep past the selection cap on purpose
        fallback_max_reach_m=0.0,
    )
    if g6d is None:
        return None, info
    return float(info["tilt_deg"]), info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", choices=("ready", "reobserve"), default="ready",
                    help="IK seed source: ready pose, or the per-object reobserve pose (runtime truth)")
    args = ap.parse_args()

    cfg = load_config(PROJECT_ROOT / "config" / "default.yaml")
    ready_cfg = cfg["robot"]["ready_pose"]
    gcfg = cfg["grasp_pipeline"]["grasp"]
    ik_check, q_seed_ready = _ik_chain_for_plan(None, ready_cfg)
    print(f"ready-pose IK seed q_deg={np.degrees(q_seed_ready).round(1).tolist()}")

    seed_ctx = None
    if args.seed == "reobserve":
        from reBotArm_control_py.kinematics.inverse_kinematics import IKParams
        from reBotArm_control_py.kinematics.robot_model import (
            get_end_effector_frame, load_robot_model)

        cam_type = str((cfg.get("camera") or {}).get("type", "")).lower()
        T_he, _mode = load_hand_eye(PROJECT_ROOT, cam_type)
        cam_dist = float((gcfg.get("reobserve") or {}).get("cam_dist_m", 0.27))
        model = load_robot_model()
        seed_ctx = (T_he, cam_dist, model, model.createData(),
                    model.getFrameId(get_end_effector_frame()),
                    IKParams(max_iter=200, tolerance=1e-4, step_size=0.5, damping=1e-6))
        print(f"reobserve seeds: cam_dist={cam_dist} m, per-object IK of observe_pose_for")

    def cell_seed(r: float, az: float) -> np.ndarray:
        if seed_ctx is None:
            return q_seed_ready
        T_he, cam_dist, model, data, fid, params = seed_ctx
        a = math.radians(az)
        q = _reobserve_seed(np.array([r * math.cos(a), r * math.sin(a), BLOCK_Z_M]),
                            cam_dist, T_he, model, data, fid, params)
        return q_seed_ready if q is None else q

    print(
        f"block top z={BLOCK_Z_M} m, jaw={JAW_WIDTH_M} m, len={OBJECT_LENGTH_M} m; "
        f"steepest_fallback='reject', step={gcfg.get('steepest_step_deg', 5.0)} deg; seed={args.seed}"
    )

    for orientation in ORIENTATIONS:
        print(f"\n=== short axis {orientation} ===")
        header = "reach\\az |" + "|".join(
            f" az={az:+.0f} deg, cap {cap:.0f} deg " for az in AZIMUTHS_DEG for cap in TILT_CAPS_DEG
        )
        print(header)
        print("-" * len(header))
        for r in REACHES_M:
            cells = []
            for az in AZIMUTHS_DEG:
                j1_deg = math.degrees(j1_needed_rad((r * math.cos(math.radians(az)), r * math.sin(math.radians(az)))))
                q_seed = cell_seed(r, az)
                for cap in TILT_CAPS_DEG:
                    tilt, info = required_tilt_deg(
                        r, az, cap, orientation, ik_check=ik_check, q_seed=q_seed, gcfg=gcfg
                    )
                    if tilt is None:
                        cells.append(f"-- (J1={j1_deg:+.0f})")
                    else:
                        axis = info.get("open_axis", "?")
                        cells.append(f"{tilt:.0f} ({axis},J1={j1_deg:+.0f})")
            print(f"r={r:.2f} |" + "|".join(cells))
        print("(cell = tilt deg solved; '--' = unreachable inside the cap; axis = gripper-open axis)")

    print("\nDone. Numbers feed default.yaml's max_reach_m / steepest_max_tilt_deg comments.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
