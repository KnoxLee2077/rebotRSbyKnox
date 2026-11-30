#!/usr/bin/env python3
"""Offline check for utils/rs_kinematics (restored from
backup/pre-purge-20261107:scripts/rs_kinematics). Never opens camera or arm.

Verifies the restored package loads THE SAME RS model ArmPlanner uses:
  1. URDF loads through the sibling-upstream resolution;
  2. joint limits equal ArmPlanner.lo/hi elementwise;
  3. FK parity with ArmPlanner.fk within 1e-9 on sampled q;
  4. collision model pairs + audited exclusions present;
  5. MISSING_GEOMETRY is recorded (camera bracket still unmodelled).

    python scripts/checks/rs_kin_offline_check.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from drivers.robot.grasp_driver import ensure_rebot_sdk_in_syspath  # noqa: E402
from utils.camera_utils import load_config  # noqa: E402


def main() -> int:
    ok = True

    def chk(name, cond, extra=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {name} {extra}")

    cfg = load_config(PROJECT_ROOT / "config/default.yaml")
    ensure_rebot_sdk_in_syspath(cfg.get("robot", {}).get("repo_root"))
    from utils.ik_session import build_planner
    from utils.rs_kinematics import CollisionModel, RobotModel

    gcfg = cfg.get("grasp_pipeline", {}).get("grasp", {})
    ik_cfg = gcfg.get("ik_candidates") or {}

    print("model identity:")
    robot = RobotModel()
    chk("urdf resolves via sibling upstream",
        "rebotArm_control_py" in robot.urdf_source or "reBotArm_control_py" in robot.urdf_path,
        f"({robot.urdf_source})")
    planner, _pp, _lim = build_planner(np.eye(4), gcfg, ik_cfg, lambda x, y: 0.0)
    chk("limits == ArmPlanner.lo/hi",
        np.array_equal(robot.lower, planner.lo) and np.array_equal(robot.upper, planner.hi),
        f"(lo={np.round(robot.lower, 3).tolist()} hi={np.round(robot.upper, 3).tolist()})")

    print("FK parity vs ArmPlanner.fk:")
    rng = np.random.default_rng(7)
    worst = 0.0
    for _ in range(25):
        q = robot.lower + rng.random(6) * (robot.upper - robot.lower)
        Ta = robot.placement(q, "gripper_end").homogeneous
        Tb = planner.fk(q)
        worst = max(worst, float(np.max(np.abs(Ta - Tb))))
    chk("FK max|diff| < 1e-9 over 25 samples", worst < 1e-9, f"(worst={worst:.2e})")

    print("collision model:")
    cm = CollisionModel(robot)
    chk("geom model built", cm.geom is not None,
        "" if cm.geom is not None else f"({getattr(cm, 'load_error', '?')})")
    chk("collision pairs > 0", cm.geom is not None and len(cm.geom.collisionPairs) > 0,
        f"({len(cm.geom.collisionPairs)} pairs)")
    chk("exclusion list audited", len(cm.disabled_pairs) > 0,
        f"({len(cm.disabled_pairs)} pairs disabled)")
    chk("MISSING_GEOMETRY records camera bracket",
        any("camera" in m for m in cm.missing_geometry),
        f"({cm.missing_geometry})")

    print("RS_KIN CHECK " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
