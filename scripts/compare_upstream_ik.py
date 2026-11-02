"""Rerunnable numerical comparison vs the UPSTREAM kinematics modules.

Pure compute only: loads pinocchio models, never instantiates
RebotArm/RebotArmEndPose or any hardware class.

Compares:
  1. FK bit-exactness between scripts/rs_kinematics (resolve_urdf source
     recorded) and reBotArm_control_py.kinematics.compute_fk (its own
     rebotarm_rs.yaml -> urdf/RS/... path), over a fixed set of poses.
  2. IK agreement on one fixed target/seed: both converge; joint-space
     delta and TCP-space delta reported.

Usage:
    /home/knox/miniforge3/envs/rebot-ros/bin/python scripts/compare_upstream_ik.py
"""
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'reference/reBotArm_control_py'))

from rs_kinematics import PoseTarget, RobotModel, fk, solve_ik            # noqa: E402
from reBotArm_control_py.kinematics import (                               # noqa: E402
    compute_fk, get_end_effector_frame_id, load_robot_model,
    pad_q_for_model)
from reBotArm_control_py.kinematics.inverse_kinematics import (             # noqa: E402
    IKParams, pos_rot_to_se3, solve_ik as up_solve_ik)

D = math.radians
TOL_DQ_DEG = 0.5       # acceptable joint-space disagreement (deg)
TOL_TCP_M = 0.001      # acceptable TCP-space disagreement (m)
TOL_FK = 1e-12         # FK must be bit-identical


def main():
    up_model = load_robot_model()          # upstream rebotarm_rs.yaml -> urdf/RS
    up_data = up_model.createData()
    up_fid = get_end_effector_frame_id(up_model)
    mine = RobotModel()
    print('upstream model : rebotarm_rs.yaml ->',
          'urdf/RS/urdf/ReBot_Arm_RS.urdf (reference copy)')
    print('mine model     :', mine.urdf_source, '->', mine.urdf_path)

    poses = {
        'folded (zeros)': [0.0] * 6,
        'grasp pose': [D(v) for v in (85.7, 27, 42.9, -65.3, 1.4, -0.4)],
        'mid': [D(v) for v in (20, 45, 60, -20, 10, 30)],
        'stretched': [D(10), D(90), D(30), D(-45), D(20), D(90)],
    }
    print('\n== FK comparison (frame: gripper_end) ==')
    worst = 0.0
    for name, q6 in poses.items():
        qu = pad_q_for_model(up_model, np.asarray(q6), controlled_joints=6)
        p, R, Tu = compute_fk(up_model, qu, 'gripper_end')
        Tm = fk(mine, q6)
        dp = float(np.max(np.abs(Tu[:3, 3] - Tm[:3, 3])))
        dr = float(np.max(np.abs(Tu[:3, :3] - Tm[:3, :3])))
        worst = max(worst, dp, dr)
        print(f'  {name:16} dpos={dp:.3e} drot={dr:.3e}')
    print(f'FK worst deviation: {worst:.3e} (tolerance {TOL_FK:.0e})',
          '-> PASS' if worst <= TOL_FK else '-> FAIL')

    print('\n== IK comparison (same target, same seed) ==')
    HOME = poses['grasp pose']
    T = fk(mine, HOME)
    seed = [0.0] * 6
    t0 = time.monotonic()
    r_up = up_solve_ik(up_model, up_data, up_fid,
                       pos_rot_to_se3(np.array(T[:3, 3]),
                                      rot=np.array(T[:3, :3])),
                       np.array(seed), controlled_joints=6)
    t_up = time.monotonic() - t0
    t0 = time.monotonic()
    r_my = solve_ik(mine, PoseTarget(T.copy()), seed)
    t_my = time.monotonic() - t0
    print(f'  upstream: ok={r_up.success} err={r_up.error:.2e} '
          f'it={r_up.iterations} {t_up * 1000:.1f}ms')
    print(f'  mine    : ok={r_my.success} pos_res={r_my.pos_residual_m:.2e} '
          f'it={r_my.iterations} {t_my * 1000:.1f}ms')
    if r_up.success and r_my.q_solution:
        dq = math.degrees(float(np.max(np.abs(
            np.asarray(r_up.q[:6]) - np.asarray(r_my.q_solution)))))
        pu, _, Tu = compute_fk(
            up_model,
            pad_q_for_model(up_model, np.asarray(r_up.q[:6]),
                            controlled_joints=6), 'gripper_end')
        Tm = fk(mine, r_my.q_solution)
        dtcp = float(np.linalg.norm(Tu[:3, 3] - Tm[:3, 3]))
        print(f'  Δq_max={dq:.3f}deg (tol {TOL_DQ_DEG})   '
              f'Δtcp={dtcp * 1000:.3f}mm (tol {TOL_TCP_M * 1000})')
        ok = dq <= TOL_DQ_DEG and dtcp <= TOL_TCP_M and worst <= TOL_FK
        print('RESULT:', 'PASS' if ok else 'FAIL')
        print('note: same-target timing differs (solver designs differ); '
              'single-case speed is not a general claim.')
        return 0 if ok else 1
    print('RESULT: FAIL (one solver did not converge)')
    return 1


if __name__ == '__main__':
    sys.exit(main())
