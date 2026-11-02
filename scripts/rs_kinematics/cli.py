"""Offline CLI: fk / ik / check / preview / mapping / frames.

Angles on the command line are DEGREES (user-facing); internals are radians
and metres. Nothing here opens CAN, imports motor SDKs, or sends commands.
"""
from __future__ import annotations

import argparse
import json
import math
import sys

import numpy as np

from .collision import CollisionModel, Scene, check_configuration
from .grasp import (APPROACH_PRESETS, ApproachSpec, GraspPolicy,
                    evaluate_grasp, plan_to_dict)
from .handeye import load_hand_eye, t_base_camera
from .mapping import report as mapping_report
from .model import BASE_FRAME, TCP_FRAME, RobotModel
from .solve import (IkResult, PoseTarget, fk, solve_ik, target_from_xyz_quat,
                    target_from_xyz_rpy)

D2R = math.radians


def _q(text):
    vals = [float(v) for v in text.split(',')]
    if len(vals) != 6:
        raise argparse.ArgumentTypeError('need 6 comma-separated degrees')
    return [D2R(v) for v in vals]


def _vec3(text, flag):
    try:
        vals = [float(v) for v in str(text).split(',')]
    except ValueError:
        raise argparse.ArgumentTypeError(f'{flag} needs x,y,z')
    if len(vals) != 3:
        raise argparse.ArgumentTypeError(f'{flag} needs x,y,z')
    return vals


def _result_dict(res: IkResult) -> dict:
    return {
        'success': res.success,
        'q_solution_rad': res.q_solution,
        'q_solution_deg': None if res.q_solution is None else
            [round(math.degrees(v), 3) for v in res.q_solution],
        'joint_names': list(res.joint_names),
        'convention': 'q is motor==model radians today (identity map, unverified)',
        'pos_residual_m': res.pos_residual_m,
        'rot_residual_deg': None if res.rot_residual_rad is None else
            math.degrees(res.rot_residual_rad),
        'max_joint_change_deg': None if res.max_joint_change is None else
            math.degrees(res.max_joint_change),
        'limits_ok': res.limits_ok,
        'limit_violations': list(res.limit_violations),
        'min_singular': res.min_singular,
        'near_singular': res.near_singular,
        'collision': res.collision,
        'collision_detail': res.collision_detail,
        'calibration': res.calibration,
        'solve_time_s': round(res.solve_time_s, 4),
        'iterations': res.iterations,
        'mode': res.mode,
        'locked': list(res.locked),
        'unconstrained': list(res.unconstrained),
        'failure': res.failure,
        'note': 'IK success = model-space solve only; never auto-executed.',
    }


def main(argv=None):
    ap = argparse.ArgumentParser(prog='rs_kinematics',
                                 description=__doc__.splitlines()[0])
    ap.add_argument('--urdf', help='override RS URDF path')
    sub = ap.add_subparsers(dest='cmd', required=True)

    p = sub.add_parser('fk', help='joint degrees -> TCP pose')
    p.add_argument('--q', type=_q, required=True, help='6 joint degrees')
    p.add_argument('--frame', default=TCP_FRAME)

    p = sub.add_parser('ik', help='TCP target -> joint solution')
    p.add_argument('--xyz', required=True, help='x,y,z metres')
    p.add_argument('--rpy', help='roll,pitch,yaw degrees (full mode)')
    p.add_argument('--quat', help='x,y,z,w quaternion (full mode)')
    p.add_argument('--seed', type=_q, required=True, help='6 joint degrees')
    p.add_argument('--mode', choices=('full', 'position', 'pos_axis'),
                   default='full')
    p.add_argument('--axis-z', help='tool z direction x,y,z (pos_axis mode)')
    p.add_argument('--lock-j1', action='store_true',
                   help='hold joint1 at its seeded angle (manual base mode)')
    p.add_argument('--tol-pos', type=float, default=1.0, help='mm')
    p.add_argument('--tol-rot', type=float, default=1.0, help='deg')
    p.add_argument('--extra-seeds', type=int, default=0, help='<=3 bounded fallbacks')
    p.add_argument('--table', type=float, help='table z in base frame (scene check)')
    p.add_argument('--hand-eye', help='hand_eye.npz to attach status')
    p.add_argument('--hand-eye-legacy', action='store_true',
                   help="explicitly assume a legacy npz holds p_flange=T@p_camera "
                        "(no metadata — imported UNVERIFIED)")
    p.add_argument('--json', action='store_true')

    p = sub.add_parser('check', help='limits + collision status for a pose')
    p.add_argument('--q', type=_q, required=True)
    p.add_argument('--table', type=float)
    p.add_argument('--json', action='store_true')

    p = sub.add_parser('path', help='sample a q_start->q_goal path for collisions')
    p.add_argument('--from', dest='q_from', type=_q, required=True)
    p.add_argument('--to', dest='q_to', type=_q, required=True)
    p.add_argument('--table', type=float)
    p.add_argument('--json', action='store_true')

    p = sub.add_parser('grasp',
                       help='offline grasp candidates: approach poses -> '
                            'multi-answer IK -> route check -> ranking. '
                            'Pure computation — never moves hardware.')
    p.add_argument('--point', required=True,
                   help='target x,y,z metres in base_link')
    p.add_argument('--seed', type=_q, required=True,
                   help='current joint state in degrees — a manual joint1 '
                        'move makes old plans stale (state_key changes)')
    p.add_argument('--approach', action='append', default=None,
                   help='preset ' + '/'.join(sorted(APPROACH_PRESETS)) +
                   ' or a direction vector x,y,z — repeatable; default: top')
    p.add_argument('--rolls', default='0',
                   help='tool-spin candidates in degrees, e.g. "0,45,90"')
    p.add_argument('--pregrasp', type=float, default=0.10,
                   help='pregrasp offset metres along the approach axis')
    p.add_argument('--view', type=float, default=0.04,
                   help='grasp-view offset metres along the approach axis')
    p.add_argument('--table', type=float, help='tabletop z (m) as scene')
    p.add_argument('--free-j1', action='store_true',
                   help='let joint1 move (default: locked — it is the '
                        'hand-positioned base joint)')
    p.add_argument('--extra-seeds', type=int, default=4)
    p.add_argument('--max-candidates', type=int, default=12)
    p.add_argument('--ik-budget', type=float, default=0.8)
    p.add_argument('--path-budget', type=float, default=1.5)
    p.add_argument('--hand-eye')
    p.add_argument('--intrinsics',
                   help='fx,fy,cx,cy[,w,h] — enables wrist visibility check')
    p.add_argument('--state-stamp', type=float,
                   help='joint-state timestamp; seeds/plans expire when '
                        'the state does')
    p.add_argument('--preview', help='PNG out path for the chosen route')
    p.add_argument('--json', action='store_true')

    p = sub.add_parser('preview', help='stick-figure PNG of a pose')
    p.add_argument('--q', type=_q, required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--show', action='store_true')

    sub.add_parser('mapping', help='print motor<->model mapping + status')
    sub.add_parser('frames', help='list frames and joint limits')

    args = ap.parse_args(argv)
    robot = RobotModel(args.urdf) if args.urdf else RobotModel()

    if args.cmd == 'mapping':
        r = mapping_report()
        print('joints :', ' '.join(r.joints))
        print('sign   :', r.sign)
        print('offset :', r.offset)
        print('status :', r.status)
        return 0

    if args.cmd == 'frames':
        info = robot.info
        print('urdf   :', info.urdf_path)
        print('base   :', info.base_frame, '| flange:', info.flange_frame,
              '| tcp:', info.tcp_frame)
        for i, n in enumerate(info.arm_joints):
            print(f'{n:8s} lim=[{math.degrees(info.lower[i]):+.0f},'
                  f'{math.degrees(info.upper[i]):+.0f}] deg')
        print('tcp transform: fixed joint in URDF —', info.tcp_status)
        return 0

    if args.cmd == 'fk':
        T = fk(robot, args.q, args.frame)
        q_deg = [round(math.degrees(v), 2) for v in args.q]
        print('q(deg) :', q_deg)
        print(f'{args.frame} xyz = [{T[0,3]:.4f} {T[1,3]:.4f} {T[2,3]:.4f}] m')
        import pinocchio as pin
        rpy = pin.rpy.matrixToRpy(T[:3, :3])
        print(f'rpy(deg) = [{math.degrees(rpy[0]):.1f} '
              f'{math.degrees(rpy[1]):.1f} {math.degrees(rpy[2]):.1f}]')
        x, y, z, w = pin.Quaternion(T[:3, :3]).coeffs()
        print(f'quat(xyzw) = [{x:.4f} {y:.4f} {z:.4f} {w:.4f}]')
        return 0

    if args.cmd == 'check':
        scene = Scene.tabletop(args.table) if args.table is not None else None
        cm = CollisionModel(robot)
        status, detail, rep = check_configuration(robot, args.q, scene, cm)
        out = {'status': status, 'detail': detail,
               'hit_pairs': list(rep.hit_pairs) if rep else [],
               'missing': list(rep.missing) if rep else []}
        print(json.dumps(out, ensure_ascii=False, indent=1) if args.json
              else f'{status}: {detail}')
        return 0 if status != 'fail' else 2

    if args.cmd == 'ik':
        xyz = [float(v) for v in args.xyz.split(',')]
        if len(xyz) != 3:
            ap.error('--xyz needs x,y,z')
        axis = None
        if args.axis_z:
            axis = [float(v) for v in args.axis_z.split(',')]
        if args.mode == 'full' and args.rpy:
            rpy = [D2R(float(v)) for v in args.rpy.split(',')]
            target = target_from_xyz_rpy(xyz, rpy, mode=args.mode)
        elif args.mode == 'full' and args.quat:
            quat = [float(v) for v in args.quat.split(',')]
            target = target_from_xyz_quat(xyz, quat, mode=args.mode)
        elif args.mode == 'full':
            ap.error('full mode needs --rpy or --quat')
        else:
            T = np.eye(4)
            T[:3, 3] = np.asarray(xyz)
            target = PoseTarget(T, BASE_FRAME, args.mode, axis)
        scene = Scene.tabletop(args.table) if args.table is not None else None
        cm = CollisionModel(robot)
        he = load_hand_eye(
            args.hand_eye,
            assumed_semantics='flange_camera' if args.hand_eye_legacy else None)
        res = solve_ik(robot, target, args.seed, lock_j1=args.lock_j1,
                       tol_pos=args.tol_pos / 1000.0,
                       tol_rot=D2R(args.tol_rot),
                       extra_seeds=min(3, max(0, args.extra_seeds)),
                       collision_check=lambda q: (
                           cm.check(q, scene).status, cm.check(q, scene).detail))
        res.calibration['hand_eye'] = 'missing' if he is None else he.status
        res.calibration['motor_command'] = (
            'NOT generated — q_solution is model angles, unverified on hardware')
        if args.json:
            print(json.dumps(_result_dict(res), ensure_ascii=False, indent=1))
        else:
            print(res.line())
            if res.q_solution:
                Tc = t_base_camera(robot, res.q_solution, he)
                print('camera frame available:', Tc is not None)
        return 0 if res.success else 2

    if args.cmd == 'path':
        from .path import check_path
        scene = Scene.tabletop(args.table) if args.table is not None else None
        cm = CollisionModel(robot)
        res = check_path(robot, args.q_from, args.q_to,
                         scene=scene, collision_model=cm)
        if args.json:
            print(json.dumps({
                'status': res.status, 'method': res.method,
                'checked_points': res.checked_points,
                'max_sample_gap_deg': math.degrees(res.max_sample_gap_rad),
                'coverage': res.coverage,
                'missing_geometry': list(res.missing_geometry),
                'violations': [
                    {'t': [round(v.t0, 3), round(v.t1, 3)],
                     'q_mid_deg': [round(math.degrees(a), 2) for a in v.q_mid],
                     'kind': v.kind, 'detail': v.detail}
                    for v in res.violations],
                'note': res.note,
            }, ensure_ascii=False, indent=1))
        else:
            print(f'{res.status}: {res.note}')
            for v in res.violations:
                qd = [round(math.degrees(a), 1) for a in v.q_mid]
                print(f'  t=[{v.t0:.2f},{v.t1:.2f}] {v.kind} @ q={qd}: {v.detail[:80]}')
        return 0 if res.status != 'fail' else 2

    if args.cmd == 'grasp':
        from .preview import render_route
        p3 = _vec3(args.point, '--point')
        specs = []
        roll_list = [float(v) for v in args.rolls.split(',') if v.strip()]
        for item in (args.approach or ['top']):
            if item in APPROACH_PRESETS:
                base = APPROACH_PRESETS[item]
                spec = ApproachSpec(item, base.direction,
                                    args.pregrasp, args.view,
                                    tuple(roll_list))
            else:
                spec = ApproachSpec(f'dir:{item}',
                                    _vec3(item, '--approach'),
                                    args.pregrasp, args.view,
                                    tuple(roll_list))
            specs.append(spec)
        cm = CollisionModel(robot)
        he = load_hand_eye(args.hand_eye) if args.hand_eye else None
        intr = [float(v) for v in args.intrinsics.split(',')] \
            if args.intrinsics else None
        scene = Scene.tabletop(args.table) if args.table is not None else None
        policy = GraspPolicy(ik_budget_s=args.ik_budget,
                             path_budget_s=args.path_budget)
        plan = evaluate_grasp(
            robot, p3, specs, args.seed, scene=scene, collision_model=cm,
            hand_eye=he, intrinsics=intr, policy=policy,
            lock_j1=not args.free_j1, extra_seeds=args.extra_seeds,
            max_candidates=args.max_candidates,
            state_stamp=args.state_stamp)
        d = plan_to_dict(plan)
        if args.json:
            print(json.dumps(d, ensure_ascii=False, indent=1))
        else:
            print(f'grasp point {p3}  state_key={plan.state_key}  '
                  f'{len(plan.candidates)} candidates  '
                  f'({plan.solve_time_s:.2f}s)')
            for c in d['candidates']:
                tag = 'CHOSEN' if c['chosen'] else (
                    'ok' if c['policy_pass'] else 'reject')
                print(f"  [{c['rank']:2}] {tag:6} {c['approach']:8} "
                      f"roll={c['roll_deg']:>6.1f} score={c['score']} "
                      f"rejects={c['rejects'] or '-'}")
            print('disclaimer:', d['disclaimer'])
            for n in plan.notes:
                print('  note:', n)
        if args.preview and plan.chosen >= 0:
            c = plan.candidates[plan.chosen]
            way = [np.asarray(args.seed, float)] + (
                [c.pre_q] if c.pre_q is not None else []) + [c.q_view]
            render_route(robot, way, a_path=args.preview, target_m=p3)
            print('preview:', args.preview)
        return 0 if plan.chosen >= 0 else 2

    if args.cmd == 'preview':
        from .preview import render
        render(robot, args.q, out=args.out, show=args.show)
        return 0
    return 1


if __name__ == '__main__':
    sys.exit(main())
