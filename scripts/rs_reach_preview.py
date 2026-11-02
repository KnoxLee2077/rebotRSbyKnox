"""Offline visual reach preview — no hardware anywhere.

Pipeline (each step's status reported separately, nothing silently passes):
    saved RGB-D bundle (+ declared joint state)   OR   --base-point (manual)
  -> surface point in camera frame (or base frame directly)
  -> base_link point   (real hand-eye npz  OR  --synthetic-he, always
                        labelled; never an identity matrix as fake truth)
  -> TCP observation pose above the target, tool z aimed at it (pos_axis)
  -> solve_ik
  -> check_path with scene incl. the object as an obstacle sphere
  -> matplotlib figure (start/goal/path/object/approach axis) + JSON report

What this is NOT: it does not close the gripper, does not descend to the
object, sends nothing to any motor, and a SYNTHETIC hand-eye never claims
the camera target is really located in base coordinates.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rs_kinematics import (CollisionModel, PoseTarget, RobotModel, Scene,
                           check_path, fk, solve_ik)
from rs_kinematics.handeye import (HandEye, camera_point_to_base,
                                  load_hand_eye)
from rs_kinematics.path import check_path

D = math.radians


def _q(s):
    v = [float(x) for x in s.split(',')]
    if len(v) != 6:
        raise argparse.ArgumentTypeError('need 6 comma-separated numbers')
    # heuristics: any magnitude beyond the joint range is clearly degrees
    return [D(x) for x in v] if max(abs(x) for x in v) > math.pi else v


def _xyz(s):
    v = [float(x) for x in s.split(',')]
    if len(v) != 3:
        raise argparse.ArgumentTypeError('need 3 comma-separated numbers')
    return v


@dataclass
class ReachPlan:
    p_base: np.ndarray
    provenance: str
    conv_status: dict
    target: PoseTarget
    approach_axis: np.ndarray


def load_bundle_surface_point(bundle: Path, label: str):
    """Surface point in CAMERA frame (metres) from an object-view bundle."""
    meta = json.loads((bundle / 'result.json').read_text())
    inst = next((o for o in meta['instances'] if o['label'] == label), None)
    if inst is None:
        raise ValueError(f'no instance {label!r}; available: '
                         + ', '.join(o['label'] for o in meta['instances']))
    p_m = inst.get('surface_point_camera_m')
    if not p_m:
        raise ValueError(f'instance {label} has no surface_point_camera_m '
                         f'(measure_status={inst.get("measure_status")})')
    stamps = {'t_capture': meta.get('t_capture'),
              'hw_ts_ms': meta.get('hw_ts_ms')}
    return np.asarray(p_m, float), inst, meta, stamps


def synthetic_hand_eye() -> HandEye:
    """A DECLARED synthetic flange<-camera transform for plumbing tests.

    NOT a calibration: clearly labelled, never verified, and every output
    that used it says so. Pose guess: camera sits ~5cm off the flange,
    optical axis tilted forward-down ~35deg — plausible for a wrist bracket,
    still arbitrary numbers, NOT a measurement."""
    T = np.eye(4)
    ang = math.radians(35)
    T[:3, :3] = np.array([[1, 0, 0],
                          [0, math.cos(ang), math.sin(ang)],
                          [0, -math.sin(ang), math.cos(ang)]])
    T[:3, 3] = [0.02, -0.03, 0.05]
    return HandEye(T_flange_camera=T, camera_frame='rgb_optical',
                   source='SYNTHETIC (declared, not a calibration)',
                   verified=False,
                   status='synthetic extrinsic — interface check only, '
                          'NOT a measured hand-eye',
                   meta={'synthetic': True})


def plan_reach(robot, p_base, pregrasp_m, up_bias=0.0):
    """Observation pose: TCP at p_base + z*pregrasp, tool z aimed down
    through the point (pos_axis mode — tool spin unconstrained, reported)."""
    tgt_pos = p_base + np.array([0.0, 0.0, pregrasp_m + up_bias])
    approach = p_base - tgt_pos
    approach = approach / np.linalg.norm(approach)
    pose = np.eye(4)
    pose[:3, 3] = tgt_pos
    target = PoseTarget(pose, mode='pos_axis', axis_z=approach)
    return target, approach


def render_reach(robot, q_now, q_goal, path_samples, p_base, approach,
                 scene, out_png, title_extra=''):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(8.5, 7))
    ax = fig.add_subplot(111, projection='3d')
    chain = ['base_link', 'link1', 'link2', 'link3', 'link6', 'gripper_end']

    def draw_arm(q, color, lw, label, alpha=1.0):
        pts = robot.joint_origins(np.asarray(q, float))
        ax.plot([pts[n][0] for n in chain], [pts[n][1] for n in chain],
                [pts[n][2] for n in chain], 'o-', lw=lw, ms=4, color=color,
                alpha=alpha, label=label)
        tcp = pts['gripper_end']
        ax.scatter(*tcp, s=90, marker='*', color=color, alpha=alpha)

    draw_arm(q_now, '#888888', 1.2, 'start q_now', 0.55)
    for q in path_samples[1:-1]:
        draw_arm(q, '#66aadd', 0.7, None, 0.35)
    if q_goal is not None:
        draw_arm(q_goal, '#2266cc', 2.2, 'candidate q_goal')
        T = robot.placement(np.asarray(q_goal), 'gripper_end')
        ax.quiver(*T.translation, *approach * -1.0, length=0.12,
                  color='#dd3333')
        ax.text(*(T.translation + approach * -0.13), 'tool z',
                color='#dd3333', fontsize=8)
    # target point + approach axis + rough object blob
    ax.scatter(*p_base, s=130, marker='X', color='#22aa44',
               label='surface point (base)')
    ax.plot([p_base[0], p_base[0] + approach[0] * 0.15],
            [p_base[1], p_base[1] + approach[1] * 0.15],
            [p_base[2], p_base[2] + approach[2] * 0.15],
            color='#22aa44', lw=1, ls='--')
    # scene obstacles — Scene stores (name, fcl_object, pose4x4) tuples
    if scene is not None:
        from pinocchio import hppfcl
        for name, obj, pose in scene.objects:
            c = pose[:3, 3]
            if isinstance(obj, hppfcl.Sphere):
                u, v = np.mgrid[0:2 * np.pi:12j, 0:np.pi:7j]
                r = obj.radius
                ax.plot_surface(c[0] + r * np.cos(u) * np.sin(v),
                                c[1] + r * np.sin(u) * np.sin(v),
                                c[2] + r * np.cos(v),
                                color='#22aa44', alpha=0.18)
            elif isinstance(obj, hppfcl.Box):
                e = obj.halfSide
                xx, yy = np.meshgrid([-e[0], e[0]], [-e[1], e[1]])
                ax.plot_surface(c[0] + xx, c[1] + yy, c[2] + e[2],
                                color='#aa8844', alpha=0.25)
    ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)'); ax.set_zlabel('z (m)')
    ax.set_title(f'reach preview — model space{title_extra}')
    ax.set_xlim(-0.5, 0.5); ax.set_ylim(-0.5, 0.5); ax.set_zlim(-0.05, 0.75)
    ax.legend(fontsize=8)
    fig.savefig(out_png, dpi=120, bbox_inches='tight')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--bundle', help='object-view replay bundle dir')
    ap.add_argument('--target', help='instance label in the bundle, e.g. W03')
    ap.add_argument('--base-point', type=_xyz,
                    help='manual base_link point x,y,z (metres)')
    ap.add_argument('--hand-eye', help='real hand_eye.npz (strict validation)')
    ap.add_argument('--hand-eye-legacy', action='store_true',
                    help='allow legacy npz via explicit semantics assumption')
    ap.add_argument('--synthetic-he', action='store_true',
                    help='DECLARED synthetic extrinsic for interface checks')
    ap.add_argument('--q-capture', type=_q,
                    help='joint state (deg) at image capture — required for '
                         'the camera path; without it sync is unknown')
    ap.add_argument('--q-now', type=_q, default=[0.0] * 6,
                    help='current joint state (deg) used as IK seed + path start')
    ap.add_argument('--pregrasp', type=float, default=0.08,
                    help='observation distance above the point (m)')
    ap.add_argument('--object-radius', type=float, default=0.03,
                    help='obstacle sphere radius for clearance checking (m)')
    ap.add_argument('--table', type=float, default=-0.075,
                    help='table top z in base frame (m)')
    ap.add_argument('--extra-seeds', type=int, default=2)
    ap.add_argument('--out', required=True, help='output dir for png+report')
    args = ap.parse_args()

    robot = RobotModel()
    cm = CollisionModel(robot)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {'inputs': {}, 'conversion': {}, 'ik': {}, 'path': {},
              'warnings': []}

    # ---------- 1) surface point + provenance ----------
    if args.base_point:
        p_base = np.asarray(args.base_point, float)
        provenance = 'manual base_link target — camera not involved'
        conv_status = {'kind': 'manual', 'calibration': 'n/a'}
    else:
        if not (args.bundle and args.target):
            sys.exit('camera path needs --bundle DIR and --target LABEL '
                     '(or use --base-point)')
        bundle = Path(args.bundle)
        p_cam, inst, meta, stamps = load_bundle_surface_point(
            bundle, args.target)
        report['inputs'] = {
            'bundle': str(bundle), 'target': args.target,
            'surface_point_camera_m': [float(v) for v in p_cam],
            't_capture': stamps['t_capture'],
            'instance_meta': {k: inst.get(k) for k in
                              ('graspability', 'z_mm', 'height_mm_p90',
                               'measure_status')},
        }
        # hand-eye: real file OR declared synthetic — never fake-truth
        if args.hand_eye:
            he = load_hand_eye(
                args.hand_eye,
                assumed_semantics='flange_camera'
                if args.hand_eye_legacy else None)
        elif args.synthetic_he:
            he = synthetic_hand_eye()
        else:
            sys.exit('camera path needs --hand-eye FILE or --synthetic-he')
        if args.q_capture is None:
            q_cap = [0.0] * 6
            cap_note = 'q_capture NOT provided — folded pose ASSUMED, ' \
                       'sync_status stays unknown'
            report['warnings'].append(cap_note)
        else:
            q_cap = args.q_capture
            cap_note = 'q_capture supplied by caller'
        conv = camera_point_to_base(
            robot, q_cap, he, p_cam,
            image_stamp=stamps.get('t_capture'),
            state_stamp=stamps.get('t_capture'))
        p_base = conv.point
        provenance = ('camera path — ' +
                      ('SYNTHETIC extrinsic (interface check only)'
                       if he.meta.get('synthetic') else
                       f'extrinsic {args.hand_eye} ({he.status})'))
        conv_status = {'sync_status': conv.sync_status,
                       'freshness': conv.freshness,
                       'camera_frame': conv.camera_frame,
                       'calibration_verified': conv.verified,
                       'calibration_status': conv.status,
                       'q_capture_note': cap_note}
    report['conversion'] = conv_status
    report['conversion']['p_base_m'] = [float(v) for v in p_base]
    report['conversion']['provenance'] = provenance
    if not np.all(np.isfinite(p_base)):
        sys.exit('base point is not finite — aborting')

    # ---------- 2) observation pose + IK ----------
    target, approach = plan_reach(robot, p_base, args.pregrasp)
    res = solve_ik(robot, target, args.q_now,
                   extra_seeds=args.extra_seeds)
    report['ik'] = {
        'success': res.success, 'mode': res.mode,
        'pregrasp_m': args.pregrasp,
        'target_pos_m': [float(v) for v in target.pose[:3, 3]],
        'approach_axis': [float(v) for v in approach],
        'unconstrained': list(res.unconstrained),
        'pos_residual_m': res.pos_residual_m,
        'axis_residual_deg': (None if res.rot_residual_rad is None
                              else math.degrees(res.rot_residual_rad)),
        'q_solution': res.q_solution,
        'q_now': [float(v) for v in args.q_now],
        'iterations': res.iterations, 'solve_time_s': res.solve_time_s,
        'limits_ok': res.limits_ok, 'near_singular': res.near_singular,
        'min_singular': res.min_singular,
        'failure': res.failure,
        'calibration': res.calibration,
    }

    # ---------- 3) path check incl. the object as an obstacle ----------
    scene = Scene()
    scene.tabletop(args.table)
    scene.add_sphere('target-object', list(p_base), args.object_radius)
    if res.q_solution is not None:
        pchk = check_path(robot, args.q_now, res.q_solution,
                          scene=scene, collision_model=cm)
        report['path'] = {
            'status': pchk.status, 'method': pchk.method,
            'checked_points': pchk.checked_points,
            'coverage': pchk.coverage,
            'missing_geometry': list(pchk.missing_geometry),
            'violations': [{'t': [v.t0, v.t1], 'kind': v.kind,
                            'detail': v.detail[:200]}
                           for v in pchk.violations],
            'note': pchk.note,
        }
    else:
        pchk = None
        report['path'] = {'status': 'not_run', 'reason': 'no IK solution'}

    # ---------- 4) figure ----------
    path_samples = []
    if res.q_solution is not None:
        qs, qg = np.asarray(args.q_now), np.asarray(res.q_solution)
        for t in np.linspace(0, 1, 9):
            path_samples.append(list(qs + (qg - qs) * t))
    else:
        path_samples = [list(args.q_now)]
    title_extra = ''
    if provenance.startswith('camera path — SYNTHETIC'):
        title_extra = ' — SYNTHETIC EXTRINSIC, not a real localisation'
    png = out / 'reach_preview.png'
    render_reach(robot, args.q_now,
                 np.asarray(res.q_solution) if res.q_solution else None,
                 path_samples, p_base, approach, scene, png,
                 title_extra)
    report['figure'] = str(png)
    report['honesty'] = {
        'no_motor_output': True,
        'discrete_sampling_not_continuous_guarantee': True,
        'model_space_only': True,
    }

    (out / 'report.json').write_text(json.dumps(report, ensure_ascii=False,
                                              indent=1))
    # ---------- 5) console summary ----------
    print(f'provenance : {provenance}')
    if conv_status.get('sync_status'):
        print(f'sync       : {conv_status["sync_status"]} '
          f'({conv_status["freshness"]})')
    print(f'p_base     : {np.round(p_base, 4)} m')
    res_p = 'n/a' if res.pos_residual_m is None else \
        f'{res.pos_residual_m * 1000:.2f}mm'
    res_r = 'n/a' if res.rot_residual_rad is None else \
        f'{math.degrees(res.rot_residual_rad):.3f}deg'
    print(f'IK         : {"OK" if res.success else "FAIL"} '
          f'res={res_p}/{res_r} it={res.iterations} '
          f'unconstr={res.unconstrained}')
    if res.failure:
        print(f'  failure  : {res.failure}')
    print(f'path       : {report["path"]["status"]} '
          f'({report["path"].get("checked_points", 0)} samples, '
          f'coverage {report["path"].get("coverage", "?")})')
    print(f'figure     : {png}')
    print(f'report     : {out / "report.json"}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
