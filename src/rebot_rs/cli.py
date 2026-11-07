"""rebot_rs.cli — scan / read / zero / float / stand / home.

The motor commands that used to live in the retired bringup layer,
re-based on rebot_rs primitives. Everything motor-side
is opt-in; every motion command still refuses unless the workspace is
verified by the caller (`./rs` mounts the right env).
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

from . import bus
from .safety import (FADE_S, PREARM_FRESH_S, TICK_S, deg_line,
                     enter_pressed, fade, precheck_feedback,
                     read_feedback, valid_pose)
from .route_latch import (LIFT_SLOW_DEG_S, RouteController, dedupe_poses,
                          lift_gains, load_lift_path, rest_is_folded,
                          save_lift_path, travel_route)

LIFT_PATH = Path(__file__).resolve().parents[2] / 'config' / 'rs_lift_path.json'


def _deg(pose):
    return deg_line(pose)


def cmd_scan(args):
    rows = bus.scan(args.channel, args.feedback_id, args.timeout_ms)
    print(f'scan {args.channel}: {len(rows)} motors answered')
    for r in rows:
        print(f"  id={r['id']:>3} {r['mode']:<10} pos={r['pos']:+.3f} "
              f"vel={r['vel']:+.3f} tau={r['tau']:+.3f} "
              f"t={r['tmos']:.0f}C fault=0x{r['fault']:X}")
    return 0


def cmd_read(args):
    rows = bus.read_joints(args.channel, args.feedback_id, args.timeout_ms)
    for r in rows:
        fault = ('OK' if r['fault'] == 0
                 else 'n/a' if r['fault'] in (-1, None)
                 else f"0x{r['fault']:X}")
        print(f"{r['name']:<8} id={r['id']} {r['model']} en={r['enabled']} "
              f"pos={r['position']} mech={r['mech_pos']:.3f} "
              f"vel={r['vel']:.3f} iq={r['iq']:.3f} "
              f"t={r['temp']:.0f}C damp={r['damper']:.2f} fault={fault}")
    return 0


def cmd_zero(args):
    print('机械臂必须已手动折叠到支撑位 — 标零写入的是“当前姿态=零点”。')
    bus.zero_joints(args.channel, args.feedback_id, args.timeout_ms,
                    joint=args.joint)
    print('完成。断电重启后生效，然后重录 rs_lift_path.json。')
    return 0


def _gravity_comp(args):
    """Shared bring-up for float: RebotArm -> SafeGravityCompensation."""
    from reBotArm_control_py.actuator import RebotArm
    from .gravity_comp import SafeGravityCompensation
    rest = None
    if LIFT_PATH.exists():
        rest = load_lift_path(LIFT_PATH)[0]
    robot = RebotArm(hw_yaml=args.hw_yaml)
    comp = SafeGravityCompensation(
        robot, mode=args.mode,
        enabled_joints=args.joints or None,
        rest_pose=rest,
        **({'kp': args.kp} if args.kp is not None else {}),
        **({'kd': args.kd} if args.kd is not None else {}))
    return robot, comp, rest


def cmd_float(args):
    """Compliant g(q) drag teaching — official control law + guardrails.

    --mode lock (default): drag freely, hold freezes at rest (example-10)
    --mode float: pure free-float teaching (example-9)
    --record PATH: Enter stamps waypoints, saved as rebotrs-lift-path-1
    Exit: Enter -> rigid hold; at folded rest or RELEASE_SUPPORTED ->
    fade -> disable; otherwise stays under torque.
    """
    robot, comp, rest = _gravity_comp(args)
    recorded = []
    last_saved = None
    step_rad = math.radians(args.record_step_deg)
    comp.start()
    print(f'柔顺重补已启动 mode={comp.mode} joints={comp._enabled_joints or "all"}')
    print('Enter/Ctrl+C = 刚性保持退出  --release-supported 声明支撑位后可卸力')
    try:
        while True:
            if enter_pressed():
                break
            q = comp.last_valid_q
            if q is not None and args.record:
                if last_saved is None or max(abs(a - b) for a, b in zip(q, last_saved)) > step_rad:
                    recorded.append(list(q))
                    last_saved = list(q)
            time.sleep(0.05)
            if comp.fault:
                print(f'安全锁存: {comp.fault}')
                break
    except KeyboardInterrupt:
        pass
    q_hold = comp.last_valid_q
    release = False
    if args.record and recorded:
        save_lift_path(Path(args.record), rest or recorded[0], recorded,
                       note=f'float {comp.mode} record')
        print(f'已记录 {len(recorded)} 点 -> {args.record}')
    if q_hold is not None and rest is not None and comp._at_rest(q_hold):
        release = True
    elif args.release_supported:
        release = True
    state = comp.safe_exit(release_supported=release,
                           auto_home=args.auto_home,
                           fade_s=args.fade_s)
    print(f'退出状态: {state}')
    robot.disconnect()
    return 0


def cmd_stand(args):
    """Rise from folded rest to the hold pose and stay there (rigid)."""
    ctrl = None
    motors = []
    try:
        rest, points = load_lift_path(LIFT_PATH)
        home = points[-1]
        target = points[args.point] if args.point is not None else home
        ctrl, motors = bus.open_arm(args.channel, args.feedback_id)
        measured = bus.read_arm_positions(motors)
        fresh = precheck_feedback(motors, measured)
        if max(abs(a - b) for a, b in zip(fresh, rest)) > math.radians(4):
            raise SystemExit('当前不在折叠位 — stand 只从支撑位起身')
        route = dedupe_poses([rest] + points[:args.point + 1] if args.point is not None
                             else [rest] + points)
        prep = RouteController(route + [target], math.radians(args.speed_deg),
                               now=time.monotonic())
        gains = [lift_gains(n) for n, _ in motors]
        n = len(motors)
        seen = [-1] * n
        received = [time.monotonic()] * n
        positions = list(fresh)
        print(f'stand: {len(route)} 段 -> hold（Enter 停）')
        while True:
            now = time.monotonic()
            fault = read_feedback(motors, seen, received, positions, now)
            if fault:
                print(f'\n反馈故障: {fault} — 锁存')
                break
            cmd = prep.command(now, positions)
            for i, ((_, m), (kp, kd)) in enumerate(zip(motors, gains)):
                m.send_mit(cmd.target[i], 0., kp * cmd.scale, kd * cmd.scale, 0.)
            if cmd.phase == 'hold':
                print(f'\rhold {_deg(cmd.target)}')
            elif cmd.phase == 'trip':
                print(f'\n跳闸: {cmd.reason}')
                break
            if enter_pressed():
                prep.pause(now)
                print('\n已暂停 — 保持当前位（刚性）')
                break
            time.sleep(TICK_S)
        fade(ctrl_cmd_target(motors, prep), motors, gains, duration=FADE_S)
    finally:
        if ctrl is not None:
            bus.shutdown_many(ctrl, motors, 'stand')
    return 0


def ctrl_cmd_target(motors, prep):
    t = prep.target
    return list(t) if t is not None else [0.] * len(motors)


def cmd_home(args):
    """Return to folded rest: travel the saved path backwards at --speed,
    verify folded, then fade and disable. Refuses unless currently at a
    pose the path actually reaches."""
    ctrl = None
    motors = []
    try:
        rest, points = load_lift_path(LIFT_PATH)
        home = points[-1]
        ctrl, motors = bus.open_arm(args.channel, args.feedback_id)
        measured = bus.read_arm_positions(motors)
        fresh = precheck_feedback(motors, measured)
        if max(abs(a - b) for a, b in zip(fresh, home)) > math.radians(30):
            raise SystemExit('当前姿态不在示教路径 home 附近 — 拒绝盲动')
        route = dedupe_poses(list(reversed(points)) + [rest])
        prep = RouteController(route, math.radians(args.speed_deg),
                               now=time.monotonic())
        gains = [lift_gains(n) for n, _ in motors]
        n = len(motors)
        seen = [-1] * n
        received = [time.monotonic()] * n
        positions = list(fresh)
        print(f'home: {len(route) - 1} 段回折叠位')
        while True:
            now = time.monotonic()
            fault = read_feedback(motors, seen, received, positions, now)
            if fault:
                print(f'\n反馈故障: {fault} — 锁存')
                break
            cmd = prep.command(now, positions)
            for i, ((_, m), (kp, kd)) in enumerate(zip(motors, gains)):
                m.send_mit(cmd.target[i], 0., kp * cmd.scale, kd * cmd.scale, 0.)
            if cmd.phase == 'hold':
                break
            if cmd.phase == 'trip':
                print(f'\n跳闸: {cmd.reason}')
                break
            if enter_pressed():
                prep.pause(now)
                print('\n已暂停')
                break
            time.sleep(TICK_S)
        if rest_is_folded(positions):
            fade(ctrl_cmd_target(motors, prep), motors, gains, duration=args.fade_s)
            print('已回折叠位并渐松。')
        else:
            print('未确认到折叠位 — 保持刚性，不卸力。')
    finally:
        if ctrl is not None:
            bus.shutdown_many(ctrl, motors, 'home')
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog='rebot_rs', description=__doc__)
    ap.add_argument('--channel', default=None, help='CAN 通道（默认自动）')
    ap.add_argument('--feedback-id', type=int, default=0x00)
    ap.add_argument('--timeout-ms', type=int, default=2000)
    sub = ap.add_subparsers(dest='cmd', required=True)

    sub.add_parser('scan', help='被动扫总线上的电机（无运动）')
    sub.add_parser('read', help='读各关节遥测/限位（无运动）')
    p = sub.add_parser('zero', help='编码器标零（双确认，写寄存器）')
    p.add_argument('joint', nargs='?', help='只标某关节，如 joint4')

    p = sub.add_parser('float', help='柔顺重力补偿拖动（官方控制律+护栏）')
    p.add_argument('--mode', choices=('lock', 'float'), default='lock')
    p.add_argument('--joints', type=lambda s: [x.strip() for x in s.split(',')],
                   help='只使能部分关节，如 joint4 或 joint2,joint3')
    p.add_argument('--hw-yaml', default=None,
                   help='硬件 yaml（默认经 reference 的 rebotarm.yaml 解析到 rebotarm_rs.yaml）')
    p.add_argument('--kp', type=float, default=None)
    p.add_argument('--kd', type=float, default=None)
    p.add_argument('--record', metavar='PATH', help='拖动中自动打点存 lift-path JSON')
    p.add_argument('--record-step-deg', type=float, default=10.)
    p.add_argument('--auto-home', action='store_true', help='停止时自动 minimum-jerk 回折叠位')
    p.add_argument('--release-supported', action='store_true',
                   help='声明臂已有支撑 — 允许在支撑位直接卸力')
    p.add_argument('--fade-s', type=float, default=1.5)

    p = sub.add_parser('stand', help='从折叠位起身到示教保持位（刚性）')
    p.add_argument('--point', type=int, default=None, help='停在路径第 N 点')
    p.add_argument('--speed-deg', type=float, default=LIFT_SLOW_DEG_S)

    p = sub.add_parser('home', help='沿示教路径回折叠位 -> 渐松失能')
    p.add_argument('--speed-deg', type=float, default=LIFT_SLOW_DEG_S)
    p.add_argument('--fade-s', type=float, default=FADE_S)

    args = ap.parse_args(argv)
    if args.channel is None:
        args.channel = bus.default_channel()
    return {
        'scan': cmd_scan, 'read': cmd_read, 'zero': cmd_zero,
        'float': cmd_float, 'stand': cmd_stand, 'home': cmd_home,
    }[args.cmd](args)


if __name__ == '__main__':
    raise SystemExit(main())
