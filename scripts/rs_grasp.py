#!/usr/bin/env python3
"""Click-to-approach verification for the wrist hand-eye calibration.

Rides from rest to the taught observe pose (lift path's last point) and
holds it. The operator clicks an object in the wrist-camera window; the
pixel + depth is projected through

    T_base = T_base_flange(q) @ T_flange_tcp @ T_tcp_cam @ T_cam

so the point lands in base_link. Pressing 'c' runs the OFFLINE grasp
evaluator (rs_kinematics.grasp.evaluate_grasp — the same ranking the
`grasp` CLI prints) and rides the chosen route to the grasp-VIEW pose,
then holds — the gripper is never enabled, nothing is closed or lifted —
so the positional error can be eyeballed. The stored base point is
re-projected into the live image as a crosshair: it should sit on the
object.

Enter / Ctrl+C in a hold returns straight to rest (stand-style travel
route) and disables. During a ride they latch a freeze first; 'r'
resumes the pending route, Enter lowers to rest. RELEASE_SUPPORTED fades
stiffness and disables where it is — support must already carry the arm.

Gates: --allow-motion --supported --yes, and an interactive terminal —
same contract as the retired prepare layer.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import threading

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
import rs_cam_view as camv          # camera helpers (pipeline, bgr, depth, K)
from rebot_rs.safety import (BASE_LIMIT_RAD, SPEED_LIMIT_RAD_S, TICK_S,  # noqa: E402
                             console_line, fade, precheck_feedback,
                             read_feedback, sequence, span, valid_pose)
from rebot_rs.route_latch import (POSE_GAINS, RouteController, dedupe_poses,  # noqa: E402
                                  lift_gains, load_lift_path, travel_route)
from rebot_rs import bus            # CAN open/close + honest position reads
from rs_kinematics.model import RobotModel, FLANGE_FRAME, TCP_FRAME
from rs_kinematics.handeye import HandEye, t_base_camera
from rs_kinematics.grasp import (APPROACH_PRESETS, ApproachSpec, GraspPolicy,
                                evaluate_grasp)
from rs_kinematics.collision import Scene, CollisionModel

JOINTS = ('joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6')
DEFAULT_NPZ = (Path(__file__).resolve().parent.parent
               / 'reference/reBot-DevArm-Grasp/config/calibration/orbbec_gemini2/hand_eye.npz')
TABLE_MARGIN_M = 0.02        # scene tabletop sits this far below the clicked point
DEPTH_WIN_PX = 2             # median depth over a (2n+1)^2 patch at the click
CAMERA_LOSS_S = 1.0


def _deg_line(q):
    return '  '.join(f'joint{i + 1}={math.degrees(v):+.1f}' for i, v in enumerate(q))


def _load_npz_transform(npz_path, robot, q_ref):
    """reference hand_eye.npz holds T_tcp_cam (camera -> gripper_end).
    Convert to the flange frame our handeye chain uses:
        T_flange_cam = T_flange_tcp @ T_tcp_cam
    T_flange_tcp is the URDF fixed flange->TCP joint (constant)."""
    data = np.load(npz_path)
    if 'T_result' not in data:
        raise SystemExit(f'{npz_path}: no T_result key')
    T_tcp_cam = np.asarray(data['T_result'], float)
    if T_tcp_cam.shape != (4, 4):
        raise SystemExit(f'{npz_path}: T_result is not 4x4')
    T_base_flange = robot.placement(q_ref, FLANGE_FRAME).homogeneous
    T_base_tcp = robot.placement(q_ref, TCP_FRAME).homogeneous
    T_flange_tcp = np.linalg.inv(T_base_flange) @ T_base_tcp
    T_flange_cam = T_flange_tcp @ T_tcp_cam
    return HandEye(T_flange_camera=T_flange_cam,
                   camera_frame='rgb_optical',
                   source=str(npz_path),
                   verified=False,
                   status='reference eye-in-hand npz; TCP->flange via URDF')


def _pixel_to_cam(u, v, z_m, K):
    fx, fy, cx, cy = K['fx'], K['fy'], K['cx'], K['cy']
    return np.array([(u - cx) * z_m / fx, (v - cy) * z_m / fy, z_m], float)


def _cam_to_pixel(p_cam, K):
    if p_cam[2] <= 1e-6:
        return None
    return (K['fx'] * p_cam[0] / p_cam[2] + K['cx'],
            K['fy'] * p_cam[1] / p_cam[2] + K['cy'])


def _depth_at(mm, u, v):
    h, w = mm.shape
    n = DEPTH_WIN_PX
    patch = mm[max(0, v - n):v + n + 1, max(0, u - n):u + n + 1]
    good = patch[np.isfinite(patch) & (patch > 50.0)]
    if good.size < 3:
        return None
    return float(np.median(good)) / 1000.0


class _Cam(threading.Thread):
    """Background camera: opens the pipeline itself, retries forever, keeps
    only the latest frame. The arm NEVER waits on it — a dead or flaky
    stream just means no clicks/overlay, not a frozen arm."""
    def __init__(self):
        super().__init__(daemon=True)
        # (bgr, depth_mm, intrinsics K, monotonic time) — atomic tuple swap
        self.latest = (None, None, None, 0.0)
        self.ready = threading.Event()
        self.stop_ev = threading.Event()
        self.pipe = None
        self.err = ''

    def run(self):
        from pyorbbecsdk import AlignFilter, OBStreamType
        reported = 0
        while not self.stop_ev.is_set():
            pipe = None
            try:
                pipe = camv.Pipeline()
                camv._start(pipe)
                self.pipe = pipe
                align = AlignFilter(align_to_stream=OBStreamType.COLOR_STREAM)
                filters = camv._depth_filters(pipe)
                self.ready.set()
                reported = 0
                print('[cam] streaming', flush=True)
                while not self.stop_ev.is_set():
                    fs = pipe.wait_for_frames(100)
                    if fs is None:
                        continue
                    fs = align.process(fs)
                    if fs is None:
                        continue
                    fs = fs.as_frame_set()
                    cf, df = fs.get_color_frame(), fs.get_depth_frame()
                    if cf is None or df is None:
                        continue
                    for f in filters:
                        out = f.process(df)
                        if out is not None:
                            df = out.as_depth_frame()
                    bgr = camv._color_bgr(cf)
                    mm = camv._depth_mm(df)
                    if bgr is None or mm is None:
                        continue
                    if mm.shape[:2] != bgr.shape[:2]:
                        mm = cv2.resize(mm, (bgr.shape[1], bgr.shape[0]),
                                        interpolation=cv2.INTER_NEAREST)
                    self.latest = (bgr, mm, camv._intrinsics(cf),
                                   time.monotonic())
            except Exception as exc:
                self.err = str(exc)
                if reported < 3:
                    reported += 1
                    print(f'[cam] {exc}；1s 后重试', flush=True)
            finally:
                self.ready.clear()
                try:
                    if pipe is not None:
                        pipe.stop()
                except Exception:
                    pass
            self.stop_ev.wait(1.0)

    def fresh(self, max_age=1.0):
        bgr, mm, K, t = self.latest
        if bgr is None or time.monotonic() - t > max_age:
            return None, None, None
        return bgr, mm, K

    def close(self):
        self.stop_ev.set()
        try:
            if self.pipe is not None:
                self.pipe.stop()
        except Exception:
            pass
        self.join(2.0)


def main() -> int:
    ap = argparse.ArgumentParser(
        description='click an object; c rides the evaluated approach route '
                    'to the grasp-view pose and holds (no gripper motion)')
    ap.add_argument('--channel', default='can0')
    ap.add_argument('--feedback-id', type=lambda x: int(x, 0), default=0xFD)
    ap.add_argument('--timeout-ms', type=int, default=300)
    ap.add_argument('--path', type=Path, default=Path('config/rs_lift_path.json'))
    ap.add_argument('--npz', type=Path, default=DEFAULT_NPZ)
    ap.add_argument('--approach', default='top', choices=sorted(APPROACH_PRESETS))
    ap.add_argument('--pregrasp', type=float, default=0.10)
    ap.add_argument('--view', type=float, default=0.04)
    ap.add_argument('--rolls', default='0,90,-90,180',
                    help='roll degrees around the approach axis to try')
    ap.add_argument('--table-margin', type=float, default=TABLE_MARGIN_M,
                    help='scene tabletop sits this many metres below the click')
    ap.add_argument('--free-j1', action='store_true',
                    help='skip the lock-j1 attempt and plan with all 6 dofs')
    ap.add_argument('--speed', type=float, default=1.0,
                    help='route speed deg/s, <= 3')
    ap.add_argument('--allow-motion', action='store_true', help='required.')
    ap.add_argument('--supported', action='store_true',
                    help='required. Independent support carries the arm if control is lost.')
    ap.add_argument('--yes', action='store_true',
                    help='skip the START confirmation (support still required)')
    args = ap.parse_args()

    if not args.allow_motion or not args.supported:
        raise SystemExit('运动需要 --allow-motion --supported；未使能')
    if not sys.stdin.isatty():
        raise SystemExit('需要交互终端，Enter/Ctrl+C 才能接管停止')
    if not 0 < args.speed <= math.degrees(SPEED_LIMIT_RAD_S):
        raise SystemExit(f'--speed 须在 (0, {math.degrees(SPEED_LIMIT_RAD_S)}] deg/s')

    rest, points = load_lift_path(args.path)
    observe = list(points[-1])
    robot = RobotModel()
    he = _load_npz_transform(args.npz, robot, observe)
    rolls = tuple(float(v) for v in args.rolls.split(',') if v.strip())
    base_spec = APPROACH_PRESETS[args.approach]
    specs = [ApproachSpec(args.approach, base_spec.direction,
                          args.pregrasp, args.view, rolls, base_spec.tool_axis)]

    controller, motors = bus.open_arm(args.channel, args.feedback_id, JOINTS)
    try:
        from motorbridge import Mode
        current = bus.read_raw_positions(motors, args.feedback_id, args.timeout_ms)
        print('[grasp] rest    ' + _deg_line(rest), flush=True)
        print('[grasp] observe ' + _deg_line(observe), flush=True)
        print(f'[grasp] hand-eye {args.npz} ({he.status})', flush=True)

        # Camera runs in a background thread and retries forever — the arm
        # never waits for it. A dead stream only means no clicks/overlay.
        cam = _Cam()
        cam.start()

        print('[grasp] 路线：rest→观察位(直落式 travel_route)；点击选点后 c →'
              ' evaluate_grasp 选优路线 → 到 grasp-view 位保持检查。', flush=True)
        print('[grasp] Enter/Ctrl+C：行进中→锁存冻结；保持中→直落回休息位。'
              "'r' 恢复未完路线；RELEASE_SUPPORTED → 就地渐松失能（须先支撑）。", flush=True)
        print('[grasp] 夹爪全程不使能、不闭合。', flush=True)
        print('[grasp] 键盘焦点说明：Enter/Ctrl+C 只在有焦点的窗口生效'
              '（终端或相机画面）；画面里按 q 等效 Enter。'
              'Ctrl+C 两次 → 立即强退（硬失能，须先支撑）。', flush=True)
        if not args.yes:
            try:
                answer = input('输入 START 使能，其他任何输入取消 > ')
            except (EOFError, KeyboardInterrupt):
                return 0
            if answer.strip() != 'START':
                print('已取消；未使能', flush=True)
                return 0

        for _, m in motors:
            m.ensure_mode(Mode.MIT, 1000)
        for (_, m), q in zip(motors, current):
            m.send_mit(q, 0., 0., 0., 0.)
        for name, m in motors:
            m.enable()
        # Travel needs the lift gains (kp 400 on joints 2/3 — the fold's
        # full gravity load); the hold uses the gentler pose gains, like
        # lift's hold did. RouteController's kps arg is the hold set.
        gains_travel = [lift_gains(n) for n in JOINTS]
        gains_hold = [POSE_GAINS[n][1:] for n in JOINTS]
        positions = precheck_feedback(motors, list(current))

        import signal
        # Escalating Ctrl+C: first press asks the loop to stop orderly (latch
        # or return); a second press raises KeyboardInterrupt immediately —
        # even mid-plan — so the process can always be killed. The finally
        # still disables the motors on the way out.
        stop_sig = {'flag': False, 'count': 0}

        def _on_sigint(*_):
            # count is never reset: the SECOND Ctrl+C since startup raises
            # KeyboardInterrupt no matter where the loop is — even inside a
            # long plan — so the process can always be killed. The finally
            # still disables the motors on the way out.
            stop_sig['count'] += 1
            stop_sig['flag'] = True
            if stop_sig['count'] >= 2:
                raise KeyboardInterrupt

        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, _on_sigint)

        # Route to the observe pose uses the same direct travel route the
        # lift return and stand use (wrist tucks first, then the body).
        now = time.monotonic()
        route0 = travel_route(list(positions), observe)
        control = RouteController(route0, math.radians(args.speed),
                                   BASE_LIMIT_RAD, now,
                                   kps=[kp for kp, _ in gains_hold])
        state = 'observe'          # observe | approach | check | paused | return
        paused_from = 'observe'    # state to restore on 'r' after a latch
        goal = observe             # pending route's terminal pose (resume)
        target = None              # clicked point in base_link (np 3,)
        target_uv = None
        plan = None
        released = False
        done = False
        seen = [sequence(m) for _, m in motors]
        received = [now] * 6
        prev_phase = ''
        click_uv = [None]          # single pending mouse click (x, y)

        win = 'grasp-check'
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)

        def on_mouse(event, x, y, _flags, _param):
            if event == cv2.EVENT_LBUTTONDOWN:
                click_uv[0] = (x, y)
        cv2.setMouseCallback(win, on_mouse)

        def console_event():
            """Only a bare newline counts as Enter; typed keys act like the
            window's keys; anything else is ignored with a hint."""
            line = console_line()
            if line is None:
                return None
            text = line.strip()
            if text == 'RELEASE_SUPPORTED':
                return 'release'
            if text == '':
                return 'enter'
            if text in ('c', 'r', 'q'):
                return text
            print(f"[grasp] '{text}' ignored — keys: c go, r resume, "
                  "q/Enter rest, RELEASE_SUPPORTED fades+disables", flush=True)
            return None

        def build_route(goal_pose, label):
            route = travel_route(list(positions), list(goal_pose))
            print(f'[grasp] {label} route {len(route)} pts at {args.speed} deg/s', flush=True)
            return RouteController(route, math.radians(args.speed),
                                    BASE_LIMIT_RAD, time.monotonic(),
                                    kps=[kp for kp, _ in gains_hold])

        tick = 0
        while not done and not released:
            now = time.monotonic()
            tick += 1
            fault = read_feedback(motors, seen, received, positions, now)
            # Frames arrive at ~30 fps; polling every 3rd tick keeps the MIT
            # cadence near 100 Hz while the camera still gates pauses.
            # The camera thread owns the stream; the arm never gates on it.
            bgr, mm, K = cam.fresh()

            # --- inputs ---------------------------------------------------
            line = console_event()
            if line == 'release':
                if control.phase != 'paused':
                    control.pause('RELEASE_SUPPORTED', positions, now)
                released = True
                break
            key = cv2.waitKey(1) & 0xFF
            cv_key = chr(key) if 32 <= key < 127 else None
            if line in ('c', 'r') and cv_key is None:
                cv_key = line
            enter = line in ('enter', 'q') or key in (10, 13) or cv_key == 'q'
            # key 3 is ETX — Ctrl+C typed INTO the camera window
            ctrl_c = stop_sig['flag'] or key == 3
            stop_sig['flag'] = False

            if click_uv[0] is not None:
                u, v = click_uv[0]
                click_uv[0] = None
                if mm is not None and K is not None:
                    z = _depth_at(mm, u, v)
                    if z is None:
                        print(f'[grasp] ({u},{v}) 深度无效；点在物体实体上重试', flush=True)
                    else:
                        p_cam = _pixel_to_cam(u, v, z, K)
                        T_bc = t_base_camera(robot, positions, he)
                        p_base = T_bc[:3, :3] @ p_cam + T_bc[:3, 3]
                        target = p_base
                        target_uv = (u, v)
                        print(f'[grasp] 锁定目标：cam {np.round(p_cam, 3).tolist()} m '
                              f'-> base ({p_base[0]:+.3f},{p_base[1]:+.3f},{p_base[2]:+.3f}) m；'
                              f"按 'c' 规划并行进到 grasp-view 位", flush=True)

            if cv_key == 'c' and state in ('observe', 'check') \
                    and control.phase == 'hold':
                if target is None:
                    print('[grasp] 先在画面里点一个目标', flush=True)
                else:
                    scene = Scene.tabletop(float(target[2]) - args.table_margin)
                    cm = CollisionModel(robot)
                    q_seed = list(positions)
                    print('[grasp] 规划中（上限 10s，Ctrl+C 两次可强退）…',
                          flush=True)
                    plan = None
                    for lock in ((True, False) if not args.free_j1 else (False,)):
                        plan = evaluate_grasp(
                            robot, list(target), specs, q_seed,
                            scene=scene, collision_model=cm, hand_eye=he,
                            lock_j1=lock, max_time_s=10.0)
                        if plan.chosen >= 0:
                            if not lock:
                                print('[grasp] lock_j1 无解，已采用 free-j1 '
                                      '路线（基座会转）', flush=True)
                            break
                        if lock:
                            print('[grasp] lock_j1 无可行候选，free-j1 重解…',
                                  flush=True)
                    print(f'[grasp] plan {len(plan.candidates)} candidates '
                          f'state={plan.state_key}', flush=True)
                    for c in plan.candidates[:6]:
                        tag = 'CHOSEN' if plan.chosen >= 0 \
                            and plan.candidates[plan.chosen] is c else (
                            'ok' if c.policy_pass else 'reject')
                        print(f"   {tag:6} {c.approach:8} roll={c.roll_deg:+5.0f} "
                              f"score={c.score:.3f} "
                              f"rejects={','.join(c.rejects) or '-'}",
                              flush=True)
                    if plan.chosen < 0:
                        print('[grasp] 无可行路线——不动', flush=True)
                        for n in plan.notes[:4]:
                            print('   note:', n, flush=True)
                    else:
                        c = plan.candidates[plan.chosen]
                        way = [list(positions)]
                        if c.pre_q is not None:
                            way.append(list(c.pre_q))
                        way.append(list(c.q_view))
                        goal = list(c.q_view)
                        control = RouteController(
                            dedupe_poses(way), math.radians(args.speed),
                            BASE_LIMIT_RAD, time.monotonic(),
                            kps=[kp for kp, _ in gains_hold])
                        state = 'approach'
                        print('[grasp] 行进到 grasp-view 位（不闭爪）；'
                              'Enter/Ctrl+C 锁存冻结', flush=True)

            stop = False
            if (enter or ctrl_c) and control.phase != 'paused':
                if control.phase == 'hold' and state in ('observe', 'check'):
                    goal, control = rest, build_route(rest, 'return-to-rest')
                    state = 'return'
                    print('[grasp] 直落回休息位，渐松后失能', flush=True)
                elif state != 'return':
                    # Any other phase is motion (ramp/travel/settle) — latch
                    # a freeze first, like lift's abort.
                    stop = True
                else:
                    print('[grasp] 已在回落中，继续下降不停', flush=True)
            elif (enter or ctrl_c) and control.phase == 'paused':
                goal, control = rest, build_route(rest, 'return-to-rest')
                state = 'return'
                print('[grasp] 冻结解除规划：直落回休息位', flush=True)

            if cv_key == 'r' and control.phase == 'paused':
                state = paused_from
                control = build_route(goal, 'resume')
                print('[grasp] 恢复未完路线', flush=True)

            cmd = control.step(now, positions, fault=fault,
                               cameras_ok=True, stop=stop,
                               gripper_pos=None)
            if cmd.phase != prev_phase:
                print(f'[grasp] phase {cmd.phase} '
                      f'({_deg_line(positions)})', flush=True)
                prev_phase = cmd.phase
            gnow = gains_hold if cmd.phase == 'hold' else gains_travel
            for i, ((name, m), (kp, kd)) in enumerate(zip(motors, gnow)):
                try:
                    m.send_mit(cmd.target[i], 0., kp * cmd.scale, kd * cmd.scale, 0.)
                except Exception as exc:
                    fault = fault or f'{name} 指令发送失败: {exc}'

            if cmd.phase == 'paused' and state != 'paused':
                paused_from = state
                state = 'paused'
                print(f'[grasp] 锁存冻结：{cmd.reason}；'
                      "'r' 恢复路线，Enter 回休息位", flush=True)
            elif cmd.phase == 'hold' and state == 'approach':
                state = 'check'
                print('[grasp] 已到 grasp-view 位并保持——查看夹爪与物体误差；'
                      'Enter 回休息位', flush=True)
            elif cmd.phase == 'hold' and state == 'return':
                done = True
                break

            # --- overlay --------------------------------------------------
            if bgr is not None:
                view = bgr.copy()
                if target is not None and K is not None:
                    T_bc = t_base_camera(robot, positions, he)
                    T_cb = np.linalg.inv(T_bc)
                    p_cam = T_cb[:3, :3] @ target + T_cb[:3, 3]
                    uv = _cam_to_pixel(p_cam, K)
                    if uv is not None:
                        pu, pv = int(round(uv[0])), int(round(uv[1]))
                        if 0 <= pu < view.shape[1] and 0 <= pv < view.shape[0]:
                            cv2.drawMarker(view, (pu, pv), (0, 0, 255),
                                           cv2.MARKER_CROSS, 24, 2)
                            z_meas = _depth_at(mm, pu, pv) \
                                if mm is not None else None
                            dz = (z_meas - p_cam[2]) if z_meas else float('nan')
                            cv2.putText(
                                view,
                                f'pred {p_cam[2] * 1000:.0f}mm depth '
                                f'{(z_meas * 1000) if z_meas else float("nan"):.0f}mm '
                                f'dz {dz * 1000:+.0f}mm',
                                (min(pu + 14, view.shape[1] - 320), max(pv - 10, 20)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                cv2.putText(view,
                            f'{state}/{cmd.phase}  click=set  c=go  q/Enter=rest',
                            (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (255, 255, 255), 1)
                cv2.imshow(win, view)
            time.sleep(max(0.0, TICK_S - (time.monotonic() - now)))

        print('[grasp] 渐松刚度…', flush=True)
        fade(list(control.target), motors, gnow, scale=control.scale,
              gtarget=control.gtarget)
        print('[grasp] 支撑接管负载；失能', flush=True)
    finally:
        # Normal exit (returned to rest, or RELEASE_SUPPORTED) disables.
        # A forced exit does too — but ONLY when the measured pose is the
        # folded rest: killing power mid-air drops the arm, so there the
        # last MIT target stays and the warning says support must carry.
        near_rest = False
        try:
            near_rest = bool(positions) and valid_pose(positions) and \
                span(list(positions), list(rest)) < math.radians(5)
        except Exception:
            near_rest = False
        if released or done or near_rest:
            bus.shutdown_many(controller, motors, 'grasp')
        else:
            print('[grasp] 强制退出：臂悬在空中，电机保持最后冻结指令仍有电流'
                  '——独立支撑必须承重；电机侧看门狗可能会切扭矩。'
                  '要断电：先支撑承重，再重跑并在保持位 Enter 正常回落。', flush=True)
            bus.shutdown_many(controller, motors, 'grasp')
        try:
            cam.close()
        except Exception:
            pass
        try:
            cv2.destroyWindow('grasp-check')
        except Exception:
            pass
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
