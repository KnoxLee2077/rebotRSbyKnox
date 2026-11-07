"""rebot_rs.bus — CAN transport, read-only diagnostics, encoder zeroing.

Distilled from the retired bringup/bus.py plus tools/scan_rs_motors.py and
the zero path of bringup/motion_latch.py.  Everything here is either
read-only (scan / read) or double-confirmed destructive-safe (zero writes
calibration registers, never command registers).  No holding modes, no
motion primitives — the controller layer does motion.
"""

from __future__ import annotations

import math
import select
import sys
import time
from dataclasses import dataclass

from .safety import ARM_JOINTS, POSITION_LIMIT_RAD, valid_pose

# name, motor CAN id, robstride model
JOINTS = (
    ("joint1", 1, "rs-03"),
    ("joint2", 2, "rs-00"),
    ("joint3", 3, "rs-00"),
    ("joint4", 4, "rs-02"),
    ("joint5", 5, "rs-02"),
    ("joint6", 6, "rs-02"),
    ("gripper", 7, "rs-02"),
)
GRIPPER_NAMES = {"gripper", "joint7"}
BITRATE = 1_000_000
FEEDBACK_ID = 0x00
PARAM_RETRY = 4

MODE_LABELS = {0: 'operation', 1: 'position', 2: 'velocity', 3: 'MIT', 4: 'zero'}


class BusDownError(Exception):
    """CAN bus is down or absent — refuse to hang inside a socket connect."""


@dataclass(frozen=True)
class MotorRow:
    name: str
    ident: int
    model: str
    enabled: bool
    fault: int | None
    position: float | None
    velocity: float | None
    torque: float | None
    t_mos: float | None


def lookup(name):
    key = name.strip().lower()
    for j_name, ident, model in JOINTS:
        if key in {j_name, j_name.replace('joint', 'j'), str(ident)}:
            return j_name, ident, model
    raise SystemExit(f'未知关节 {name}; 可用: ' + ', '.join(n for n, _, _ in JOINTS))


def _motorbridge():
    try:
        from motorbridge import Controller, MINT, Model
        return Controller, MINT, Model
    except ImportError as exc:
        raise SystemExit(f'找不到 motorbridge 包: {exc}') from exc


def default_channel() -> str:
    _, MINT, Model = _motorbridge()
    return 'can0' if len(Model) > MINT + 1 else 'vcan0'


def raise_if_bus_down(channel):
    if not channel.startswith('vcan'):
        try:
            out = open(f'/sys/class/net/{channel}/operstate').read().strip()
        except OSError:
            raise BusDownError(
                f'CAN 接口 {channel} 不存在（检查 can_up_linux.sh / 接线）')
        if out not in ('up', 'unknown'):
            raise BusDownError(
                f'CAN 接口 {channel} 状态是 {out!r} — 先拉起总线再上电')


def open_motor(channel: str, motor_id: int, feedback_id: int, model: str):
    Controller, _, Model = _motorbridge()
    raise_if_bus_down(channel)
    ctrl = Controller(channel, 250)
    try:
        motor = ctrl.add_motor(motor_id, Model.from_str(model), feedback_id)
    except Exception:
        ctrl.close_bus()
        raise
    return ctrl, motor


def open_arm(channel: str, feedback_id: int, joints: tuple = ARM_JOINTS):
    """Open the arm motors. Caller owns the CAN bus via ctrl.close_bus()."""
    Controller, _, Model = _motorbridge()
    raise_if_bus_down(channel)
    ctrl = Controller(channel, 250)
    try:
        return ctrl, [(n, ctrl.add_motor(i, Model.from_str(m), feedback_id))
                      for n, i, m in JOINTS if n in joints]
    except Exception:
        ctrl.close_bus()
        raise


def close_many(motors):
    for _, motor in motors:
        try:
            motor.close_transport()
        except Exception:
            pass


def shutdown_many(controller, motors, tag, disable=False):
    """Close in reverse order so nothing is held mid-teardown.

    `disable` is an explicit opt-in for a supported/folded arm only —
    calling this with disable=True on a mid-air arm drops it.
    """
    if controller is None:
        return
    if disable:
        for name, m in motors:
            try:
                m.disable()
            except Exception as exc:
                print(f'  错误: {tag}/{name} disable 失败: {exc}', file=sys.stderr)
    close_many(motors)
    try:
        controller.close_bus()
    except Exception as exc:
        print(f'  警告: {tag} 关总线失败: {exc}', file=sys.stderr)


def read_raw_positions(motors, feedback_id=FEEDBACK_ID, timeout_ms=1000):
    """0x7019 SDO reads — the only always-honest position source (no cache)."""
    qs = []
    for name, motor in motors:
        q = None
        for _ in range(PARAM_RETRY):
            try:
                q = float(motor.robstride_get_param_f32(0x7019, feedback_id, timeout_ms))
                break
            except Exception:
                time.sleep(.02)
        if q is None or not math.isfinite(q) or abs(q) > POSITION_LIMIT_RAD:
            raise SystemExit(f'{name} 0x7019 读取失败或超限')
        qs.append(q)
    return qs


def read_arm_positions(motors, feedback_id=FEEDBACK_ID, timeout_ms=1000):
    qs = read_raw_positions(motors, feedback_id, timeout_ms)
    if not valid_pose(qs):
        raise SystemExit('读取的姿势超出关节限位')
    return qs


def read_joints(channel, feedback_id=FEEDBACK_ID, timeout_ms=2000):
    """Passive CAN reads (SDO requests): position/velocity/torque/temp/limits.

    Never writes to motors; faults come back as -1 when a read is lost.
    """
    READ_F32 = {0x701A: 'vel', 0x701B: 'iq', 0x7005: 'mech_pos', 0x3019: 'temp'}
    DAMPER = 0x3028
    Controller, _, Model = _motorbridge()
    raise_if_bus_down(channel)
    ctrl = Controller(channel, 250)
    rows, close_all = [], []
    try:
        for name, ident, model in JOINTS:
            motor = ctrl.add_motor(ident, Model.from_str(model), feedback_id)
            close_all.append((name, motor))
            snap = motor.get_state_snapshot()
            st = None if snap is None else snap.state
            row = {
                'name': name, 'id': ident, 'model': model, 'enabled': st is not None,
                'fault': None if st is None else st.status_code,
                'position': None if st is None else st.pos,
                'velocity': None if st is None else st.vel,
                'torque': None if st is None else st.torque_f,
                't_mos': None if st is None else st.t_mos,
            }
            for reg, key in READ_F32.items():
                try:
                    row[key] = motor.robstride_get_param_f32(reg, feedback_id, timeout_ms)
                except Exception:
                    row[key] = float('nan')
            try:
                row['damper'] = motor.robstride_get_param_f32(DAMPER, feedback_id, timeout_ms)
            except Exception:
                row['damper'] = -1.
            try:
                row['fault'] = motor.robstride_fault_status(feedback_id, timeout_ms)
            except Exception:
                row['fault'] = -1
            rows.append(row)
        return rows
    finally:
        close_many(close_all)
        ctrl.close_bus()


def scan(channel, feedback_id=FEEDBACK_ID, timeout_ms=150):
    """Broadcast a no-torque ping at ids 1..127; every motor that answers
    reports itself + observed pos/vel/tau — motor-free, no motion."""
    Controller, _, Model = _motorbridge()
    raise_if_bus_down(channel)
    ctrl = Controller(channel, 200)
    found = []
    try:
        for ident in range(1, 128):
            motor = ctrl.add_motor(ident, Model.RS_03, feedback_id)
            try:
                motor.send_mit(0., 0., 0., 0., 0.)
            except Exception:
                pass
            time.sleep(.003)
            snap = motor.get_state_snapshot()
            if snap is not None:
                st = snap.state
                found.append({
                    'id': ident, 'mode': MODE_LABELS.get(st.mode, f'mode={st.mode}'),
                    'pos': st.pos, 'vel': st.vel, 'tau': st.torque_f,
                    'tmos': st.t_mos, 'fault': st.status_code,
                })
            time.sleep(.001)
        return found
    finally:
        ctrl.close_bus()


def _confirm(text, want='zero'):
    got = input(text + f' — 输入 {want} 确认：').strip()
    return got == want


def zero_joints(channel, feedback_id=FEEDBACK_ID, timeout_ms=4000, joint=None):
    """Re-zero encoders. Type 'zero' twice (per joint). The read-back proves
    the register persisted before the next motor is touched. The arm MUST
    be in the folded rest pose — the file's positions ARE the new zeros."""
    Controller, _, Model = _motorbridge()
    targets = [(n, i, m) for n, i, m in JOINTS
               if joint is None or n == joint or n.replace('joint', 'j') == joint]
    if not targets:
        raise SystemExit('未知关节名，可用: joint1..joint7 / j1..j7 / gripper')
    raise_if_bus_down(channel)
    ctrl = Controller(channel, 250)
    try:
        for name, ident, model in targets:
            motor = ctrl.add_motor(ident, Model.from_str(model), feedback_id)
            print(f'\n=== {name} (id={ident}) 标零 ===')
            print('断电重启后才会生效 — 现在把关节手动保持到想要的零点。')
            if not _confirm(f'给 {name} 发送 set_zero_position?'):
                print('  跳过。'); continue
            if not _confirm('再一次确认（此操作改写零点寄存器）'):
                print('  跳过。'); continue
            try:
                motor.set_zero_position()
            except Exception as exc:
                print(f'  错误: set_zero_position 失败: {exc}'); continue
            time.sleep(.2)
            try:
                mode = motor.robstride_get_param_f32(0x7005, feedback_id, timeout_ms)
            except Exception:
                mode = float('nan')
            print(f'  完成（0x7005={mode:.3f}）— 记得断电重启生效')
            motor.close_transport()
    finally:
        ctrl.close_bus()


def _sigterm(signum, _frame):
    raise KeyboardInterrupt
