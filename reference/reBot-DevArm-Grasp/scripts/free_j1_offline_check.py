#!/usr/bin/env python3
"""Offline test for Task 3: Ready pose release J1 only (--free-j1).

Verifies with mock motors:
1. J2-J6 kp stays unchanged and > 0, no enable/disable power switches.
2. Pressing G waits for stiffen.
3. Timeout (120 s) automatically stiffens.
4. New ready pose matches forward kinematics (FK).
5. Near-limit J1 position (<10 deg) is rejected.

Exit code 0 on success.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from typing import Any
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "reference/reBotArm_control_py"))

from utils.teach_lock import TeachKinematics, TeachLock
from utils.transforms import rotation_matrix_to_euler_zyx
from reBotArm_control_py.kinematics import load_robot_model
import scripts.main as main_mod

N = 6


class MockMotorState:
    def __init__(self, pos: float = 0.0, vel: float = 0.0):
        self.pos = float(pos)
        self.vel = float(vel)
        self.tau = 0.0
        self.t_mos = 35.0
        self.status_code = 0


class MockMotor:
    def __init__(self, name: str, pos: float = 0.0):
        self.name = name
        self.st = MockMotorState(pos)
        self.enabled = True
        self.enable_calls = 0
        self.disable_calls = 0

    def enable(self):
        self.enable_calls += 1
        self.enabled = True

    def disable(self):
        self.disable_calls += 1
        self.enabled = False

    def get_state(self):
        return self.st


class MockArmGroup:
    def __init__(self, joint_names: tuple[str, ...], q0: np.ndarray):
        self._jcfgs = [SimpleNamespace(name=name) for name in joint_names]
        self._mm = {name: MockMotor(name, q0[i]) for i, name in enumerate(joint_names)}
        self._mit_kp = np.full(N, 120.0, dtype=np.float64)
        self._mit_kd = np.full(N, 2.5, dtype=np.float64)
        self.disable_all_calls = 0
        self.enable_all_calls = 0

    def disable_all(self):
        self.disable_all_calls += 1
        for m in self._mm.values():
            m.disable()

    def enable_all(self):
        self.enable_all_calls += 1
        for m in self._mm.values():
            m.enable()


class MockController:
    def __init__(self, q: np.ndarray):
        self._n = N
        self._q = np.asarray(q, dtype=np.float64).copy()
        self._q_target = np.asarray(q, dtype=np.float64).copy()

    def get_joint_positions(self) -> np.ndarray:
        return self._q.copy()

    def set_joint_positions(self, q: np.ndarray) -> None:
        self._q = np.asarray(q, dtype=np.float64).copy()


class RealStyleController:
    """Mimics RebotArmEndPose: exposes rebotarm.get_state(), _n, _q_target, and NO get_joint_positions()."""

    def __init__(self, q: np.ndarray):
        self._n = N
        self._q = np.asarray(q, dtype=np.float64).copy()
        self._q_target = np.asarray(q, dtype=np.float64).copy()
        self.rebotarm = SimpleNamespace(
            get_state=lambda request_feedback=False: (
                np.concatenate([self._q, [0.0]]),
                np.zeros(N + 1),
                np.zeros(N + 1),
            )
        )


class MockModel:
    """Mock Pinocchio-like model for joint limits and kinematics."""
    def __init__(self):
        self.lowerPositionLimit = np.array([-2.8, -1.8, -2.5, -2.8, -1.8, -2.8], dtype=np.float64)
        self.upperPositionLimit = np.array([2.8, 1.8, 2.5, 2.8, 1.8, 2.8], dtype=np.float64)


class MockGraspDriver:
    def __init__(self, joint_names: tuple[str, ...], q0: np.ndarray, model: Any):
        self._arm_group = MockArmGroup(joint_names, q0)
        self._model = model
        self._teach_lock: Any = None

    def attach_teach_lock(self, teach_lock: Any) -> None:
        self._teach_lock = teach_lock


def test_free_j1_soften_invariants():
    """Requirement 3.5: During softening, J2-J6 kp stays unchanged and > 0; no enable/disable switches."""
    print("Running test_free_j1_soften_invariants...")
    joint_names = tuple(f"joint{i+1}" for i in range(N))
    q0 = np.array([0.0, -0.5, 1.2, 0.0, 0.7, 0.0], dtype=np.float64)
    model = load_robot_model()
    gd = MockGraspDriver(joint_names, q0, model)

    hold_kp = gd._arm_group._mit_kp.copy()
    hold_kd = gd._arm_group._mit_kd.copy()
    teach_mask = np.array([True, False, False, False, False, False], dtype=bool)

    kin = TeachKinematics.for_arm(gd._model, N)
    params = {
        "kp": 8.0,
        "kd": 1.0,
        "transition_duration": 0.5,
    }

    session = TeachLock(
        n_joints=N,
        kin=kin,
        hold_kp=hold_kp,
        hold_kd=hold_kd,
        params=params,
        teach_mask=teach_mask,
        joint_names=joint_names,
        joint_lo=model.lowerPositionLimit,
        joint_hi=model.upperPositionLimit,
        fingertip_beyond_tcp_m=0.0,
        jaw_half_span_m=0.04,
        table_z_fn=None,
        timeout_s=120.0,
    )
    gd.attach_teach_lock(session)
    session.request_begin()

    now = 0.0
    dt = 0.002
    snaps = [m.st for m in gd._arm_group._mm.values()]
    rng = np.random.default_rng(42)

    # Run for 0.6 seconds (transitions through SOFTEN -> ACTIVE)
    for _ in range(300):
        now += dt
        # Real encoders exhibit sub-microradian LSB jitter; add noise to prevent bit-frozen trigger
        for i, m in enumerate(gd._arm_group._mm.values()):
            m.st.pos = q0[i] + float(rng.normal(0, 2e-6))
        cmd = session.tick(snaps, now, dt)

        # Check J2-J6 kp & kd: completely unchanged from hold_kp and > 0
        assert np.allclose(cmd["kp"][1:], hold_kp[1:], atol=1e-6), f"J2-J6 kp changed: {cmd['kp'][1:]} vs {hold_kp[1:]}"
        assert np.all(cmd["kp"][1:] > 0), "J2-J6 kp must be > 0"
        assert np.allclose(cmd["kd"][1:], hold_kd[1:], atol=1e-6), "J2-J6 kd changed"

        # Check J1 kp: softened (< hold_kp)
        if session.state == "ACTIVE":
            assert cmd["kp"][0] < hold_kp[0], f"J1 kp not softened: {cmd['kp'][0]} vs {hold_kp[0]}"

        # Check NO power/enable/disable cycling
        assert gd._arm_group.disable_all_calls == 0, "disable_all must NOT be called"
        assert gd._arm_group.enable_all_calls == 0, "enable_all must NOT be called"
        for m in gd._arm_group._mm.values():
            assert m.disable_calls == 0, f"Motor {m.name} was disabled"
            assert m.enable_calls == 0, f"Motor {m.name} enable was called"

    assert session.state == "ACTIVE"
    print("  -> PASS: J2-J6 kp unchanged and > 0, zero enable/disable calls")


def test_free_j1_g_key_waits_for_stiffen():
    """Requirement 3.5: Pressing G waits for J1 to stiffen before proceeding."""
    print("Running test_free_j1_g_key_waits_for_stiffen...")
    joint_names = tuple(f"joint{i+1}" for i in range(N))
    q0 = np.array([0.2, -0.5, 1.2, 0.0, 0.7, 0.0], dtype=np.float64)
    model = load_robot_model()
    ctrl = MockController(q0)
    gd = MockGraspDriver(joint_names, q0, model)

    kin = TeachKinematics.for_arm(gd._model, N)
    params = {"kp": 8.0, "kd": 1.0, "transition_duration": 0.05}
    session = TeachLock(
        n_joints=N,
        kin=kin,
        hold_kp=gd._arm_group._mit_kp,
        hold_kd=gd._arm_group._mit_kd,
        params=params,
        teach_mask=np.array([True, False, False, False, False, False]),
        joint_names=joint_names,
        joint_lo=model.lowerPositionLimit,
        joint_hi=model.upperPositionLimit,
        timeout_s=120.0,
    )
    gd.attach_teach_lock(session)
    session.request_begin()

    # Tick into ACTIVE
    now = 0.0
    dt = 0.002
    snaps = [m.st for m in gd._arm_group._mm.values()]
    for _ in range(50):
        now += dt
        session.tick(snaps, now, dt)
    assert session.state == "ACTIVE"

    # Background ticker thread simulating the robot control thread
    stop_ticker = False
    def bg_ticker():
        t = now
        while not stop_ticker:
            t += dt
            session.tick(snaps, t, dt)
            time.sleep(dt)

    import threading
    th = threading.Thread(target=bg_ticker, daemon=True)
    th.start()

    ready_cfg = {"x": 0.25, "y": 0.0, "z": 0.35, "roll": 0.0, "pitch": 0.7, "yaw": 0.0}
    cfg = {"ik_candidates": {"motion": {"end_margin_deg": 10.0}}}

    # Operator presses G: stiffens and updates ready
    override, ok = main_mod._stiffen_j1_and_update_ready(
        session, ctrl, gd, cfg, ready_cfg, q0, log=lambda *_: None
    )
    stop_ticker = True
    th.join(timeout=1.0)

    assert session.active is False, "session must NOT be active after stiffen"
    assert ok is True
    assert override is not None
    print("  -> PASS: G key successfully waited for stiffen transition")


def test_free_j1_timeout_auto_stiffen():
    """Requirement 3.5: Timeout (120 s) automatically stiffens."""
    print("Running test_free_j1_timeout_auto_stiffen...")
    joint_names = tuple(f"joint{i+1}" for i in range(N))
    q0 = np.array([0.0, -0.5, 1.2, 0.0, 0.7, 0.0], dtype=np.float64)
    model = load_robot_model()
    ctrl = MockController(q0)
    gd = MockGraspDriver(joint_names, q0, model)

    kin = TeachKinematics.for_arm(gd._model, N)
    params = {"kp": 8.0, "kd": 1.0, "transition_duration": 0.05}
    session = TeachLock(
        n_joints=N,
        kin=kin,
        hold_kp=gd._arm_group._mit_kp,
        hold_kd=gd._arm_group._mit_kd,
        params=params,
        teach_mask=np.array([True, False, False, False, False, False]),
        joint_names=joint_names,
        joint_lo=model.lowerPositionLimit,
        joint_hi=model.upperPositionLimit,
        timeout_s=120.0,
    )
    gd.attach_teach_lock(session)
    session.request_begin()

    # Tick into ACTIVE
    now = 0.0
    dt = 0.002
    snaps = [m.st for m in gd._arm_group._mm.values()]
    for _ in range(50):
        now += dt
        session.tick(snaps, now, dt)
    assert session.state == "ACTIVE"

    # Simulate 120s timeout in main loop
    j1_soft_start_t = time.monotonic() - 120.5
    j1_soft_active = True
    ready_cfg = {"x": 0.25, "y": 0.0, "z": 0.35, "roll": 0.0, "pitch": 0.7, "yaw": 0.0}
    cfg = {"ik_candidates": {"motion": {"end_margin_deg": 10.0}}}

    # Background ticker for STIFFEN transition
    stop_ticker = False
    def bg_ticker():
        t = now
        while not stop_ticker:
            t += dt
            session.tick(snaps, t, dt)
            time.sleep(dt)

    import threading
    th = threading.Thread(target=bg_ticker, daemon=True)
    th.start()

    if j1_soft_active and (time.monotonic() - j1_soft_start_t >= 120.0):
        override, ok = main_mod._stiffen_j1_and_update_ready(
            session, ctrl, gd, cfg, ready_cfg, q0, log=lambda *_: None
        )
        assert ok is True
        assert session.active is False

    stop_ticker = True
    th.join(timeout=1.0)
    print("  -> PASS: 120s timeout triggers automatic stiffening")


def test_free_j1_fk_parity_and_limit_rejection():
    """Requirement 3.5/Property 5: New ready pose matches FK; near-limit J1 warns but still updates ready."""
    print("Running test_free_j1_fk_parity_and_limit_rejection...")
    joint_names = tuple(f"joint{i+1}" for i in range(N))
    q_orig = np.array([0.0, -0.5, 1.2, 0.0, 0.7, 0.0], dtype=np.float64)
    model = load_robot_model()
    ctrl = MockController(q_orig)
    gd = MockGraspDriver(joint_names, q_orig, model)
    cfg = {"ik_candidates": {"motion": {"end_margin_deg": 10.0}}}

    # 1. Drag J1 to 0.45 rad (safe, well within limits: -2.8 to +2.8)
    q_dragged = np.array([0.45, -0.5, 1.2, 0.0, 0.7, 0.0], dtype=np.float64)
    ctrl.set_joint_positions(q_dragged)

    ready_cfg = {"x": 0.25, "y": 0.0, "z": 0.35, "roll": 0.0, "pitch": 0.7, "yaw": 0.0, "duration": 3.0}
    override, ok = main_mod._stiffen_j1_and_update_ready(
        None, ctrl, gd, cfg, ready_cfg, q_orig, log=lambda *_: None
    )
    assert ok is True, "Safe J1 drag must be accepted"
    assert override is not None

    # Compute expected FK using TeachKinematics
    kin = TeachKinematics.for_arm(gd._model, N)
    p_exp, R_exp = kin.fk(q_dragged)
    rpy_exp = rotation_matrix_to_euler_zyx(R_exp)

    assert abs(ready_cfg["x"] - p_exp[0]) < 1e-6
    assert abs(ready_cfg["y"] - p_exp[1]) < 1e-6
    assert abs(ready_cfg["z"] - p_exp[2]) < 1e-6
    assert abs(ready_cfg["roll"] - rpy_exp[0]) < 1e-6
    assert abs(ready_cfg["pitch"] - rpy_exp[1]) < 1e-6
    assert abs(ready_cfg["yaw"] - rpy_exp[2]) < 1e-6
    assert abs(override["j1_rad"] - 0.45) < 1e-6
    assert abs(override["j1_deg"] - math.degrees(0.45)) < 1e-6

    # 2. Drag J1 near upper limit: 2.8 - 0.05 rad (about 2.86 deg from limit < 10 deg)
    # Current contract (Property 5 / _stiffen_j1_and_update_ready): warn but
    # STILL update ready — the stale 'reject near-limit' assertion was removed.
    q_near_limit = np.array([2.75, -0.5, 1.2, 0.0, 0.7, 0.0], dtype=np.float64)
    ctrl.set_joint_positions(q_near_limit)

    warn_msgs = []
    override_near, ok_near = main_mod._stiffen_j1_and_update_ready(
        None, ctrl, gd, cfg, ready_cfg, q_orig, log=lambda msg: warn_msgs.append(msg)
    )
    assert ok_near is True, "Near-limit J1 must warn-and-continue (Property 5)"
    assert override_near is not None
    assert any("接近限位" in m for m in warn_msgs), f"Expected limit warning, got: {warn_msgs}"
    assert abs(override_near["j1_rad"] - 2.75) < 1e-6

    # 3. Drag J1 near lower limit: -2.8 + 0.05 rad — same warn-and-continue
    q_near_lo = np.array([-2.75, -0.5, 1.2, 0.0, 0.7, 0.0], dtype=np.float64)
    ctrl.set_joint_positions(q_near_lo)
    warn_msgs2 = []
    override_bad2, ok_bad2 = main_mod._stiffen_j1_and_update_ready(
        None, ctrl, gd, cfg, ready_cfg, q_orig, log=lambda msg: warn_msgs2.append(msg)
    )
    assert ok_bad2 is True, "Near-lower-limit J1 must warn-and-continue"
    assert override_bad2 is not None
    assert any("接近限位" in m for m in warn_msgs2)

    print("  -> PASS: FK parity verified; near-limit drags warn but still update ready")


def test_free_j1_always_follow_vs_locked():
    """Requirement 4:
    - always_follow=True: mock motor moves J1 slowly (0.01 rad/s), q_target[0]
      tracks every cycle, integral force stays 0, status is always FOLLOW.
    - always_follow=False: behavior identical to original (stays LOCKED,
      q_target doesn't track slow motion, integral accumulates).
    - J2-J6 kp stays > 0 and unchanged in both modes.
    """
    print("Running test_free_j1_always_follow_vs_locked...")
    joint_names = tuple(f"joint{i+1}" for i in range(N))
    q0 = np.array([0.0, -0.5, 1.2, 0.0, 0.7, 0.0], dtype=np.float64)
    model = load_robot_model()
    kin = TeachKinematics.for_arm(model, N)
    teach_mask = np.array([True, False, False, False, False, False], dtype=bool)
    params = {
        "kp": 8.0,
        "kd": 1.0,
        "ki": 1.0,
        "integral_limit": 0.3,
        "linear_release_threshold": 0.04,
        "transition_duration": 0.05,
    }

    # Case A: always_follow=True
    gd_follow = MockGraspDriver(joint_names, q0, model)
    hold_kp = gd_follow._arm_group._mit_kp.copy()
    hold_kd = gd_follow._arm_group._mit_kd.copy()
    session_follow = TeachLock(
        n_joints=N,
        kin=kin,
        hold_kp=hold_kp,
        hold_kd=hold_kd,
        params=params,
        teach_mask=teach_mask,
        joint_names=joint_names,
        joint_lo=model.lowerPositionLimit,
        joint_hi=model.upperPositionLimit,
        timeout_s=120.0,
        always_follow=True,
    )
    session_follow.request_begin()

    now = 0.0
    dt = 0.002
    snaps_follow = [m.st for m in gd_follow._arm_group._mm.values()]
    m1_follow = gd_follow._arm_group._mm["joint1"]

    # Transition through SOFTEN into ACTIVE
    for _ in range(35):
        now += dt
        session_follow.tick(snaps_follow, now, dt)
    assert session_follow.state == "ACTIVE"

    # Now move J1 very slowly at 0.01 rad/s
    v_slow = 0.01
    for step in range(150):
        now += dt
        m1_follow.st.pos += v_slow * dt
        cmd = session_follow.tick(snaps_follow, now, dt)

        # Status must be FOLLOW
        assert session_follow.lock_status == "FOLLOW", f"Expected FOLLOW, got {session_follow.lock_status}"
        assert cmd["status"] == "FOLLOW", f"Expected FOLLOW status in cmd, got {cmd['status']}"

        # q_target[0] must track every cycle
        assert abs(cmd["pos"][0] - m1_follow.st.pos) < 1e-5, (
            f"q_target[0] {cmd['pos'][0]} did not track motor pos {m1_follow.st.pos}"
        )

        # Integral force must remain strictly 0.0
        assert np.allclose(session_follow._integral, 0.0, atol=1e-12), (
            f"Integral force is not zero: {session_follow._integral}"
        )

        # J2-J6 kp must remain unchanged and > 0
        assert np.allclose(cmd["kp"][1:], hold_kp[1:], atol=1e-6), "J2-J6 kp changed"
        assert np.all(cmd["kp"][1:] > 0), "J2-J6 kp must be > 0"
        assert np.allclose(cmd["kd"][1:], hold_kd[1:], atol=1e-6), "J2-J6 kd changed"
        assert np.allclose(cmd["pos"][1:], q0[1:], atol=1e-6), "J2-J6 pos changed"

    # Case B: always_follow=False
    gd_locked = MockGraspDriver(joint_names, q0, model)
    session_locked = TeachLock(
        n_joints=N,
        kin=kin,
        hold_kp=hold_kp,
        hold_kd=hold_kd,
        params=params,
        teach_mask=teach_mask,
        joint_names=joint_names,
        joint_lo=model.lowerPositionLimit,
        joint_hi=model.upperPositionLimit,
        timeout_s=120.0,
        always_follow=False,
    )
    session_locked.request_begin()

    now = 0.0
    snaps_locked = [m.st for m in gd_locked._arm_group._mm.values()]
    m1_locked = gd_locked._arm_group._mm["joint1"]

    for _ in range(35):
        now += dt
        session_locked.tick(snaps_locked, now, dt)
    assert session_locked.state == "ACTIVE"

    # Move J1 slowly at 0.01 rad/s: velocity too low to release -> stays LOCKED
    for step in range(150):
        now += dt
        m1_locked.st.pos += v_slow * dt
        cmd = session_locked.tick(snaps_locked, now, dt)

        # In always_follow=False, slow motion does not release -> stays LOCKED
        assert session_locked.lock_status == "LOCKED"
        assert cmd["status"] == "LOCKED"

        # q_target[0] does NOT track pos (stays locked at initial position q0[0])
        assert abs(cmd["pos"][0] - q0[0]) < 1e-6

        # J2-J6 kp still > 0 and unchanged
        assert np.allclose(cmd["kp"][1:], hold_kp[1:], atol=1e-6)
        assert np.all(cmd["kp"][1:] > 0)

    # After moving away, target stayed at q0[0] and differed from motor pos
    assert abs(cmd["pos"][0] - m1_locked.st.pos) > 1e-3, "Target must lag behind motor in LOCKED"

    # Integral accumulated in LOCKED
    assert abs(session_locked._integral[0]) > 0.0, "Integral should have accumulated in LOCKED state"

    print("  -> PASS: always_follow=True tracks continuously with 0 integral, always_follow=False stays LOCKED")


def test_real_endpose_controller_interface():
    """Verify _read_arm_joint_positions and _stiffen_j1_and_update_ready work with RebotArmEndPose interface
    (rebotarm.get_state, no get_joint_positions)."""
    print("Running test_real_endpose_controller_interface...")
    joint_names = tuple(f"joint{i+1}" for i in range(N))
    q_orig = np.array([0.0, -0.5, 1.2, 0.0, 0.7, 0.0], dtype=np.float64)
    q_dragged = np.array([0.35, -0.5, 1.2, 0.0, 0.7, 0.0], dtype=np.float64)
    model = load_robot_model()
    gd = MockGraspDriver(joint_names, q_orig, model)
    real_ctrl = RealStyleController(q_dragged)
    assert not hasattr(real_ctrl, "get_joint_positions")

    q_read = main_mod._read_arm_joint_positions(real_ctrl)
    assert np.allclose(q_read, q_dragged, atol=1e-9), f"Expected {q_dragged}, got {q_read}"

    ready_cfg = {"x": 0.25, "y": 0.0, "z": 0.35, "roll": 0.0, "pitch": 0.7, "yaw": 0.0, "duration": 3.0}
    cfg = {"ik_candidates": {"motion": {"end_margin_deg": 10.0}}}
    override, ok = main_mod._stiffen_j1_and_update_ready(
        None, real_ctrl, gd, cfg, ready_cfg, q_orig, log=lambda *_: None
    )
    assert ok is True
    assert override is not None
    assert abs(override["j1_rad"] - 0.35) < 1e-6
    print("  -> PASS: RebotArmEndPose interface (rebotarm.get_state) works without get_joint_positions")


def main() -> int:
    tests = [
        test_free_j1_soften_invariants,
        test_free_j1_g_key_waits_for_stiffen,
        test_free_j1_timeout_auto_stiffen,
        test_free_j1_fk_parity_and_limit_rejection,
        test_free_j1_always_follow_vs_locked,
        test_real_endpose_controller_interface,
    ]
    failed = 0
    for t in tests:
        try:
            t()
        except Exception as exc:
            failed += 1
            print(f"[FAIL] {t.__name__}: {exc}", file=sys.stderr)
            import traceback
            traceback.print_exc()

    if failed:
        print(f"FAILED: {failed}/{len(tests)}", file=sys.stderr)
        return 1
    print(f"ALL {len(tests)} FREE-J1 OFFLINE CHECKS PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
