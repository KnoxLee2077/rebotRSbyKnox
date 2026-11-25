"""Offline checks for hand-eye calibration & verification scripts.

Verifies without hardware:
1. Both import orders (verify_handeye <-> collect_handeye_eih) have no circular import.
2. rotate_poses_about_base with 0 deg reproduces CALIB_POSES_XYZ / CALIB_POSES_WIDE_XYZ identically,
   and -90 deg rotates position and orientation by Rz(-90 deg).
3. select_moves + explain_unreachable keep >= 8 poses on --poses wide --azimuth-deg -90
   and return None (refuse motion) when fewer than 8 poses are reachable.
4. backup_existing_handeye writes hand_eye.npz.bak-<timestamp> with original bytes
   before saving a new hand_eye.npz.
5. verify_handeye.check_scatter invokes on_first_pose (table check) AFTER the first
   scatter move, never before motion, and only once.
"""
from __future__ import annotations

import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pinocchio as pin

ROOT = Path(__file__).resolve().parents[2]
SDK_ROOT = ROOT.parent / "reBotArm_control_py"
sys.path.insert(0, str(ROOT))
if SDK_ROOT.is_dir():
    sys.path.insert(0, str(SDK_ROOT))

from reBotArm_control_py.kinematics import get_end_effector_frame_id, load_robot_model
from reBotArm_control_py.kinematics.inverse_kinematics import IKParams
from scripts.collect_handeye_eih import (
    CALIB_POSES_WIDE_XYZ,
    CALIB_POSES_XYZ,
    backup_existing_handeye,
)
from scripts.calib.verify_handeye import (
    SCATTER_POSES,
    check_scatter,
    explain_unreachable,
    rotate_poses_about_base,
    select_moves,
)
from utils.base_frame_grasp import make_controller_ik_check


class _FakeController:
    def __init__(self, with_model: bool = True) -> None:
        self.moves: list[tuple[float, ...]] = []
        if with_model:
            self._model = load_robot_model()
            self._data = self._model.createData()
            self._end_frame_id = get_end_effector_frame_id(self._model)
            self._n = 6
            self._ik_solver_params = IKParams(
                max_iter=200, tolerance=1e-4, step_size=0.5, damping=1e-6
            )

    def move_to_traj(self, x, y, z, r, p, w, duration=3.0) -> bool:
        self.moves.append((float(x), float(y), float(z), float(r), float(p), float(w)))
        return True


class _FakeCam:
    def __init__(self, events: list[str]) -> None:
        self._events = events

    def get_frame(self):
        self._events.append("cam.get_frame")
        return np.zeros((10, 10, 3), dtype=np.uint8), np.ones((10, 10), dtype=np.uint16)

    def detect_aruco(self, _bgr):
        class _Pose:
            T_marker2cam = np.eye(4)

        return _Pose()


class _FakeGraspDriver:
    def get_tcp_pose(self) -> np.ndarray:
        return np.eye(4)


def check_imports() -> None:
    for mod_order in (
        "import scripts.calib.verify_handeye, scripts.collect_handeye_eih",
        "import scripts.collect_handeye_eih, scripts.calib.verify_handeye",
    ):
        res = subprocess.run(
            [sys.executable, "-c", f"import sys; sys.path[:0]=[{str(ROOT)!r},{str(SDK_ROOT)!r}]; {mod_order}"],
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"Import failed for {mod_order}: {res.stderr}"
    print("[PASS] import orders")


def check_rotation_zero_and_90() -> None:
    for name, poses in (("legacy", CALIB_POSES_XYZ), ("wide", CALIB_POSES_WIDE_XYZ)):
        rot0 = rotate_poses_about_base(poses, 0.0)
        assert rot0 == poses, f"{name} azimuth=0 mismatch"
        az = math.radians(-90.0)
        Rz = pin.rpy.rpyToMatrix(0.0, 0.0, az)
        for a, b in zip(poses, rotate_poses_about_base(poses, az)):
            A = pin.rpy.rpyToMatrix(*a[3:])
            B = pin.rpy.rpyToMatrix(*b[3:])
            assert np.allclose(Rz @ A, B, atol=1e-9)
            assert np.allclose(Rz @ np.array(a[:3]), b[:3], atol=1e-9)
    print("[PASS] zero-deg identity & -90 deg rotation")


def check_select_moves_gate() -> None:
    ctrl = _FakeController(with_model=True)
    ik = make_controller_ik_check(ctrl)
    q0 = np.zeros(6)
    wide_rot = rotate_poses_about_base(CALIB_POSES_WIDE_XYZ, math.radians(-90.0))
    kept = select_moves(
        wide_rot,
        ik,
        q0,
        lambda _i, p, q: explain_unreachable(ctrl, p, q),
        tag="[Auto]",
    )
    assert kept is not None and len(kept) >= 8, f"expected >=8 kept poses, got {kept}"

    # Fewer than 8 reachable -> must return None (refuse motion).
    impossible = [(5.0, 0.0, 0.3, 0.0, 0.5, 0.0)] * 10
    refused = select_moves(
        impossible,
        ik,
        q0,
        lambda _i, p, q: explain_unreachable(ctrl, p, q),
        tag="[Auto]",
    )
    assert refused is None, "expected None when fewer than 8 poses are reachable"
    print(f"[PASS] select_moves kept {len(kept)}/{len(wide_rot)} and refused unreachable set")


def check_backup() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "hand_eye.npz"
        assert backup_existing_handeye(p, stamp="20261112-185000") is None
        orig = b"old-handeye-bytes-v1"
        p.write_bytes(orig)
        bak = backup_existing_handeye(p, stamp="20261112-185000")
        assert bak is not None
        assert bak.name == "hand_eye.npz.bak-20261112-185000"
        assert bak.exists() and bak.read_bytes() == orig
    print("[PASS] backup_existing_handeye")


def check_table_after_first_scatter() -> None:
    import scripts.calib.verify_handeye as vh

    events: list[str] = []
    ctrl = _FakeController(with_model=False)
    orig_move = ctrl.move_to_traj

    def tracked_move(*a, **kw):
        events.append(f"move:{len(ctrl.moves) + 1}")
        return orig_move(*a, **kw)

    ctrl.move_to_traj = tracked_move
    orig_sleep = vh.time.sleep
    vh.time.sleep = lambda _s: None
    try:
        stats = check_scatter(
            _FakeCam(events),
            np.eye(4),
            _FakeGraspDriver(),
            ctrl,
            {},
            manual=False,
            on_first_pose=lambda: events.append("table_check"),
        )
    finally:
        vh.time.sleep = orig_sleep

    assert stats is not None and stats["n"] == len(SCATTER_POSES)
    assert events.count("table_check") == 1, f"table_check count={events.count('table_check')}"
    idx_move1 = events.index("move:1")
    idx_table = events.index("table_check")
    idx_move2 = events.index("move:2")
    assert idx_move1 < idx_table < idx_move2, f"unexpected order: {events}"
    print("[PASS] table check runs once after first scatter pose")


def main() -> int:
    check_imports()
    check_rotation_zero_and_90()
    check_select_moves_gate()
    check_backup()
    check_table_after_first_scatter()
    print("ALL HANDEYE OFFLINE CHECKS PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
