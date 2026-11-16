"""Offline checks for U=release / single-Q=quit key behavior in scripts/main.py.

Runs headless without real camera, CAN, or YOLO weights:
1. _q_key_action is removed (no two-step QQ arming state machine).
2. Key sequence [U, G, U, Q] (+ unconsumed sentinel): open_gripper() is called
   once per U without exiting, subsequent G still executes grasp, and single Q
   exits cleanly without consuming the sentinel.
3. Single Q (+ unconsumed sentinel): exits immediately without extra open_gripper()
   calls, running shutdown release_gripper() + safe_exit disconnect without controller.end().
4. Esc while J1 is soft stiffens J1, then second Esc exits without calling open_gripper().
5. Status bar displays "U=release Q=quit" (never "Q=release QQ=quit" or "Q again=quit").
6. EStopAbort during U (open_gripper) triggers _estop_recover and continues loop;
   kept _release_on_q helper handles grasp_driver=None safely.
"""
from __future__ import annotations

import contextlib
import io
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent
SDK_ROOT = ROOT.parent / "reBotArm_control_py"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if SDK_ROOT.is_dir() and str(SDK_ROOT) not in sys.path:
    sys.path.insert(0, str(SDK_ROOT))

from utils.estop import EStopAbort  # noqa: E402
from utils.ordinary_grasp import GraspPose  # noqa: E402
import scripts.main as main_mod  # noqa: E402


class _FakeCam:
    def __init__(self) -> None:
        self.K = np.array([[600.0, 0.0, 80.0], [0.0, 600.0, 60.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        self.color = np.zeros((120, 160, 3), dtype=np.uint8)
        self.depth = np.full((120, 160), 300, dtype=np.uint16)

    def open(self) -> None:
        pass

    def warm_up(self, _n: int) -> None:
        pass

    def get_frame(self) -> tuple[np.ndarray, np.ndarray]:
        return self.color, self.depth

    def close(self) -> None:
        pass


class _FakeModel:
    def predict(self, *_a, **_kw) -> list:
        return []


class _FakeController:
    def __init__(self, *_a, **_kw) -> None:
        self._running = True
        self._n = 6
        self._q_target = np.zeros(6, dtype=np.float64)
        self._qd_target = np.zeros(6, dtype=np.float64)
        self.rebotarm = None
        self.end_calls = 0

    def move_to_traj(self, *_a, **_kw) -> bool:
        return True

    def end(self) -> None:
        self.end_calls += 1
        self._running = False


class _FakeArm:
    def __init__(self) -> None:
        self.disable_calls = 0
        self.enable_calls = 0
        self.disconnect_calls = 0

    def disable_all(self) -> None:
        self.disable_calls += 1

    def enable_all(self) -> None:
        self.enable_calls += 1

    def disconnect(self) -> None:
        self.disconnect_calls += 1

    def get_state(self, request_feedback: bool = True):
        return np.zeros(7), np.zeros(7), np.zeros(7)


class _FakeGraspDriver:
    def __init__(self, *, estop_on_open: bool = False) -> None:
        self.open_calls = 0
        self.release_calls = 0
        self.estop_on_open = estop_on_open
        self._arm = _FakeArm()
        self._teach_lock = None
        self._arm_group = None
        self._ctrl = None

    def bind_controller(self, ctrl: "_FakeController") -> None:
        """Arm group whose motor snapshots echo _q_target — the same
        pretend-feedback contract the old zero-pose fallback relied on,
        except now the descent verifies against a real measured rest."""
        self._ctrl = ctrl
        names = [f"j{i + 1}" for i in range(6)]
        mm = {}
        for i, nm in enumerate(names):
            def get_state(_i=i, _ctrl=ctrl):
                return SimpleNamespace(
                    pos=float(_ctrl._q_target[_i]), vel=0.0, torq=0.0,
                    t_mos=30.0, status_code=0)
            mm[nm] = SimpleNamespace(name=nm, get_state=get_state)
        self._arm_group = SimpleNamespace(
            _jcfgs=[SimpleNamespace(name=nm) for nm in names],
            _mm=mm,
            _mit_kp=np.array([50.0, 150.0, 150.0, 30.0, 30.0, 20.0]),
            _mit_kd=np.array([3.0, 10.0, 10.0, 1.5, 1.5, 1.0]),
        )

    def start(self) -> None:
        pass

    def open_gripper(self) -> None:
        self.open_calls += 1
        if self.estop_on_open:
            raise EStopAbort("simulated estop during open_gripper")

    def release_gripper(self) -> None:
        self.release_calls += 1

    def set_monitor_enabled(self, _flag: bool) -> None:
        pass

    def attach_teach_lock(self, _session: object) -> None:
        pass


class _FakeTeachSession:
    def __init__(self) -> None:
        self.active = True
        self.wants_arm = True
        self.lock_status = "FOLLOW"
        self.last_q = np.zeros(6, dtype=np.float64)
        self.last_qd = np.zeros(6, dtype=np.float64)

    def request_stiffen(self) -> None:
        self.active = False
        self.wants_arm = False

    def take_handover(self) -> np.ndarray:
        return np.zeros(6, dtype=np.float64)


def _make_fake_grasp() -> GraspPose:
    return GraspPose(
        class_name="block",
        conf=0.95,
        bbox_xyxy=(70, 50, 90, 70),
        center_px=(80, 60),
        position=np.array([0.0, 0.0, 0.30], dtype=np.float64),
        rotation=np.eye(3, dtype=np.float64),
        tcp_rotation=np.eye(3, dtype=np.float64),
        jaw_width_m=0.04,
        object_length_m=0.06,
        angle_deg=0.0,
        rect_points=np.array([[70, 50], [90, 50], [90, 70], [70, 70]], dtype=np.float32),
        short_edge_points=np.array([[80, 50], [80, 70]], dtype=np.float32),
        valid_depth_pixels=400,
        rejected_reason=None,
        mask=None,
    )


def _run_main_with_keys(
    keys: list[int],
    *,
    grasp_driver: _FakeGraspDriver | None,
    no_estop: bool = True,
) -> dict:
    key_queue = list(keys)
    statuses: list[str] = []
    exec_calls = [0]
    recover_calls = [0]
    mount_calls = [0]
    stiffen_calls = [0]
    arm_inst = _FakeArm()
    ctrl_inst = _FakeController()
    ctrl_inst.rebotarm = arm_inst
    if grasp_driver is not None:
        grasp_driver.bind_controller(ctrl_inst)
    arm_inst.get_state = lambda request_feedback=True: (
        np.append(ctrl_inst._q_target, 0.0),
        np.zeros(7, dtype=np.float64),
        np.zeros(7, dtype=np.float64),
    )

    fake_cfg = {
        "robot": {
            "repo_root": str(SDK_ROOT),
            "ready_pose": {"x": 0.25, "y": 0.0, "z": 0.35, "roll": 0.0, "pitch": 0.7, "yaw": 0.0},
            "gripper": {},
            "lift_path": str(Path(__file__).resolve().parents[3] / "config" / "rs_lift_path.json"),
            "rest_settle": {
                "still_deg": [5.0] * 6,
                "confirm_before_poweroff": False,
                "max_vel_rad_s": 1.0,
                "window_s": 0.1,
            },
        },
        "camera": {"type": "orbbec"},
        "yolo": {"model_name": "fake.pt", "device": "cpu", "conf": 0.25, "iou": 0.45},
        "grasp_pipeline": {
            "infer_every_live": 1,
            "grasp": {
                "approach_mode": "camera_ray",
                "measure_mode": "center_pixel",
                "pregrasp_offset_m": 0.08,
                "insertion_depth_m": 0.015,
                "depth_quantile": 0.75,
                "table_z_m": 0.0,
                "reobserve": {"enabled": False},
                "visual_servo": {"enabled": False},
                "pregrasp_adjust": {"enabled": False},
            },
        },
        "estop": {},
    }

    def _fake_render(color, _grasps, _best, status, **_kw):
        statuses.append(status)
        return color.copy()

    def _fake_wait_key(_ms: int = 1) -> int:
        if not key_queue:
            raise AssertionError("Key queue exhausted unexpectedly before loop exited")
        return key_queue.pop(0)

    def _fake_execute_grasp(*_a, **_kw) -> bool:
        exec_calls[0] += 1
        return True

    def _fake_recover(*_a, **_kw) -> bool:
        recover_calls[0] += 1
        return True

    def _fake_mount(*_a, **_kw):
        mount_calls[0] += 1
        return _FakeTeachSession(), np.zeros(6, dtype=np.float64), 0.0

    def _fake_stiffen(session, *_a, **_kw):
        if session is not None:
            stiffen_calls[0] += 1
            session.request_stiffen()
        return None, True

    stdout_buf = io.StringIO()
    orig_argv = list(sys.argv)
    try:
        sys.argv = ["main.py"] + (["--no-estop"] if no_estop else [])
        patches = [
            patch.object(cv2, "namedWindow", lambda *_a, **_kw: None),
            patch.object(cv2, "imshow", lambda *_a, **_kw: None),
            patch.object(cv2, "waitKey", _fake_wait_key),
            patch.object(cv2, "getWindowProperty", lambda *_a, **_kw: 1.0),
            patch.object(cv2, "destroyAllWindows", lambda: None),
            patch.object(main_mod, "load_config", lambda *_a, **_kw: fake_cfg),
            patch.object(main_mod, "make_camera", lambda *_a, **_kw: _FakeCam()),
            patch.object(main_mod, "load_yolo", lambda *_a, **_kw: (_FakeModel(), fake_cfg["yolo"])),
            patch.object(main_mod, "selected_arm_config", lambda *_a, **_kw: SimpleNamespace(controller_mode="mit")),
            patch.object(main_mod, "RebotArm", lambda *_a, **_kw: arm_inst),
            patch.object(main_mod, "RebotArmEndPose", lambda *_a, **_kw: ctrl_inst),
            patch.object(main_mod, "GraspDriver", lambda *_a, **_kw: grasp_driver),
            patch.object(main_mod, "load_hand_eye", lambda *_a, **_kw: (np.eye(4, dtype=np.float64), "eye_in_hand")),
            patch.object(main_mod, "_cam_to_base", lambda *_a, **_kw: np.eye(4, dtype=np.float64)),
            patch.object(main_mod, "_move_ready", lambda *_a, **_kw: None),
            patch.object(main_mod, "_wait_motion", lambda *_a, **_kw: None),
            patch.object(main_mod, "_mount_free_j1", _fake_mount),
            patch.object(main_mod, "_stiffen_j1_and_update_ready", _fake_stiffen),
            patch("utils.safe_exit.time.sleep", lambda *_a, **_kw: None),
            patch.object(main_mod, "estimate_grasps", lambda *_a, **_kw: [_make_fake_grasp()]),
            patch.object(main_mod, "_render_display", _fake_render),
            patch.object(main_mod, "_execute_grasp", _fake_execute_grasp),
            patch.object(main_mod, "_estop_recover", _fake_recover),
            patch.object(main_mod, "_trace_dump_normal", lambda *_a, **_kw: None),
            contextlib.redirect_stdout(stdout_buf),
        ]
        with contextlib.ExitStack() as stack:
            for cm in patches:
                stack.enter_context(cm)
            rc = main_mod.main()
    finally:
        sys.argv = orig_argv

    return {
        "rc": rc,
        "remaining_keys": key_queue,
        "statuses": statuses,
        "exec_calls": exec_calls[0],
        "recover_calls": recover_calls[0],
        "mount_calls": mount_calls[0],
        "stiffen_calls": stiffen_calls[0],
        "arm": arm_inst,
        "ctrl": ctrl_inst,
        "stdout": stdout_buf.getvalue(),
    }


def main() -> int:
    # 1. Legacy _q_key_action removed (single-key U=release, Q=quit)
    assert not hasattr(main_mod, "_q_key_action"), "_q_key_action should be removed"

    # 2. Sequence U -> G -> U -> Q (+ unconsumed sentinel):
    #    open_gripper called 2 times without exiting, G still executes grasp,
    #    single Q exits cleanly without consuming trailing sentinel.
    gd1 = _FakeGraspDriver()
    r1 = _run_main_with_keys([ord("u"), ord("g"), ord("U"), ord("q"), ord("x")], grasp_driver=gd1)
    assert r1["rc"] == 0
    assert gd1.open_calls == 2, f"expected 2 open_gripper calls, got {gd1.open_calls}"
    assert r1["exec_calls"] == 1
    assert r1["mount_calls"] == 2 and r1["stiffen_calls"] == 2
    assert r1["remaining_keys"] == [ord("x")], f"unexpected remaining keys: {r1['remaining_keys']}"
    assert gd1._arm.disable_calls == 0 and gd1._arm.enable_calls == 0
    assert any("U=release Q=quit" in s for s in r1["statuses"])
    assert all("Q=release QQ=quit" not in s and "Q again=quit" not in s for s in r1["statuses"])
    assert r1["stdout"].count("[U] 夹爪已松开，可继续 G 抓取或 Q 回家") == 2
    assert gd1.release_calls == 1 and r1["arm"].disconnect_calls == 1 and r1["ctrl"].end_calls == 0

    # 3. Single Q (+ unconsumed sentinel): exits immediately without extra open_gripper(),
    #    running shutdown release_gripper() + safe_exit disconnect() without controller.end().
    gd2 = _FakeGraspDriver()
    r2 = _run_main_with_keys([ord("Q"), ord("x")], grasp_driver=gd2)
    assert r2["rc"] == 0
    assert gd2.open_calls == 0, f"expected 0 open_gripper calls on single Q, got {gd2.open_calls}"
    assert r2["mount_calls"] == 1 and r2["stiffen_calls"] == 1
    assert r2["remaining_keys"] == [ord("x")], f"single Q should have exited cleanly: {r2['remaining_keys']}"
    assert gd2.release_calls == 1 and r2["arm"].disconnect_calls == 1 and r2["ctrl"].end_calls == 0

    # 4. Esc while j1_soft_active stiffens J1, then second Esc exits immediately without calling open_gripper
    gd3 = _FakeGraspDriver()
    r3 = _run_main_with_keys([27, 27, ord("q")], grasp_driver=gd3)
    assert r3["rc"] == 0
    assert gd3.open_calls == 0
    assert r3["stiffen_calls"] == 1
    assert r3["arm"].disconnect_calls == 1 and r3["ctrl"].end_calls == 0
    assert r3["remaining_keys"] == [ord("q")]

    # 5. EStopAbort during U (open_gripper) recovers cleanly and continues until Q
    gd4 = _FakeGraspDriver(estop_on_open=True)
    r4 = _run_main_with_keys([ord("u"), ord("q")], grasp_driver=gd4)
    assert r4["rc"] == 0
    assert gd4.open_calls == 1
    assert r4["recover_calls"] == 1
    assert r4["arm"].disconnect_calls == 1 and r4["ctrl"].end_calls == 0

    # 6. Kept _release_on_q helper handles grasp_driver=None safely
    buf_none = io.StringIO()
    with contextlib.redirect_stdout(buf_none):
        armed_none, nr_none = main_mod._release_on_q(
            None,
            estop_ctx=lambda _m: None,
            estop=None,
            controller=None,
            cam=None,
            window_name="",
            display_scale=0.5,
        )
    assert armed_none is True and nr_none is None
    assert "再按一次 Q=结束归位" in buf_none.getvalue()

    print("ALL U/Q RELEASE & EXIT OFFLINE CHECKS PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
