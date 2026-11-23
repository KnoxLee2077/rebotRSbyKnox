"""Offline tests for reBot-DevArm-Grasp scripts/main.py --stop (fake arm, no hardware).

Run: python -m unittest tests/test_grasp_main_stop.py
"""

import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

GRASP_ROOT = Path(__file__).resolve().parents[1] / "reference" / "reBot-DevArm-Grasp"
spec = importlib.util.spec_from_file_location("grasp_main", GRASP_ROOT / "scripts" / "main.py")
main = importlib.util.module_from_spec(spec)
spec.loader.exec_module(main)
sys.path.insert(0, str(GRASP_ROOT))
from utils import grasp_flow  # noqa: E402
from utils.transforms import pose6d_to_mat4  # noqa: E402

try:
    from reBotArm_control_py.kinematics.inverse_kinematics import IKParams  # noqa: F401
    from reBotArm_control_py.kinematics.robot_model import get_end_effector_frame, load_robot_model  # noqa: F401
    _HAS_IK = True
except Exception:
    _HAS_IK = False

READY = {"x": 0.21, "y": -0.21, "z": 0.3, "roll": 0.0, "pitch": 0.7, "yaw": -0.785, "duration": 3.0}
GRASP = (0.30, -0.20, 0.02, 0.0, 1.2, -0.6)
PRE = (0.28, -0.19, 0.09, 0.0, 1.2, -0.6)


class FakeController:
    def __init__(self, q_meas=None, fail_moves=()):
        self.calls = []
        self.fail_moves = set(fail_moves)  # 0-based move_to_traj indices that return False
        self._send_thread = None
        self._q_target = np.zeros(6)
        self.rebotarm = mock.Mock()
        q = np.zeros(7) if q_meas is None else q_meas
        self.rebotarm.get_state.return_value = (q, np.zeros(7), np.zeros(7))

    def move_to_traj(self, x, y, z, roll=0.0, pitch=0.0, yaw=0.0, duration=2.0):
        idx = sum(1 for c in self.calls if c[0] == "move")
        self.calls.append(("move", (x, y, z, roll, pitch, yaw)))
        return idx not in self.fail_moves


class FakeDriver:
    def __init__(self, log, T_actual=None):
        self.log = log
        self.T_actual = np.eye(4) if T_actual is None else T_actual

    def open_gripper(self):
        self.log.append(("open",))

    def release_gripper(self):
        self.log.append(("release",))

    def grasp(self):
        self.log.append(("close",))
        return True

    def rest_gripper(self):
        self.log.append(("rest",))

    def get_tcp_pose(self):
        return self.T_actual


def run(stop_hook, grasp6d=GRASP, pre6d=PRE, **kw):
    ctrl = FakeController()
    drv = FakeDriver(ctrl.calls)
    with mock.patch.object(main, "_wait_motion"):
        ok = main._execute_grasp(ctrl, drv, grasp6d, pre6d, READY, dry_run=False, stop_hook=stop_hook, **kw)
    return ok, ctrl.calls


class ExecuteGraspStopTests(unittest.TestCase):
    def test_stop_holds_open_and_never_closes(self):
        seen = []
        ctrl = FakeController()
        calls = ctrl.calls

        def hook(g, p):
            seen.append((g, p))
            calls.append(("hook",))

        with mock.patch.object(main, "_wait_motion"):
            ok = main._execute_grasp(ctrl, FakeDriver(calls), GRASP, PRE, READY, dry_run=False, stop_hook=hook)
        self.assertFalse(ok)
        self.assertNotIn(("close",), calls)
        kinds = [c[0] for c in calls]
        # "rest" at the end: jaw parks near-closed after returning ready —
        # that is NOT a grasp/close, just the idle park position.
        self.assertEqual(kinds, ["open", "move", "move", "hook", "move", "move", "rest"])
        self.assertEqual(calls[1][1], PRE)
        self.assertEqual(calls[2][1], GRASP)
        self.assertEqual(calls[4][1], PRE, "must back out along approach before ready")
        self.assertAlmostEqual(calls[5][1][0], READY["x"])
        self.assertEqual(seen, [(GRASP, PRE)])

    def test_without_stop_closes(self):
        ok, calls = run(None)
        self.assertTrue(ok)
        self.assertIn(("close",), calls)

    def test_hook_receives_corrected_pose(self):
        seen = []
        high = (0.30, -0.20, 0.50, 0.3, 0.2, 0.1)
        run(lambda g, p: seen.append((g, p)), grasp6d=high, pre6d=high, table_z_m=0.0, pregrasp_offset_m=0.08)
        g, p = seen[0]
        self.assertAlmostEqual(g[2], 0.0)
        self.assertAlmostEqual(p[2], 0.08)
        self.assertEqual(g[3:], (READY["roll"], READY["pitch"], READY["yaw"]))

    def test_dry_run_skips_hook(self):
        hook = mock.Mock()
        ctrl = FakeController()
        main._execute_grasp(ctrl, FakeDriver(ctrl.calls), GRASP, PRE, READY, dry_run=True, stop_hook=hook)
        hook.assert_not_called()
        self.assertEqual(ctrl.calls, [])


class TrackingReportTests(unittest.TestCase):
    def test_zero_error(self):
        r = main._tracking_report(GRASP, pose6d_to_mat4(*GRASP))
        self.assertAlmostEqual(r["err_norm_mm"], 0.0, places=6)
        self.assertAlmostEqual(r["rot_err_deg"], 0.0, places=4)
        self.assertAlmostEqual(r["reach_xy_m"], float(np.hypot(0.30, -0.20)))

    def test_known_offset(self):
        T = pose6d_to_mat4(*GRASP)
        T[:3, 3] += [0.004, 0.0, -0.003]
        r = main._tracking_report(GRASP, T)
        np.testing.assert_allclose(r["err_xyz_mm"], [4.0, 0.0, -3.0], atol=1e-6)
        self.assertAlmostEqual(r["err_norm_mm"], 5.0, places=6)


class StopInspectionTests(unittest.TestCase):
    def _run(self, keys):
        cam = mock.Mock()
        cam.get_frame.return_value = (np.zeros((72, 128, 3), np.uint8), np.zeros((72, 128), np.uint16))
        ctrl = FakeController(q_meas=np.array([0.01, 0, 0, 0, 0, 0, 0.5]))
        T = pose6d_to_mat4(*GRASP)
        T[2, 3] -= 0.006
        record = {"K": np.eye(3)}
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(main.time, "sleep"), \
                mock.patch.object(main.cv2, "imshow"), \
                mock.patch.object(main.cv2, "waitKey", side_effect=keys), \
                mock.patch.object(main.cv2, "getWindowProperty", return_value=1.0):
            out = Path(tmp) / "run"
            main._stop_inspection(cam, ctrl, FakeDriver([], T), "w", 0.5, record, out, GRASP, PRE)
            info = json.loads((out / "info.json").read_text(encoding="utf-8"))
            self.assertTrue((out / "at_grasp.jpg").is_file())
        return record, info

    def test_continue_key_returns_without_quit(self):
        record, info = self._run([255, 255, ord("c")])
        self.assertNotIn("quit", record)
        self.assertAlmostEqual(info["tracking"]["err_xyz_mm"][2], -6.0, places=6)
        self.assertAlmostEqual(info["q_err_deg"][0], np.degrees(0.01), places=6)
        self.assertEqual(len(info["q_meas_rad"]), 6)

    def test_quit_key_sets_flag(self):
        record, _ = self._run([ord("q")])
        self.assertTrue(record["quit"])

    def test_reobserve_record_with_objects_is_json_safe(self):
        """Regression (2026-11-18 --side --stop run): _reobserve's record
        carries GraspPose/ndarray/YOLO-Results — info.json crashed with
        TypeError. The stored copy must drop the raw fields and keep a
        compact best summary; the live record stays untouched."""
        from utils.ordinary_grasp import GraspPose
        g = GraspPose(
            class_name="block", conf=0.9, bbox_xyxy=(0, 0, 4, 4),
            center_px=(2, 2), position=np.zeros(3), rotation=np.eye(3),
            tcp_rotation=np.eye(3), jaw_width_m=0.03, object_length_m=0.06,
            angle_deg=0.0, rect_points=np.zeros((4, 2)),
            short_edge_points=np.zeros((2, 2)), valid_depth_pixels=10)
        rec = {
            "used": True, "observe6d": (0.1,) * 6, "best": g, "grasps": [g],
            "results": object(), "color": np.zeros((4, 4, 3), np.uint8),
            "depth": np.zeros((4, 4), np.uint16), "T_cam2base": np.eye(4),
            "reassoc_px": 1.5,
        }
        pub = main._reobserve_public(rec)
        self.assertNotIn("color", pub)
        self.assertNotIn("depth", pub)
        self.assertNotIn("results", pub)
        self.assertNotIn("grasps", pub)
        self.assertEqual(pub["best"]["class_name"], "block")
        self.assertEqual(pub["n_grasps"], 1)
        self.assertIs(rec["best"], g, "live record must keep the objects")
        json.dumps(main._to_jsonable({"reobserve": pub}))

    def test_to_jsonable_unknown_object_degrades_to_str(self):
        class Weird:
            pass
        out = main._to_jsonable({"w": Weird(), "n": 3, "b": True, "z": None})
        self.assertIsInstance(out["w"], str)
        self.assertEqual(out["n"], 3)
        self.assertIs(out["b"], True)
        self.assertIsNone(out["z"])
        json.dumps(out)


READY6 = (READY["x"], READY["y"], READY["z"], READY["roll"], READY["pitch"], READY["yaw"])
LIFT = (0.30, -0.20, 0.10, 0.0, 1.2, -0.6)
PLACE = (0.30, -0.20, 0.02, 0.0, 1.2, -0.6)


class TeachCarryPlaceTests(unittest.TestCase):
    """1st Q carries the gripped block to ready (lift along tool-x, then
    _move_ready); 2nd Q/C puts it back at the close pose and opens."""

    def _cam(self):
        cam = mock.Mock()
        cam.get_frame.return_value = (np.zeros((72, 128, 3), np.uint8), np.zeros((72, 128), np.uint16))
        return cam

    def test_carry_lifts_then_moves_ready(self):
        ctrl = FakeController()
        with mock.patch.object(main, "_wait_motion"):
            ok = main._teach_carry_to_ready(ctrl, READY, LIFT)
        self.assertTrue(ok)
        self.assertEqual(ctrl.calls, [("move", LIFT), ("move", READY6)])
        # every logged call is a move — the gripper is never touched
        self.assertTrue(all(c[0] == "move" for c in ctrl.calls))

    def test_carry_lift_ik_failure_stays_at_grasp(self):
        ctrl = FakeController(fail_moves={0})
        with mock.patch.object(main, "_wait_motion"):
            ok = main._teach_carry_to_ready(ctrl, READY, LIFT)
        self.assertFalse(ok)
        self.assertEqual(ctrl.calls, [("move", LIFT)], "ready must never be commanded")

    def test_release_carried_drives_lift_place_then_opens(self):
        ctrl = FakeController()
        drv = FakeDriver(ctrl.calls)
        record = {"teach": {}}
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(main, "_wait_motion"):
            ok = main._teach_release(self._cam(), ctrl, drv, Path(tmp), record, PLACE, LIFT, True)
        self.assertTrue(ok)
        self.assertEqual([c[0] for c in ctrl.calls], ["move", "move", "open"])
        self.assertEqual(ctrl.calls[0][1], LIFT)
        self.assertEqual(ctrl.calls[1][1], PLACE)
        self.assertNotIn(("release",), ctrl.calls, "release_gripper would re-clamp the block")
        place = record["teach"]["place"]
        self.assertTrue(place["released"])
        self.assertTrue(place["carried"])
        self.assertEqual(place["photo"], "released.jpg")

    def test_release_place_ik_failure_keeps_block(self):
        ctrl = FakeController(fail_moves={1})  # lift-back ok, descend to place fails
        drv = FakeDriver(ctrl.calls)
        record = {"teach": {}}
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(main, "_wait_motion"):
            ok = main._teach_release(self._cam(), ctrl, drv, Path(tmp), record, PLACE, LIFT, True)
        self.assertFalse(ok)
        self.assertNotIn(("open",), ctrl.calls)
        self.assertNotIn("place", record["teach"])

    def test_release_not_carried_opens_in_place(self):
        ctrl = FakeController()
        drv = FakeDriver(ctrl.calls)
        record = {"teach": {}}
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(main, "_wait_motion"):
            ok = main._teach_release(self._cam(), ctrl, drv, Path(tmp), record, PLACE, LIFT, False)
        self.assertTrue(ok)
        self.assertEqual(ctrl.calls, [("open",)])
        self.assertTrue(record["teach"]["place"]["released"])

    def test_lift6d_is_tool_x_backout_above_close_pose(self):
        # caller formula: lift = place backed out along tool-x; with tool-x
        # straight down (pitch = +pi/2) the lift is straight up by the offset.
        close = (0.30, -0.20, 0.02, 0.0, np.pi / 2, 0.0)
        lift = main._teach_retreat6d(pose6d_to_mat4(*close), 0.08)
        self.assertAlmostEqual(lift[0], close[0], places=6)
        self.assertAlmostEqual(lift[1], close[1], places=6)
        self.assertAlmostEqual(lift[2], 0.10, places=6)

    def test_release_none_lift_opens_in_place(self):
        # lift IK found nothing: place-back still opens in place and records
        # lift6d=None without crashing.
        ctrl = FakeController()
        drv = FakeDriver(ctrl.calls)
        record = {"teach": {}}
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(main, "_wait_motion"):
            ok = main._teach_release(self._cam(), ctrl, drv, Path(tmp), record, PLACE, None, False)
        self.assertTrue(ok)
        self.assertEqual(ctrl.calls, [("open",)])
        self.assertIsNone(record["teach"]["place"]["lift6d"])
        self.assertTrue(record["teach"]["place"]["released"])


class FeasibleLiftTests(unittest.TestCase):
    def test_picks_largest_ik_ok_dz(self):
        z0 = PLACE[2]
        attempts = []

        def check(T, q):
            attempts.append(round(T[2, 3] - z0, 6))
            return np.zeros(6) if T[2, 3] <= z0 + 0.04 + 1e-9 else None

        out = main._feasible_lift6d(check, np.zeros(6), PLACE, 0.08)
        self.assertAlmostEqual(out[2], z0 + 0.04, places=6)
        self.assertEqual(out[:2], PLACE[:2])
        self.assertEqual(out[3:], PLACE[3:])
        self.assertEqual(attempts, [0.08, 0.07, 0.06, 0.05, 0.04])

    def test_all_fail_returns_none(self):
        attempts = []

        def check(T, q):
            attempts.append(round(T[2, 3] - PLACE[2], 6))
            return None

        out = main._feasible_lift6d(check, np.zeros(6), PLACE, 0.08)
        self.assertIsNone(out)
        self.assertEqual(len(attempts), 7)
        self.assertAlmostEqual(attempts[-1], 0.02, places=6)

    @unittest.skipUnless(_HAS_IK, "pinocchio / reBotArm_control_py not importable")
    def test_real_model_straight_down_grasp(self):
        # Logged close pose (run 20261110-191013): tool-x straight down, so
        # the fixed 8 cm tool-x back-out jams J4 at its -90 deg limit. With
        # the 5 deg margin only a 4 cm straight-up lift is feasible.
        ns = types.SimpleNamespace(
            _model=load_robot_model(),
            _n=6,
            _ik_solver_params=IKParams(max_iter=200, tolerance=1e-4, step_size=0.5, damping=1e-6),
        )
        ns._data = ns._model.createData()
        ns._end_frame_id = ns._model.getFrameId(get_end_effector_frame())
        check = main.make_controller_ik_check(ns, min_joint_margin_rad=np.radians(5.0))
        q_seed = np.radians([43.5, 137.8, 120.0, -72.7, 2.6, -46.4])
        place = (0.32027925275614827, -0.290968306161668, 0.014050800264860386,
                 2.551917883408576, 1.5252685356245845, 0.9824314396381687)
        out = main._feasible_lift6d(check, q_seed, place, 0.08)
        self.assertIsNotNone(out)
        self.assertAlmostEqual(out[2] - place[2], 0.04, places=6)


class StopRetreatFallbackTests(unittest.TestCase):
    def test_retreat_failure_falls_back_to_straight_up_lift(self):
        # move idx: 0=pregrasp, 1=grasp, 2=retreat(fails), 3=lift, 4=ready
        ctrl = FakeController(fail_moves={2})
        drv = FakeDriver(ctrl.calls, T_actual=pose6d_to_mat4(*PLACE))

        def hook(g, p):
            ctrl.calls.append(("hook",))
            return PRE

        def check(T, q):
            return np.zeros(6) if T[2, 3] <= PLACE[2] + 0.03 + 1e-9 else None

        with mock.patch.object(main, "_wait_motion"), \
                mock.patch.object(grasp_flow, "_lift_ik_check", return_value=(check, np.zeros(6))):
            ok = main._execute_grasp(ctrl, drv, GRASP, PRE, READY, dry_run=False, stop_hook=hook)
        self.assertFalse(ok)
        self.assertEqual([c[0] for c in ctrl.calls],
                         ["open", "move", "move", "hook", "move", "move", "move", "rest"])
        moves = [c[1] for c in ctrl.calls if c[0] == "move"]
        self.assertEqual(moves[2], PRE, "the failed retreat is still commanded first")
        self.assertAlmostEqual(moves[3][0], PLACE[0], places=6)
        self.assertAlmostEqual(moves[3][1], PLACE[1], places=6)
        self.assertAlmostEqual(moves[3][2], PLACE[2] + 0.03, places=6)
        self.assertEqual(moves[4], READY6)


if __name__ == "__main__":
    unittest.main()
