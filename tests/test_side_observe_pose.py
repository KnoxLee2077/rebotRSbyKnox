"""Offline tests for utils/base_frame_grasp.side_observe_pose_for (--side
oblique re-observation, 2026-11-21 task book).

Geometry checks need no hardware; reachability checks use the real RS URDF
+ official solve_ik on the same single-seed chain move_to_traj uses.

Run: python -m unittest tests/test_side_observe_pose.py
"""
import math
import sys
import types
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
GRASP = REPO / "reference" / "reBot-DevArm-Grasp"
SDK = REPO / "reference" / "reBotArm_control_py"
sys.path.insert(0, str(GRASP))

from utils.base_frame_grasp import (  # noqa: E402
    _poses_for_rotation,
    _tilted_rotation,
    make_controller_ik_check,
    observe_pose_for,
    side_observe_pose_for,
)
from utils.transforms import (  # noqa: E402
    canonicalize_parallel_gripper_tcp_rotation,
    pose6d_to_mat4,
)

try:
    import pinocchio as pin
    sys.path.insert(0, str(SDK))
    from reBotArm_control_py.kinematics.inverse_kinematics import (
        IKParams,
        pos_rot_to_se3,
        solve_ik,
    )
    _URDF = SDK / "urdf" / "RS" / "urdf" / "ReBot_Arm_RS.urdf"
    _HAS_IK = _URDF.exists()
except Exception:
    _HAS_IK = False

CAL_DIR = GRASP / "config" / "calibration" / "orbbec_gemini2"
T_HAND_EYE = np.load(str(CAL_DIR / "hand_eye.npz"))["T_result"].astype(np.float64)
AZ = math.radians(-45.0)        # ready-pose reach azimuth (test convention)
CAM_DIST_SIDE = 0.30            # default.yaml reobserve.side_cam_dist_m
CAM_DIST_TOP = 0.32             # default.yaml reobserve.cam_dist_m
TILT = 35.0                     # default.yaml reobserve.side_observe_tilt_deg


def target_at(reach, z=0.045, az=AZ):
    return np.array([reach * math.cos(az), reach * math.sin(az), z])


class GeometryTests(unittest.TestCase):
    """Pose construction invariants — no robot model needed."""

    def test_tilt_zero_falls_back_to_observe_pose_for(self):
        p = target_at(0.50)
        a = side_observe_pose_for(p, CAM_DIST_SIDE, T_HAND_EYE, 0.0)
        b = observe_pose_for(p, CAM_DIST_SIDE, T_HAND_EYE)
        np.testing.assert_allclose(a, b, atol=1e-12)
        # azimuth args at tilt=0 still degenerate to observe_pose_for
        c = side_observe_pose_for(
            p, CAM_DIST_SIDE, T_HAND_EYE, 0.0,
            approach_azimuth_rad=AZ + 0.4, azimuth_blend=0.5)
        np.testing.assert_allclose(b, c, atol=1e-12)

    def test_camera_axis_through_target_at_cam_dist(self):
        for reach, az in ((0.45, AZ), (0.60, AZ), (0.65, AZ), (0.50, math.radians(30.0))):
            p = target_at(reach, az=az)
            obs6d = side_observe_pose_for(p, CAM_DIST_SIDE, T_HAND_EYE, TILT)
            T_cam = pose6d_to_mat4(*obs6d) @ T_HAND_EYE
            cam_pos, cam_z = T_cam[:3, 3], T_cam[:3, 2]
            v = p - cam_pos
            dist = float(np.linalg.norm(v))
            self.assertAlmostEqual(dist, CAM_DIST_SIDE, places=6,
                                   msg=f"reach={reach}: cam-target dist")
            np.testing.assert_allclose(v / dist, cam_z, atol=1e-9,
                                       err_msg=f"reach={reach}: optical axis off target")
            # cam_z must point outward-radial and down at `tilt` from -Z
            want = np.array([math.sin(math.radians(TILT)) * math.cos(az),
                             math.sin(math.radians(TILT)) * math.sin(az),
                             -math.cos(math.radians(TILT))])
            np.testing.assert_allclose(cam_z, want, atol=1e-9)

    def test_tool_x_xy_has_no_tangent_component(self):
        """The in-plane roll must zero the azimuth-tangent part of the TCP
        tool_x XY projection (same alignment rule as observe_pose_for)."""
        for az in (AZ, math.radians(30.0), math.radians(120.0)):
            p = target_at(0.55, az=az)
            obs6d = side_observe_pose_for(p, CAM_DIST_SIDE, T_HAND_EYE, TILT)
            tool_x = pose6d_to_mat4(*obs6d)[:3, 0]
            tangent = np.array([-math.sin(az), math.cos(az)])
            self.assertAlmostEqual(float(np.dot(tool_x[:2], tangent)), 0.0,
                                   places=6, msg=f"az={math.degrees(az):.0f}")

    def test_small_tilt_continuity(self):
        """tilt->0 should converge to the straight-down observe pose."""
        p = target_at(0.50)
        ref = np.asarray(observe_pose_for(p, CAM_DIST_SIDE, T_HAND_EYE))
        near = np.asarray(side_observe_pose_for(p, CAM_DIST_SIDE, T_HAND_EYE, 0.5))
        self.assertLess(float(np.linalg.norm(near[:3] - ref[:3])), 0.010)


def _observe_azimuth(obs6d):
    """Horizontal azimuth the camera looks along (cam_z XY projection)."""
    cam_z = (pose6d_to_mat4(*obs6d) @ T_HAND_EYE)[:3, 2]
    return math.atan2(float(cam_z[1]), float(cam_z[0]))


def _ang_diff_t(a, b):
    return (a - b + math.pi) % (2.0 * math.pi) - math.pi


class AzimuthBlendTests(unittest.TestCase):
    """approach_azimuth_rad blend (2026-11-21 ready-preplan): the tilted
    observe's radial azimuth rotates azimuth_blend of the way toward the
    planned approach azimuth, clamped to +/-max_azimuth_offset_deg."""

    def test_no_azimuth_arg_is_pure_radial(self):
        for az in (AZ, math.radians(30.0), math.radians(120.0)):
            p = target_at(0.55, az=az)
            ref = side_observe_pose_for(p, CAM_DIST_SIDE, T_HAND_EYE, TILT)
            # no arg / None / blend=0 / non-finite -> bit-identical
            for kw in ({},
                       dict(approach_azimuth_rad=None),
                       dict(approach_azimuth_rad=az + 0.5,
                            azimuth_blend=0.0),
                       dict(approach_azimuth_rad=float("nan"),
                            azimuth_blend=0.5)):
                out = side_observe_pose_for(
                    p, CAM_DIST_SIDE, T_HAND_EYE, TILT, **kw)
                np.testing.assert_allclose(ref, out, atol=1e-12,
                                           err_msg=f"az={az} kw={kw}")

    def test_blend_halfway_toward_approach(self):
        az = AZ
        p = target_at(0.50, az=az)
        psi = az + math.radians(30.0)          # approach 30deg off radial
        obs = side_observe_pose_for(
            p, CAM_DIST_SIDE, T_HAND_EYE, TILT,
            approach_azimuth_rad=psi, azimuth_blend=0.5)
        # horizontal view azimuth rotated exactly half way (+15deg)
        self.assertAlmostEqual(
            _ang_diff_t(_observe_azimuth(obs), az),
            math.radians(15.0), places=9)
        T_cam = pose6d_to_mat4(*obs) @ T_HAND_EYE
        # still aims at the object from cam_dist away
        v = p - T_cam[:3, 3]
        np.testing.assert_allclose(
            v / np.linalg.norm(v), T_cam[:3, 2], atol=1e-9)
        self.assertAlmostEqual(float(np.linalg.norm(v)), CAM_DIST_SIDE,
                               places=9)
        # tilt from -Z unchanged at 35deg
        self.assertAlmostEqual(float(np.dot(T_cam[:3, 2], [0, 0, -1])),
                               math.cos(math.radians(TILT)), places=9)

    def test_azimuth_offset_clamped(self):
        az = AZ
        p = target_at(0.50, az=az)
        for sign, want in ((+1, 35.0), (-1, -35.0)):
            obs = side_observe_pose_for(
                p, CAM_DIST_SIDE, T_HAND_EYE, TILT,
                approach_azimuth_rad=az + sign * math.radians(80.0),
                azimuth_blend=0.5, max_azimuth_offset_deg=35.0)
            # blend 0.5 * 80 = 40deg raw -> clamped to the 35deg cap
            self.assertAlmostEqual(
                _ang_diff_t(_observe_azimuth(obs), az),
                math.radians(want), places=9,
                msg=f"sign={sign}")

    def test_wrap_around_azimuth(self):
        """Blend must use the wrapped angle diff (approach across +/-pi
        rotates the short way, not the long way around)."""
        az = math.radians(170.0)
        p = target_at(0.50, az=az)
        psi = az - math.radians(40.0) + 2.0 * math.pi   # -40deg wrapped
        obs = side_observe_pose_for(
            p, CAM_DIST_SIDE, T_HAND_EYE, TILT,
            approach_azimuth_rad=psi, azimuth_blend=0.5)
        self.assertAlmostEqual(
            _ang_diff_t(_observe_azimuth(obs), az),
            math.radians(-20.0), places=9)


def _ik_chain():
    model = pin.buildModelFromUrdf(str(_URDF))
    data = model.createData()
    fid = model.getFrameId("gripper_end")
    params = IKParams(max_iter=200, tolerance=1e-4, step_size=0.5, damping=1e-6)
    ns = types.SimpleNamespace(
        _model=model, _data=data, _end_frame_id=fid, _n=6, _ik_solver_params=params)
    ik = make_controller_ik_check(ns)
    T_ready = pos_rot_to_se3(
        np.array([0.212132, -0.212132, 0.3]), roll=0.0, pitch=0.7, yaw=-math.pi / 4)
    r = solve_ik(model, data, fid, T_ready, np.zeros(6), params, controlled_joints=6)
    assert r.success, "ready-pose IK failed — test setup broken"
    return ik, np.asarray(r.q[:6])


def _side_pregrasp_T(target, tilt_deg=75.0, azimuth=None):
    """Synthetic tilt-75 param-sweep-style pregrasp (same construction as
    iter_param_candidates: _tilted_rotation + canonicalize + _poses_for_rotation).
    `azimuth` overrides the default base->object radial approach azimuth."""
    az = (math.atan2(float(target[1]), float(target[0]))
          if azimuth is None else float(azimuth))
    oxy = np.array([-math.sin(az), math.cos(az), 0.0])
    R = canonicalize_parallel_gripper_tcp_rotation(
        _tilted_rotation(oxy, math.radians(tilt_deg), az))
    _, T_p, _, _, _, _ = _poses_for_rotation(
        R, target,
        pregrasp_offset_m=0.08,
        insertion_depth_m=0.026,
        z_floor_m=0.017,
        fingertip_beyond_tcp_m=0.005,
        finger_half_thickness_m=0.008)
    return T_p


@unittest.skipUnless(_HAS_IK, "pinocchio or RS URDF unavailable")
class ObserveReachabilityTests(unittest.TestCase):
    """The task book's failure mode: straight-down observe runs out of wrist
    margin past r~0.56m (observe_ik_failed 8/20) and sits ~289deg of joint
    travel away from the side pregrasp."""

    @classmethod
    def setUpClass(cls):
        ik, cls.q_ready = _ik_chain()
        cls.ik = staticmethod(ik)   # avoid instance binding of the closure

    def test_observe_ik_solvable_at_full_reach(self):
        for reach in (0.45, 0.56, 0.60, 0.65):
            p = target_at(reach)
            obs6d = side_observe_pose_for(p, CAM_DIST_SIDE, T_HAND_EYE, TILT)
            q = self.ik(pose6d_to_mat4(*obs6d), self.q_ready)
            self.assertIsNotNone(
                q, f"reach={reach}: tilted observe IK failed "
                   f"({self.ik.last_reason})")

    def test_observe_to_pregrasp_joint_distance_reduced(self):
        """sum|q_pre - q_observe| for the tilted observe must be well below
        the straight-down one (measured ~290deg -> ~40-80deg on the URDF).
        Pregrasp per reach = closest of the t60..t75 candidates the pool can
        actually reach (t75 itself is unreachable below r~0.56)."""
        for reach in (0.45, 0.50, 0.56, 0.60, 0.65):
            p = target_at(reach)
            dist = {}
            for name, obs6d in (
                    ("tilt35", side_observe_pose_for(p, CAM_DIST_SIDE, T_HAND_EYE, TILT)),
                    ("vert", observe_pose_for(p, CAM_DIST_TOP, T_HAND_EYE))):
                q_obs = self.ik(pose6d_to_mat4(*obs6d), self.q_ready)
                if q_obs is None:
                    # the straight-down observe running out of wrist margin at
                    # far reach IS the documented failure this pose fixes —
                    # record it, don't fail the comparison on it
                    dist[name] = None
                    continue
                best = None
                for pt in (60.0, 65.0, 70.0, 75.0):
                    q_pre = self.ik(_side_pregrasp_T(p, tilt_deg=pt), np.asarray(q_obs))
                    if q_pre is not None:
                        d = float(np.degrees(np.sum(np.abs(q_pre - q_obs))))
                        if best is None or d < best:
                            best = d
                self.assertIsNotNone(best, f"{name}: no reachable pregrasp at r={reach}")
                dist[name] = best
            self.assertIsNotNone(dist["tilt35"], f"tilt35 observe IK failed at r={reach}")
            vert_txt = f"{dist['vert']:.0f} deg" if dist["vert"] is not None else "IK-FAILED"
            print(f"[observe->pregrasp] r={reach}: "
                  f"tilt35 {dist['tilt35']:.0f} deg vs vert {vert_txt}")
            if dist["vert"] is not None:
                self.assertLess(dist["tilt35"], dist["vert"],
                                f"r={reach}: tilted observe no closer to pregrasp")
            self.assertLess(dist["tilt35"], 120.0,
                            f"r={reach}: tilted observe still {dist['tilt35']:.0f} deg away")

    def test_170318_oblique_block_azimuth_blend(self):
        """Real 170318 cell: obj=(0.448,-0.244,0.038), radial az -28.6deg,
        winning param approach azimuth -62.0deg. Blending the observe
        azimuth 50% toward the planned approach must cut observe->pregrasp
        joint travel far below the pure-radial ~221deg route."""
        p = np.array([0.448, -0.244, 0.038])
        az_radial = math.atan2(p[1], p[0])
        psi_win = math.radians(-62.0)
        T_pre = _side_pregrasp_T(p, tilt_deg=75.0, azimuth=psi_win)

        obs_radial = side_observe_pose_for(
            p, CAM_DIST_SIDE, T_HAND_EYE, TILT)
        obs_blend = side_observe_pose_for(
            p, CAM_DIST_SIDE, T_HAND_EYE, TILT,
            approach_azimuth_rad=psi_win, azimuth_blend=0.5)
        # blended azimuth sits exactly halfway between radial and approach
        # (33.4deg diff * 0.5 = 16.7deg, inside the +-35deg cap)
        self.assertAlmostEqual(
            _ang_diff_t(_observe_azimuth(obs_blend), az_radial),
            _ang_diff_t(psi_win, az_radial) * 0.5, places=9)

        def _travel(obs6d):
            q_obs = self.ik(pose6d_to_mat4(*obs6d), self.q_ready)
            self.assertIsNotNone(q_obs, "observe IK failed")
            q_pre = self.ik(T_pre, np.asarray(q_obs))
            self.assertIsNotNone(q_pre, "pregrasp IK failed")
            return float(np.degrees(np.sum(np.abs(q_pre - q_obs))))

        d_radial, d_blend = _travel(obs_radial), _travel(obs_blend)
        print(f"[170318] observe->pregrasp travel: radial {d_radial:.0f} deg "
              f"vs blended {d_blend:.0f} deg")
        self.assertGreater(d_radial, 210.0)
        self.assertLess(d_blend, 160.0)
        self.assertLess(d_blend, d_radial - 60.0,
                        "blend did not meaningfully shorten the route")


if __name__ == "__main__":
    unittest.main()
