"""Offline tests for 20261128-01 fused launch profile.

Bare ``scripts/main.py`` now defaults to the multi-IK scored selection
(``attitude_select.presets.auto``) on the double-C++ fast chain; ``--legacy``
is the bit-for-bit escape hatch and ``--IK`` keeps its independent flow.
Also covers ``apply_side_preset(preset=...)``, the auto top-winner fallback
semantics in ``select_attitude_grasp``, and the top fast-chain dispatch in
``execute_planned_grasp_stage``. Pure offline mocks — zero hardware.

Run: python -m pytest tests/test_fused_launch.py
"""

import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
_DEVARM = _REPO / "reference" / "reBot-DevArm-Grasp"
sys.path.insert(0, str(_DEVARM))

import scripts.main as main_mod  # noqa: E402
from utils import attitude_candidates as ac  # noqa: E402
from utils import side_session  # noqa: E402
from utils.attitude_candidates import (  # noqa: E402
    AttitudeCandidate,
    AttitudeConfig,
    CandidateResult,
    apply_side_preset,
    parse_attitude_config,
    select_attitude_grasp,
)

W_AUTO = {
    "tilt_pref": 0.6, "wrist_twist": 0.3, "branch": 0.2, "path": 0.2,
    "margin_pen": 0.3, "sing_pen": 0.3, "clear_pen": 0.2,
    "opening_pen": 0.90, "radial_align": -0.25,
}


class FusedLaunchParseTests(unittest.TestCase):
    """T1: parse_args launch-profile contract."""

    def test_default_fused_profile(self):
        a = main_mod.parse_args([])
        self.assertTrue(a.side)
        self.assertEqual(a.side_preset, "auto")
        self.assertEqual(a.side_mode, "continuous_retarget")
        self.assertEqual(a.rt_backend, "cpp")
        self.assertEqual(a.planner_backend, "cpp")
        self.assertEqual(a.cam_res, "848x480@60")
        self.assertEqual(a.cam_align, "hw")
        self.assertTrue(a.cam_sync)
        self.assertTrue(a.cpp_vision)
        self.assertFalse(a.observe_log)
        self.assertFalse(a.legacy)

    def test_log_does_not_enable_observe_log(self):
        a = main_mod.parse_args(["--log"])
        self.assertTrue(a.log)
        self.assertFalse(a.observe_log)
        self.assertTrue(a.side)
        self.assertEqual(a.side_preset, "auto")
        a2 = main_mod.parse_args(["--log", "--observe-log"])
        self.assertTrue(a2.observe_log)

    def test_legacy_restores_baseline(self):
        a = main_mod.parse_args(["--legacy"])
        self.assertFalse(a.side)
        self.assertIsNone(a.side_mode)
        self.assertIsNone(a.rt_backend)
        self.assertIsNone(a.planner_backend)
        self.assertFalse(a.cpp_vision)
        self.assertFalse(a.cam_sync)
        self.assertIsNone(a.cam_res)
        self.assertIsNone(a.cam_align)
        self.assertFalse(a.observe_log)
        # legacy --fast keeps the old expansion incl. the --log coupling and
        # the missing---side error downstream (side stays False here).
        a_f = main_mod.parse_args(["--legacy", "--fast", "--log"])
        self.assertEqual(a_f.side_mode, "continuous_retarget")
        self.assertTrue(a_f.rt_backend == "cpp" and a_f.planner_backend == "cpp")
        self.assertTrue(a_f.observe_log)
        self.assertFalse(a_f.side)

    def test_explicit_side_prefers_prefer_side(self):
        a = main_mod.parse_args(["--side"])
        self.assertTrue(a.side)
        self.assertEqual(a.side_preset, "prefer_side")
        self.assertEqual(a.side_mode, "continuous_retarget")
        self.assertTrue(a.cpp_vision)
        self.assertFalse(a.observe_log)

    def test_ik_flag_rejected_exit2(self):
        with self.assertRaises(SystemExit) as cm:
            main_mod.parse_args(["--IK"])
        self.assertEqual(cm.exception.code, 2)

    def test_side_bias_requires_explicit_side(self):
        with self.assertRaises(SystemExit) as cm:
            main_mod.parse_args(["--side-bias", "2.0"])
        self.assertEqual(cm.exception.code, 2)
        a = main_mod.parse_args(["--side", "--side-bias", "2.0"])
        self.assertEqual(a.side_preset, "prefer_side")


class AutoPresetTests(unittest.TestCase):
    """T2/T4: apply_side_preset(preset='auto') + AttitudeConfig fields."""

    def _grasp_cfg(self):
        w = {k: 0.1 for k in ac.WEIGHT_KEYS}
        return {"attitude_select": {
            "mode": "legacy",
            "weights": dict(w),
            "presets": {"auto": dict(W_AUTO), "prefer_side": dict(w)},
            "finger_half_thickness_m": 0.008,
        }}

    def test_auto_preset_arms_top_fast_exec(self):
        gcfg = self._grasp_cfg()
        apply_side_preset(gcfg, preset="auto")
        asel = gcfg["attitude_select"]
        self.assertEqual(asel["mode"], "scored")
        self.assertEqual(asel["active_preset"], "auto")
        self.assertIs(asel["top_fast_exec"], True)
        self.assertEqual(asel["weights"], W_AUTO)
        parsed = parse_attitude_config(gcfg)
        self.assertEqual(parsed.active_preset, "auto")
        self.assertIs(parsed.top_fast_exec, True)
        self.assertEqual(parsed.mode, "scored")

    def test_prefer_side_default_keeps_top_fast_exec_off(self):
        gcfg = self._grasp_cfg()
        apply_side_preset(gcfg)  # default preset="prefer_side"
        asel = gcfg["attitude_select"]
        self.assertEqual(asel["active_preset"], "prefer_side")
        self.assertNotIn("top_fast_exec", asel)
        parsed = parse_attitude_config(gcfg)
        self.assertEqual(parsed.active_preset, "prefer_side")
        self.assertIs(parsed.top_fast_exec, False)

    def test_missing_auto_preset_raises_with_name(self):
        gcfg = self._grasp_cfg()
        del gcfg["attitude_select"]["presets"]["auto"]
        with self.assertRaises(ValueError) as cm:
            apply_side_preset(gcfg, preset="auto")
        self.assertIn("auto", str(cm.exception))
        # failed apply leaves the block untouched (zero residue)
        self.assertEqual(gcfg["attitude_select"]["mode"], "legacy")
        self.assertNotIn("active_preset", gcfg["attitude_select"])

    def test_real_yaml_auto_preset_parses(self):
        from utils.camera_utils import load_config
        cfg = load_config(_DEVARM / "config" / "default.yaml")
        gcfg = cfg["grasp_pipeline"]["grasp"]
        apply_side_preset(gcfg, preset="auto")
        parsed = parse_attitude_config(gcfg)
        self.assertEqual(parsed.active_preset, "auto")
        self.assertIs(parsed.top_fast_exec, True)
        self.assertEqual(set(parsed.weights), set(ac.WEIGHT_KEYS))


def _cand(family, tilt_deg):
    T = np.eye(4)
    T[:3, 3] = [0.3, 0.0, 0.05]
    return AttitudeCandidate(
        source="param", source_kind="param", variant_key=f"{family}_k",
        order=0, family=family, tilt_deg=tilt_deg,
        heading_offset_deg=0.0, open_axis="short", dir_label="outward",
        T_grasp=T.copy(), T_pre=T.copy(), prior_q=None,
        pregrasp_offset_m=0.06, pre_min_m=0.04, pose_info={})


def _result(cand, feasible=True, score=0.1):
    return CandidateResult(
        cand=cand, feasible=feasible, score=score,
        q_g=np.zeros(6), T_pre_used=np.eye(4),
        pregrasp_offset_used_m=0.06, finger_low_m=0.01,
        terms={"tilt_pref": 0.1})


def _run_select(att_cfg, side):
    """Drive select_attitude_grasp with the pool/validation/winner seams
    mocked: only a feasible TOP candidate survives -> exercises the
    active_preset fallback decision block."""
    g6 = (0.3, 0.0, 0.05, 0.0, 0.0, 0.0)
    p6 = (0.3, 0.0, 0.10, 0.0, 0.0, 0.0)
    info = {"object_top_xyz_m": [0.3, 0.0, 0.05], "rejected": None}
    cand_top = _cand("top", 0.0)
    cand_side = _cand("side", 70.0)
    res_top = _result(cand_top, True, 0.1)
    res_side = _result(cand_side, False, None)
    logs: list[str] = []
    with mock.patch.object(ac, "build_base_frame_grasp",
                           return_value=(g6, p6, dict(info))), \
            mock.patch.object(ac, "_ctx_from_legacy_info",
                              return_value=SimpleNamespace(block_frame=None)), \
            mock.patch.object(ac, "generate_candidates",
                              return_value=[cand_top, cand_side]), \
            mock.patch.object(ac, "validate_pool",
                              return_value=[res_top, res_side]), \
            mock.patch.object(ac, "select_winner",
                              return_value=(res_top, [res_top])), \
            mock.patch.object(ac, "_print_attitude_report"):
        out = select_attitude_grasp(
            None, None, None, None,
            table_z_fn=lambda x, y: 0.0,
            ik_check=lambda T, q: np.zeros(6),
            q_seed=np.zeros(6), kin=None,
            att_cfg=att_cfg, grasp_cfg={}, ik_cfg={},
            log=logs.append, side=side)
    return out, logs


class AutoTopWinnerTests(unittest.TestCase):
    """T2: auto preset — top winner is legal, never a fallback/reject."""

    def _att(self, preset, fallback="reject"):
        return AttitudeConfig(
            mode="scored", active_preset=preset, side_fallback=fallback,
            side_confirm=False,
            weights={k: 0.1 for k in ac.WEIGHT_KEYS},
            finger_half_thickness_m=0.008)

    def _side(self):
        return SimpleNamespace(collision_status="disabled")

    def test_auto_top_winner_not_rejected(self):
        (g6, _p6, info), logs = _run_select(self._att("auto"), self._side())
        self.assertIsNotNone(g6, "auto preset must not reject a top winner")
        side_info = (info.get("attitude_select") or {}).get("side") or {}
        self.assertEqual(side_info.get("preset"), "auto")
        self.assertEqual(side_info.get("note"), "top winner (auto preset)")
        self.assertNotIn("side_fallback", str(info.get("rejected", "")))
        self.assertFalse(any("[Side][WARN]" in m for m in logs))
        self.assertTrue(any("[Fused]" in m and "top" in m for m in logs))

    def test_prefer_side_still_rejects_without_lateral(self):
        (g6, _p6, info), logs = _run_select(
            self._att("prefer_side"), self._side())
        self.assertIsNone(g6)
        self.assertIn("side_fallback", str(info.get("rejected", "")))
        side_info = (info.get("attitude_select") or {}).get("side") or {}
        self.assertEqual(side_info.get("preset"), "prefer_side")


class FusedStartupGateTests(unittest.TestCase):
    """T3: --no-estop under the fused default points at --legacy."""

    def test_no_estop_dry_run_exits_2_with_legacy_hint(self):
        proc = subprocess.run(
            [sys.executable, str(_DEVARM / "scripts" / "main.py"),
             "--no-estop", "--dry-run"],
            capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)
        self.assertIn("--legacy", proc.stdout + proc.stderr)


def _prep(att_family):
    return {
        "att_sel": {"family": att_family},
        "att_family": att_family,
        "eff_vs_cfg": SimpleNamespace(
            oneshot_retreat_on_target_lost=False,
            oneshot_side_insertion_m=0.0,
            oneshot_z_down_limit_m=0.02,
            oneshot_z_up_limit_m=0.02,
            oneshot_live_table_clear_m=0.005,
        ),
        "servo_state": {"result": None},
        "planned_jaw_open_m": 0.09,
        "direct_land_extra_m": 0.0,
    }


def _run_exec(att_cfg, att_family, *, stop=False, obs_rec=None):
    """Drive execute_planned_grasp_stage with confirm/obs seams mocked and
    capture the ops.execute_grasp kwargs (top fast-chain contract)."""
    ops = SimpleNamespace(
        project_root=_DEVARM,
        estop_ctx=lambda *a, **k: None,
        lift_after_grasp=ac.lift_after_grasp,
        trace_dump_normal=lambda *a, **k: None,
        compose_cam_to_base_transform=lambda *a, **k: np.eye(4),
        execute_grasp=mock.Mock(return_value=True),
    )
    args = SimpleNamespace(
        stop=stop, dry_run=True, log=False, observe_log=False,
        side=True, cam_sync=False,
    )
    side_reobs_cfg = {
        "side_mode": "continuous_retarget",
        "direct_outbound_phase_sync": True,
        "direct_return_blended_arc": True,
        "direct_descend_line_dev_m": None,
    }
    sess = SimpleNamespace(
        obs_rec=obs_rec, stop_hook=None, pregrasp_adjust_hook=None,
        pre_close_check=None, retry_runner=None, pre_close_photo=None,
    )
    with mock.patch.object(side_session, "confirm_side_execution",
                           return_value=(False, None, None, False, False, None)), \
            mock.patch.object(side_session, "start_continuous_obs_session",
                              return_value=sess), \
            mock.patch.object(side_session, "get_max_joint_vel",
                              return_value=0.9), \
            mock.patch.object(side_session, "get_max_joint_jerk",
                              return_value=1.0):
        side_session.execute_planned_grasp_stage(
            ops=ops, args=args, prep=_prep(att_family), sv_bundle=None,
            best=SimpleNamespace(class_name="block", jaw_width_m=0.04,
                                 object_length_m=0.08),
            bf_info={"attitude_select": {"family": att_family},
                     "object_top_xyz_m": [0.3, 0.0, 0.05]},
            grasp6d=(0.3, 0.0, 0.05, 0.0, 0.0, 0.0),
            pre6d=(0.3, 0.0, 0.10, 0.0, 0.0, 0.0),
            tabletop_rpy=None, reobserve_record=None,
            att_scored=True, att_cfg=att_cfg, att_failed_keys=[],
            asel={}, side_skip_confirm=True, side_env=None,
            side_dir=None, side_images=[], side_record=None,
            servo_dir_rel=None, stop_hook=None, stop_record={},
            exec_report={}, table_z_m=0.0, pregrasp_offset_m=0.06,
            K=np.eye(3), T_hand_eye=np.eye(4), T_cam2base=np.eye(4),
            cfg={}, grasp_cfg={}, ready_cfg={}, j1lead_cfg=None,
            side_reobs_cfg=side_reobs_cfg,
            descend_lin_vel_m_s=None, to_pregrasp_lin_vel_m_s=None,
            to_pregrasp_scales={"vel_scale": 1.0, "jerk_scale": 1.0},
            descend_min_duration_s=None, descend_ease_out_alpha=0.0,
            pregrasp_settle_s=0.0, descend_settle_s=0.0,
            side_descend={"lin_vel_m_s": 0.1, "min_duration_s": 0.5,
                          "settle_s": 0.05},
            side_descend_scales={"vel_scale": 1.0, "jerk_scale": 1.0},
            controller=mock.Mock(), grasp_driver=mock.Mock(), cam=mock.Mock(),
            predict_live=lambda *a: [], resolved_rt_backend="cpp",
            resolved_planner_backend="cpp", estop=None,
            window_name="t", display_scale=1.0, need_ready=False,
            frozen=False, last_display=None, g_trace_start_mono=0.0,
            set_active_obs_recorder=lambda r: None,
            remount_free_j1_fn=lambda nr: None,
        )
    return ops.execute_grasp.call_args.kwargs


class TopFastDispatchTests(unittest.TestCase):
    """T7: top fast chain — joint PTP outbound + blended return, C² isolated."""

    def _att(self, top_fast):
        return AttitudeConfig(mode="scored", active_preset="auto",
                              top_fast_exec=top_fast)

    def test_top_fast_exec_arms_both_legs(self):
        kw = _run_exec(self._att(True), "top",
                       obs_rec=mock.Mock())
        self.assertIs(kw["pregrasp_joint_ptp"], True)
        self.assertIs(kw["post_grasp_lift"], True)
        self.assertIs(kw["descend_joint_ptp"], True)
        self.assertIsNone(kw["retarget_ctx"])

    def test_top_without_fast_keeps_legacy_kwargs(self):
        kw = _run_exec(self._att(False), "top",
                       obs_rec=mock.Mock())
        self.assertIs(kw["pregrasp_joint_ptp"], False)
        self.assertIs(kw["post_grasp_lift"], False)
        self.assertIs(kw["descend_joint_ptp"], False)
        self.assertIsNone(kw["retarget_ctx"])

    def test_top_fast_disabled_by_stop(self):
        kw = _run_exec(self._att(True), "top", stop=True,
                       obs_rec=mock.Mock())
        self.assertIs(kw["pregrasp_joint_ptp"], False)
        self.assertIs(kw["post_grasp_lift"], False)
        self.assertIs(kw["descend_joint_ptp"], False)

    def test_lateral_family_kwargs_unchanged_and_retarget_ctx(self):
        kw = _run_exec(self._att(True), "oblique",
                       obs_rec=mock.Mock())
        self.assertIs(kw["pregrasp_joint_ptp"], True)
        self.assertIs(kw["post_grasp_lift"], True)
        self.assertIs(kw["descend_joint_ptp"], True)
        self.assertIsNotNone(kw["retarget_ctx"])


if __name__ == "__main__":
    unittest.main()
