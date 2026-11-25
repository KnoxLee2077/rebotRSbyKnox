#!/usr/bin/env python3
"""Offline verification for Tasks 1 & 2 (table span measure, workspace & IK checks).

Tests:
  1. Task 1.5 (Mock motors + real TeachLock(always_follow=True)):
     - J1 compliant + J2-J6 rigid hold, zero motor enable/disable switching
     - Smooth J1 sweep 0 deg -> L (-10 deg) -> R (+170 deg), read via _read_arm_joint_positions
     - Q stiffen handover preserves target angle and restores J1 kp
     - record_and_evaluate computes center=+80 deg, suggested_base_rotation=-80 deg,
       right_margin_deg < 0, emits out-of-range warning, writes valid JSON
  2. Task 2.1: startup table_span_j1_deg warning (non-blocking), null & in-range pass
  3. Task 2.2: startup ready_pose center deviation warning (default tol=30 deg vs aligned/wider tol)
  4. Task 2.3: --IK template q_taught_deg[0] mismatch warning vs branch_tol_deg without mutating templates
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import sys
import tempfile
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from drivers.robot.grasp_driver import ensure_rebot_sdk_in_syspath  # noqa: E402
from scripts.checks import free_j1_offline_check as f1_mocks  # noqa: E402
from scripts import main as main_mod  # noqa: E402
from scripts.calib import table_span_measure as span_mod  # noqa: E402
from utils.base_frame_grasp import (  # noqa: E402
    check_ik_templates_j1,
    check_workspace_startup,
    get_branch_tol_deg,
)
from utils.camera_utils import load_config  # noqa: E402
from utils.ik_candidates import load_templates  # noqa: E402

JOINT_NAMES = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")


def _sync_mock_positions(
    arm_group: f1_mocks.MockArmGroup,
    controller: f1_mocks.RealStyleController,
    q: np.ndarray,
    vel0: float = 0.0,
    tick_idx: int = 0,
) -> None:
    """Update mock motor feedback and RealStyleController state consistently.

    Adds realistic 1e-5 rad encoder LSB dither on J6 so TeachLock's
    bit-frozen feedback stream watchdog stays happy while holding still.
    """
    controller._q = np.asarray(q, dtype=np.float64).copy()
    dither = 1e-5 if (tick_idx % 2 == 0) else -1e-5
    for i, name in enumerate(JOINT_NAMES):
        arm_group._mm[name].st.pos = float(q[i] + (dither if i == 5 else 0.0))
        arm_group._mm[name].st.vel = float(vel0 if i == 0 else 0.0)


def _step_ticks(
    session: Any,
    arm_group: f1_mocks.MockArmGroup,
    controller: f1_mocks.RealStyleController,
    q: np.ndarray,
    t_now: float,
    n_ticks: int,
    *,
    dt: float = 0.002,
    j1_target_rad: float | None = None,
) -> tuple[float, dict[str, Any]]:
    """Advance TeachLock synchronously at 500 Hz, optionally sweeping J1 smoothly."""
    hold_kp = arm_group._mit_kp.copy()
    q_start = float(q[0])
    last_cmd: dict[str, Any] = {}
    for k in range(1, n_ticks + 1):
        if j1_target_rad is not None:
            alpha = float(k) / float(n_ticks)
            q[0] = q_start + alpha * (float(j1_target_rad) - q_start)
            vel0 = (float(j1_target_rad) - q_start) / max(n_ticks * dt, 1e-6)
        else:
            vel0 = 0.0
        _sync_mock_positions(arm_group, controller, q, vel0=vel0, tick_idx=k)
        snaps = [arm_group._mm[name].get_state() for name in JOINT_NAMES]
        t_now += dt
        last_cmd = session.tick(snaps, now=t_now, dt=dt)

        assert arm_group.enable_all_calls == 0, f"unexpected enable_all_calls={arm_group.enable_all_calls}"
        assert arm_group.disable_all_calls == 0, f"unexpected disable_all_calls={arm_group.disable_all_calls}"
        for name in JOINT_NAMES:
            m = arm_group._mm[name]
            assert m.enable_calls == 0 and m.disable_calls == 0, (
                f"unexpected enable/disable on {name}: en={m.enable_calls}, dis={m.disable_calls}"
            )
        # Gravity & other arm joints J2-J6 must keep rigid hold_kp > 0 at every tick.
        assert np.all(last_cmd["kp"][1:] > 0.0), f"J2-J6 kp dropped to zero: {last_cmd['kp']}"
        assert np.allclose(last_cmd["kp"][1:], hold_kp[1:], atol=1e-6), (
            f"J2-J6 kp altered during J1 soft mode: got={last_cmd['kp'][1:]} vs hold={hold_kp[1:]}"
        )
    return t_now, last_cmd


def test_task1_mock_table_span_and_json(cfg: dict[str, Any], model: Any) -> None:
    """Task 1.5: sweep mock J1 L=-10 deg, R=+170 deg under always_follow TeachLock + JSON."""
    q0 = np.array([0.0, 0.35, 1.15, -0.55, 0.40, 0.0], dtype=np.float64)
    controller = f1_mocks.RealStyleController(q0)
    grasp_driver = f1_mocks.MockGraspDriver(JOINT_NAMES, q0, model)
    arm_group = grasp_driver._arm_group
    grasp_cfg = ((cfg.get("grasp_pipeline") or {}).get("grasp") or {})

    logs: list[str] = []
    session = main_mod._create_free_j1_teach_lock(
        controller, grasp_driver, grasp_cfg, timeout_s=120.0, log=logs.append
    )
    assert session.always_follow is True, "table_span session must enable always_follow=True"
    grasp_driver.attach_teach_lock(session)

    t_now = 100.0
    dt = 0.002
    q_sim = q0.copy()
    session.request_begin()
    # Settle transition SOFTENING -> ACTIVE/FOLLOW (0.5 s ramp => 350 ticks).
    t_now, cmd = _step_ticks(session, arm_group, controller, q_sim, t_now, 350, dt=dt)
    assert session.state == "ACTIVE", f"expected ACTIVE, got {session.state} (logs={logs})"
    assert cmd["status"] == "FOLLOW", f"always_follow must report FOLLOW, got {cmd['status']}"

    # Sweep J1 0 -> -10 deg smoothly (~20 deg/s => 250 ticks = 0.5 s) and sample L via _read_arm_joint_positions.
    t_now, cmd_l = _step_ticks(
        session, arm_group, controller, q_sim, t_now, 250, dt=dt, j1_target_rad=math.radians(-10.0)
    )
    assert session.state == "ACTIVE" and cmd_l["status"] == "FOLLOW"
    left_deg = math.degrees(float(main_mod._read_arm_joint_positions(controller)[0]))
    assert abs(left_deg - (-10.0)) < 1e-4, f"left_deg mismatch: {left_deg}"

    # Sweep J1 -10 -> +170 deg smoothly (~20 deg/s => 4500 ticks = 9.0 s) and sample R.
    t_now, cmd_r = _step_ticks(
        session, arm_group, controller, q_sim, t_now, 4500, dt=dt, j1_target_rad=math.radians(170.0)
    )
    assert session.state == "ACTIVE" and cmd_r["status"] == "FOLLOW", (
        f"unexpected exit during sweep: state={session.state}, status={cmd_r.get('status')}, logs={logs}"
    )
    right_deg = math.degrees(float(main_mod._read_arm_joint_positions(controller)[0]))
    assert abs(right_deg - 170.0) < 1e-4, f"right_deg mismatch: {right_deg}"

    # Simulate pressing Q: request stiffen ramp, complete handover cleanly.
    session.request_stiffen()
    t_now, cmd_end = _step_ticks(session, arm_group, controller, q_sim, t_now, 400, dt=dt)
    assert not session.active, f"session stayed active after stiffen ramp: {session.state}"
    assert np.allclose(cmd_end["kp"], arm_group._mit_kp, atol=1e-6), (
        f"J1 kp not restored after Q stiffen: {cmd_end['kp']} vs {arm_group._mit_kp}"
    )
    handover = session.take_handover()
    grasp_driver.attach_teach_lock(None)
    assert handover is not None and abs(math.degrees(float(handover[0])) - 170.0) < 1e-4
    controller._q_target = handover.copy()

    # Evaluate L=-10, R=+170 and inspect saved JSON.
    eval_logs: list[str] = []
    with tempfile.TemporaryDirectory() as td:
        payload, out_path = span_mod.record_and_evaluate(
            left_deg, right_deg, cfg, model=model, out_root=Path(td), stamp="offline_test", log=eval_logs.append
        )
        assert abs(payload["center_j1_deg"] - 80.0) < 1e-4, payload
        assert abs(payload["suggested_base_rotation_deg"] - (-80.0)) < 1e-4, payload
        assert abs(payload["span_deg"] - 180.0) < 1e-4, payload
        assert payload["left_margin_deg"] > 0.0, payload
        assert payload["right_margin_deg"] < 0.0, payload
        assert payload["right_out_of_range"] is True and payload["left_out_of_range"] is False
        assert any("超出 J1 可达范围" in w for w in payload["warnings"]), payload["warnings"]
        assert any("建议底座转角" in line for line in eval_logs), eval_logs

        expected_json = Path(td) / "Log" / "table_span" / "offline_test.json"
        assert out_path == expected_json and out_path.is_file()
        loaded = json.loads(out_path.read_text(encoding="utf-8"))
        assert abs(loaded["center_j1_deg"] - 80.0) < 1e-4
        assert loaded["config_snippet"]["robot"]["workspace"]["table_span_j1_deg"] == [-10.0, 170.0]

    print(
        f"[PASS] Task 1.5: L={left_deg:+.1f}°, R={right_deg:+.1f}°, "
        f"center={payload['center_j1_deg']:+.1f}°, rot={payload['suggested_base_rotation_deg']:+.1f}°, "
        f"right_margin={payload['right_margin_deg']:+.1f}° (<0), 0 enable/disable, JSON ok"
    )


def test_task2_workspace_startup(cfg: dict[str, Any], model: Any) -> None:
    """Task 2.1 & 2.2: startup span check & ready_pose center deviation warning (non-blocking)."""
    # Default config (table_span_j1_deg: null) must skip cleanly.
    logs_null: list[str] = []
    res_null = check_workspace_startup(cfg, model=model, log=logs_null.append)
    assert res_null["checked"] is False and logs_null == [], (res_null, logs_null)

    # Configured span [-10, 170] with ready_pose at -25 deg azimuth -> J1=+25 deg, center=+80 deg.
    cfg_warn = copy.deepcopy(cfg)
    cfg_warn["robot"]["workspace"]["table_span_j1_deg"] = [-10.0, 170.0]
    cfg_warn["robot"]["ready_pose"]["x"] = 0.271892
    cfg_warn["robot"]["ready_pose"]["y"] = -0.126785
    cfg_warn["robot"]["ready_pose"]["yaw"] = -0.4363323130
    logs_warn: list[str] = []
    res_warn = check_workspace_startup(cfg_warn, model=model, log=logs_warn.append)
    assert res_warn["checked"] is True
    assert res_warn["right_out_of_range"] is True
    assert any("[WARN] 桌面右侧 170.0° 超出 J1 可达范围，请转底座或重新测量" in line for line in logs_warn), logs_warn
    assert res_warn["ready_off_center"] is True
    assert abs(res_warn["ready_center_diff_deg"] - 55.0) < 0.2, res_warn
    assert any("ready_pose" in line and "偏离桌面中心" in line for line in logs_warn), logs_warn

    # Aligned ready_pose pointing at +80 deg (x=0.30*cos(-80), y=0.30*sin(-80)) + in-range span [-90, 90].
    cfg_ok = copy.deepcopy(cfg)
    cfg_ok["robot"]["workspace"]["table_span_j1_deg"] = [-90.0, 90.0]
    cfg_ok["robot"]["ready_pose"]["x"] = 0.30
    cfg_ok["robot"]["ready_pose"]["y"] = 0.0
    logs_ok: list[str] = []
    res_ok = check_workspace_startup(cfg_ok, model=model, log=logs_ok.append)
    assert res_ok["checked"] is True
    assert not res_ok["left_out_of_range"] and not res_ok["right_out_of_range"]
    assert res_ok["ready_off_center"] is False
    assert logs_ok == [], f"expected zero warnings when centered & in-range, got {logs_ok}"

    # Raising ready_center_tol_deg above 55 deg silences the center deviation hint.
    cfg_wide = copy.deepcopy(cfg_warn)
    cfg_wide["robot"]["workspace"]["table_span_j1_deg"] = [-80.0, 80.0]
    cfg_wide["robot"]["workspace"]["ready_center_tol_deg"] = 60.0
    # Center is 0 deg, ready_j1 is +25 deg -> diff=25 deg <= 60 deg. Set ready to x=0.3*cos(50), y=0.3*sin(50).
    cfg_wide["robot"]["ready_pose"]["x"] = 0.30 * math.cos(math.radians(-50.0))
    cfg_wide["robot"]["ready_pose"]["y"] = 0.30 * math.sin(math.radians(-50.0))
    logs_wide: list[str] = []
    res_wide = check_workspace_startup(cfg_wide, model=model, log=logs_wide.append)
    assert res_wide["ready_off_center"] is False and logs_wide == [], (res_wide, logs_wide)

    print(
        f"[PASS] Task 2.1/2.2: startup warnings emitted cleanly without blocking "
        f"(right_out={res_warn['right_out_of_range']}, ready_diff={res_warn['ready_center_diff_deg']:.1f}° > tol=30.0°)"
    )


def test_task2_ik_templates_j1(cfg: dict[str, Any]) -> None:
    """Task 2.3: warn when template q_taught_deg[0] deviates > branch_tol_deg without mutating templates."""
    grasp_cfg = ((cfg.get("grasp_pipeline") or {}).get("grasp") or {})
    templates = load_templates(grasp_cfg.get("ik_candidates") or {})
    assert len(templates) >= 3, f"expected >= 3 templates, got {len(templates)}"
    branch_tol = get_branch_tol_deg(cfg)
    before_qt = {t.name: tuple(float(v) for v in t.q_taught_deg) for t in templates}

    # Target requiring J1 = +120 deg: xy at azimuth -120 deg (since j1_needed = -atan2(y, x)).
    target_far = (0.30 * math.cos(math.radians(-120.0)), 0.30 * math.sin(math.radians(-120.0)))
    logs_bad: list[str] = []
    mismatches = check_ik_templates_j1(templates, target_far, branch_tol, log=logs_bad.append)
    assert len(mismatches) == len(templates), f"expected all templates to mismatch J1=+120°, got {mismatches}"
    for tpl in templates:
        assert tuple(float(v) for v in tpl.q_taught_deg) == before_qt[tpl.name], (
            f"template {tpl.name} q_taught_deg mutated!"
        )
        assert any(
            f"模板 {tpl.name} 的 J1 示教姿态与当前底座朝向不符，请重新 --teach" in line
            for line in logs_bad
        ), f"missing warning for {tpl.name}: {logs_bad}"

    # Target aligned near template range: J1 needed = +40 deg (templates have q_taught[0] in [17.7, 66.2]).
    target_near = (0.30 * math.cos(math.radians(-40.0)), 0.30 * math.sin(math.radians(-40.0)))
    logs_ok: list[str] = []
    mismatches_ok = check_ik_templates_j1(templates, target_near, branch_tol, log=logs_ok.append)
    assert mismatches_ok == [] and logs_ok == [], (mismatches_ok, logs_ok)

    print(
        f"[PASS] Task 2.3: template J1 mismatch check warned {len(mismatches)} templates "
        f"(branch_tol={branch_tol:.1f}°) with zero mutation"
    )


def main() -> int:
    cfg = load_config(PROJECT_ROOT / "config/default.yaml")
    ensure_rebot_sdk_in_syspath((cfg.get("robot") or {}).get("repo_root"))
    from reBotArm_control_py.kinematics.robot_model import load_robot_model

    model = load_robot_model()
    test_task1_mock_table_span_and_json(cfg, model)
    test_task2_workspace_startup(cfg, model)
    test_task2_ik_templates_j1(cfg)
    print("ALL TABLE SPAN & WORKSPACE OFFLINE CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
