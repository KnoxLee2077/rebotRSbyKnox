#!/usr/bin/env python3
"""Measure tabletop angular span in J1 using --free-j1 TeachLock(always_follow=True).

Workflow (no power/enable switching, J2-J6 stay rigid):
  1. Press L when J1 is pushed to the leftmost visible tabletop edge.
  2. Press R when J1 is pushed to the rightmost visible tabletop edge.
  3. Press Q to stiffen J1 cleanly, print the span / margins / suggested
     base rotation angle, write Log/table_span/<timestamp>.json, and exit safely.

Usage:
    python scripts/calib/table_span_measure.py
    python scripts/calib/table_span_measure.py --selftest
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Callable, Optional

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from drivers.robot.grasp_driver import GraspDriver, ensure_rebot_sdk_in_syspath, selected_arm_config  # noqa: E402
from utils.base_frame_grasp import evaluate_table_span_j1, get_end_margin_deg  # noqa: E402
from utils.camera_utils import load_config  # noqa: E402
from utils.estop import EStopAbort, check_active as _estop_check, get_active as _estop_get  # noqa: E402
from utils.safe_exit import _move_ready, safe_exit, wait_teach_handover  # noqa: E402
import scripts.main as main_mod  # noqa: E402


def record_and_evaluate(
    left_deg: float,
    right_deg: float,
    cfg: dict[str, Any],
    *,
    model: Any = None,
    out_root: Optional[Path] = PROJECT_ROOT,
    stamp: Optional[str] = None,
    log: Callable[[str], None] = print,
) -> tuple[dict[str, Any], Optional[Path]]:
    """Evaluate measured L/R J1 angles against model limits and write Log/table_span/<stamp>.json."""
    if model is None:
        ensure_rebot_sdk_in_syspath((cfg.get("robot") or {}).get("repo_root"))
        from reBotArm_control_py.kinematics.robot_model import load_robot_model
        model = load_robot_model()

    j1_lo_rad = float(model.lowerPositionLimit[0])
    j1_hi_rad = float(model.upperPositionLimit[0])
    end_margin_deg = get_end_margin_deg(cfg)
    summary = evaluate_table_span_j1(
        left_deg, right_deg, j1_lo_rad, j1_hi_rad, end_margin_deg
    )

    ts = stamp or time.strftime("%Y%m%d-%H%M%S")
    payload = {
        "time": ts,
        **summary,
        "config_snippet": {
            "robot": {
                "workspace": {
                    "table_span_j1_deg": [round(float(left_deg), 2), round(float(right_deg), 2)]
                }
            }
        },
    }

    log("\n=== 桌面 J1 范围测量结果 ===")
    log(f"  左边界 (L)        : {summary['left_j1_deg']:+.2f}°")
    log(f"  右边界 (R)        : {summary['right_j1_deg']:+.2f}°")
    log(f"  桌面跨度          : {summary['span_deg']:.2f}°")
    log(f"  桌面中心 J1       : {summary['center_j1_deg']:+.2f}°")
    log(
        f"  模型 J1 限位      : [{summary['j1_lo_deg']:+.2f}°, {summary['j1_hi_deg']:+.2f}°]"
        f"（程序余量 {summary['end_margin_deg']:.1f}° -> 可用范围 "
        f"[{summary['usable_lo_deg']:+.2f}°, {summary['usable_hi_deg']:+.2f}°]）"
    )
    log(f"  左侧可用余量      : {summary['left_margin_deg']:+.2f}°")
    log(f"  右侧可用余量      : {summary['right_margin_deg']:+.2f}°")
    log(
        f"  建议底座转角      : {summary['suggested_base_rotation_deg']:+.2f}°"
        f"（转完后中心落在 J1=0°，两侧预计 {summary['post_rotation_left_deg']:+.1f}° ~ "
        f"{summary['post_rotation_right_deg']:+.1f}°，最小余量 {summary['post_rotation_min_margin_deg']:+.1f}°）"
    )
    for w in summary["warnings"]:
        log(f"  {w}")

    out_path: Optional[Path] = None
    if out_root is not None:
        out_dir = Path(out_root) / "Log" / "table_span"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{ts}.json"
        out_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        log(f"[Span] 已保存测量记录: {out_path}")
    return payload, out_path


def _live(cfg: dict[str, Any], *, no_estop: bool = False) -> int:
    from drivers.camera import make_camera
    from reBotArm_control_py.actuator import RebotArm
    from reBotArm_control_py.controllers import RebotArmEndPose
    from utils.estop import install as _estop_install

    robot_cfg = cfg.get("robot") or {}
    ensure_rebot_sdk_in_syspath(robot_cfg.get("repo_root"))
    ready_cfg = robot_cfg.get(
        "ready_pose",
        {"x": 0.25, "y": 0.0, "z": 0.35, "roll": 0.0, "pitch": 1.2, "yaw": 0.0, "duration": 3.0},
    )
    grasp_cfg = ((cfg.get("grasp_pipeline") or {}).get("grasp") or {})

    cam = make_camera(cfg)
    rebotarm = controller = grasp_driver = None
    session = None
    estop = estop_hotkeys = None
    left_deg: Optional[float] = None
    right_deg: Optional[float] = None
    aborted = False
    window_name = "Table Span Measure (L=Left R=Right Q=Finish)"
    display_scale = 0.5

    try:
        cam.open()
        cam.warm_up(8)

        selected = selected_arm_config(robot_cfg.get("repo_root"))
        rebotarm = RebotArm()
        controller = RebotArmEndPose(rebotarm, arm_control_mode=selected.controller_mode)
        grasp_driver = GraspDriver(
            rebotarm,
            controller,
            gripper_config=robot_cfg.get("gripper"),
            repo_root=robot_cfg.get("repo_root"),
            motion_config=robot_cfg.get("motion_smoothing"),
            monitor_config=(cfg.get("estop") or {}).get("monitor"),
            trace_config=robot_cfg.get("motion_trace"),
            friction_ff=robot_cfg.get("friction_ff"),
            deep_check_config=robot_cfg.get("deep_check"),
        )
        grasp_driver.start()

        if not no_estop:
            estop, estop_hotkeys = _estop_install(cfg.get("estop"), controller, grasp_driver, PROJECT_ROOT)

        print("[Span] 移动至 ready 位姿，准备放柔 J1...")
        _move_ready(controller, ready_cfg)
        _estop_check()

        session = main_mod._create_free_j1_teach_lock(
            controller,
            grasp_driver,
            grasp_cfg,
            timeout_s=120.0,
            log=print,
        )
        grasp_driver.attach_teach_lock(session)
        session.request_begin()
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        print("[Span] J1 已放柔 (J2-J6 保持刚性，无使能/失能切换)")
        print("[Span] 请推动 J1：桌面最左边按 L，桌面最右边按 R，完成后按 Q 恢复刚性并保存；Esc 放弃退出")

        last_diag_t = time.monotonic()
        while True:
            _estop_check()
            frame, _ = cam.get_frame()
            if frame is None:
                frame = np.zeros((480, 640, 3), dtype=np.uint8)

            q_curr = main_mod._read_arm_joint_positions(controller)
            j1_deg = math.degrees(float(q_curr[0]))
            now = time.monotonic()
            if now - last_diag_t >= 1.0:
                last_diag_t = now
                qd_deg = (
                    math.degrees(float(session.last_qd[0]))
                    if (session is not None and session.last_qd is not None)
                    else 0.0
                )
                st = session.lock_status if session is not None else "OFF"
                print(f"[Span] J1={j1_deg:+.1f}°, vel={qd_deg:+.1f}°/s, state={session.state}/{st}")

            disp = frame.copy()
            st_txt = f"{session.state}/{session.lock_status}" if session is not None else "OFF"
            l_txt = f"{left_deg:+.1f}deg" if left_deg is not None else "(unset)"
            r_txt = f"{right_deg:+.1f}deg" if right_deg is not None else "(unset)"
            lines = [
                f"TABLE SPAN [{st_txt}]  J1={j1_deg:+.1f} deg",
                f"L(left)={l_txt}   R(right)={r_txt}",
                "L=mark left   R=mark right   T=re-soften   Q=stiffen+save   Esc=abort",
            ]
            y = 30
            for text in lines:
                cv2.putText(disp, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
                cv2.putText(disp, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 215, 255), 2)
                y += 30
            if display_scale != 1.0:
                disp = cv2.resize(disp, None, fx=display_scale, fy=display_scale, interpolation=cv2.INTER_AREA)
            cv2.imshow(window_name, disp)
            key = cv2.waitKey(20) & 0xFF
            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                aborted = True
                break
            if key == 27:
                print("[Span] 用户按 Esc，放弃测量")
                aborted = True
                break
            if key in (ord("l"), ord("L")):
                q_mark = main_mod._read_arm_joint_positions(controller)
                left_deg = math.degrees(float(q_mark[0]))
                print(f"[Span] 已记录最左边 L: J1={left_deg:+.2f}°")
            elif key in (ord("r"), ord("R")):
                q_mark = main_mod._read_arm_joint_positions(controller)
                right_deg = math.degrees(float(q_mark[0]))
                print(f"[Span] 已记录最右边 R: J1={right_deg:+.2f}°")
            elif key in (ord("t"), ord("T")):
                if session is not None and not session.active:
                    session = main_mod._create_free_j1_teach_lock(
                        controller, grasp_driver, grasp_cfg, timeout_s=120.0, log=print
                    )
                    grasp_driver.attach_teach_lock(session)
                    session.request_begin()
                    print("[Span] 重新开启 J1 放柔")
            elif key in (ord("q"), ord("Q")):
                print("[Span] 按 Q，恢复 J1 刚性并计算结果...")
                break

        main_mod._stiffen_teach_lock(session, controller, grasp_driver)
        if not aborted and left_deg is not None and right_deg is not None:
            record_and_evaluate(
                left_deg,
                right_deg,
                cfg,
                model=grasp_driver._model,
                out_root=PROJECT_ROOT,
                log=print,
            )
        elif not aborted:
            print(f"[Span][WARN] 未同时记录 L 与 R (L={left_deg}, R={right_deg})，跳过保存 JSON")
        return 0
    except EStopAbort:
        print("[Span][E-STOP] 触发急停，保持当前位置并退出")
        return 1
    finally:
        if session is not None and getattr(session, "active", False):
            session.request_abort("exit")
        wait_teach_handover(session, grasp_driver, controller)
        es = _estop_get()
        if controller is not None and getattr(controller, "_running", False):
            safe_exit(controller, grasp_driver, ready_cfg, es, cfg)
        elif rebotarm is not None and (es is None or not getattr(es, "latched", False)):
            rebotarm.disconnect()
        if estop_hotkeys is not None:
            estop_hotkeys.stop()
        try:
            cam.close()
        except Exception:
            pass
        cv2.destroyAllWindows()


def _selftest() -> int:
    """Delegate offline verification (L=-10, R=170 on mock motors)."""
    import tempfile
    cfg = load_config(PROJECT_ROOT / "config/default.yaml")
    ensure_rebot_sdk_in_syspath((cfg.get("robot") or {}).get("repo_root"))
    from reBotArm_control_py.kinematics.robot_model import load_robot_model

    model = load_robot_model()
    with tempfile.TemporaryDirectory() as td:
        payload, out_path = record_and_evaluate(
            -10.0, 170.0, cfg, model=model, out_root=Path(td), log=print
        )
        assert abs(payload["center_j1_deg"] - 80.0) < 1e-6
        assert abs(payload["suggested_base_rotation_deg"] - (-80.0)) < 1e-6
        assert abs(payload["span_deg"] - 180.0) < 1e-6
        assert payload["left_margin_deg"] > 0.0
        assert payload["right_margin_deg"] < 0.0
        assert payload["right_out_of_range"] is True
        assert any("超出 J1 可达范围" in w for w in payload["warnings"])
        assert out_path is not None and out_path.is_file()
    print("[Selftest] table_span_measure SELFTEST PASS")
    return 0


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Measure tabletop J1 boundaries with compliant J1")
    ap.add_argument("--config", default="config/default.yaml", help="Config path relative to reBot-DevArm-Grasp")
    ap.add_argument("--no-estop", action="store_true", help="Disable Ctrl+Space global e-stop")
    ap.add_argument("--selftest", action="store_true", help="Run offline calculation selftest and exit")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    if args.selftest:
        return _selftest()
    cfg = load_config(PROJECT_ROOT / args.config)
    return _live(cfg, no_estop=args.no_estop)


if __name__ == "__main__":
    raise SystemExit(main())
