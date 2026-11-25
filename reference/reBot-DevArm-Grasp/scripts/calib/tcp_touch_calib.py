#!/usr/bin/env python3
"""Layer 2: TCP four-point calibration. Camera is not used in the solve.

Drag the closed fingertips onto a fixed pointed tip from >= 6 distinct
attitudes (vertical, 30–60 deg tilt, J6 +90). TeachLock is the same session
main.py --stop --teach uses. Does not write YAML or the URDF.

    python scripts/calib/tcp_touch_calib.py --selftest
    python scripts/calib/tcp_touch_calib.py            # robot: e-stop in hand, support in place
    python scripts/calib/tcp_touch_calib.py --append Log/touch/<stamp>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from drivers.robot.grasp_driver import ensure_rebot_sdk_in_syspath  # noqa: E402
from utils.camera_utils import load_config  # noqa: E402
from utils.safe_exit import dump_motion_trace, safe_exit, wait_teach_handover  # noqa: E402
from utils.touch_test import (  # noqa: E402
    DUP_Q_MAX_DEG, MIN_POSES, RESID_WARN_MM, URDF_TCP_XYZ_M,
    analyze_tcp_samples, attitude_report, dedupe_samples, duplicate_index,
    empty_result, format_attitude, frames_at_q, load_layer2_samples,
    loo_tcp_stability, make_teach_lock, new_result_dir, q_max_diff_deg,
    resolve_result_json, sample_arrays, solve_tcp_from_link6,
    urdf_tcp_in_link6, write_result,
)


def _selftest() -> int:
    ensure_rebot_sdk_in_syspath(
        load_config(PROJECT_ROOT / "config/default.yaml").get("robot", {}).get("repo_root"))
    from reBotArm_control_py.actuator import load_gravity_compensation_config
    from reBotArm_control_py.kinematics.robot_model import load_robot_model
    from utils.teach_lock import TeachLock

    rng = np.random.default_rng(0)
    t_true = np.array([0.012, -0.008, 0.170], dtype=np.float64)
    p_fixed = np.array([0.30, -0.22, 0.02], dtype=np.float64)
    # Six well-spread link6 orientations (axis-angle).
    axes = [
        (0.0, 0.0, 0.0),
        (0.6, 0.0, 0.0),
        (0.0, 0.7, 0.0),
        (0.0, 0.0, 1.2),
        (0.5, 0.4, 0.3),
        (-0.4, 0.6, 0.8),
    ]

    def _R(ax):
        a = np.asarray(ax, dtype=np.float64)
        th = float(np.linalg.norm(a))
        if th < 1e-12:
            return np.eye(3)
        k = a / th
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        return np.eye(3) + math_sin(th) * K + (1 - math_cos(th)) * (K @ K)

    def math_sin(x):
        return float(np.sin(x))

    def math_cos(x):
        return float(np.cos(x))

    Rs = [_R(a) for a in axes]
    noise = 0.0005  # 0.5 mm
    ps = [p_fixed - R @ t_true + rng.normal(0, noise, 3) for R in Rs]
    fit = solve_tcp_from_link6(Rs, ps)
    err = float(np.linalg.norm(fit["t_link6_m"] - t_true) * 1000.0)
    print(f"  [selftest] recovered t err {err:.2f} mm  rms {fit['rms_mm']:.2f} mm  span {fit['rot_span_deg']:.1f} deg")
    ok = err < 1.0
    try:
        solve_tcp_from_link6(Rs[:3], ps[:3])
        few = False
    except ValueError as exc:
        few = "too few" in str(exc)
        print(f"  [selftest] few poses rejected: {exc}")
    try:
        solve_tcp_from_link6([Rs[0]] * 6, [ps[0]] * 6)
        deg = False
    except ValueError as exc:
        deg = "degenerate" in str(exc)
        print(f"  [selftest] degenerate poses rejected: {exc}")
    # TeachLock is the production class (fake kin, no motors).
    class _K:
        def ee_speed(self, q, qd):
            return 0.0, 0.0

        def gravity_unscaled(self, q):
            return np.zeros(6)

        def fk(self, q):
            return np.array([0.3, 0.0, 0.2]), np.eye(3)

    tl = TeachLock(
        n_joints=6, kin=_K(),
        hold_kp=np.array([50, 150, 150, 40, 40, 40], dtype=np.float64),
        hold_kd=np.array([2, 10, 10, 1.5, 1.5, 1.5], dtype=np.float64),
        params=load_gravity_compensation_config("velocity_lock"),
        teach_mask=np.ones(6, dtype=bool),
        joint_names=("j1", "j2", "j3", "j4", "j5", "j6"),
        joint_lo=np.full(6, -2.0), joint_hi=np.full(6, 2.0),
        log=lambda *a, **k: None,
    )
    print(f"  [selftest] TeachLock constructed (velocity_lock profile), state={tl.state}")
    model = load_robot_model()
    t_urdf = urdf_tcp_in_link6(model)
    print(f"  [selftest] URDF gripper_end in link6 {np.round(t_urdf * 1000, 2)} mm  "
          f"(doc {tuple(v * 1000 for v in URDF_TCP_XYZ_M)})")
    urdf_ok = abs(t_urdf[2] - URDF_TCP_XYZ_M[2]) < 1e-4
    extra_ok = _selftest_append_loo(model, t_true, Rs, ps)
    passed = ok and few and deg and urdf_ok and extra_ok
    print("TCP TOUCH CALIB SELFTEST", "PASS" if passed else "FAIL")
    return 0 if passed else 1


def _selftest_append_loo(model, t_true, Rs, ps) -> bool:
    """Synthetic append / dedupe / leave-one-out. Does not change the LS solve."""
    from utils.touch_test import loo_tcp_stability as _loo

    recs = []
    for i, (R, p) in enumerate(zip(Rs, ps)):
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = p
        Te = T.copy()
        Te[:3, 3] = p + R @ t_true
        recs.append({"q": np.zeros(6) + i * np.radians(3.0), "T_link6": T, "T_gripper_end": Te,
                     "source": "synth_a"})
    # Exact duplicate of sample 0 (same joints).
    dup = dict(recs[0])
    dup["q"] = recs[0]["q"].copy()
    dup["source"] = "synth_a"
    kept, dropped = dedupe_samples(recs + [dup])
    print(f"  [selftest] dedupe {len(recs)+1} -> {len(kept)} (dropped {len(dropped)})")
    dup_ok = len(kept) == len(recs) and len(dropped) == 1

    # Merge a second source whose first pose copies sample 0 joints.
    extra = sample_arrays(recs[0])
    extra["q"] = recs[0]["q"].copy()
    extra["source"] = "synth_b"
    merged, dropped_m = dedupe_samples(kept + [extra])
    merge_ok = len(merged) == len(kept) and len(dropped_m) == 1
    print(f"  [selftest] append-merge kept {len(merged)} (dup from synth_b dropped)")

    # Near-duplicate: 0.4° on J6 only — still reject (< 1°).
    near = sample_arrays(recs[1])
    near["q"] = recs[1]["q"].copy()
    near["q"][5] += np.radians(0.4)
    hit = duplicate_index(near["q"], kept)
    near_ok = hit is not None
    print(f"  [selftest] 0.4° J6 vs sample {hit} rejected (< {DUP_Q_MAX_DEG}°)")

    # Distinct: 2° on J6 — keep.
    far = sample_arrays(recs[1])
    far["q"] = recs[1]["q"].copy()
    far["q"][5] += np.radians(2.0)
    far_ok = duplicate_index(far["q"], kept) is None
    print(f"  [selftest] 2° J6 accepted as a new attitude")

    # Well-spread LOO: z jump should stay under the 2 mm residual warn.
    loo = _loo(recs, model)
    z_jump = (loo.get("max_jump_mm") or {}).get("z")
    spread_ok = loo["n_ok"] == len(recs) and z_jump is not None and z_jump <= RESID_WARN_MM
    print(f"  [selftest] LOO well-spread max |Δt| mm "
          f"x={loo['max_jump_mm']['x']:.2f} y={loo['max_jump_mm']['y']:.2f} "
          f"z={z_jump:.2f}  hint={loo['hint']}")

    # Clustered + one outlier in p_link6 z: LOO z jump should trip the 2 mm hint.
    bad = [sample_arrays(s) for s in recs]
    bad[-1]["T_link6"] = bad[-1]["T_link6"].copy()
    bad[-1]["T_link6"][2, 3] += 0.050  # 50 mm tip error on one pose
    loo_bad = _loo(bad, model)
    z_bad = (loo_bad.get("max_jump_mm") or {}).get("z")
    cluster_ok = z_bad is not None and z_bad > RESID_WARN_MM and loo_bad["hint"] is not None
    print(f"  [selftest] LOO outlier z jump {z_bad:.2f} mm  hint={loo_bad['hint']}")

    att = attitude_report(recs[0])
    att_ok = "tilt_from_down_deg" in att
    print(f"  [selftest] attitude {format_attitude(att)}")

    real_ok = True
    stamp = PROJECT_ROOT / "Log" / "touch" / "20261112-175941" / "result.json"
    if stamp.is_file():
        loaded, meta = load_layer2_samples(stamp)
        kept_r, dropped_r = dedupe_samples(loaded)
        real_ok = meta["loaded_n"] == 6 and len(kept_r) == 5 and len(dropped_r) == 1
        print(f"  [selftest] append {meta['source']}: "
              f"{meta['loaded_n']} -> {len(kept_r)} after dedupe")
        if dropped_r:
            print(f"  [selftest]   dropped vs sample {dropped_r[0]['duplicate_of']+1} "
                  f"({dropped_r[0]['dup_deg']:.2f}°)")

    ok = dup_ok and merge_ok and near_ok and far_ok and spread_ok and cluster_ok and att_ok and real_ok
    print("  [selftest] append/dedupe/LOO", "PASS" if ok else "FAIL")
    return ok


def _connect(cfg):
    from drivers.robot.grasp_driver import GraspDriver, selected_arm_config
    from reBotArm_control_py.actuator import RebotArm
    from reBotArm_control_py.controllers import RebotArmEndPose

    robot_cfg = cfg.get("robot", {})
    selected = selected_arm_config(robot_cfg.get("repo_root"))
    rebotarm = RebotArm()
    controller = RebotArmEndPose(rebotarm, arm_control_mode=selected.controller_mode)
    grasp_driver = GraspDriver(
        rebotarm, controller,
        gripper_config=robot_cfg.get("gripper"),
        repo_root=robot_cfg.get("repo_root"),
        motion_config=robot_cfg.get("motion_smoothing"),
        monitor_config=(cfg.get("estop") or {}).get("monitor"),
        trace_config=robot_cfg.get("motion_trace"),
        friction_ff=robot_cfg.get("friction_ff"),
        deep_check_config=robot_cfg.get("deep_check"),
    )
    grasp_driver.start()
    return rebotarm, controller, grasp_driver


def _shutdown(session, grasp_driver, controller, rebotarm, ready, cfg, out_dir,
              reason: str = "exit") -> str:
    """Wait for TeachLock handover, then lift → ready → end (or hold)."""
    from utils.estop import get_active as _estop_get

    if session is not None and getattr(session, "active", False):
        session.request_abort(reason)
    wait_teach_handover(session, grasp_driver, controller)
    es = _estop_get()
    kind = "held"
    if controller is not None and getattr(controller, "_running", False):
        kind = safe_exit(controller, grasp_driver, ready, es, cfg)
        print(f"[Exit] {kind}")
    elif rebotarm is not None and (es is None or not getattr(es, "latched", False)):
        rebotarm.disconnect()
        kind = "ended"
    dump_motion_trace(grasp_driver, out_dir / "motion_trace.npz")
    return kind


def _print_estop_udp(hk) -> None:
    """Operator must see udp : ACTIVE before dragging. FAILED = port 47811 taken."""
    if hk is None:
        return
    udp = str((hk.status or {}).get("udp") or "")
    if udp.startswith("ACTIVE"):
        return
    print("[TCP] 急停 UDP 未激活（启动横幅需要 udp : ACTIVE）。"
          "先结束占用 47811 的进程（另一份 main.py / 触碰脚本），再重开。"
          "现在全局 Ctrl+Space 无效。")


def _coverage_line(samples: list[dict], p_xy) -> str:
    rels = []
    for s in samples:
        r = attitude_report(s, p_xy).get("tilt_vs_radial_deg")
        if r is not None:
            rels.append(f"{r:+.0f}")
    if not rels:
        return ""
    return "已有相对角 " + ",".join(rels) + "°"


def _live(cfg, append_spec: str | None = None) -> int:
    from drivers.camera import make_camera
    from utils.estop import EStopAbort, check_active as _estop_check, install as _estop_install

    ready = cfg.get("robot", {}).get("ready_pose") or {}
    gcfg = (cfg.get("grasp_pipeline") or {}).get("grasp") or {}
    table_z = float(gcfg.get("table_z_m", 0.0))
    cam = make_camera(cfg)
    rebotarm = controller = grasp_driver = None
    session = None
    payload = empty_result()
    samples: list[dict] = []
    append_info: dict | None = None
    p_fixed_xy = None
    if append_spec:
        try:
            src_json = resolve_result_json(append_spec, PROJECT_ROOT)
            loaded, meta = load_layer2_samples(src_json)
        except (OSError, ValueError) as exc:
            print(f"[TCP] 无法追加 {append_spec}: {exc}")
            return 2
        kept, dropped = dedupe_samples(loaded)
        samples = kept
        pf = meta.get("p_fixed_m")
        if pf is not None:
            p_fixed_xy = np.asarray(pf, dtype=np.float64)[:2]
        append_info = {
            "sources": [meta["source"]],
            "path": meta["path"],
            "loaded_n": meta["loaded_n"],
            "kept_n": len(kept),
            "dropped_n": len(dropped),
            "dropped": [
                {"duplicate_of": d["duplicate_of"] + 1,
                 "dup_deg": round(float(d["dup_deg"]), 3)}
                for d in dropped
            ],
        }
        print(f"[TCP] 追加 {meta['source']}: 载入 {meta['loaded_n']} 个，"
              f"去重后 {len(kept)} 个"
              + (f"（去掉 {len(dropped)} 个重复）" if dropped else ""))
        for d in dropped:
            print(f"[TCP]   去掉与样本 {d['duplicate_of']+1} 相同的姿态 "
                  f"（差 {d['dup_deg']:.2f}°）")
        print("[TCP] 本轮只补不同方向；Q = 与旧样本合并求解")
        if p_fixed_xy is not None:
            print("[TCP] " + _coverage_line(samples, p_fixed_xy))
    out_dir = new_result_dir(PROJECT_ROOT)
    done_exit = False
    try:
        cam.open()
        cam.warm_up(8)
        rebotarm, controller, grasp_driver = _connect(cfg)
        _, hk = _estop_install(cfg.get("estop"), controller, grasp_driver, PROJECT_ROOT)
        _print_estop_udp(hk)
        print("[TCP] closing jaw, moving to ready — independent support, e-stop in hand")
        grasp_driver.rest_gripper()
        dur = max(4.0, float(ready.get("duration", 3.0)))
        controller.move_to_traj(
            x=float(ready.get("x", 0.25)), y=float(ready.get("y", 0.0)),
            z=float(ready.get("z", 0.35)), roll=float(ready.get("roll", 0.0)),
            pitch=float(ready.get("pitch", 0.7)), yaw=float(ready.get("yaw", 0.0)),
            duration=dur)
        th = getattr(controller, "_send_thread", None)
        if th is not None and th.is_alive():
            th.join(timeout=dur + 3.0)
        _estop_check()
        session = make_teach_lock(
            grasp_driver, controller, table_z_m=table_z,
            fingertip_beyond_tcp_m=float(gcfg.get("fingertip_beyond_tcp_m", 0.0)),
            jaw_half_span_m=float(gcfg.get("finger_half_span_m", 0.0)))
        grasp_driver.attach_teach_lock(session)
        win = "TCP touch calib"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        print("[TCP] Enter = start teach / freeze+record when LOCKED")
        print("      need >= 6 attitudes (vertical, tilt 30-60, J6 +90). Q = solve  Esc = abort current")
        while True:
            frame, _ = cam.get_frame()
            if frame is None:
                frame = np.zeros((240, 320, 3), np.uint8)
            disp = frame.copy()
            lines = [
                f"samples {len(samples)}/{MIN_POSES}  TEACH {session.state}/{session.lock_status}",
                "Enter=begin or freeze+record   Esc=abort drag   Q=solve",
            ]
            y = 28
            for text in lines:
                cv2.putText(disp, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 215, 255), 2)
                y += 26
            cv2.imshow(win, cv2.resize(disp, None, fx=0.5, fy=0.5))
            key = cv2.waitKey(30) & 0xFF
            _estop_check()
            for kind, pl in session.pop_events():
                if kind == "stiffen_done" and session.result is not None:
                    q = np.asarray(session.result["q_taught_rad"], dtype=np.float64)
                    hit = duplicate_index(q, samples)
                    if hit is not None:
                        ddeg = q_max_diff_deg(q, samples[hit]["q"])
                        print(f"[TCP] 姿态没变，请换姿态"
                              f"（与样本 {hit+1} 差 {ddeg:.2f}° < {DUP_Q_MAX_DEG:.0f}°）")
                    else:
                        rec = frames_at_q(grasp_driver._model, q)
                        rec["source"] = "this_run"
                        samples.append(rec)
                        att = attitude_report(rec, p_fixed_xy)
                        print(f"[TCP] sample {len(samples)}  "
                              f"q_deg={np.round(np.degrees(q), 1).tolist()}  "
                              f"{format_attitude(att)}")
                        cov = _coverage_line(samples, p_fixed_xy)
                        if cov:
                            print(f"[TCP] {cov}")
                elif kind == "abort":
                    print(f"[TCP] abort: {pl.get('reason')}")
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1 or key in (ord("q"), ord("Q")):
                break
            if session.active:
                if key in (13, 10):
                    ans = session.request_finish()
                    if ans == "not_locked":
                        print("[TCP] still FOLLOWING — hold still until LOCKED")
                elif key == 27:
                    session.request_abort("esc")
            else:
                if key in (13, 10):
                    session.request_begin()
                    print("[TCP] SOFTEN — drag closed tips onto the point, hold still, Enter")
        if session.active:
            session.request_abort("quit")
        wait_teach_handover(session, grasp_driver, controller)
        if len(samples) < MIN_POSES:
            print(f"[TCP] only {len(samples)} samples; not solving")
            payload["layer2_tcp"] = {"n": len(samples), "reason": "too few samples"}
            if append_info is not None:
                payload["layer2_tcp"]["append"] = append_info
        else:
            report = analyze_tcp_samples(samples, grasp_driver._model)
            loo = loo_tcp_stability(samples, grasp_driver._model)
            payload["layer2_tcp"] = {
                **report,
                "samples": [
                    {"q": s["q"].tolist(), "T_link6": s["T_link6"].tolist(),
                     "T_gripper_end": s["T_gripper_end"].tolist(),
                     "source": s.get("source")}
                    for s in samples],
                "loo": {
                    "n_ok": loo["n_ok"],
                    "max_jump_mm": loo["max_jump_mm"],
                    "hint": loo["hint"],
                },
            }
            if append_info is not None:
                payload["layer2_tcp"]["append"] = {
                    **append_info,
                    "new_n": sum(1 for s in samples if s.get("source") == "this_run"),
                    "merged_n": len(samples),
                }
            d = report["t_minus_urdf_mm"]
            print(f"[TCP] t_link6 mm {np.round(np.array(report['t_link6_m'])*1000, 2).tolist()}")
            print(f"[TCP] URDF      mm {np.round(np.array(report['t_urdf_link6_m'])*1000, 2).tolist()}")
            print(f"[TCP] t − URDF  mm x={d['x']:+.1f} y={d['y']:+.1f} z={d['z']:+.1f}  |{d['norm']:.1f}|")
            print(f"[TCP] residual RMS {report['residual_rms_mm']:.1f} mm  max {report['residual_max_mm']:.1f} mm")
            print(f"[TCP] gripper_end scatter max {report['gripper_end_scatter']['max_dev_mm']:.1f} mm "
                  f"(tip drift while rotating, URDF TCP)")
            mj = loo.get("max_jump_mm") or {}
            if mj:
                print(f"[TCP] 留一法 t 最大跳动 mm  x={mj['x']:.2f} y={mj['y']:.2f} z={mj['z']:.2f}"
                      f"  ({loo['n_ok']}/{len(samples)} folds)")
            if loo.get("hint"):
                print("[TCP] " + loo["hint"])
            if report["redo_hint"]:
                print("[TCP] " + report["redo_hint"])
        write_result(out_dir / "result.json", payload)
        print(f"[TCP] wrote {out_dir.relative_to(PROJECT_ROOT)}/result.json")
        _shutdown(session, grasp_driver, controller, rebotarm, ready, cfg, out_dir, "quit")
        done_exit = True
        return 0
    except EStopAbort:
        print("[TCP] e-stop — not writing a solve")
        return 2
    finally:
        if not done_exit:
            try:
                _shutdown(session, grasp_driver, controller, rebotarm, ready, cfg, out_dir, "exit")
            except Exception as exc:
                print(f"[Exit] {exc}")
        try:
            cam.close()
        except Exception:
            pass
        cv2.destroyAllWindows()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--append", default=None, metavar="DIR",
                    help="merge samples from Log/touch/<stamp>/result.json, write a new dir")
    args = ap.parse_args()
    if args.selftest:
        return _selftest()
    cfg = load_config(PROJECT_ROOT / args.config)
    ensure_rebot_sdk_in_syspath(cfg.get("robot", {}).get("repo_root"))
    print("[TCP] this will enable TeachLock and move to ready. E-stop in hand, independent support.")
    return _live(cfg, append_spec=args.append)


if __name__ == "__main__":
    raise SystemExit(main())
