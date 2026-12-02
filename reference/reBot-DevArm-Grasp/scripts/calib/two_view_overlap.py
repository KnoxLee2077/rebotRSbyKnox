#!/usr/bin/env python3
"""Static two-viewpoint raw-FK + hand-eye overlap check (L5 calib/diagnostic)."""

from __future__ import annotations

import argparse
import http.server
import json
import math
from pathlib import Path
import select
import sys
import threading
import time
from typing import Any, Optional
import urllib.request

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
_CONTROL_PY = ROOT.parent / "reBotArm_control_py"
if _CONTROL_PY.is_dir() and str(_CONTROL_PY) not in sys.path:
    sys.path.insert(0, str(_CONTROL_PY))

from utils.base_frame_grasp import make_controller_ik_check  # noqa: E402
from utils.camera_utils import load_config, load_hand_eye  # noqa: E402
from utils.http_ui_base import (  # noqa: E402
    LocalThreadingHTTPServer,
    load_inlined_html,
    read_json_body,
    send_bytes,
    send_json,
)
from utils.scene_3d import parse_scene_3d_config  # noqa: E402
from utils.scene_3d_nbv_core import (  # noqa: E402, F401
    OVERLAP_BIN_MAGIC,
    OVERLAP_HEADER_STRUCT,
    PT7_DTYPE,
    CapturedView,
    _build_synthetic_pair,
    _config_joint_offset_deg,
    _deg_array_to_rad,
    _estimate_trimmed_shift_mm,
    _fit_raw_table_plane,
    _get_robot_model,
    _load_view_input,
    _pack_pt7,
    _parse_joint_offset_deg,
    _plane_z_at,
    _print_joint_offset_compare,
    _report_metrics_flat,
    _save_view_npz,
    _stride_K,
    _symmetric_nn_stats,
    _uniform_downsample,
    build_raw_view,
    capture_static_view,
    compute_fk_tcp,
    evaluate_two_view_overlap,
    pack_views_binary,
    print_overlap_report,
    render_overlap_png,
    render_synthetic_boxes,
    save_overlap_session,
    wait_until_still,
)


_OVERLAP_HTML = load_inlined_html(
    'two_view_overlap',
    css_placeholder='/* __INLINE_STYLE__ */',
    js_placeholders={'// __INLINE_SCRIPT__': 'app.js'},
)


class OverlapStateStore:
    """Thread-safe container shared between live capture loop and HTTP UI server."""

    def __init__(self, *, mode: str = "live", interactive: bool = True) -> None:
        self._lock = threading.Lock()
        self._seq = 0
        self.view1: Optional[CapturedView] = None
        self.view2: Optional[CapturedView] = None
        self.report: Optional[dict[str, Any]] = None
        self.out_dir: str = ""
        self.live: dict[str, Any] = {
            "mode": mode,
            "interactive": bool(interactive),
            "j1_deg": None,
            "still_text": "等待连接",
            "status_msg": "请先在角度 1 停稳按 1，再换角度 2 停稳按 2。",
        }
        self._actions: list[str] = []

    def push_action(self, action: str) -> None:
        with self._lock:
            self._actions.append(str(action))

    def pop_action(self) -> Optional[str]:
        with self._lock:
            return self._actions.pop(0) if self._actions else None

    def set_live(self, **kw: Any) -> None:
        with self._lock:
            self.live.update(kw)

    def set_views(
        self,
        view1: Optional[CapturedView],
        view2: Optional[CapturedView],
        report: Optional[dict[str, Any]],
        *,
        out_dir: str = "",
    ) -> None:
        with self._lock:
            self.view1 = view1
            self.view2 = view2
            self.report = report
            if out_dir:
                self.out_dir = out_dir
            self._seq += 1

    def snapshot(self) -> tuple[dict[str, Any], bytes]:
        with self._lock:
            focus = [0.42, -0.10, 0.04]
            fg_pts = [v.pts_fg for v in (self.view1, self.view2) if v is not None and len(v.pts_fg) > 0]
            if fg_pts:
                c = np.mean(np.vstack(fg_pts), axis=0)
                focus = [float(c[0]), float(c[1]), float(c[2])]
            state = {
                "seq": self._seq,
                "has_v1": self.view1 is not None,
                "has_v2": self.view2 is not None,
                "report": self.report,
                "out_dir": self.out_dir,
                "live": dict(self.live),
                "robot1": self.view1.robot_vis if self.view1 is not None else None,
                "robot2": self.view2.robot_vis if self.view2 is not None else None,
                "focus_xyz": focus,
            }
            pkt = pack_views_binary(self._seq, self.view1, self.view2)
            return state, pkt


class TwoViewOverlapServer:
    """Loopback WebGL2 HTTP server for static two-view overlap inspection."""

    def __init__(self, store: OverlapStateStore, host: str = "127.0.0.1", port: int = 8767) -> None:
        self._store = store
        self._host = str(host or "127.0.0.1")
        self._port = int(port)
        self._httpd: Optional[LocalThreadingHTTPServer] = None
        self._th: Optional[threading.Thread] = None

    @property
    def url(self) -> str:
        return f"http://{self._host}:{self._port}"

    def start(self) -> str:
        if self._httpd is not None:
            return self.url
        srv = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                path = self.path.split("?", 1)[0]
                if path in ("/", "/index.html"):
                    send_bytes(self, _OVERLAP_HTML.encode("utf-8"), "text/html; charset=utf-8")
                elif path == "/api/state":
                    st, _ = srv._store.snapshot()
                    send_json(self, st)
                elif path == "/api/views.bin":
                    _, pkt = srv._store.snapshot()
                    send_bytes(self, pkt, "application/octet-stream")
                else:
                    self.send_error(404)

            def do_POST(self) -> None:
                if self.path.split("?", 1)[0] != "/api/action":
                    self.send_error(404)
                    return
                body = read_json_body(self, max_bytes=4096)
                if body is None:
                    send_bytes(self, b'{"ok":false}', "application/json", status=400)
                    return
                act = str(body.get("action") or "").strip()
                if act in ("capture_1", "capture_2", "clear", "safe_exit"):
                    srv._store.push_action(act)
                    send_bytes(self, b'{"ok":true}', "application/json")
                else:
                    send_bytes(self, b'{"ok":false,"error":"unknown action"}', "application/json", status=400)

        httpd = LocalThreadingHTTPServer((self._host, self._port), _Handler)
        self._port = int(httpd.server_address[1])
        self._httpd = httpd
        self._th = threading.Thread(
            target=httpd.serve_forever, kwargs={"poll_interval": 0.15},
            name="two-view-overlap-ui", daemon=True,
        )
        self._th.start()
        return self.url

    def close(self) -> None:
        httpd = self._httpd
        self._httpd = None
        if httpd is not None:
            try:
                httpd.shutdown()
                httpd.server_close()
            except Exception:
                pass
        th = self._th
        self._th = None
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=2.0)


def _run_selftest() -> int:
    import tempfile

    # Case 1: Exact hand-eye -> must PASS (< 3 mm, < 0.3 deg)
    v1_ok, v2_ok, rep_ok = _build_synthetic_pair(err_tilt_deg=0.0, err_shift_m=(0.0, 0.0, 0.0))
    assert rep_ok["verdict_code"] == "PASS", f"expected PASS, got {rep_ok}"
    assert rep_ok["foreground_overlap"]["median_3d_mm"] <= 3.0
    assert rep_ok["plane_consistency"]["normal_angle_deg"] <= 0.3

    # Case 2: Injected 3.5 deg + 14 mm hand-eye error -> must FAIL (> 8 mm / > 1.5 deg)
    v1_bad, v2_bad, rep_bad = _build_synthetic_pair(err_tilt_deg=3.5, err_shift_m=(0.012, -0.008, 0.0))
    assert rep_bad["verdict_code"] == "FAIL", f"expected FAIL, got {rep_bad}"
    assert rep_bad["foreground_overlap"]["median_3d_mm"] > 8.0

    # Save / reload / PNG / WebGL2 HTTP check
    with tempfile.TemporaryDirectory() as td:
        sdir = Path(td) / "sess"
        save_overlap_session(v1_ok, v2_ok, rep_ok, sdir)
        assert (sdir / "view1.npz").is_file()
        assert (sdir / "view2.npz").is_file()
        assert (sdir / "report.json").is_file()
        assert (sdir / "overlap_top_side.png").is_file()
        r1 = _load_view_input(sdir / "view1.npz", {}, None, apply_comp=False, label="view1", robot_model=_get_robot_model())
        r2 = _load_view_input(sdir / "view2.npz", {}, None, apply_comp=False, label="view2", robot_model=_get_robot_model())
        rep_re = evaluate_two_view_overlap(r1, r2)
        assert rep_re["verdict_code"] == "PASS"

        store = OverlapStateStore(mode="selftest", interactive=False)
        store.set_views(v1_ok, v2_ok, rep_ok, out_dir=str(sdir))
        srv = TwoViewOverlapServer(store, port=0)
        try:
            url = srv.start()
            with urllib.request.urlopen(f"{url}/", timeout=2.0) as r:
                assert r.status == 200 and b"TVO1" in r.read()
            with urllib.request.urlopen(f"{url}/api/state", timeout=2.0) as r:
                st = json.loads(r.read().decode("utf-8"))
                assert st["has_v1"] and st["has_v2"] and st["report"]["verdict_code"] == "PASS"
            with urllib.request.urlopen(f"{url}/api/views.bin", timeout=2.0) as r:
                b = r.read()
                assert b[:4] == OVERLAP_BIN_MAGIC and len(b) > 32
        finally:
            srv.close()

    print(
        f"[PASS] two_view_overlap selftest OK | "
        f"clean_med={rep_ok['foreground_overlap']['median_3d_mm']}mm ({rep_ok['verdict_code']}) | "
        f"bad_med={rep_bad['foreground_overlap']['median_3d_mm']}mm "
        f"dAng={rep_bad['plane_consistency']['normal_angle_deg']}deg ({rep_bad['verdict_code']})"
    )
    return 0


def _open_camera_with_args(cfg: dict[str, Any], args: argparse.Namespace) -> Any:
    from drivers.camera import make_camera

    cam_cfg = cfg.setdefault("camera", {})
    if args.cam_res:
        parts = str(args.cam_res).strip().lower().split("@")
        wh = parts[0].split("x")
        if len(wh) != 2 or len(parts) != 2:
            raise ValueError(f"--cam-res must be WxH@FPS, got {args.cam_res!r}")
        cw, ch, cfps = int(wh[0]), int(wh[1]), int(parts[1])
        cam_cfg["color_width"] = cw
        cam_cfg["color_height"] = ch
        cam_cfg["depth_width"] = cw
        cam_cfg["depth_height"] = ch
        cam_cfg["fps"] = cfps
    cam = make_camera(cfg)
    if hasattr(cam, "set_align_mode") and args.cam_align:
        cam.set_align_mode(args.cam_align)
    if hasattr(cam, "set_frame_sync"):
        cam.set_frame_sync(not args.no_cam_sync)
    if hasattr(cam, "set_depth_filters"):
        cam.set_depth_filters(not args.no_sdk_filters)
    cam.open()
    cam.warm_up(12)
    return cam


def _connect_robot(cfg: dict[str, Any]) -> tuple[Any, Any, Any]:
    from drivers.robot.grasp_driver import GraspDriver, ensure_rebot_sdk_in_syspath, selected_arm_config
    from reBotArm_control_py.actuator import RebotArm
    from reBotArm_control_py.controllers import RebotArmEndPose

    robot_cfg = cfg.get("robot") or {}
    ensure_rebot_sdk_in_syspath(robot_cfg.get("repo_root"))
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
        inertia_ff=robot_cfg.get("inertia_ff"),
        payload=robot_cfg.get("payload"),
        deep_check_config=robot_cfg.get("deep_check"),
    )
    grasp_driver.start()
    return rebotarm, controller, grasp_driver


def _resolve_path(raw: str | Path) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (ROOT / p)


def _load_hand_eye_override(hand_eye_arg: Optional[str]) -> Optional[np.ndarray]:
    if not hand_eye_arg:
        return None
    return np.load(str(_resolve_path(hand_eye_arg)), allow_pickle=False)["T_result"].astype(np.float64)


def _run_live(cfg: dict[str, Any], args: argparse.Namespace) -> int:
    from scripts.calib.verify_handeye import rotate_poses_about_base
    from utils.estop import EStopAbort, check_active as _estop_check, get_active as _estop_get, install as _estop_install
    from utils.grasp_flow import _read_arm_joint_positions
    from utils.safe_exit import _move_ready, safe_exit, wait_teach_handover
    from utils.teach_flow import _create_free_j1_teach_lock, _stiffen_teach_lock

    robot_cfg = cfg.get("robot") or {}
    ready_cfg = robot_cfg.get(
        "ready_pose",
        {"x": 0.271892, "y": -0.126785, "z": 0.30, "roll": 0.0, "pitch": 0.7, "yaw": -0.436332313, "duration": 2.0},
    )
    grasp_cfg = ((cfg.get("grasp_pipeline") or {}).get("grasp") or {})
    cam_type = str((cfg.get("camera") or {}).get("type", "orbbec_gemini2"))
    T_hand_eye = _load_hand_eye_override(args.hand_eye)
    if T_hand_eye is None:
        T_hand_eye, _ = load_hand_eye(ROOT, cam_type)
    if T_hand_eye is None:
        print(f"[Error] 未找到手眼标定文件 (camera={cam_type})", file=sys.stderr)
        return 2

    apply_comp = not args.no_comp
    rm = _get_robot_model()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_dir = ROOT / "Log" / "handeye_overlap" / stamp

    # 视觉软零偏（默认关）：--joint-offset-deg 优先，否则读
    # calibration.hand_eye_joint_offset_deg；非法值在打开相机/上电前 fail-closed。
    # 仅作用于视觉坐标链 FK(q6+offset)@T_hand_eye，绝不写电机零点。
    try:
        if getattr(args, "joint_offset_deg", None):
            offset_deg_live = _parse_joint_offset_deg(args.joint_offset_deg)
        else:
            offset_deg_live = _config_joint_offset_deg(cfg)
    except Exception as exc:
        print(f"[Overlap][Error] joint offset 配置非法: {exc}", file=sys.stderr)
        return 2
    joint_offset_rad = _deg_array_to_rad(offset_deg_live)
    if joint_offset_rad is not None:
        print(f"[Overlap] 视觉软零偏已启用 offset_deg={offset_deg_live.tolist()}（仅视觉坐标链）")

    # 20261130-02 T1: 前景工作区裁剪（--no-ws-crop 回退旧全场景口径）。
    ws_crop = not bool(getattr(args, "no_ws_crop", False))
    _s3d = parse_scene_3d_config(cfg)
    ws_xy = (tuple(_s3d.workspace_x_m), tuple(_s3d.workspace_y_m)) if ws_crop else None

    cam = _open_camera_with_args(cfg, args)
    store = OverlapStateStore(mode=("auto" if args.auto else "free-j1"), interactive=(not args.auto))
    srv = TwoViewOverlapServer(store, port=int(args.port))
    rebotarm = controller = grasp_driver = None
    session = estop_hotkeys = None
    view1: Optional[CapturedView] = None
    view2: Optional[CapturedView] = None
    keep_server_after_exit = False
    window_name = "Two-View Static Overlap (1=Red  2=Blue  C=Clear  Q=Quit)"

    try:
        url = srv.start()
        print(f"[Overlap] WebGL2 3D 叠图查看器已启动: {url}")
        rebotarm, controller, grasp_driver = _connect_robot(cfg)
        if not args.no_estop:
            _, estop_hotkeys = _estop_install(cfg.get("estop"), controller, grasp_driver, ROOT)

        print("[Overlap] 移动至 ready 位姿...")
        _move_ready(controller, ready_cfg)
        _estop_check()

        def _read_q() -> np.ndarray:
            return _read_arm_joint_positions(controller)

        if args.auto:
            base_pose = (
                float(ready_cfg["x"]), float(ready_cfg["y"]), float(ready_cfg["z"]),
                float(ready_cfg.get("roll", 0.0)), float(ready_cfg.get("pitch", 0.7)), float(ready_cfg.get("yaw", 0.0)),
            )
            half_d = abs(float(args.auto_delta_deg)) * 0.5
            p1 = rotate_poses_about_base([base_pose], math.radians(-half_d))[0]
            p2 = rotate_poses_about_base([base_pose], math.radians(+half_d))[0]
            ik_chk = make_controller_ik_check(controller)
            q_seed = _read_q()
            for idx, pose in enumerate((p1, p2), start=1):
                from utils.transforms import pose6d_to_mat4
                q_sol = ik_chk(pose6d_to_mat4(*pose), q_seed)
                if q_sol is None:
                    print(f"[Error] --auto 视角 {idx} IK 不可达或关节余量不足，拒绝运动", file=sys.stderr)
                    return 2
                q_seed = np.asarray(q_sol, dtype=np.float64)

            dur = max(1.8, float(ready_cfg.get("duration", 2.0)))
            print(f"[Auto] 移动至视角 1 (ΔJ1={-half_d:+.1f}°)...")
            if not controller.move_to_traj(*p1, duration=dur):
                print("[Error] 视角 1 运动执行失败", file=sys.stderr)
                return 2
            time.sleep(dur + 0.8)
            view1 = capture_static_view(
                cam, _read_q, T_hand_eye, cfg, label="view1",
                apply_comp=apply_comp, robot_model=rm, abort_check=_estop_check,
                joint_offset_rad=joint_offset_rad,
                crop_fg_to_workspace=ws_crop,
            )
            store.set_views(view1, None, None)

            print(f"[Auto] 移动至视角 2 (ΔJ1={+half_d:+.1f}°)...")
            if not controller.move_to_traj(*p2, duration=dur):
                print("[Error] 视角 2 运动执行失败", file=sys.stderr)
                return 2
            time.sleep(dur + 0.8)
            view2 = capture_static_view(
                cam, _read_q, T_hand_eye, cfg, label="view2",
                apply_comp=apply_comp, robot_model=rm, abort_check=_estop_check,
                joint_offset_rad=joint_offset_rad,
                crop_fg_to_workspace=ws_crop,
            )
            if view1 is not None and view2 is not None:
                report = evaluate_two_view_overlap(view1, view2, workspace_xy=ws_xy)
                save_overlap_session(view1, view2, report, out_dir)
                store.set_views(view1, view2, report, out_dir=str(out_dir))
                print_overlap_report(report, out_dir)
                keep_server_after_exit = not args.no_serve
            return 0

        # Default interactive --free-j1 mode
        session = _create_free_j1_teach_lock(
            controller, grasp_driver, grasp_cfg, timeout_s=600.0, log=print,
        )
        grasp_driver.attach_teach_lock(session)
        session.request_begin()
        print("[Overlap] J1 已放柔 (J2-J6 保持刚性，无断电切换)。")
        print("[Overlap] 操作步骤：")
        print("  1. 轻推 J1 到第 1 个角度（让桌面物体进入画面），松手停稳后按 [1]（或网页按钮）拍红色视角；")
        print("  2. 再轻推 J1 转动 25°~45° 到第 2 个角度（同一物体仍在画面），松手停稳后按 [2] 拍青蓝视角；")
        print(f"  3. 打开浏览器查看 3D 叠图: {url} ；检查完毕按 [Q] 或 [Esc] 安全退出。")

        if not args.headless:
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

        q_hist: list[tuple[float, np.ndarray]] = []
        last_report: Optional[dict[str, Any]] = None

        live_cam_fn = getattr(cam, "get_latest_frame", None) or cam.get_frame
        while True:
            _estop_check()
            bgr, _depth = live_cam_fn()
            q_now = _read_q()
            now = time.monotonic()
            q_hist.append((now, q_now))
            q_hist = [(t, qi) for (t, qi) in q_hist if now - t <= 0.43]
            span_deg = 99.0
            if len(q_hist) >= 4 and (q_hist[-1][0] - q_hist[0][0]) >= 0.32:
                qs = np.stack([qi for _, qi in q_hist], axis=0)
                span_deg = float(np.degrees(np.max(qs.max(axis=0) - qs.min(axis=0))))
            is_still = span_deg <= 0.08
            j1_deg = math.degrees(float(q_now[0]))
            store.set_live(
                j1_deg=j1_deg,
                still_text=(f"STILL OK ({span_deg:.3f}°)" if is_still else f"MOVING ({span_deg:.2f}°)"),
            )

            action = store.pop_action()
            if action is None and sys.stdin is not None and sys.stdin.isatty():
                try:
                    if select.select([sys.stdin], [], [], 0.0)[0]:
                        cmd = sys.stdin.readline().strip().lower()
                        if cmd == "1":
                            action = "capture_1"
                        elif cmd == "2":
                            action = "capture_2"
                        elif cmd == "c":
                            action = "clear"
                        elif cmd in ("q", "quit", "exit"):
                            action = "safe_exit"
                except Exception:
                    pass

            if not args.headless:
                disp = bgr.copy() if bgr is not None else np.zeros((480, 848, 3), dtype=np.uint8)
                still_col = (80, 235, 110) if is_still else (40, 180, 255)
                lines = [
                    (f"J1={j1_deg:+.1f} deg | {'STILL OK' if is_still else 'MOVING'} ({span_deg:.2f} deg)", still_col),
                    (f"V1(Red)={'OK' if view1 else '--'}  V2(Cyan)={'OK' if view2 else '--'}  "
                     + (f"[{last_report['verdict_code']}]" if last_report else ""), (230, 240, 250)),
                    ("Keys: 1=Capture V1(Red)  2=Capture V2(Cyan)  C=Clear  Q/Esc=SafeExit", (180, 210, 235)),
                ]
                for idx_l, (txt, col) in enumerate(lines):
                    y_l = 28 + idx_l * 28
                    cv2.putText(disp, txt, (12, y_l), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 4, cv2.LINE_AA)
                    cv2.putText(disp, txt, (12, y_l), cv2.FONT_HERSHEY_SIMPLEX, 0.62, col, 2, cv2.LINE_AA)
                cv2.imshow(window_name, disp)
                key = cv2.waitKey(15) & 0xFF
                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    action = "safe_exit"
                elif key == 49:  # '1'
                    action = "capture_1"
                elif key == 50:  # '2'
                    action = "capture_2"
                elif key in (ord("c"), ord("C")):
                    action = "clear"
                elif key in (ord("q"), ord("Q"), 27):
                    action = "safe_exit"
            else:
                time.sleep(0.02)

            if action == "safe_exit":
                if args.serve_after and view1 is not None and view2 is not None:
                    keep_server_after_exit = True
                break
            if action == "clear":
                view1 = None
                view2 = None
                last_report = None
                store.set_views(None, None, None)
                print("[Overlap] 已清空两视角缓存，可重新拍 1 / 2。")
                continue
            if action in ("capture_1", "capture_2"):
                v_new = capture_static_view(
                    cam, _read_q, T_hand_eye, cfg,
                    label=("view1" if action == "capture_1" else "view2"),
                    apply_comp=apply_comp, robot_model=rm, abort_check=_estop_check,
                    joint_offset_rad=joint_offset_rad,
                    crop_fg_to_workspace=ws_crop,
                )
                if v_new is not None:
                    if action == "capture_1":
                        view1 = v_new
                    else:
                        view2 = v_new
                    if view1 is not None and view2 is not None:
                        last_report = evaluate_two_view_overlap(view1, view2, workspace_xy=ws_xy)
                        save_overlap_session(view1, view2, last_report, out_dir)
                        store.set_views(view1, view2, last_report, out_dir=str(out_dir))
                        print_overlap_report(last_report, out_dir)
                        print(f"[Overlap] 已刷新 WebGL2 3D 查看器: {url} （可继续改角度重拍 1/2，或按 Q 安全退出）")
                    else:
                        store.set_views(view1, view2, None)
                        print("[Overlap] 已抓拍视角 1，请换角度 (+25°~45°) 停稳后按 2。")

        return 0
    except EStopAbort:
        print("[Overlap][E-STOP] 触发急停，保持当前姿态退出")
        return 2
    except KeyboardInterrupt:
        print("\n[Overlap] 收到中断，准备安全退出...")
        return 0
    finally:
        if session is not None:
            try:
                _stiffen_teach_lock(session, controller, grasp_driver)
            except Exception:
                pass
            wait_teach_handover(session, grasp_driver, controller)
        es = _estop_get()
        if controller is not None and getattr(controller, "_running", False):
            try:
                safe_exit(controller, grasp_driver, ready_cfg, es, cfg)
            except Exception as exc:
                print(f"[Exit][WARN] {exc}")
        elif rebotarm is not None and (es is None or not getattr(es, "latched", False)):
            try:
                rebotarm.disconnect()
            except Exception:
                pass
        if estop_hotkeys is not None:
            try:
                estop_hotkeys.stop()
            except Exception:
                pass
        try:
            cam.close()
        except Exception:
            pass
        if not args.headless:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass

        if (out_dir / "report.json").is_file():
            print(f"[Overlap] 后续可零硬件离线复看: python scripts/calib/two_view_overlap.py --replay Log/handeye_overlap/{stamp}")
        if keep_server_after_exit:
            print(f"[Overlap] 机械臂已安全断开；WebGL2 3D 查看器继续运行: {srv.url} （按 Ctrl+C 关闭）")
            try:
                while True:
                    time.sleep(0.5)
            except KeyboardInterrupt:
                pass
        srv.close()


def _run_replay(cfg: dict[str, Any], args: argparse.Namespace) -> int:
    rm = _get_robot_model()
    T_he_override = _load_hand_eye_override(args.hand_eye)

    # 视觉软零偏软补偿对比（默认关）：--joint-offset-deg j1..j6（deg）。
    # 非法输入在任何 IO 前 fail-closed。
    offset_deg: Optional[np.ndarray] = None
    if getattr(args, "joint_offset_deg", None):
        try:
            offset_deg = _parse_joint_offset_deg(args.joint_offset_deg)
        except Exception as exc:
            print(f"[Overlap][Error] --joint-offset-deg 非法: {exc}", file=sys.stderr)
            return 2
    offset_rad = _deg_array_to_rad(offset_deg)

    if args.replay:
        rdir = _resolve_path(args.replay)
        p1, p2 = rdir / "view1.npz", rdir / "view2.npz"
        out_dir = rdir
    else:
        p1, p2 = _resolve_path(args.view1), _resolve_path(args.view2)
        out_dir = ROOT / "Log" / "handeye_overlap" / f"replay_{time.strftime('%Y%m%d-%H%M%S')}"

    apply_comp = not args.no_comp
    # 20261130-02 T1: 前景工作区裁剪（--no-ws-crop 回退旧全场景口径）。
    ws_crop = not bool(getattr(args, "no_ws_crop", False))
    _s3d = parse_scene_3d_config(cfg)
    ws_xy = (tuple(_s3d.workspace_x_m), tuple(_s3d.workspace_y_m)) if ws_crop else None
    v1 = _load_view_input(p1, cfg, T_he_override, apply_comp=apply_comp, label="view1",
                          robot_model=rm, crop_fg_to_workspace=ws_crop)
    v2 = _load_view_input(p2, cfg, T_he_override, apply_comp=apply_comp, label="view2",
                          robot_model=rm, crop_fg_to_workspace=ws_crop)
    report = evaluate_two_view_overlap(v1, v2, workspace_xy=ws_xy)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    render_overlap_png(v1, v2, report, out_dir / "overlap_top_side.png")
    print_overlap_report(report, out_dir)

    if offset_rad is not None:
        # 补偿前后对比：同一对视角用 FK(q6+offset) @ T_hand_eye 重算。
        v1c = _load_view_input(
            p1, cfg, T_he_override, apply_comp=apply_comp, label="view1",
            robot_model=rm, joint_offset_rad=offset_rad,
            crop_fg_to_workspace=ws_crop,
        )
        v2c = _load_view_input(
            p2, cfg, T_he_override, apply_comp=apply_comp, label="view2",
            robot_model=rm, joint_offset_rad=offset_rad,
            crop_fg_to_workspace=ws_crop,
        )
        rep_c = evaluate_two_view_overlap(v1c, v2c, workspace_xy=ws_xy)
        (out_dir / "report_joint_offset.json").write_text(
            json.dumps(rep_c, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        render_overlap_png(v1c, v2c, rep_c, out_dir / "overlap_joint_offset.png")
        _print_joint_offset_compare(report, rep_c, offset_deg, out_dir)
        v1, v2, report = v1c, v2c, rep_c

    if args.no_serve:
        return 0
    store = OverlapStateStore(mode="replay", interactive=False)
    store.set_views(v1, v2, report, out_dir=str(out_dir))
    srv = TwoViewOverlapServer(store, port=int(args.port))
    try:
        url = srv.start()
        print(f"[Overlap] 离线回放 3D 查看器已就绪: {url} （按 Ctrl+C 退出）")
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n[Overlap] 已退出。")
        return 0
    finally:
        srv.close()


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Static two-view raw FK*HandEye overlap diagnostic")
    ap.add_argument("--config", default="config/default.yaml", help="YAML config path relative to DevArm-Grasp")
    ap.add_argument("--port", type=int, default=8767, help="Loopback WebGL2 HTTP port (default 8767)")
    ap.add_argument("--auto", action="store_true", help="Hands-free automatic two-angle J1 capture")
    ap.add_argument("--auto-delta-deg", type=float, default=30.0, help="Total J1 delta in --auto mode (deg, default 30)")
    ap.add_argument("--headless", action="store_true", help="Disable OpenCV preview window (use Web UI / terminal keys)")
    ap.add_argument("--cam-res", default="848x480@60", help="Camera WxH@FPS (default 848x480@60)")
    ap.add_argument("--cam-align", default="hw", choices=("hw", "sw", "auto"), help="D2C align mode (default hw)")
    ap.add_argument("--no-cam-sync", action="store_true", help="Disable Orbbec frame_sync")
    ap.add_argument("--no-sdk-filters", action="store_true", help="Disable Orbbec SDK depth filter chain")
    ap.add_argument("--hand-eye", default=None, help="Optional override hand_eye.npz path")
    ap.add_argument("--joint-offset-deg", default=None, metavar="J1,J2,J3,J4,J5,J6",
                    help="视觉软零偏软补偿（deg，默认关=不传则全0）；--replay 下与 --hand-eye 联用打印补偿前后对比")
    ap.add_argument("--no-comp", action="store_true", help="Ignore hand_eye_compensation_m from YAML")
    ap.add_argument("--no-ws-crop", action="store_true",
                    help="20261130-02 T1 回退开关：前景统计/桌面采样不裁 scene_3d 工作区（旧全场景口径）")
    ap.add_argument("--no-estop", action="store_true", help="Disable Ctrl+Space global e-stop")
    ap.add_argument("--replay", default=None, metavar="DIR", help="Offline replay Log/handeye_overlap/<stamp>")
    ap.add_argument("--view1", default=None, help="Offline view1 (.npz or Log/stop/* dir)")
    ap.add_argument("--view2", default=None, help="Offline view2 (.npz or Log/stop/* dir)")
    ap.add_argument("--no-serve", action="store_true", help="Print report + save PNG and exit without starting web server")
    ap.add_argument("--serve-after", action="store_true", help="Keep WebGL2 viewer open after safe-exiting the arm")
    ap.add_argument("--selftest", action="store_true", help="Run zero-hardware self-test and exit")
    return ap


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.selftest:
        return _run_selftest()
    if bool(args.view1) ^ bool(args.view2):
        raise SystemExit("require both --view1 and --view2 together")
    cfg_path = _resolve_path(args.config)
    cfg = load_config(cfg_path) if cfg_path.is_file() else {}
    if args.replay or (args.view1 and args.view2):
        return _run_replay(cfg, args)
    return _run_live(cfg, args)


if __name__ == "__main__":
    raise SystemExit(main())
