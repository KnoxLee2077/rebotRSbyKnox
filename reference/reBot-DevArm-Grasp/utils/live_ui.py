"""L4 UI, inference-worker, e-stop recovery, and clean shutdown helpers.

Extracted from ``scripts/main.py`` (20261127-01 T1-c) with zero behaviour
changes. All monkeypatch-sensitive hooks accept explicit callables or ``ops``
so test patches on ``scripts.main.*`` continue to apply transparently.
"""

from __future__ import annotations

import inspect
import math
import os
import re
import threading
import time
from typing import Any, Callable, Optional

import cv2
import numpy as np

from utils.base_frame_grasp import (
    check_workspace_startup,
    get_end_margin_deg,
    j1_needed_rad,
    j1_reach_margin_rad,
)
from utils.estop import EStopAbort, get_active as _estop_get
from utils.ordinary_grasp import GraspPose
from utils import safe_exit as _safe_exit_mod


class _LiveInferWorker:
    """Capacity-1 latest-frame slot for background YOLO inference (T3).

    The UI thread hands the worker only the NEWEST frame: a submit while
    one frame is still queued replaces it, so a ~11 ms FP16 pass can never
    pile latency behind the 30 FPS capture loop — the green box updates at
    camera rate while the worker runs at most one inference ahead.

    An optional ``global_runner`` shares the same single worker thread and
    ``_run_lock`` at lower priority (wrist frames always drain first) and
    rate-limited by ``global_min_interval_s`` (20261127-03 T2), so Ultralytics
    YOLO is never invoked concurrently from two threads and ``quiesce()``
    parks both pipelines at zero CPU/GPU/GIL during arm motion.
    """

    def __init__(
        self,
        runner: Callable[[np.ndarray, np.ndarray], tuple[list[Any], list[GraspPose]]],
        *,
        global_runner: Optional[Callable[[np.ndarray], Any]] = None,
        global_min_interval_s: float = 0.25,
    ) -> None:
        self._runner = runner
        self._global_runner = global_runner
        self._global_min_interval_s = max(0.0, float(global_min_interval_s))
        self._cv = threading.Condition()
        self._run_lock = threading.Lock()
        self._pending: Optional[tuple[np.ndarray, np.ndarray]] = None
        self._latest: Optional[tuple[list[Any], list[GraspPose]]] = None
        self._pending_global: Optional[np.ndarray] = None
        self._latest_global: Optional[Any] = None
        self._last_global_t: float = -float("inf")
        self._paused = False
        self._closed = False
        self._th = threading.Thread(target=self._run, name="live-infer", daemon=True)
        self._th.start()

    def submit(self, color_bgr: np.ndarray, depth_mm: np.ndarray) -> None:
        with self._cv:
            if self._paused or self._closed:
                return
            self._pending = (color_bgr, depth_mm)   # replace — never queue
            self._cv.notify()

    def submit_global(self, color_bgr: np.ndarray) -> None:
        if self._global_runner is None:
            return
        with self._cv:
            if self._paused or self._closed:
                return
            self._pending_global = color_bgr
            self._cv.notify()

    def poll(self) -> Optional[tuple[list[Any], list[GraspPose]]]:
        with self._cv:
            out = self._latest
            self._latest = None
            return out

    def poll_global(self) -> Optional[Any]:
        with self._cv:
            out = self._latest_global
            self._latest_global = None
            return out

    def quiesce(self) -> None:
        with self._cv:
            self._paused = True
            self._pending = None
            self._pending_global = None
            self._cv.notify_all()
        with self._run_lock:   # wait out the in-flight pass (<=1 frame)
            pass
        with self._cv:
            self._latest = None
            self._latest_global = None

    def resume(self) -> None:
        with self._cv:
            self._paused = False
            self._cv.notify_all()

    def close(self) -> None:
        with self._cv:
            self._closed = True
            self._pending = None
            self._pending_global = None
            self._cv.notify_all()
        th = self._th
        if th.is_alive() and th is not threading.current_thread():
            th.join(timeout=1.0)

    def _run(self) -> None:
        while True:
            wrist_item: Optional[tuple[np.ndarray, np.ndarray]] = None
            global_item: Optional[np.ndarray] = None
            with self._cv:
                while not self._closed:
                    if not self._paused and self._pending is not None:
                        wrist_item = self._pending
                        self._pending = None
                        break
                    if (
                        not self._paused
                        and self._global_runner is not None
                        and self._pending_global is not None
                    ):
                        wait_s = self._global_min_interval_s - (time.monotonic() - self._last_global_t)
                        if wait_s <= 0.0:
                            global_item = self._pending_global
                            self._pending_global = None
                            break
                        self._cv.wait(timeout=wait_s)
                        continue
                    self._cv.wait()
                if self._closed:
                    return
            if wrist_item is not None:
                color_bgr, depth_mm = wrist_item
                try:
                    with self._run_lock:
                        result = self._runner(color_bgr, depth_mm)
                except Exception as exc:
                    print(f"[LiveInfer] inference failed: {exc}")
                    result = None
                with self._cv:
                    if result is not None and not self._paused:
                        self._latest = result
            elif global_item is not None:
                try:
                    with self._run_lock:
                        g_res = self._global_runner(global_item)
                        self._last_global_t = time.monotonic()
                except Exception as exc:
                    print(f"[LiveInfer] global inference failed: {exc}")
                    g_res = None
                    self._last_global_t = time.monotonic()
                with self._cv:
                    if g_res is not None and not self._paused:
                        self._latest_global = g_res


def _waitkey_pumps_real_events(wk: Any = None) -> bool:
    """True only for the real cv2.waitKey builtin or the e-stop wrapper
    around it — a scripted test double (plain function, lambda, Mock)
    must never be called from the motion pump or it would eat the queued
    keys (q_release_offline_check asserts remaining_keys)."""
    if wk is None:
        wk = cv2.waitKey
    return inspect.isbuiltin(wk) or getattr(wk, "_estop_patched", None) is True


class _MotionUIKeepalive:
    """Static-frame UI keepalive while the arm executes a G (T4).

    Same design as IKSession._poll_motion's 'static' motion_view: one
    imshow per stage change (dirty flag), then only <=12.5 Hz waitKey(1)
    event pumps — zero camera reads, zero re-renders, zero GIL load on
    the 500 Hz loop, and the E-key e-stop stays armed."""

    PUMP_PERIOD_S = 0.08

    def __init__(
        self,
        window_name: str,
        display_scale: float,
        display_fn: Callable[[], Optional[np.ndarray]],
    ) -> None:
        self._window_name = window_name
        self._display_scale = display_scale
        self._display_fn = display_fn
        self.stage: Optional[str] = None
        self.dirty = False
        self._last_pump = 0.0

    def show_scaled(
        self,
        img: Optional[np.ndarray],
        overlay_text: Optional[str] = None,
    ) -> None:
        if img is None:
            return
        disp = img
        if overlay_text is not None:
            disp = img.copy()
            cv2.putText(
                disp, overlay_text, (10, 90), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 215, 255), 2,
            )
        if self._display_scale != 1.0:
            disp = cv2.resize(
                disp, None, fx=self._display_scale, fy=self._display_scale,
                interpolation=cv2.INTER_AREA,
            )
        cv2.imshow(self._window_name, disp)

    def stage_hook(self, seg: str) -> None:
        self.stage = seg
        self.dirty = True

    def pump_hook(self) -> None:
        if self.dirty:
            img = self._display_fn()
            if img is not None:
                self.dirty = False
                try:
                    self.show_scaled(img, f"[G: {self.stage}]")
                except Exception:
                    pass
        now = time.monotonic()
        if now - self._last_pump < self.PUMP_PERIOD_S:
            return
        self._last_pump = now
        wk = cv2.waitKey
        if not _waitkey_pumps_real_events(wk):
            return
        try:
            wk(1)
        except Exception:
            pass

    def reset(self) -> None:
        self.stage = None
        self.dirty = False
        self._last_pump = 0.0


def _estop_ctx(text: str) -> None:
    es = _estop_get()
    if es is not None and not es.latched:
        es.context = text


def _estop_recover(
    es: Any,
    controller: Any,
    cam: Any,
    window_name: str,
    display_scale: float,
    *,
    cv2_mod: Any = None,
) -> bool:
    """Main-thread side of an e-stop: keep the window alive (Ctrl+Space / E
    = pause/resume the retrace) until the slow retrace has finished, then
    hand the end pose back to the normal controller. True = ended at ready."""
    cv = cv2_mod or cv2
    last: list[Any] = [None]

    def poll() -> None:
        try:
            f, _ = cam.get_frame()
        except Exception:
            f = None
        if f is not None:
            last[0] = f
        if last[0] is not None:
            disp = last[0].copy()
            cv.putText(disp, es.status_text(), (10, 40), cv.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
            if display_scale != 1.0:
                disp = cv.resize(disp, None, fx=display_scale, fy=display_scale, interpolation=cv.INTER_AREA)
            cv.imshow(window_name, disp)
        cv.waitKey(30)

    print("[E-STOP] waiting for the slow retrace to finish (Ctrl+Space / E = pause/resume)")
    es.wait_finished(poll)
    rep = es.release(controller)
    end_kind = str(rep.get("end_kind", "hold"))
    if rep.get("verified") is False or rep.get("error"):
        print(f"[E-STOP] retrace NOT executed ({rep.get('error')}) — arm holds where it froze. Motion ended.")
    else:
        print(f"[E-STOP] motion ended at {end_kind}. Back to live view (gripper untouched).")
    return end_kind.startswith("ready")


def _scale_servo_px_for_camera(
    vs_cfg: Optional[dict[str, Any]],
    K: np.ndarray,
    *,
    color_w: int,
    color_h: int,
) -> Optional[dict[str, Any]]:
    """Scale 1280x720-calibrated S6 pixel anchors in memory to another resolution via K."""
    ref_w, ref_h = 1280, 720
    if int(color_w) == ref_w and int(color_h) == ref_h:
        return None
    if not isinstance(vs_cfg, dict):
        return None

    ref_fx, ref_fy = 611.7377, 612.1493
    ref_cx, ref_cy = 640.2551, 359.6596
    K_arr = np.asarray(K, dtype=np.float64)
    fx, fy = float(K_arr[0, 0]), float(K_arr[1, 1])
    cx, cy = float(K_arr[0, 2]), float(K_arr[1, 2])
    if fx <= 1.0 or fy <= 1.0:
        return None
    sx = fx / ref_fx
    sy = fy / ref_fy

    def _map_pt(pt: Any) -> list[float]:
        return [
            round(cx + (float(pt[0]) - ref_cx) * sx, 2),
            round(cy + (float(pt[1]) - ref_cy) * sy, 2),
        ]

    old_gap = vs_cfg.get("finger_gap_px")
    old_u_mid: Optional[float] = None
    new_u_mid: Optional[float] = None
    if isinstance(old_gap, (list, tuple)) and len(old_gap) == 2:
        old_u_mid = 0.5 * (float(old_gap[0][0]) + float(old_gap[1][0]))
        new_gap = [_map_pt(old_gap[0]), _map_pt(old_gap[1])]
        vs_cfg["finger_gap_px"] = new_gap
        new_u_mid = 0.5 * (new_gap[0][0] + new_gap[1][0])

    if isinstance(vs_cfg.get("ref_px"), (list, tuple)) and len(vs_cfg["ref_px"]) == 2:
        vs_cfg["ref_px"] = _map_pt(vs_cfg["ref_px"])
    if vs_cfg.get("max_reassoc_px") is not None:
        vs_cfg["max_reassoc_px"] = round(max(40.0, float(vs_cfg["max_reassoc_px"]) * sx), 1)
    if vs_cfg.get("wrap_margin_px") is not None:
        vs_cfg["wrap_margin_px"] = round(max(1.0, float(vs_cfg["wrap_margin_px"]) * sx), 2)

    return {
        "old_u_mid": old_u_mid,
        "new_u_mid": new_u_mid,
        "sx": round(sx, 4),
        "sy": round(sy, 4),
        "finger_gap_px": vs_cfg.get("finger_gap_px"),
    }


def _release_on_q(
    grasp_driver: Any,
    *,
    estop_ctx: Callable[[str], None],
    estop: Any,
    controller: Any,
    cam: Any,
    window_name: str,
    display_scale: float,
    estop_recover_fn: Optional[Callable[..., bool]] = None,
) -> tuple[bool, Optional[bool]]:
    """Open gripper on first Q press without disabling motors (legacy helper).

    Returns ``(new_q_armed, new_need_ready_or_None)``.
    """
    recover = estop_recover_fn or _estop_recover
    if grasp_driver is None:
        print("[Q] 夹爪未连接，仅提示；再按一次 Q=结束归位")
        return True, None
    estop_ctx("Q: open gripper")
    try:
        grasp_driver.open_gripper()
        print("[Q] 夹爪已张开。G=继续抓取，再按一次 Q=结束归位")
        return True, None
    except EStopAbort:
        need_ready_val = not recover(estop, controller, cam, window_name, display_scale)
        return False, need_ready_val
    finally:
        estop_ctx("idle (live view)")


def _effective_side_observe_tilt(
    cfg_tilt_deg: Optional[float],
    reach_m: float,
    winner_family: Optional[str] = None,
) -> Optional[float]:
    """Reach-adaptive side-observe tilt (2026-11-22 --side task book T5)."""
    if cfg_tilt_deg is None or float(cfg_tilt_deg) <= 0.0:
        return cfg_tilt_deg
    if winner_family == "top" or float(reach_m) <= 0.42:
        return 0.0
    if float(reach_m) < 0.52:
        return float(cfg_tilt_deg) * (float(reach_m) - 0.42) / 0.10
    return float(cfg_tilt_deg)


def make_live_infer_fns(
    model: Any,
    yolo_opts: dict[str, Any],
    K: np.ndarray,
    depth_quantile: float,
    *,
    estimate_grasps_fn: Callable[..., list[GraspPose]],
) -> tuple[Callable[[np.ndarray], list[Any]], Callable[[np.ndarray, np.ndarray], tuple[list[Any], list[GraspPose]]]]:
    """Build FP16-autocast live prediction & synchronous grasp estimation helpers."""
    def _predict_live(img: np.ndarray) -> list[Any]:
        device = str(yolo_opts.get("device", "cpu"))
        if device.startswith("cuda"):
            try:
                import torch
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    return model.predict(
                        img,
                        verbose=False,
                        device=device,
                        conf=float(yolo_opts.get("conf", 0.25)),
                        iou=float(yolo_opts.get("iou", 0.45)),
                    )
            except Exception:
                pass
        return model.predict(
            img,
            verbose=False,
            device=device,
            conf=float(yolo_opts.get("conf", 0.25)),
            iou=float(yolo_opts.get("iou", 0.45)),
        )

    def _run_live_infer(
        color_bgr: np.ndarray, depth_mm: np.ndarray,
    ) -> tuple[list[Any], list[GraspPose]]:
        res = _predict_live(color_bgr)
        return res, estimate_grasps_fn(res, depth_mm, K, depth_quantile=depth_quantile)

    return _predict_live, _run_live_infer


def warmup_yolo_cuda(
    model: Any,
    yolo_opts: dict[str, Any],
    cam_cfg: dict[str, Any],
    predict_live: Callable[[np.ndarray], list[Any]],
    *,
    dry_run: bool,
) -> None:
    """Validate CUDA availability and pre-warm FP32/FP16 kernels before motor power."""
    if model is not None and str(yolo_opts.get("device", "")).startswith("cuda"):
        try:
            import torch
            cuda_ok = bool(torch.cuda.is_available())
        except Exception:
            cuda_ok = False
        if not cuda_ok:
            print("[YOLO][WARN] CUDA 不可用，自动回退 device='cpu'")
            yolo_opts["device"] = "cpu"
    if (
        model is not None
        and str(yolo_opts.get("device", "")).startswith("cuda")
        and not dry_run
    ):
        try:
            t_warm = time.perf_counter()
            dummy = np.zeros(
                (int(cam_cfg.get("color_height", 720)),
                 int(cam_cfg.get("color_width", 1280)), 3),
                dtype=np.uint8,
            )
            model.predict(
                dummy,
                verbose=False,
                device=yolo_opts["device"],
                conf=float(yolo_opts.get("conf", 0.25)),
                iou=float(yolo_opts.get("iou", 0.45)),
            )
            predict_live(dummy)
            print(
                f"[YOLO] CUDA 预热完成 device={yolo_opts['device']} "
                f"({time.perf_counter() - t_warm:.2f} s)"
            )
        except Exception as exc:
            print(f"[YOLO][WARN] CUDA 预热失败（{exc}）——首次推理可能短暂卡顿")


def log_free_j1_periodic(
    j1_soft_active: bool,
    j1_last_diag_t: float,
    j1_teach_session: Any,
    controller: Any,
    *,
    read_q_fn: Callable[[Any], Any],
) -> float:
    """1 Hz terminal diagnostic print while Free-J1 compliant following is active."""
    if not j1_soft_active:
        return j1_last_diag_t
    now_mono = time.monotonic()
    if now_mono - j1_last_diag_t < 1.0:
        return j1_last_diag_t
    q_val = None
    qd_val = 0.0
    st = "FOLLOW"
    if j1_teach_session is not None:
        st = j1_teach_session.lock_status
        if j1_teach_session.last_q is not None:
            q_val = j1_teach_session.last_q[0]
        if j1_teach_session.last_qd is not None:
            qd_val = j1_teach_session.last_qd[0]
    if q_val is None:
        q_curr = read_q_fn(controller)
        if q_curr is not None and len(q_curr) > 0:
            q_val = q_curr[0]
    if q_val is not None:
        print(
            f"[Free-J1] J1 实测: 角度={math.degrees(q_val):+.1f}°, "
            f"速度={math.degrees(qd_val):+.1f}°/s, status={st}"
        )
    return now_mono


def render_live_preview(
    *,
    color_bgr: np.ndarray,
    last_grasps: list[GraspPose],
    best_live: Optional[GraspPose],
    frozen: bool,
    last_display: Optional[np.ndarray],
    need_ready: bool,
    j1_soft_active: bool,
    j1_teach_session: Any,
    fps_value: float,
    T_hand_eye: Any,
    grasp_driver: Any,
    cfg: dict[str, Any],
    estop_warn: str,
    display_scale: float,
    cam_to_base_fn: Callable[[Any, Any, dict[str, Any]], np.ndarray],
    render_display_fn: Callable[..., np.ndarray],
    cv2_mod: Any = None,
) -> np.ndarray:
    """Render live camera preview with Free-J1 / e-stop status overlays."""
    cv = cv2_mod or cv2
    lock_st = (
        j1_teach_session.lock_status
        if (j1_soft_active and j1_teach_session is not None)
        else "HOLD"
    )
    if need_ready:
        status = f"HELD: G=回ready U=松爪 Q=退出归位 | Ctrl+Space=回溯 | {fps_value:.1f}fps"
    else:
        status = f"J1-FREE [{lock_st}] | G=grasp U=release Q=quit | {fps_value:.1f}fps"
    if frozen and last_display is not None:
        display = last_display.copy()
        cv.putText(display, "[FROZEN]", (10, 54), cv.FONT_HERSHEY_SIMPLEX, 0.55, (0, 215, 255), 2)
        if need_ready:
            cv.putText(
                display,
                "HELD LOW: press G=ready | U=open | Q=quit",
                (10, 82), cv.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2,
            )
    else:
        T_live_cam2base = (
            cam_to_base_fn(T_hand_eye, grasp_driver, cfg)
            if (T_hand_eye is not None and grasp_driver is not None)
            else None
        )
        j1_lo_disp = (
            float(grasp_driver._model.lowerPositionLimit[0])
            if (grasp_driver and hasattr(grasp_driver, "_model"))
            else -2.8
        )
        j1_hi_disp = (
            float(grasp_driver._model.upperPositionLimit[0])
            if (grasp_driver and hasattr(grasp_driver, "_model"))
            else 2.8
        )
        end_margin_deg_disp = get_end_margin_deg(cfg)
        display = render_display_fn(
            color_bgr,
            last_grasps,
            best_live,
            status,
            T_cam2base=T_live_cam2base,
            j1_limits=(j1_lo_disp, j1_hi_disp),
            j1_margin_rad=math.radians(end_margin_deg_disp),
        )
    if estop_warn:
        cv.putText(
            display, estop_warn, (10, display.shape[0] - 14),
            cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2,
        )
    if display_scale != 1.0:
        display = cv.resize(
            display, None, fx=display_scale, fy=display_scale,
            interpolation=cv.INTER_AREA,
        )
    return display


def print_no_valid_grasp_diag(
    snap_grasps: list[GraspPose],
    T_cam2base: Optional[np.ndarray],
    j1_limits: tuple[float, float],
    j1_margin_rad: float,
    end_margin_deg: float,
    max_reach: float,
    steepest_max_tilt: float,
    dropped_reach: int,
) -> None:
    """Print clear reachability / J1-limit diagnostics when no grasp qualifies."""
    if snap_grasps and T_cam2base is not None:
        top = max(snap_grasps, key=lambda g: g.conf)
        p_top = (
            T_cam2base[:3, :3] @ np.asarray(top.position, dtype=np.float64)
            + T_cam2base[:3, 3]
        )
        margin = j1_reach_margin_rad((p_top[0], p_top[1]), j1_limits[0], j1_limits[1])
        reach_xy = float(math.hypot(p_top[0], p_top[1]))
        if margin < j1_margin_rad:
            needed_deg = math.degrees(j1_needed_rad((p_top[0], p_top[1])))
            print(
                f"[G] 物体在 J1 可达范围外：需要 J1={needed_deg:.1f}°，"
                f"限位 ±{math.degrees(abs(j1_limits[1])):.1f}°（余量 {end_margin_deg:.0f}°）。"
                "请把物体移向正前方，或手推 J1 往回转"
            )
            return
        if max_reach > 0.0 and reach_xy > max_reach:
            print(
                f"[G] 物体超出最远抓取距离：实际距离 {reach_xy:.3f} m > max_reach_m={max_reach:.3f} m；"
                f"当前 steepest_max_tilt_deg={steepest_max_tilt:.0f}°"
            )
            return
        msg = "[G] No valid grasp"
        if dropped_reach:
            msg += f" ({dropped_reach} detection(s) beyond reach / J1 limits)"
        print(msg)
        return
    print("[G] No valid grasp")


def shutdown_live_session(
    *,
    active_obs_recorder: Any,
    live_worker: Optional[_LiveInferWorker],
    j1_teach_session: Any,
    j1_soft_active: bool,
    controller: Any,
    grasp_driver: Any,
    cfg: Optional[dict[str, Any]],
    ready_cfg: dict[str, Any],
    q_ready_orig: Any,
    robot_ready: bool,
    estop: Any,
    estop_hotkeys: Any,
    global_cam_session: Any,
    cam: Any,
    ops: Any,
    dataset_recorder: Any = None,
) -> None:
    """Identical teardown sequence from ``scripts/main.py`` finally block.

    20261201-04: ``dataset_recorder`` is optional for backward compatibility;
    it is closed only after the safe-exit/fold sequence has completed.
    """
    _safe_exit_mod._ui_pump_hook = None
    _safe_exit_mod._ui_stage_hook = None
    if active_obs_recorder is not None:
        try:
            active_obs_recorder.stop()
        except Exception:
            pass
    if live_worker is not None:
        live_worker.close()
    if (
        j1_teach_session is not None
        and (
            j1_soft_active
            or getattr(j1_teach_session, "active", False)
            or getattr(j1_teach_session, "wants_arm", False)
        )
    ):
        try:
            ops.stiffen_j1_and_update_ready(
                j1_teach_session, controller, grasp_driver, cfg, ready_cfg, q_ready_orig,
            )
        except Exception as exc:
            print(f"[Exit] J1 stiffen failed: {exc} — safe_exit will hold or retrace from current pose")
    print("\n[Exit] Release gripper and home")
    ops.estop_ctx("shutdown (release gripper + measured rest fold)")
    if grasp_driver is not None and hasattr(grasp_driver, "set_monitor_enabled"):
        grasp_driver.set_monitor_enabled(False)   # no auto e-stop during shutdown
    _prompted = False
    _rounds = 0
    _allow_unf = bool(
        (((cfg or {}).get("robot") or {}).get("rest_settle") or {})
        .get("allow_unfolded_poweroff", False)
    )
    while True:
        _rounds += 1
        try:
            if estop is not None and estop.latched:
                if not ops.estop_exit_hold(estop, controller, prompt=not _prompted):
                    kind = ops.wait_operator_poweroff(
                        "[Exit] 急停后操作员接管", controller, grasp_driver,
                        es=estop, allow_unfolded_poweroff=_allow_unf,
                    )
                    print(f"[Exit] {kind}")
                    break
                _prompted = True
            if _rounds > 4:
                kind = ops.wait_operator_poweroff(
                    "[Exit] 归位中连续多次急停——不再重试", controller, grasp_driver,
                    es=estop, allow_unfolded_poweroff=_allow_unf,
                )
                print(f"[Exit] {kind}")
                break
            try:
                if (
                    robot_ready
                    and grasp_driver is not None
                    and controller is not None
                    and getattr(controller, "_running", False)
                ):
                    grasp_driver.release_gripper()
            except Exception as exc:
                print(f"[Exit] {exc}")
            try:
                if controller is not None and getattr(controller, "_running", False):
                    kind = ops.safe_exit(controller, grasp_driver, ready_cfg, estop, cfg)
                    print(f"[Exit] {kind}")
            except Exception as exc:
                print(f"[Exit] {exc}")
            break
        except EStopAbort:
            continue
        except KeyboardInterrupt:
            if estop is not None and estop.latched:
                estop.force_finish("Ctrl-C during shutdown")
                try:
                    estop.release(controller)
                except Exception:
                    pass
            print("\n[Exit] Ctrl-C during shutdown — exiting now")
            break
    # 20261201-04: flush the asynchronous episode recorder only *after* the
    # safety fold/power-down path above. A slow disk must never delay safe_exit.
    if dataset_recorder is not None:
        try:
            _flush_s = float(
                getattr(getattr(dataset_recorder, "config", None), "flush_timeout_s", 3.0) or 3.0
            )
            close_result = dataset_recorder.close(timeout_s=_flush_s)
            print(
                f"[Dataset] close: completed={close_result.get('completed')} "
                f"dropped_frames={close_result.get('dropped_frames')}"
            )
        except Exception as exc:
            print(f"[Dataset][WARN] recorder close failed: {exc}")
    if estop_hotkeys is not None:
        estop_hotkeys.stop()
    try:
        if global_cam_session is not None and getattr(global_cam_session, "cam", None) is not None:
            global_cam_session.cam.close()
    except Exception:
        pass
    try:
        cam.close()
    except Exception:
        pass
    cv = getattr(ops, "cv2", cv2)
    cv.destroyAllWindows()
    print("Done.")


def prepare_live_startup(
    args: Any,
    *,
    ops: Any,
    validate_side_gates_fn: Callable[[Any, dict[str, Any]], int],
) -> Optional[dict[str, Any]]:
    """Validate CLI flags, backends, --side gates, workspace, and open wrist camera object."""
    if args.side_bias is not None and not args.side:
        print("[Error] --side-bias only applies together with --side")
        return None
    if args.side_mode is not None and not args.side:
        print("[Error] --side-mode only applies together with --side")
        return None
    if args.side_bias is not None and not (0.0 <= float(args.side_bias) <= 5.0):
        print(f"[Error] --side-bias must be in [0, 5], got {args.side_bias}")
        return None
    if args.teach:
        args.stop = True
    place_container_arg = bool(getattr(args, "place_container", False))
    eff_place = bool(
        getattr(args, "place", False) or getattr(args, "auto_clear", False) or place_container_arg
    )
    if (getattr(args, "auto_clear", False) or place_container_arg) and hasattr(args, "place"):
        args.place = True
    if eff_place and (args.stop or args.teach):
        print("[Error] --place / --auto-clear / --place-container cannot be combined with --stop or --teach")
        return None
    try:
        teach_mask = ops.parse_teach_joints(args.teach_joints)
    except ValueError as exc:
        print(f"[Error] {exc}")
        return None

    cfg = ops.load_config(ops.project_root / args.config)

    # 20261201-04: validate dataset recorder configuration and instantiate it
    # before any motor/camera startup work. Invalid config is fail-closed.
    dataset_recorder = None
    dataset_log_cfg = None
    try:
        from utils.dataset_recorder import DatasetRecorder, parse_dataset_log_config
        dataset_log_cfg = parse_dataset_log_config(
            cfg.get("dataset_log"),
            cli_enabled=bool(getattr(args, "dataset_log", False)),
            cli_dir=getattr(args, "dataset_dir", None),
            cli_stream=bool(getattr(args, "dataset_stream", False)),
            cli_stream_fps=getattr(args, "dataset_stream_fps", None),
        )
    except ValueError as exc:
        print(f"[Error] invalid dataset_log configuration: {exc}")
        return None
    except Exception as exc:
        print(f"[Error] dataset_log initialization error: {exc}")
        return None
    if dataset_log_cfg.enabled:
        try:
            dataset_recorder = DatasetRecorder(
                dataset_log_cfg,
                project_root=ops.project_root,
                runtime_config=cfg,
                cv2_mod=getattr(ops, "cv2", None),
            )
            if getattr(dataset_recorder, "enabled", False):
                print(f"[Dataset] recording root: {dataset_recorder.root_dir}")
            else:
                print(
                    f"[Dataset][WARN] recording unavailable "
                    f"({dataset_recorder.disabled_reason}); continuing without dataset capture"
                )
        except Exception as exc:
            print(f"[Dataset][WARN] recorder initialization failed: {exc}; continuing without capture")
            dataset_recorder = None

    mt = cfg.setdefault("robot", {}).setdefault("motion_trace", {})
    mt["enabled"] = bool(
        args.log
        or args.observe_log
        or (dataset_log_cfg.enabled and dataset_log_cfg.save_trace)
    )

    # 20261208-03a: wire scene_3d.cpp_backend and pick_and_place.closed_loop.cpp_backend
    # (opt-in, default false, fail-closed on missing exports, retired keys, or --no-estop).
    if getattr(args, "scene_3d_cpp", False):
        if not (bool(getattr(args, "scene_3d", False)) or bool((cfg.get("scene_3d") or {}).get("enabled", False))):
            print("[Error] --scene-3d-cpp only applies together with --scene-3d")
            return None
        cfg.setdefault("scene_3d", {})["cpp_backend"] = True
    if getattr(args, "scene_3d_live_map", False):
        if not (bool(getattr(args, "scene_3d", False)) or bool((cfg.get("scene_3d") or {}).get("enabled", False))):
            print("[Error] --scene-3d-live-map only applies together with --scene-3d")
            return None
        _pm_sec = cfg.setdefault("scene_3d", {}).setdefault("persistent_map", {})
        if isinstance(_pm_sec, dict):
            _pm_sec["enabled"] = True
    if getattr(args, "place_cpp", False):
        if not eff_place:
            print("[Error] --place-cpp only applies together with --place or --auto-clear")
            return None
        _pp_mut = cfg.setdefault("pick_and_place", {})
        if isinstance(_pp_mut, dict):
            _pp_mut.setdefault("closed_loop", {})["cpp_backend"] = True

    _s3d_sec = cfg.get("scene_3d") or {}
    _pp_sec = cfg.get("pick_and_place") or {}
    _pp_cl = (_pp_sec.get("closed_loop") or {}) if isinstance(_pp_sec, dict) else {}
    _pp_cont = (_pp_sec.get("container") or {}) if isinstance(_pp_sec, dict) else {}
    _estop_sec = cfg.get("estop") or {}
    _retired_backend_key = "rust_" + "backend"
    _retired_guard_key = "rust_" + "guard"
    _retired_keys = []
    if isinstance(_s3d_sec, dict) and _retired_backend_key in _s3d_sec:
        _retired_keys.append(f"scene_3d.{_retired_backend_key} (use scene_3d.cpp_backend)")
    if isinstance(_pp_cl, dict) and _retired_backend_key in _pp_cl:
        _retired_keys.append(f"pick_and_place.closed_loop.{_retired_backend_key} (use cpp_backend)")
    if isinstance(_pp_cont, dict) and _retired_backend_key in _pp_cont:
        _retired_keys.append(f"pick_and_place.container.{_retired_backend_key} (use cpp_backend)")
    if isinstance(_estop_sec, dict) and _retired_guard_key in _estop_sec:
        _retired_keys.append(f"estop.{_retired_guard_key}")
    if _retired_keys:
        print(
            "[Error] Retired Rust config key(s) detected (removed in 20261208-03a): "
            f"{', '.join(_retired_keys)}."
        )
        return None

    _cpp_3d_specs = (
        ("scene_3d.cpp_backend", _s3d_sec, "cpp_backend"),
        ("pick_and_place.closed_loop.cpp_backend", _pp_cl, "cpp_backend"),
        ("pick_and_place.container.cpp_backend", _pp_cont, "cpp_backend"),
    )
    cpp_3d_bad = []
    cpp_3d_enabled = []
    for _name, _sec, _key in _cpp_3d_specs:
        if isinstance(_sec, dict) and _key in _sec:
            _val = _sec[_key]
            if not isinstance(_val, bool):
                cpp_3d_bad.append(f"{_name}={_val!r}")
            elif _val:
                cpp_3d_enabled.append(_name)
    if cpp_3d_bad:
        print(
            "[Error] C++ 3D flag(s) must be booleans (true/false): "
            f"{', '.join(cpp_3d_bad)}."
        )
        return None
    if cpp_3d_enabled:
        estop_off = bool(getattr(args, "no_estop", False)) or (
            isinstance(_estop_sec, dict) and _estop_sec.get("enabled") is False
        )
        if estop_off:
            print(
                f"[Error] C++ 3D backend(s) {', '.join(cpp_3d_enabled)} cannot run with "
                "--no-estop or estop.enabled=false."
            )
            return None
        try:
            from cpp_core import build_info, require_cpp_geometry_3d, require_cpp_spatial_3d  # noqa: PLC0415

            if "scene_3d.cpp_backend" in cpp_3d_enabled or "pick_and_place.closed_loop.cpp_backend" in cpp_3d_enabled:
                require_cpp_spatial_3d()
            if (
                "pick_and_place.closed_loop.cpp_backend" in cpp_3d_enabled
                or "pick_and_place.container.cpp_backend" in cpp_3d_enabled
            ):
                require_cpp_geometry_3d()
            print(f"[cpp-3d] active={', '.join(cpp_3d_enabled)} build={build_info()}")
        except Exception as exc:
            print(f"[Error] C++ 3D backend requested ({', '.join(cpp_3d_enabled)}) but cpp_core unavailable: {exc}")
            return None

    try:
        from utils import cpp_backend as _cppb
        resolved_planner_backend = _cppb.resolve_backend(cfg, args.planner_backend, "planner")
        resolved_rt_backend = _cppb.resolve_backend(cfg, args.rt_backend, "rt")
    except (ValueError, RuntimeError) as exc:
        print(f"[Error] {exc}")
        return None
    _cppb.set_planner_backend(resolved_planner_backend)
    _cppb.set_rt_backend(resolved_rt_backend)
    if resolved_planner_backend == "cpp" or resolved_rt_backend == "cpp":
        print(
            f"[cpp] planner_backend={resolved_planner_backend} "
            f"rt_backend={resolved_rt_backend} "
            f"build={_cppb.build_info()}"
        )
    # 20261209-03 T2: native-owned estop/teach branch — resolve the flag
    # (explicit --native-owned-branch wins, else YAML key; --legacy forces
    # it off) and merge the result into robot.motion_smoothing in memory so
    # GraspDriver picks it up through motion_config. Arming it requires the
    # resolved cpp rt backend + every N3 symbol — refused pre-power-on.
    _ms = (cfg.setdefault("robot", {})
              .setdefault("motion_smoothing", {}))
    _nob_cli = getattr(args, "native_owned_branch", None)
    if getattr(args, "legacy", False):
        native_owned = False
    elif _nob_cli is not None:
        native_owned = bool(_nob_cli)
    else:
        native_owned = bool(_ms.get("native_owned_branch"))
    if native_owned:
        if resolved_rt_backend != "cpp":
            print(
                "[Error] native_owned_branch=true requires rt_backend='cpp' "
                f"(resolved {resolved_rt_backend!r}) — refused pre-power-on"
            )
            return None
        try:
            from cpp_core import require_cpp_native_owned  # noqa: PLC0415
            require_cpp_native_owned()
        except Exception as exc:
            print(
                "[Error] native_owned_branch requires rebuilt cpp_core "
                f"with the N3 symbols: {exc}"
            )
            return None
        print("[N3] native_owned_branch=true (zero-GIL estop/teach engines)")
    _ms["native_owned_branch"] = native_owned
    if getattr(args, "cpp_vision", False):
        try:
            ops.set_cpp_vision_enabled(True)
            ops.vision_cpp()
        except Exception as exc:
            ops.set_cpp_vision_enabled(False)
            print(f"[Error] --cpp-vision: {exc}")
            return None
        print("[Vision] backend=cpp (vision_cloud_core)")
    if getattr(args, "cpp_batch_eval", False):
        cfg.setdefault("grasp_pipeline", {}).setdefault("grasp", {}).setdefault(
            "attitude_select", {},
        )["cpp_batch_eval"] = True
    _att_sec = ((cfg.get("grasp_pipeline") or {}).get("grasp") or {}).get("attitude_select") or {}
    if isinstance(_att_sec, dict) and "cpp_batch_eval" in _att_sec:
        _cbe = _att_sec["cpp_batch_eval"]
        if not isinstance(_cbe, bool):
            print(f"[Error] attitude_select.cpp_batch_eval must be bool, got {_cbe!r}")
            return None
        if _cbe:
            if resolved_planner_backend != "cpp" or not _cppb.is_available() or not _cppb.planner_has("evaluate_candidates_batch"):
                print(
                    "[Error] --cpp-batch-eval / attitude_select.cpp_batch_eval=true "
                    "requires planner_backend='cpp' and rebuilt _rebot_cpp_core."
                )
                return None
            print("[cpp] attitude_select.cpp_batch_eval=true (IkPlannerCore.evaluate_candidates_batch)")
    # 20261208-03c T2: --grasp-3d arms the antipodal pool in memory — same
    # nested-setdefault idiom as cpp_batch_eval. --grasp-3d --legacy was
    # already refused in _apply_launch_profile; a yaml-armed flag under a
    # non-scored effective mode (no side preset to flip it) is refused here
    # too — never silently no-op.
    if getattr(args, "grasp_3d", False):
        cfg.setdefault("grasp_pipeline", {}).setdefault(
            "grasp", {}).setdefault("attitude_select", {},
        )["grasp_3d_enabled"] = True
    if isinstance(_att_sec, dict) and _att_sec.get("grasp_3d_enabled", False):
        if str(_att_sec.get("mode", "legacy")).strip().lower() != "scored" \
                and not getattr(args, "side", False):
            print(
                "[Error] attitude_select.grasp_3d_enabled=true requires "
                "attitude_select.mode=='scored' (--side preset arms it; a "
                "bare legacy-mode run must never silently no-op)"
            )
            return None
        print("[Grasp3D] attitude_select.grasp_3d_enabled=true "
              "(antipodal 6-DoF candidates join the scored pool)")
    if isinstance(_pp_cl, dict) and "corridor_native_backend" in _pp_cl:
        _cnb = _pp_cl["corridor_native_backend"]
        if not isinstance(_cnb, bool):
            print(f"[Error] pick_and_place.closed_loop.corridor_native_backend must be bool, got {_cnb!r}")
            return None
        if _cnb and (not _cppb.is_available() or not _cppb.planner_has("audit_swept_corridor_kinematics")):
            print(
                "[Error] pick_and_place.closed_loop.corridor_native_backend=true "
                "requires rebuilt _rebot_cpp_core with audit_swept_corridor_kinematics."
            )
            return None
    if args.observe_log and resolved_rt_backend != "cpp":
        print(
            "[Obs][WARN] --observe-log 在 rt_backend=python 下运行可能因 GIL "
            "引起 500 Hz 环抖动；建议搭配 --rt-backend cpp"
        )

    if validate_side_gates_fn(args, cfg) != 0:
        return None

    raw_pp = dict(cfg.get("pick_and_place") or {})
    place_mode_arg = getattr(args, "place_mode", None)
    forced_zone = getattr(args, "place_zone", None)
    if eff_place:
        raw_pp["enabled"] = True
    if place_container_arg:
        _c_sec = dict(raw_pp.get("container") or {}) if isinstance(raw_pp.get("container"), dict) else {}
        _c_sec["enabled"] = True
        raw_pp["container"] = _c_sec
        if forced_zone is None:
            forced_zone = "pen_holder"
            if hasattr(args, "place_zone"):
                args.place_zone = forced_zone
        raw_pp["default_zone"] = str(forced_zone)
    if place_mode_arg is not None:
        raw_pp["mode"] = str(place_mode_arg)
    if forced_zone is not None:
        raw_pp["default_zone"] = str(forced_zone)
    if eff_place or place_container_arg or place_mode_arg is not None or forced_zone is not None:
        cfg["pick_and_place"] = raw_pp
    _container_sec = raw_pp.get("container")
    if isinstance(_container_sec, dict) and _container_sec.get("enabled") is True:
        _estop_off_c = bool(getattr(args, "no_estop", False)) or (
            isinstance(_estop_sec, dict) and _estop_sec.get("enabled") is False
        )
        if _estop_off_c or args.stop or args.teach:
            print("[Error] --place-container / pick_and_place.container cannot run with --stop, --teach, or --no-estop")
            return None
    try:
        from utils.place_plan import parse_place_config
        place_cfg = parse_place_config(cfg, project_root=ops.project_root)
    except ValueError as exc:
        print(f"[Error] {exc}")
        return None
    if forced_zone is not None and str(forced_zone) not in place_cfg.zones:
        print(
            f"[Error] --place-zone={forced_zone!r} unknown; "
            f"available zones: {sorted(place_cfg.zones)}"
        )
        return None
    if place_cfg.container_enabled:
        _tgt_name = str(forced_zone or place_cfg.default_zone)
        _tgt_zone = place_cfg.zones.get(_tgt_name)
        _tgt_kind = getattr(_tgt_zone, "kind", None) if _tgt_zone is not None else None
        if _tgt_zone is None or _tgt_kind != "cylinder_container":
            print(
                f"[Error] --place-container target zone {_tgt_name!r} has kind={_tgt_kind!r}, "
                "expected 'cylinder_container'"
            )
            return None
        _r_mm = float(_tgt_zone.container_radius_m or 0.043) * 1000.0
        _h_mm = float(_tgt_zone.container_height_m or 0.098) * 1000.0
        print(
            f"[Place][Container] enabled zone={_tgt_name} xy={_tgt_zone.xy_base_m} "
            f"R={_r_mm:.1f}mm H={_h_mm:.1f}mm tilt={place_cfg.container.place_tilt_range_deg}"
        )
    if getattr(args, "place_teach", False):
        _estop_off_t = bool(getattr(args, "no_estop", False)) or (
            isinstance(_estop_sec, dict) and _estop_sec.get("enabled") is False
        )
        if _estop_off_t or args.stop or args.teach or args.dry_run:
            print("[Error] --place-teach cannot run with --stop, --teach, --dry-run, or --no-estop")
            return None
        print("[Mode] --place-teach enabled: G 抓取回 ready 后按 T 柔顺示教放入并快速复现")

    try:
        j1lead_cfg = ops.parse_j1lead_config(((cfg.get("grasp_pipeline") or {}).get("grasp") or {}))
    except ValueError as exc:
        print(f"[Error] {exc}")
        return None
    ops.set_j1lead_config(cfg)

    try:
        side_reobs_cfg = ops.parse_side_reobserve_cfg(
            ((cfg.get("grasp_pipeline") or {}).get("grasp") or {}).get("reobserve"),
            getattr(args, "side_mode", None),
        )
    except ValueError as exc:
        print(f"[Error] {exc}")
        return None
    if side_reobs_cfg.get("side_mode") == "continuous_retarget":
        if resolved_rt_backend != "cpp" or resolved_planner_backend != "cpp":
            print(
                "[Error] continuous_retarget 要求 --rt-backend cpp 且 "
                "--planner-backend cpp（禁止静默退回 Python 环路）"
            )
            return None
        if not args.side:
            print("[Error] continuous_retarget 只能与 --side 同时使用")
            return None

    robot_cfg = cfg.get("robot", {})
    ops.ensure_rebot_sdk_in_syspath(robot_cfg.get("repo_root"))
    _ws_check = getattr(ops, "check_workspace_startup", check_workspace_startup)
    try:
        _ws_check(cfg)
    except Exception as exc:
        print(f"[WARN] workspace 配置检查跳过: {exc}")
    ready_cfg = robot_cfg.get(
        "ready_pose",
        {"x": 0.25, "y": 0.0, "z": 0.35, "roll": 0.0, "pitch": 1.2, "yaw": 0.0, "duration": 3.0},
    )
    cam_cfg = cfg.setdefault("camera", {})
    if args.cam_res:
        _m = re.match(r"^\s*(\d+)x(\d+)@(\d+)\s*$", str(args.cam_res))
        if not _m:
            print(f"[Error] --cam-res must match WxH@FPS (e.g. 848x480@60), got {args.cam_res!r}")
            return None
        _cw, _ch, _cfps = int(_m.group(1)), int(_m.group(2)), int(_m.group(3))
        if _cw <= 0 or _ch <= 0 or _cfps <= 0:
            print(f"[Error] --cam-res values must be > 0, got {args.cam_res!r}")
            return None
        cam_cfg["color_width"] = _cw
        cam_cfg["color_height"] = _ch
        cam_cfg["depth_width"] = _cw
        cam_cfg["depth_height"] = _ch
        cam_cfg["fps"] = _cfps
        if (_cw, _ch) != (1280, 720) and args.side:
            print(
                f"[Cam] 分辨率已改为 {_cw}x{_ch}@{_cfps}，cam.open() 后将按真实内参 K "
                "在内存中自动换算 S6 finger_gap_px"
            )
    print(f"=== Camera config key: {cam_cfg.get('type')} ===")
    cam = ops.make_camera(cfg)
    if args.cam_align is not None and hasattr(cam, "set_align_mode"):
        cam.set_align_mode(args.cam_align)
    if args.cam_sync and hasattr(cam, "set_frame_sync"):
        cam.set_frame_sync(True)
    if side_reobs_cfg.get("side_mode") == "continuous_retarget":
        _cw_eff = int(cam_cfg.get("color_width", 0) or 0)
        _ch_eff = int(cam_cfg.get("color_height", 0) or 0)
        _fps_eff = int(cam_cfg.get("fps", 0) or 0)
        _align_eff = str(args.cam_align or getattr(cam, "align_mode", "") or "").lower()
        if (_cw_eff, _ch_eff, _fps_eff) != (848, 480, 60) or _align_eff != "hw":
            print(
                "[WARN] continuous_retarget 已在 848x480@60 + hw 对齐上标定；"
                f"当前配置 {_cw_eff}x{_ch_eff}@{_fps_eff} align={_align_eff or 'sw'}，"
                "融合可能拒切并回退 S6/S7"
            )

    # 20261128-02 VLM advisor: parse ALWAYS (illegal config fails closed
    # before power); --vlm activates the client + one non-blocking health
    # probe. require_server_on_startup=true + unreachable -> refuse power.
    vlm_cfg = None
    vlm_client = None
    try:
        from utils.grasp_vlm_advisor import (
            OllamaGraspAdvisorClient, parse_vlm_advisor_config)
        vlm_cfg = parse_vlm_advisor_config(cfg)
    except Exception as exc:
        print(f"[Error] vlm_advisor 配置非法: {exc}")
        return None
    if getattr(args, "vlm", False) and vlm_cfg is not None:
        _vmode = getattr(args, "vlm_mode", None)
        if _vmode:
            vlm_cfg.mode = str(_vmode)
        vlm_client = OllamaGraspAdvisorClient(vlm_cfg)
        _vok, _vmsg = vlm_client.health_check()
        if _vok:
            print(f"[VLM] advisor online: {_vmsg} (mode={vlm_cfg.mode})")
        elif vlm_cfg.require_server_on_startup:
            print(f"[Error] --vlm 本地 VLM 服务不可达（{_vmsg}）"
                  " 且 require_server_on_startup=true，拒绝上电")
            return None
        else:
            print(f"[VLM][WARN] 本地服务未连通（{_vmsg}），"
                  "将自动退回纯几何选解")

    # 20261128-05 Rev.1 scene_3d: always validate BEFORE motor power (fail-closed).
    scene_3d_cfg = None
    try:
        from utils.scene_3d import parse_scene_3d_config
        scene_3d_cfg = parse_scene_3d_config(cfg)
    except Exception as exc:
        print(f"[Error] scene_3d 配置非法: {exc}")
        return None
    if scene_3d_cfg is not None and scene_3d_cfg.persistent_map_enabled:
        _pm_estop_off = bool(getattr(args, "no_estop", False)) or (
            isinstance(_estop_sec, dict) and _estop_sec.get("enabled") is False
        )
        if _pm_estop_off:
            print("[Error] --scene-3d-live-map / scene_3d.persistent_map cannot run with --no-estop or estop.enabled=false")
            return None
        if scene_3d_cfg.cpp_backend:
            try:
                from cpp_core import require_cpp_spatial_3d  # noqa: PLC0415

                require_cpp_spatial_3d()
            except Exception as exc:
                print(f"[Error] scene_3d.persistent_map with cpp_backend=true missing PersistentWorldMapCore: {exc}")
                return None
    # 20261129-02: opt-in Orbbec SDK native depth filter chain (Spatial +
    # Temporal + HoleFilling) BEFORE cam.open() in main(); runtime hot-toggle
    # stays available through the 3D viewer. Default off -> bitwise unchanged.
    _s3d_on = bool(getattr(args, "scene_3d", False)) or bool(
        scene_3d_cfg is not None and scene_3d_cfg.enabled
    )
    _s3d_sdk = bool(getattr(scene_3d_cfg, "sdk_depth_filters", False)) or bool(
        (cfg.get("camera") or {}).get("depth_filters", False)
    )
    if _s3d_on and _s3d_sdk and hasattr(cam, "set_depth_filters"):
        try:
            cam.set_depth_filters(True)
            print("[Scene3D] 奥比 SDK 三联深度滤波已预设（cam.open() 时挂载 "
                  "SpatialAdvancedFilter+TemporalFilter+HoleFillingFilter）")
        except Exception as exc:
            print(f"[Scene3D][WARN] SDK 深度滤波挂载失败（降级原始深度）: {exc}")
    if (
        dataset_recorder is not None
        and getattr(dataset_recorder, "enabled", False)
        and dataset_log_cfg is not None
        and dataset_log_cfg.stream_fps > 0.0
    ):
        from utils.dataset_recorder import ThreadedWristCamTap  # noqa: PLC0415

        cam = ThreadedWristCamTap(cam)
        print(
            f"[Dataset] continuous stream tap active: "
            f"{dataset_log_cfg.stream_fps:.1f} Hz (depth={dataset_log_cfg.stream_save_depth})"
        )
    return {
        "cfg": cfg,
        "teach_mask": teach_mask,
        "resolved_planner_backend": resolved_planner_backend,
        "resolved_rt_backend": resolved_rt_backend,
        "j1lead_cfg": j1lead_cfg,
        "side_reobs_cfg": side_reobs_cfg,
        "robot_cfg": robot_cfg,
        "ready_cfg": ready_cfg,
        "cam_cfg": cam_cfg,
        "cam": cam,
        "place_cfg": place_cfg,
        "vlm_cfg": vlm_cfg,
        "vlm_client": vlm_client,
        "scene_3d_cfg": scene_3d_cfg,
        "dataset_log_cfg": dataset_log_cfg,
        "dataset_recorder": dataset_recorder,
    }


def draw_vlm_hud(disp: np.ndarray, vlm_state_txt: str,
                 cv2_mod: Any = None) -> None:
    """ASCII-only VLM status strip for the preview window (Chinese thought
    is printed to the terminal instead — putText would mojibake it)."""
    cv = cv2_mod if cv2_mod is not None else cv2
    if disp is None or not vlm_state_txt:
        return
    txt = str(vlm_state_txt).encode("ascii", "replace").decode("ascii")
    try:
        cv.putText(disp, txt, (10, max(18, int(disp.shape[0]) - 36)),
                   cv.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
    except Exception:
        pass


def draw_vlm_target_overlay(disp: np.ndarray,
                            bbox_xyxy: Optional[tuple[int, int, int, int]],
                            label: str = "TARGET",
                            cv2_mod: Any = None) -> None:
    """Highlight the VLM semantically locked candidate box in cyan-yellow."""
    cv = cv2_mod if cv2_mod is not None else cv2
    if disp is None or bbox_xyxy is None or len(bbox_xyxy) < 4:
        return
    try:
        h, w = int(disp.shape[0]), int(disp.shape[1])
        x1 = max(0, min(w - 1, int(bbox_xyxy[0])))
        y1 = max(0, min(h - 1, int(bbox_xyxy[1])))
        x2 = max(0, min(w - 1, int(bbox_xyxy[2])))
        y2 = max(0, min(h - 1, int(bbox_xyxy[3])))
        if x2 <= x1 or y2 <= y1:
            return
        cv.rectangle(disp, (x1, y1), (x2, y2), (255, 255, 0), 3)
        txt = str(label or "TARGET").encode("ascii", "replace").decode("ascii")
        cv.putText(disp, txt, (x1, max(18, y1 - 8)),
                   cv.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 0), 2, cv.LINE_AA)
    except Exception:
        pass


def inspect_opened_camera(
    cam: Any,
    cam_cfg: dict[str, Any],
    cfg: dict[str, Any],
    args: Any,
) -> Optional[np.ndarray]:
    """Validate color/depth alignment dimensions and scale S6 anchors by actual K."""
    K = cam.K.astype(np.float32)
    device_name = getattr(cam, "device_name", None)
    if isinstance(device_name, str) and device_name:
        print(f"[Camera] SDK device: {device_name}")
    meta0 = getattr(cam, "last_frame_meta", None) or {}
    c_shape = meta0.get("color_shape")
    d_shape = meta0.get("depth_shape")
    if c_shape and d_shape and list(c_shape) != list(d_shape):
        print(
            f"[Error] 相机 Color {c_shape} 与 Depth {d_shape} 输出尺寸不一致，"
            "禁止上电（避免内参 K 尺度错位）"
        )
        return None
    act_h, act_w = (
        (int(c_shape[0]), int(c_shape[1]))
        if c_shape else (int(cam_cfg.get("color_height", 720)), int(cam_cfg.get("color_width", 1280)))
    )
    vs_raw = ((cfg.get("grasp_pipeline") or {}).get("grasp") or {}).get("visual_servo")
    scaled_vs = _scale_servo_px_for_camera(vs_raw, K, color_w=act_w, color_h=act_h)
    if scaled_vs is not None and scaled_vs.get("new_u_mid") is not None:
        print(
            f"[Cam] 已按 {act_w}x{act_h} 内参 K 自动换算 S6 finger_gap_px: "
            f"u_mid {scaled_vs['old_u_mid']:.1f} -> {scaled_vs['new_u_mid']:.1f} px "
            f"(scale={scaled_vs['sx']:.3f}x)"
        )
    if args.cam_align or args.cam_res or args.cam_sync or args.observe_log:
        print(
            f"[Camera] active align={getattr(cam, 'active_align_mode', 'unknown')} "
            f"color={getattr(cam, 'actual_color_profile', None)} "
            f"depth={getattr(cam, 'actual_depth_profile', None)} "
            f"sync={bool(args.cam_sync)}"
        )
    return K


# ---------------------------------------------------------------------------
# Reused Gemini 305 RGB + Aligned RGB-D Live Preview (restored from
# backup/pre-purge-20261107:scripts/rs_cam_view.py & rs_three_view.py)
# ---------------------------------------------------------------------------

_RGBD_PROBE_HALF = 3
_RGBD_TABLE_TOL_MM = 4.0
_RGBD_HEIGHT_TOP_MM = 60.0
_RGBD_PLANE_EVERY = 5
_RGBD_EDGE_MM = 8.0
_RGBD_EDGE_REL = 0.02
_RGBD_EDGE_MIN_PX = 40
_RGBD_SHADE_BLUR = 15
_RGBD_SHADE_WEIGHT = 0.35
_RGBD_TABLE_PICK_HALF = 75


def has_desktop_display() -> bool:
    """True when an X11 or Wayland desktop display is available for HighGUI."""
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def _rgbd_k_params(shape: tuple[int, int], K: Optional[np.ndarray]) -> Optional[tuple[float, float, float, float]]:
    if K is None:
        return None
    k_arr = np.asarray(K, dtype=np.float64)
    if k_arr.shape != (3, 3) or not np.all(np.isfinite(k_arr)):
        return None
    fx, fy, cx, cy = float(k_arr[0, 0]), float(k_arr[1, 1]), float(k_arr[0, 2]), float(k_arr[1, 2])
    if fx <= 1e-6 or fy <= 1e-6:
        return None
    # K was calibrated at native camera resolution; infer scale if mm is downsampled
    # using principal point ~ half-width / half-height only when explicitly tracked by caller,
    # or caller passes scaled K matching ``shape``.
    del shape
    return fx, fy, cx, cy


def rgbd_rays(
    shape: tuple[int, int],
    K: Optional[np.ndarray],
    cache: Optional[dict[Any, Any]] = None,
) -> Optional[tuple[np.ndarray, np.ndarray, float]]:
    """Per-pixel (x/z, y/z, fx) cached on image shape & intrinsics."""
    kp = _rgbd_k_params(shape, K)
    if kp is None:
        return None
    fx, fy, cx, cy = kp
    h, w = int(shape[0]), int(shape[1])
    key = (h, w, round(fx, 4), round(fy, 4), round(cx, 4), round(cy, 4))
    if cache is not None and key in cache:
        return cache[key]
    u = ((np.arange(w, dtype=np.float32) - np.float32(cx)) / np.float32(fx))
    v = ((np.arange(h, dtype=np.float32) - np.float32(cy)) / np.float32(fy))[:, None]
    out = (np.broadcast_to(u, (h, w)), np.broadcast_to(v, (h, w)), fx)
    if cache is not None:
        cache.clear()
        cache[key] = out
    return out


def rgbd_probe_pixel(
    mm: np.ndarray,
    u: int,
    v: int,
    K: Optional[np.ndarray] = None,
    *,
    ray_cache: Optional[dict[Any, Any]] = None,
) -> tuple[Optional[float], Optional[tuple[float, float, float]]]:
    """Median depth (mm) and camera-frame XYZ (mm) over a small window around (u, v)."""
    h, w = mm.shape[:2]
    if h <= 0 or w <= 0:
        return None, None
    uc = max(0, min(w - 1, int(u)))
    vc = max(0, min(h - 1, int(v)))
    patch = mm[
        max(0, vc - _RGBD_PROBE_HALF):min(h, vc + _RGBD_PROBE_HALF + 1),
        max(0, uc - _RGBD_PROBE_HALF):min(w, uc + _RGBD_PROBE_HALF + 1),
    ]
    good = patch[(patch > 0) & np.isfinite(patch)]
    if good.size == 0:
        return None, None
    z = float(np.median(good))
    rays = rgbd_rays((h, w), K, ray_cache)
    if rays is None:
        return z, None
    rx, ry, _ = rays
    return z, (float(rx[vc, uc]) * z, float(ry[vc, uc]) * z, z)


def _rgbd_smooth(mm: np.ndarray, ksize: int = 5, *, cv2_mod: Any = None) -> tuple[np.ndarray, np.ndarray]:
    cv = cv2_mod or cv2
    clean = np.where(np.isfinite(mm) & (mm > 0.0), mm, 0.0).astype(np.float32)
    valid = (clean > 0.0).astype(np.float32)
    num = cv.GaussianBlur(clean, (ksize, ksize), 0)
    den = cv.GaussianBlur(valid, (ksize, ksize), 0)
    return num / np.maximum(den, 1e-3), den > 0.3


def _rgbd_shade(z: np.ndarray, fx: float, *, cv2_mod: Any = None) -> np.ndarray:
    cv = cv2_mod or cv2
    px = np.maximum(z, 1.0) / max(1.0, float(fx))
    nx = -cv.Sobel(z, cv.CV_32F, 1, 0, ksize=3) / (8.0 * px)
    ny = -cv.Sobel(z, cv.CV_32F, 0, 1, ksize=3) / (8.0 * px)
    lit = (-0.5 * nx - 0.5 * ny + 0.707) / np.sqrt(nx * nx + ny * ny + 1.0)
    return np.clip(lit / 0.707, 0.0, 1.0)


def _rgbd_edges(z: np.ndarray, valid: np.ndarray, *, cv2_mod: Any = None) -> np.ndarray:
    cv = cv2_mod or cv2
    lap = np.abs(cv.Laplacian(z, cv.CV_32F, ksize=3))
    eroded = cv.erode(valid.astype(np.uint8), None).astype(bool)
    edge = (lap > np.maximum(_RGBD_EDGE_MM, _RGBD_EDGE_REL * z)) & eroded
    n, labels, stats, _ = cv.connectedComponentsWithStats(edge.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, dtype=bool)
    if n > 1:
        keep[1:] = stats[1:, cv.CC_STAT_AREA] >= _RGBD_EDGE_MIN_PX
    return keep[labels]


def _rgbd_colorize(t: np.ndarray, *, cv2_mod: Any = None) -> np.ndarray:
    cv = cv2_mod or cv2
    return cv.applyColorMap((np.clip(t, 0.0, 1.0) * 255.0).astype(np.uint8), cv.COLORMAP_TURBO)


def rgbd_fit_table_plane(
    mm: np.ndarray,
    K: Optional[np.ndarray],
    *,
    far_mm: float = 500.0,
    roi: Optional[tuple[int, int]] = None,
    rng: Optional[np.random.Generator] = None,
    ray_cache: Optional[dict[Any, Any]] = None,
) -> Optional[tuple[np.ndarray, float]]:
    """RANSAC dominant plane (table) matching backup rs_cam_view._fit_plane."""
    rays = rgbd_rays(mm.shape[:2], K, ray_cache)
    if rays is None:
        return None
    sel = (mm > 0) & np.isfinite(mm) & (mm < float(far_mm))
    if roi is not None:
        h, w = mm.shape[:2]
        u, v = max(0, min(w - 1, int(roi[0]))), max(0, min(h - 1, int(roi[1])))
        win = np.zeros_like(sel)
        win[
            max(0, v - _RGBD_TABLE_PICK_HALF):min(h, v + _RGBD_TABLE_PICK_HALF + 1),
            max(0, u - _RGBD_TABLE_PICK_HALF):min(w, u + _RGBD_TABLE_PICK_HALF + 1),
        ] = True
        sel &= win
    vs, us = np.nonzero(sel)
    if us.size < 800:
        return None
    gen = rng if rng is not None else np.random.default_rng(0)
    pick = gen.choice(us.size, size=min(2500, us.size), replace=False)
    rx, ry, _ = rays
    z = mm[vs[pick], us[pick]]
    pts = np.stack((rx[vs[pick], us[pick]] * z, ry[vs[pick], us[pick]] * z, z), axis=1)
    best, best_count = None, 0
    for _ in range(90):
        a, b, c = pts[gen.choice(len(pts), 3, replace=False)]
        n = np.cross(b - a, c - a)
        norm = float(np.linalg.norm(n))
        if norm < 1e-6:
            continue
        n /= norm
        inliers = np.abs(pts @ n - float(n @ a)) < _RGBD_TABLE_TOL_MM
        cnt = int(inliers.sum())
        if cnt > best_count:
            best, best_count = inliers, cnt
    if best is None or best_count < 0.25 * len(pts):
        return None
    inl = pts[best]
    centre = inl.mean(axis=0)
    n = np.linalg.svd(inl - centre, full_matrices=False)[2][-1]
    d = -float(n @ centre)
    return (n, d) if d > 0.0 else (-n, -d)


def tile_preview_panel(
    frame: np.ndarray,
    title: str,
    width: int,
    height: int,
    *,
    cv2_mod: Any = None,
) -> tuple[np.ndarray, tuple[int, int, int, int, int, int]]:
    """Letterbox ``frame`` below a 36px dark header (from backup rs_three_view.tile)."""
    cv = cv2_mod or cv2
    pw, ph = max(64, int(width)), max(48, int(height))
    panel = np.full((ph + 36, pw, 3), 24, dtype=np.uint8)
    h, w = frame.shape[:2]
    scale = min(pw / max(1, w), ph / max(1, h))
    rw, rh = max(1, round(w * scale)), max(1, round(h * scale))
    x, y = (pw - rw) // 2, 36 + (ph - rh) // 2
    interp = cv.INTER_AREA if scale < 1.0 else cv.INTER_LINEAR
    panel[y:y + rh, x:x + rw] = cv.resize(frame, (rw, rh), interpolation=interp)
    cv.putText(panel, str(title), (10, 24), cv.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv.LINE_AA)
    return panel, (x, y, rw, rh, w, h)


def _scale_K_for_shape(K: Optional[np.ndarray], src_hw: tuple[int, int], dst_hw: tuple[int, int]) -> Optional[np.ndarray]:
    if K is None:
        return None
    k_arr = np.asarray(K, dtype=np.float64).copy()
    if k_arr.shape != (3, 3):
        return None
    sh, sw = src_hw
    dh, dw = dst_hw
    if sw <= 0 or sh <= 0 or (sw == dw and sh == dh):
        return k_arr
    sx, sy = float(dw) / float(sw), float(dh) / float(sh)
    k_arr[0, 0] *= sx
    k_arr[0, 2] *= sx
    k_arr[1, 1] *= sy
    k_arr[1, 2] *= sy
    return k_arr


def _draw_rgbd_crosshair(img: np.ndarray, u: int, v: int, text: str, *, cv2_mod: Any = None) -> None:
    cv = cv2_mod or cv2
    cv.drawMarker(img, (u, v), (255, 255, 255), cv.MARKER_CROSS, 22, 3)
    cv.drawMarker(img, (u, v), (0, 0, 255), cv.MARKER_CROSS, 22, 1)
    org = (min(u + 10, max(10, img.shape[1] - 240)), max(v - 10, 26))
    cv.putText(img, text, org, cv.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv.LINE_AA)
    cv.putText(img, text, org, cv.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1, cv.LINE_AA)


def _draw_rgbd_legend(img: np.ndarray, mode: str, near_mm: float, far_mm: float, plane_ok: bool, *, cv2_mod: Any = None) -> None:
    cv = cv2_mod or cv2
    h, w = img.shape[:2]
    bw = min(200, max(60, w - 24))
    bh = 10
    x0, y0 = 10, max(8, h - 28)
    bar = _rgbd_colorize(np.linspace(0.0, 1.0, bw)[None, :].repeat(bh, axis=0), cv2_mod=cv)
    img[y0:y0 + bh, x0:x0 + bw] = bar
    if mode == "height":
        lo, hi = ("table" if plane_ok else "no plane"), f"+{_RGBD_HEIGHT_TOP_MM:.0f}mm"
    else:
        lo, hi = f"{far_mm:.0f}mm", f"{near_mm:.0f}mm"
    for text, x in ((lo, x0), (hi, max(x0 + 48, x0 + bw - 54))):
        cv.putText(img, text, (x, min(h - 4, y0 + bh + 14)), cv.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 2, cv.LINE_AA)
        cv.putText(img, text, (x, min(h - 4, y0 + bh + 14)), cv.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv.LINE_AA)


def render_rgbd_split_panel(
    color_bgr: np.ndarray,
    depth_mm: Optional[np.ndarray],
    *,
    K: Optional[np.ndarray] = None,
    near_mm: float = 100.0,
    far_mm: float = 500.0,
    mode: str = "depth",
    plane: Optional[tuple[np.ndarray, float]] = None,
    show_edges: bool = True,
    blend: bool = False,
    probe_uv: Optional[tuple[int, int]] = None,
    panel_width: int = 560,
    title_left: str = "Gemini 305 RGB",
    title_right: Optional[str] = None,
    global_bgr: Optional[np.ndarray] = None,
    title_global: str = "Global Cam",
    hud_text: str = "",
    footer_text: str = "",
    ray_cache: Optional[dict[Any, Any]] = None,
    cv2_mod: Any = None,
) -> tuple[np.ndarray, list[tuple[int, int, int, int, int, int]], dict[str, Any]]:
    """Compose Opus-style side-by-side RGB + aligned Depth/RGB-D view (+ optional Global cam + HUD)."""
    cv = cv2_mod or cv2
    rgb_full = np.asarray(color_bgr)
    h, w = rgb_full.shape[:2]
    pw = max(200, int(panel_width))
    ph = max(120, round(pw * h / max(1, w)))

    if probe_uv is None:
        u_full, v_full = w // 2, h // 2
    else:
        u_full = max(0, min(w - 1, int(probe_uv[0])))
        v_full = max(0, min(h - 1, int(probe_uv[1])))

    rgb_small = cv.resize(rgb_full, (pw, ph), interpolation=cv.INTER_AREA if pw < w else cv.INTER_LINEAR)
    u_s = max(0, min(pw - 1, round(u_full * pw / max(1, w))))
    v_s = max(0, min(ph - 1, round(v_full * ph / max(1, h))))

    probe_z_mm = None
    probe_xyz_mm = None
    height_val_mm = None
    if depth_mm is not None and np.asarray(depth_mm).size > 0:
        mm_full = np.asarray(depth_mm, dtype=np.float32)
        if mm_full.shape[:2] != (h, w):
            mm_full = cv.resize(mm_full, (w, h), interpolation=cv.INTER_NEAREST)
        probe_z_mm, probe_xyz_mm = rgbd_probe_pixel(mm_full, u_full, v_full, K, ray_cache=ray_cache)
        mm_s = cv.resize(mm_full, (pw, ph), interpolation=cv.INTER_NEAREST)
        k_s = _scale_K_for_shape(K, (h, w), (ph, pw))
        z_s, valid_s = _rgbd_smooth(mm_s, cv2_mod=cv)
        rays_s = rgbd_rays((ph, pw), k_s, ray_cache)
        fx_s = rays_s[2] if rays_s is not None else 400.0 * (float(pw) / max(1.0, float(w)))
        shade = _rgbd_shade(_rgbd_smooth(mm_s, _RGBD_SHADE_BLUR, cv2_mod=cv)[0], fx_s, cv2_mod=cv)
        grey = (40.0 + 110.0 * shade).astype(np.uint8)
        far_mask = valid_s & (z_s > float(far_mm))
        h_map = None
        if mode == "height" and plane is not None and rays_s is not None:
            rx, ry, _ = rays_s
            n, d = plane
            h_map = z_s * (float(n[0]) * rx + float(n[1]) * ry + float(n[2])) + float(d)
            col = _rgbd_colorize(0.15 + 0.85 * h_map / _RGBD_HEIGHT_TOP_MM, cv2_mod=cv)
            table_mask = h_map < 1.5 * _RGBD_TABLE_TOL_MM
            col[table_mask] = np.repeat(grey[table_mask, None], 3, axis=1)
            if valid_s[v_s, u_s]:
                height_val_mm = float(h_map[v_s, u_s])
        else:
            span = max(1.0, float(far_mm) - float(near_mm))
            col = _rgbd_colorize(1.0 - (z_s - float(near_mm)) / span, cv2_mod=cv)
        col = (col.astype(np.float32) * ((1.0 - _RGBD_SHADE_WEIGHT) + _RGBD_SHADE_WEIGHT * shade)[..., None]).astype(np.uint8)
        col[far_mask] = np.repeat((grey[far_mask] * 0.5).astype(np.uint8)[:, None], 3, axis=1)
        if show_edges:
            col[_rgbd_edges(z_s, valid_s, cv2_mod=cv) & ~far_mask] = (255, 255, 255)
        col[~valid_s] = 0
        vis_s = cv.addWeighted(rgb_small, 0.5, col, 0.5, 0.0) if blend else col
        label = "no depth" if probe_z_mm is None else f"Z {probe_z_mm:.0f}mm"
        if height_val_mm is not None:
            label += f" H{height_val_mm:+.0f}"
        _draw_rgbd_crosshair(rgb_small, u_s, v_s, label, cv2_mod=cv)
        _draw_rgbd_crosshair(vis_s, u_s, v_s, label, cv2_mod=cv)
        _draw_rgbd_legend(vis_s, mode, near_mm, far_mm, plane is not None, cv2_mod=cv)
        right_title = title_right or f"Aligned {'Height' if mode == 'height' else 'Depth'} | {label}"
    else:
        vis_s = np.full_like(rgb_small, 20)
        cv.putText(vis_s, "Waiting for aligned depth...", (20, ph // 2), cv.FONT_HERSHEY_SIMPLEX, 0.65, (180, 180, 180), 2, cv.LINE_AA)
        right_title = title_right or "Aligned Depth (pending)"

    p_left, rect_l = tile_preview_panel(rgb_small, title_left, pw, ph, cv2_mod=cv)
    p_right, rect_r = tile_preview_panel(vis_s, right_title, pw, ph, cv2_mod=cv)
    top_y_off = 32 if hud_text else 0
    rects = [
        (rect_l[0], rect_l[1] + top_y_off, rect_l[2], rect_l[3], w, h),
        (rect_r[0] + pw, rect_r[1] + top_y_off, rect_r[2], rect_r[3], w, h),
    ]
    rows: list[np.ndarray] = []
    if hud_text:
        hdr = np.full((32, pw * 2, 3), 18, dtype=np.uint8)
        txt = hud_text.encode("ascii", "replace").decode("ascii")
        cv.putText(hdr, txt, (10, 22), cv.FONT_HERSHEY_SIMPLEX, 0.54, (120, 255, 160), 1, cv.LINE_AA)
        rows.append(hdr)
    rows.append(np.hstack((p_left, p_right)))
    if global_bgr is not None and np.asarray(global_bgr).size > 0:
        gb = np.asarray(global_bgr)
        gh, gw = gb.shape[:2]
        gph = max(120, min(ph, round((pw * 2) * gh / max(1, gw))))
        p_glob, _ = tile_preview_panel(gb, title_global, pw * 2, gph, cv2_mod=cv)
        rows.append(p_glob)
    if footer_text:
        ftr = np.full((28, pw * 2, 3), 24, dtype=np.uint8)
        ftxt = footer_text.encode("ascii", "replace").decode("ascii")
        cv.putText(ftr, ftxt, (10, 19), cv.FONT_HERSHEY_SIMPLEX, 0.43, (210, 210, 210), 1, cv.LINE_AA)
        rows.append(ftr)
    info = {
        "probe_uv": (u_full, v_full),
        "probe_z_mm": probe_z_mm,
        "probe_xyz_mm": probe_xyz_mm,
        "height_mm": height_val_mm,
    }
    return np.vstack(rows), rects, info


class AsyncRgbdPreview:
    """Single-slot non-blocking RGB + RGB-D OpenCV preview window for 50 Hz loops.

    Renders ``render_rgbd_split_panel`` on one background thread (capacity-1 slot,
    identical non-queuing pattern as ``_LiveInferWorker``) while executing all
    OpenCV HighGUI calls exclusively on the owner thread.
    """

    _TELEOP_FORWARD_KEYS = {
        32: " ",
        13: "\n",
        10: "\n",
        ord("q"): "q",
        ord("c"): "c",
        ord("v"): "v",
        ord("h"): "h",
        ord("a"): "a",
        ord("s"): "s",
        ord("y"): "y",
        ord("f"): "f",
        ord("x"): "x",
        ord("r"): "r",
    }

    def __init__(
        self,
        *,
        window_name: str = "Gemini 305 Live | RGB + Aligned RGB-D",
        panel_width: int = 560,
        mode: str = "depth",
        blend: bool = False,
        near_mm: float = 100.0,
        far_mm: float = 500.0,
        max_fps: float = 25.0,
        cv2_mod: Any = None,
    ) -> None:
        self._window_name = str(window_name)
        self._panel_width = max(200, int(panel_width))
        self._mode = "height" if str(mode) == "height" else "depth"
        self._blend = bool(blend or str(mode) == "blend")
        self._show_edges = True
        self._near_mm = float(near_mm)
        self._far_mm = float(far_mm)
        self._min_interval_s = 1.0 / max(1.0, float(max_fps))
        self._cv2 = cv2_mod or cv2

        self._cv = threading.Condition()
        self._pending: Optional[tuple[Any, ...]] = None
        self._latest_disp: Optional[tuple[np.ndarray, list[tuple[int, int, int, int, int, int]], dict[str, Any]]] = None
        self._latest_seq = 0
        self._rendered_seq = 0
        self._last_submit_t = -float("inf")
        self._last_cam_seq = -1

        self._plane: Optional[tuple[np.ndarray, float]] = None
        self._plane_locked = False
        self._plane_tick = 0
        self._probe_uv: Optional[tuple[int, int]] = None
        self._rects: list[tuple[int, int, int, int, int, int]] = []
        self._ray_cache: dict[Any, Any] = {}
        self._rng = np.random.default_rng(0)
        self._last_mm_k: Optional[tuple[np.ndarray, Optional[np.ndarray]]] = None
        self._fps_count = 0
        self._fps_t0 = time.perf_counter()
        self._fps_val = 0.0

        self._opened = False
        self._sized = False
        self._closed = False
        self._th: Optional[threading.Thread] = None

    @property
    def opened(self) -> bool:
        return self._opened

    def start(self) -> bool:
        for k, v in (
            ("QT_AUTO_SCREEN_SCALE_FACTOR", "0"),
            ("QT_ENABLE_HIGHDPI_SCALING", "0"),
            ("QT_SCALE_FACTOR", "1"),
        ):
            os.environ.setdefault(k, v)
        try:
            self._cv2.namedWindow(self._window_name, self._cv2.WINDOW_NORMAL | self._cv2.WINDOW_KEEPRATIO)
            self._cv2.setMouseCallback(self._window_name, self._on_mouse)
        except Exception as exc:
            print(f"[teleop][WARN] 无法打开桌面预览窗口 ({exc})，保持无窗口运行", flush=True)
            return False
        self._opened = True
        self._th = threading.Thread(target=self._run, name="teleop-rgbd-preview", daemon=True)
        self._th.start()
        return True

    def _on_mouse(self, event: int, x: int, y: int, _flags: int, _param: Any) -> None:
        if event == getattr(self._cv2, "EVENT_RBUTTONDOWN", 2):
            with self._cv:
                self._probe_uv = None
                self._last_submit_t = -float("inf")
            return
        if event != getattr(self._cv2, "EVENT_LBUTTONDOWN", 1):
            return
        with self._cv:
            rects = list(self._rects)
        for ox, oy, rw, rh, iw, ih in rects:
            if ox <= x < ox + rw and oy <= y < oy + rh:
                u = max(0, min(iw - 1, int((x - ox) * iw / max(1, rw))))
                v = max(0, min(ih - 1, int((y - oy) * ih / max(1, rh))))
                with self._cv:
                    self._probe_uv = (u, v)
                    self._last_submit_t = -float("inf")
                break

    def submit(
        self,
        color_bgr: Optional[np.ndarray],
        depth_mm: Optional[np.ndarray],
        *,
        K: Optional[np.ndarray] = None,
        global_bgr: Optional[np.ndarray] = None,
        hud_text: str = "",
        cam_seq: int = 0,
    ) -> None:
        if not self._opened or self._closed or color_bgr is None:
            return
        now = time.monotonic()
        with self._cv:
            if (now - self._last_submit_t) < self._min_interval_s:
                return
            self._last_submit_t = now
            self._last_cam_seq = int(cam_seq)
            self._pending = (
                color_bgr,
                depth_mm,
                K,
                global_bgr,
                str(hud_text),
            )
            self._cv.notify()

    def _run(self) -> None:
        while True:
            item = None
            with self._cv:
                while not self._closed and self._pending is None:
                    self._cv.wait(timeout=0.1)
                if self._closed:
                    return
                item = self._pending
                self._pending = None
                mode = self._mode
                blend = self._blend
                edges = self._show_edges
                probe_uv = self._probe_uv
                plane_locked = self._plane_locked
                plane = self._plane
            color_bgr, depth_mm, K, global_bgr, hud_text = item
            try:
                self._fps_count += 1
                now_p = time.perf_counter()
                dt_p = now_p - self._fps_t0
                if dt_p >= 1.0:
                    self._fps_val = float(self._fps_count) / dt_p
                    self._fps_count = 0
                    self._fps_t0 = now_p
                if mode == "height" and depth_mm is not None and K is not None and not plane_locked:
                    self._plane_tick += 1
                    if plane is None or (self._plane_tick % _RGBD_PLANE_EVERY == 0):
                        fitted = rgbd_fit_table_plane(
                            np.asarray(depth_mm, dtype=np.float32),
                            K,
                            far_mm=self._far_mm,
                            rng=self._rng,
                            ray_cache=self._ray_cache,
                        )
                        if fitted is not None:
                            plane = fitted
                            with self._cv:
                                self._plane = fitted
                footer = (
                    "LClick:probe RClick:center | m:depth/height b:blend t:lock_table g:edges | "
                    "Space:run/freeze C:prec Q/X:quit E:estop"
                )
                img, rects, info = render_rgbd_split_panel(
                    color_bgr,
                    depth_mm,
                    K=K,
                    near_mm=self._near_mm,
                    far_mm=self._far_mm,
                    mode=mode,
                    plane=plane,
                    show_edges=edges,
                    blend=blend,
                    probe_uv=probe_uv,
                    panel_width=self._panel_width,
                    title_left=f"Gemini 305 RGB | {self._fps_val:.1f} fps",
                    global_bgr=global_bgr,
                    hud_text=hud_text,
                    footer_text=footer,
                    ray_cache=self._ray_cache,
                    cv2_mod=self._cv2,
                )
                with self._cv:
                    self._last_mm_k = (depth_mm, K) if depth_mm is not None else None
                    self._latest_disp = (img, rects, info)
                    self._latest_seq += 1
            except Exception:
                pass

    def pump_window(self) -> Optional[str]:
        """Display latest rendered frame and poll HighGUI keys / window close on owner thread."""
        if not self._opened or self._closed:
            return None
        to_show = None
        with self._cv:
            if self._latest_disp is not None and self._latest_seq > self._rendered_seq:
                self._rendered_seq = self._latest_seq
                to_show = self._latest_disp
        if to_show is not None:
            img, rects, _info = to_show
            with self._cv:
                self._rects = rects
            try:
                self._cv2.imshow(self._window_name, img)
                if not self._sized:
                    self._cv2.resizeWindow(self._window_name, int(img.shape[1]), int(img.shape[0]))
                    self._sized = True
            except Exception:
                pass
        try:
            vis = self._cv2.getWindowProperty(self._window_name, self._cv2.WND_PROP_VISIBLE)
            if self._sized and vis < 1:
                return "__close__"
        except Exception:
            pass
        try:
            raw_k = int(self._cv2.waitKey(1))
        except Exception:
            return None
        if raw_k == -1:
            return None
        code = raw_k & 0xFF
        low = ord(chr(code).lower()) if 32 <= code < 127 else code
        if low == ord("m"):
            with self._cv:
                self._mode = "height" if self._mode == "depth" else "depth"
                self._plane = None
                self._plane_locked = False
                self._last_submit_t = -float("inf")
            return None
        if low == ord("b"):
            with self._cv:
                self._blend = not self._blend
                self._last_submit_t = -float("inf")
            return None
        if low == ord("g"):
            # 20261209-01 T3: edge overlay moved from 'v' to 'g' — 'v' is the
            # teleop clutch key forwarded via _TELEOP_FORWARD_KEYS, and 'e' is
            # the estop window key (must not be swallowed here).
            with self._cv:
                self._show_edges = not self._show_edges
                self._last_submit_t = -float("inf")
            return None
        if low == ord("t"):
            with self._cv:
                if self._plane_locked:
                    self._plane_locked = False
                    self._plane = None
                else:
                    mk = self._last_mm_k
                    uv = self._probe_uv
                    if mk is not None and mk[0] is not None and mk[1] is not None:
                        fitted = rgbd_fit_table_plane(
                            np.asarray(mk[0], dtype=np.float32),
                            mk[1],
                            far_mm=self._far_mm,
                            roi=uv,
                            rng=self._rng,
                            ray_cache=self._ray_cache,
                        )
                        if fitted is not None:
                            self._plane = fitted
                            self._plane_locked = True
                            self._mode = "height"
                self._last_submit_t = -float("inf")
            return None
        return self._TELEOP_FORWARD_KEYS.get(low) or self._TELEOP_FORWARD_KEYS.get(code)

    def stop_worker(self) -> None:
        with self._cv:
            self._closed = True
            self._pending = None
            self._cv.notify_all()
        th = self._th
        self._th = None
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=1.5)

    def close(self) -> None:
        self.stop_worker()
        if self._opened:
            self._opened = False
            try:
                self._cv2.destroyWindow(self._window_name)
                self._cv2.waitKey(1)
            except Exception:
                pass
