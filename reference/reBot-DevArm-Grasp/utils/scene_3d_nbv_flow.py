"""L4 live NBV orchestration (NbvHub, LiveNbv, embedded request runner).

Extracted from scripts/analysis/scene_3d_nbv_live.py in 20261130-03 T2 so
scripts/main.py stays strictly L4 -> L4/L3/L2/L1/L0 without importing L5.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
import json
import math
from pathlib import Path
import queue
import threading
import time
from typing import Any, Callable, Optional

import numpy as np

from utils.base_frame_grasp import (
    fingertip_floor_drop_m,
    make_controller_ik_check,
    palm_housing_floor_drop_m,
)
from utils.estop import EStopAbort
from utils.place_plan import UNKNOWN_SHADOW, UNKNOWN_UNSEEN
from utils.scene_3d import Scene3DWorker, parse_scene_3d_config
from utils.scene_3d_nbv_core import (
    CAND_DELTA_DEG,
    CAND_DIST_M,
    CAND_ROLL_DEG,
    CAND_TILT_DEG,
    DEFAULT_NBV_MODE,
    MODE_NAMES,
    NBV_MODES,
    CapturedView,
    _alignment,
    _first_grid,
    _get_robot_model,
    _hint_rays,
    _plane_z_at,
    _static_plane,
    build_preview_payload,
    capture_static_view,
    compute_fk_tcp,
    display_level_transform,
    evaluate_two_view_overlap,
    optical_poses,
    refine_second_view,
    save_overlap_session,
    tcp_from_camera,
    with_rolls,
)

TABLE_CLEARANCE_M = 0.04
MAX_OPTICAL_TILT_DEG = 45.0
DEFAULT_MAX_JOINT_DELTA_DEG = 70.0
NOMINAL_MOVE_S = 3.0
PICK_RADIUS_M = 0.08


def _wait_next_snapshot(worker: Scene3DWorker, prev_seq: int, timeout: float = 15.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        snap = worker.get_latest()
        if snap is not None and snap.seq > prev_seq:
            return snap
        time.sleep(0.005)
    return None


class LiveNbv:
    """One first-frame session. request() from HTTP thread; process_pending()/run_request() on the motion thread."""

    def __init__(
        self, *, view1: CapturedView, objects: list[dict[str, Any]], cfg: Any,
        T_hand_eye: np.ndarray, config: dict[str, Any], ik_check: Callable[[np.ndarray, np.ndarray], Optional[np.ndarray]],
        read_q: Callable[[], np.ndarray], fk_tcp: Callable[[np.ndarray], np.ndarray],
        plan_duration: Callable[[np.ndarray, np.ndarray, np.ndarray], Optional[float]],
        move_to: Callable[[np.ndarray, float], bool], capture: Callable[[str], Optional[CapturedView]],
        estop_check: Callable[[], None] = lambda: None, wait_motion: Callable[[float], None] = time.sleep,
        motion: bool = True, max_delta_deg: float = DEFAULT_MAX_JOINT_DELTA_DEG, apply_comp: bool = True,
        log: Callable[[str], None] = print, sink: Optional[Callable[[str, str, Optional[dict[str, Any]]], None]] = None,
        trace: Callable[[str], None] = lambda seg: None, log_dir: Optional[Path] = None,
    ) -> None:
        if view1.q6 is None or view1.T_tcp is None:
            raise ValueError("view1 needs q6/T_tcp to define the return pose")
        self.view1, self.objects, self.cfg = view1, objects, cfg
        self.T_he, self.config, self.apply_comp = T_hand_eye, config, apply_comp
        self.ik_check, self.read_q, self.fk_tcp, self.plan_duration = ik_check, read_q, fk_tcp, plan_duration
        self.move_to, self.capture, self.estop_check, self.wait_motion = move_to, capture, estop_check, wait_motion
        self.motion, self.max_delta_deg, self.log, self.sink, self.trace = motion, float(max_delta_deg), log, sink, trace
        self.log_dir = log_dir
        self._lock = threading.Lock()
        self._queue: "queue.Queue[tuple[str, str]]" = queue.Queue()
        self._phase, self._message, self._version = "idle", "就绪：点选物体后按 N。", 0
        self._payload = build_preview_payload(view1, None, objects, cfg, "live")
        self._payload["live"] = True
        self._grid = _first_grid(view1, cfg)

    def payload(self) -> dict[str, Any]:
        with self._lock:
            return self._payload

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {"phase": self._phase, "message": self._message, "payload_version": self._version}

    def _unknown_near(self, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        g = self._grid
        ids = np.argwhere(np.isin(g.states, (UNKNOWN_SHADOW, UNKNOWN_UNSEEN)))
        c = g.origin_m + (ids + 0.5) * g.voxel_size_m
        return c[((c >= lo) & (c <= hi)).all(axis=1)]

    def ranked_poses(self, lo: np.ndarray, hi: np.ndarray, mode: Optional[str] = None) -> list[tuple[str, np.ndarray, float, int]]:
        unknown = self._unknown_near(lo, hi)
        aim = (lo + hi) / 2
        scored = [(lab, T, mv, _hint_rays(self._grid, self.view1, T, unknown, self.cfg))
                  for lab, T, mv in optical_poses(self.view1, aim, mode, obj_top_z_m=float(hi[2]))] if len(unknown) else []
        return sorted([x for x in scored if x[3] > 0], key=lambda x: (-x[3], -x[2]))

    def _set(self, phase: str, message: str, payload: Optional[dict[str, Any]] = None) -> None:
        with self._lock:
            self._phase, self._message = phase, message
            if payload is not None:
                self._payload, self._version = payload, self._version + 1
        self.log(f"[NBV-Live][{phase}] {message}")
        self.trace(f"nbv_{phase}")
        if self.sink is not None:
            self.sink(phase, message, payload)

    def request(self, target: str, body: Optional[dict[str, Any]] = None) -> tuple[bool, str]:
        with self._lock:
            if self._phase not in ("idle", "done", "failed"):
                return False, "补看进行中，请等待当前动作结束。"
            if target not in self._payload["targets"]:
                return False, "未知目标。"
            mode = str((body or {}).get("mode") or DEFAULT_NBV_MODE)
            if mode not in NBV_MODES:
                return False, "未知补看方式。"
            self._phase, self._message = "planning", "正在检查补看视角与安全门禁…"
        self._queue.put((target, mode))
        return True, "已受理"

    def process_pending(self) -> bool:
        try:
            target, mode = self._queue.get_nowait()
        except queue.Empty:
            return False
        try:
            self.run_request(target, mode)
        except EStopAbort:
            self._set("failed", "急停触发：保持当前姿态，不再下发任何运动。")
            raise
        except Exception as exc:
            self._set("failed", f"补看异常中止（{type(exc).__name__}: {exc}）：机械臂保持当前姿态，请人工检查。")
        return True

    def gate(self, T_cam: np.ndarray, q_seed: np.ndarray) -> tuple[Optional[np.ndarray], Optional[np.ndarray], str]:
        fwd = np.asarray(T_cam)[:3, 2]
        tilt = math.degrees(math.acos(float(np.clip(-fwd[2], -1.0, 1.0))))
        if tilt > MAX_OPTICAL_TILT_DEG + 1e-6:
            return None, None, "光轴倾角超限"
        T_tcp = tcp_from_camera(T_cam, self.T_he, self.config, self.apply_comp)
        plane = self.view1.plane_raw
        table_z = None if plane is None else _plane_z_at(plane, float(T_tcp[0, 3]), float(T_tcp[1, 3]))
        if table_z is None:
            return None, None, "首帧桌面缺失"
        R = T_tcp[:3, :3]
        drop = max(fingertip_floor_drop_m(R), palm_housing_floor_drop_m(R))
        if T_tcp[2, 3] - drop < table_z + TABLE_CLEARANCE_M:
            return None, None, "低于底板下界"
        q_sol = self.ik_check(T_tcp, q_seed)
        if q_sol is None:
            return None, None, "IK不可达/关节余量不足"
        delta = float(np.degrees(np.max(np.abs(np.asarray(q_sol)[:6] - np.asarray(self.view1.q6)[:6]))))
        if delta > self.max_delta_deg:
            return None, None, f"关节位移超{self.max_delta_deg:.0f}°"
        return T_tcp, np.asarray(q_sol, dtype=np.float64), ""

    def _return_home(self) -> bool:
        q_now = np.asarray(self.read_q(), dtype=np.float64)[:6]
        dur = self.plan_duration(self.fk_tcp(q_now), self.view1.T_tcp, q_now)
        if dur is None:
            return False
        ok = bool(self.move_to(self.view1.T_tcp, dur))
        if ok:
            self.wait_motion(dur)
        return ok

    def _save(self, view2: CapturedView, report: dict[str, Any], meta: dict[str, Any]) -> Optional[Path]:
        if self.log_dir is None:
            return None
        try:
            out = Path(self.log_dir) / time.strftime("%Y%m%d-%H%M%S")
            save_overlap_session(self.view1, view2, report, out)
            (out / "nbv.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
            return out
        except Exception as exc:
            self.log(f"[NBV-Live][WARN] 录包失败: {exc}")
            return None

    def run_request(self, target_id: str, mode: str = DEFAULT_NBV_MODE) -> bool:
        tgt = self._payload["targets"][target_id]
        obj = next((o for o in self.objects if o["id"] == target_id), {})
        if not _static_plane(self.view1, self.cfg):
            self._set("failed", "首帧缺少停稳/桌面证据，未运动。")
            return True
        if obj.get("transparent_suspect") or obj.get("top_clipped") or obj.get("multi_suspect"):
            self._set("failed", "目标深度、边界或分割不可靠，未运动。")
            return True
        lo, hi = (np.asarray(b, dtype=np.float64) for b in tgt["bounds_xyz_m"])
        ranked = self.ranked_poses(lo, hi, mode)
        if not ranked:
            self._set("failed", f"{MODE_NAMES[mode]}：目标周围没有可补的未观测区域，或该方式的候选都看不到，未运动。")
            return True
        q_start = np.asarray(self.read_q(), dtype=np.float64)[:6]
        reasons: Counter[str] = Counter()
        chosen = None
        for label, T_opt, move, rays in ranked:
            for roll, T_cam in with_rolls(T_opt):
                self.estop_check()
                T_tcp, _, why = self.gate(T_cam, q_start)
                if not why:
                    dur = self.plan_duration(self.view1.T_tcp, T_tcp, q_start)
                    if dur is not None:
                        chosen = (f"{label}/滚{roll:+.0f}°（相机移动 {move * 100:.0f} cm，{rays} 条新视线）", T_tcp, dur)
                        break
                    why = "直线路径IK/速度不可行"
                reasons[why] += 1
            if chosen is not None:
                break
        if chosen is None:
            summary = "，".join(f"{k}×{v}" for k, v in reasons.most_common())
            self._set("failed", f"{MODE_NAMES[mode]}：{sum(reasons.values())} 个候选视角全部未过门禁（{summary}），未运动。")
            return True
        label, T_tcp, dur = chosen
        if not self.motion:
            self._set("done", f"仅演算（--no-motion）：{label} 通过全部门禁，预计 {dur:.1f} s，未运动。")
            return True
        self._set("moving_out", f"移动到 {label}（{dur:.1f} s）…")
        self.estop_check()
        out_ok = bool(self.move_to(T_tcp, dur))
        view2 = None
        if out_ok:
            self.wait_motion(dur)
            self._set("capturing", "等待停稳并抓拍第二帧…")
            view2 = self.capture("view2")
        self._set("returning", "回到首帧原位…" if out_ok else "去程运动失败，尝试回到首帧位姿…")
        if not self._return_home():
            self._set("failed", "回原位失败：机械臂原地刚性保持，需人工处理（不松爪、不断使能）。")
            return False
        if not out_ok:
            self._set("failed", "去程运动失败，已回到首帧原位。")
            return True
        if view2 is None:
            self._set("failed", "第二帧抓拍失败（未停稳或无数据），已回到首帧原位。")
            return True
        self._set("verifying", "校验双帧对齐…")
        raw_report = evaluate_two_view_overlap(
            self.view1, view2, rust_backend=bool(getattr(self.cfg, "rust_backend", False)))
        view2_used, ref = refine_second_view(
            self.view1, view2, (lo + hi) / 2, self.config, self.cfg, bounds=(lo, hi))
        payload = build_preview_payload(
            self.view1, view2_used, self.objects, self.cfg, "live",
            refined=bool(ref.get("applied")), refine_info=ref)
        payload["live"] = True
        payload["refine"] = ref
        n_new = payload["targets"][target_id]["new_voxels"]
        fg = raw_report.get("foreground_overlap") or {}
        pc = raw_report.get("plane_consistency") or {}
        covis = payload["targets"][target_id].get("covis") or {}
        metrics = (f"前景错位中位 {fg.get('median_3d_mm', '—')} mm、桌面法向差 {pc.get('normal_angle_deg', '—')}°、"
                   f"桌面高差 {pc.get('table_z_max_diff_mm', '—')} mm"
                   f"、共视残差 {covis.get('median_3d_mm', '—')} mm/自由空间 {covis.get('free_space_ratio', '—')}")
        if ref["applied"]:
            check = f"双帧校验 {ref['before']}（{metrics}）→配准修正 {ref['shift_mm']:.1f} mm/{ref['rot_deg']:.2f}°→PASS"
        elif ref["before"] != "PASS":
            check = f"双帧校验 {ref['before']}（{metrics}），配准修正未通过：{ref.get('reason', '')}"
        else:
            check = "双帧校验 PASS"
        saved = self._save(view2, raw_report, {
            "mode": mode, "view": label, "target": target_id, "alignment_used": payload["alignment"],
            "new_voxels": n_new, "refine": ref, "q_view1_deg": np.degrees(self.view1.q6).tolist(),
            "q_view2_deg": None if view2.q6 is None else np.degrees(view2.q6).tolist(),
        })
        if saved is not None:
            check += f"；录包 {saved.name}"
        self._set("done", f"{label}：{check}，新增 {n_new} 个表面体素，已回到首帧原位。", payload)
        return True


class NbvHub:
    """Thread-safe HTTP-facing state for the 8766 page; main loop owns every motion."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._phase, self._message, self._version = "idle", "点选物体后按 N 申请补看。", 0
        self._result: Optional[dict[str, Any]] = None
        self._pending: Optional[tuple[str, list[float], str]] = None

    def payload(self) -> dict[str, Any]:
        with self._lock:
            return {"live": True, "embed": True, "targets": {}, "result": self._result,
                    "first_camera_xyz_m": None, "second_camera_xyz_m": None}

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {"phase": self._phase, "message": self._message, "payload_version": self._version}

    def request(self, target: str, body: Optional[dict[str, Any]] = None) -> tuple[bool, str]:
        c = (body or {}).get("center_xyz_m")
        if not (isinstance(c, list) and len(c) == 3 and all(isinstance(v, (int, float)) and math.isfinite(v) for v in c)):
            return False, "缺少目标中心坐标。"
        mode = str((body or {}).get("mode") or DEFAULT_NBV_MODE)
        if mode not in NBV_MODES:
            return False, "未知补看方式。"
        with self._lock:
            if self._pending is not None or self._phase not in ("idle", "done", "failed"):
                return False, "补看进行中，请等待当前动作结束。"
            self._pending = (target, [float(v) for v in c], mode)
            self._phase, self._message = "planning", "已受理，等待主循环空闲…"
        return True, "已受理"

    def take(self) -> Optional[tuple[str, list[float], str]]:
        with self._lock:
            req, self._pending = self._pending, None
            return req

    def set(self, phase: str, message: str, result: Optional[dict[str, Any]] = None) -> None:
        with self._lock:
            self._phase, self._message = phase, message
            if result is not None:
                self._result, self._version = result, self._version + 1


def first_frame_objects(view1: CapturedView, nbv_cfg: Any) -> list[dict[str, Any]]:
    worker = Scene3DWorker(nbv_cfg)
    try:
        worker.submit(view1.color_bgr, view1.depth_mm, view1.K, view1.T_cam2base_raw, None, force=True)
        snap = _wait_next_snapshot(worker, -1, timeout=10)
        return [] if snap is None else list(snap.objects)
    finally:
        worker.close()


def nbv_scene_config(config: dict[str, Any]) -> Any:
    return replace(parse_scene_3d_config(config), enabled=True, log_enabled=False, temporal_window=1,
                   plane_correction_enabled=False, track_enabled=False)


def run_embedded_request(
    hub: NbvHub, req: tuple[str, list[float], str], *, live_cfg: Any, config: dict[str, Any],
    T_hand_eye: np.ndarray, capture: Callable[[str], Optional[CapturedView]],
    first_objects: Callable[[CapturedView], list[dict[str, Any]]], make_live: Callable[..., LiveNbv],
) -> bool:
    _, center_disp, mode = req
    hub.set("capturing", "停稳并抓拍首帧…")
    view1 = capture("view1")
    if view1 is None:
        hub.set("failed", "首帧抓拍失败（机械臂未停稳或无深度），未运动。")
        return True
    T_lvl = display_level_transform(view1, live_cfg)
    c_raw = (np.linalg.inv(T_lvl) @ np.array([*center_disp, 1.0]))[:3]
    objects = first_objects(view1)
    best, best_d = None, PICK_RADIUS_M
    for o in objects:
        d = math.hypot(o["center_xyz_m"][0] - c_raw[0], o["center_xyz_m"][1] - c_raw[1])
        if d <= best_d:
            best, best_d = o, d
    if best is None:
        hub.set("failed", f"首帧在点选位置 {PICK_RADIUS_M * 100:.0f} cm 内没有前景物体，未运动。")
        return True

    def sink(phase: str, message: str, payload: Optional[dict[str, Any]]) -> None:
        if payload is None:
            hub.set(phase, message)
            return
        t = payload["targets"][best["id"]]
        pts = np.asarray(t["points_xyzrgb"], dtype=np.float64).reshape(-1, 6)
        if len(pts):
            pts[:, :3] = pts[:, :3] @ T_lvl[:3, :3].T + T_lvl[:3, 3]
        cam2 = payload["second_camera_xyz_m"]
        to_disp = lambda p: (T_lvl[:3, :3] @ np.asarray(p) + T_lvl[:3, 3]).tolist()  # noqa: E731
        hub.set(phase, message, {
            "alignment": payload["alignment"], "reason": t["reason"], "new_voxels": t["new_voxels"],
            "points_xyzrgb": pts.astype(np.float32).ravel().tolist(),
            "second_camera_xyz_m": None if cam2 is None else to_disp(cam2),
            "center_xyz_m": to_disp([(a + b) / 2 for a, b in zip(*t["bounds_xyz_m"])]),
            "refine": payload.get("refine"), "covis": t.get("covis"),
        })

    live = make_live(view1=view1, objects=objects, sink=sink)
    return live.run_request(best["id"], mode)


def make_hardware_live_factory(
    *, controller: Any, cam: Any, T_hand_eye: np.ndarray, config: dict[str, Any], nbv_cfg: Any,
    max_joint_vel: float, motion: bool = True, max_delta_deg: float = DEFAULT_MAX_JOINT_DELTA_DEG,
    apply_comp: bool = True, trace: Callable[[str], None] = lambda seg: None,
    log_dir: Optional[Path] = None,
) -> tuple[Callable[[str], Optional[CapturedView]], Callable[..., LiveNbv]]:
    from utils.estop import check_active as estop_check
    from utils.grasp_flow import _read_arm_joint_positions
    from utils.safe_exit import _call_wait_motion
    from utils.smooth_motion import plan_safe_duration
    from utils.transforms import mat4_to_pose6d

    if log_dir is None:
        log_dir = Path(__file__).resolve().parents[1] / "Log" / "nbv"
    rm = _get_robot_model()
    read_q = lambda: _read_arm_joint_positions(controller)  # noqa: E731
    ik_check = make_controller_ik_check(controller)

    def capture(label: str) -> Optional[CapturedView]:
        return capture_static_view(cam, read_q, T_hand_eye, config, label=label, apply_comp=apply_comp,
                                   robot_model=rm, abort_check=estop_check)

    def plan_duration(T0: np.ndarray, T1: np.ndarray, q_seed: np.ndarray) -> Optional[float]:
        return plan_safe_duration(ik_check, q_seed, T0, T1, nominal_s=NOMINAL_MOVE_S, max_joint_vel=max_joint_vel)[0]

    def make_live(**kw: Any) -> LiveNbv:
        return LiveNbv(
            cfg=nbv_cfg, T_hand_eye=T_hand_eye, config=config, ik_check=ik_check, read_q=read_q,
            fk_tcp=lambda q: compute_fk_tcp(q, robot_model=rm), plan_duration=plan_duration,
            move_to=lambda T, d: bool(controller.move_to_traj(*mat4_to_pose6d(T), duration=d)),
            capture=capture, estop_check=estop_check,
            wait_motion=lambda d: _call_wait_motion(controller, d, 0.8),
            motion=motion, max_delta_deg=max_delta_deg, apply_comp=apply_comp, trace=trace,
            log_dir=log_dir, **kw,
        )

    return capture, make_live
