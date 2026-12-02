"""L4 VLM session orchestration, UI server lifecycle & live grasp round runner (20261130-03 T7)."""

from __future__ import annotations

import dataclasses
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np

from utils.base_frame_grasp import (
    filter_grasps_within_reach,
    get_end_margin_deg,
    grasp_reach_xy,
    resolve_reach_limits,
    select_grasp_within_reach,
)
from utils.camera_utils import compose_cam_to_base_transform
from utils.estop import EStopAbort
from utils.ordinary_grasp import select_best_grasp
from utils.place_flow import (
    execute_place_sequence,
    refresh_dynamic_drop_zones,
    run_auto_clear_loop,
    teach_and_replay_place_key_t,
    teach_drop_zone_key_p,
)
from utils.place_plan import PlaceGraspContext, grasp_tilt_from_pose6d
import utils.safe_exit as _safe_exit_mod
from utils.side_session import (
    begin_side_stop_record,
    build_servo_adjust_hook,
    capture_ready_observation,
    execute_planned_grasp_stage,
    prepare_grasp_execution_prep,
    run_direct_aim_stage,
    run_legacy_select_stage,
    run_side_reobserve_preplan,
)
from utils.teach_flow import prepare_stop_inspection_hook


@dataclasses.dataclass
class LiveSessionState:
    """Mutable per-loop live session state shared with scripts/main.py."""

    j1_teach_session: Optional[Any] = None
    j1_soft_active: bool = False
    j1_soft_start_t: float = 0.0
    j1_last_diag_t: float = 0.0
    q_ready_orig: Optional[np.ndarray] = None
    ready_override_data: Optional[dict[str, Any]] = None
    need_ready: bool = False
    frozen: bool = False
    last_display: Optional[np.ndarray] = None
    last_results: list[Any] = dataclasses.field(default_factory=list)
    last_grasps: list[Any] = dataclasses.field(default_factory=list)
    last_global_results: Any = None
    last_g_submit_ts: float = -1.0
    active_obs_recorder: Any = None
    last_grasped_class: str = ""


def warmup_global_cam_yolo(
    global_cam_session: Any,
    model: Any,
    yolo_opts: dict[str, Any],
    *,
    dry_run: bool,
    predict_global_fn: Callable[..., Any],
) -> None:
    """Warm up global-camera YOLO CUDA kernel once before robot power-on."""
    if (
        global_cam_session is None
        or model is None
        or not str(yolo_opts.get("device", "")).startswith("cuda")
        or dry_run
    ):
        return
    try:
        t0 = time.perf_counter()
        gh = int(global_cam_session.cfg.get("height", global_cam_session.intr.height))
        gw = int(global_cam_session.cfg.get("width", global_cam_session.intr.width))
        g_dummy = np.zeros((gh, gw, 3), dtype=np.uint8)
        predict_global_fn(model, g_dummy, yolo_opts, global_cam_session.cfg, use_fp16=True)
        print(
            f"[GlobalCam] YOLO CUDA 预热完成 "
            f"imgsz={global_cam_session.cfg.get('infer_imgsz', 1280)} "
            f"({time.perf_counter() - t0:.2f} s)"
        )
    except Exception as exc:
        print(f"[GlobalCam][WARN] YOLO CUDA 预热失败（{exc}）——首次全局推理可能短暂卡顿")


def start_chat_ui_server(
    args: Any,
    vlm_client: Any,
    yolo_opts: dict[str, Any],
) -> tuple[bool, Optional[Any]]:
    """Start local VlmChatServer when ``--chat-ui`` is active; fail-closed on port error."""
    if not (getattr(args, "chat_ui", False) and vlm_client is not None):
        return True, None
    from utils.vlm_chat_ui import VlmChatServer

    ui_port = int(getattr(args, "chat_port", None) or 8765)
    try:
        chat_server = VlmChatServer(host="127.0.0.1", port=ui_port)
        ui_url = chat_server.start()
    except OSError as exc:
        print(f"[Error] --chat-ui 端口 {ui_port} 启动失败: {exc}，拒绝上电")
        return False, None
    vocab_n = len(yolo_opts.get("custom_classes") or [])
    chat_server.set_state(
        vocab_count=vocab_n,
        prompt=getattr(args, "prompt", None),
        vlm_enabled=True,
        auto_grasp=False,
        status_text="空闲就绪",
    )
    chat_server.add_message(
        "system",
        f"实时语义控制台已启动（词表 {vocab_n} 类）。输入想抓的目标并发送即可。",
    )
    print(f"[ChatUI] 本地实时对话界面已启动: {ui_url}")
    return True, chat_server


def start_scene_3d_server(
    args: Any,
    cfg: dict[str, Any],
    scene_3d_cfg: Any,
    cam: Any,
    T_hand_eye: Optional[np.ndarray],
    chat_server: Optional[Any],
) -> tuple[bool, Optional[Any], Optional[Any], Optional[Any], Optional[Any]]:
    """Start Scene3DWorker + Scene3DServer when enabled; returns (ok, worker, server, nbv_hub, eff_s3d)."""
    if not (getattr(args, "scene_3d", False) or (scene_3d_cfg is not None and scene_3d_cfg.enabled)):
        return True, None, None, None, None

    from utils.scene_3d import Scene3DWorker, parse_scene_3d_config
    from utils.scene_3d_ui import Scene3DServer

    eff_s3d = dataclasses.replace(
        scene_3d_cfg if scene_3d_cfg is not None else parse_scene_3d_config(cfg),
        enabled=True,
    )
    if getattr(args, "scene_3d_port", None) is not None:
        eff_s3d.port = int(args.scene_3d_port)
    if chat_server is not None and int(chat_server.port) == int(eff_s3d.port):
        print(
            f"[Error] --scene-3d 端口 {eff_s3d.port} 与 --chat-ui 端口冲突，拒绝上电",
            file=sys.stderr,
        )
        return False, None, None, None, None
    if getattr(args, "scene_3d_log", False):
        eff_s3d.log_enabled = True
    sdk_toggle = None
    if hasattr(cam, "set_depth_filters"):
        sdk_toggle = lambda enabled: cam.set_depth_filters(bool(enabled))  # noqa: E731
    init_sdk_active = list(
        getattr(cam, "depth_filters_active", None)
        or (getattr(cam, "last_frame_meta", None) or {}).get("depth_filters_active")
        or []
    )
    worker = Scene3DWorker(
        eff_s3d,
        on_sdk_filter_toggle=sdk_toggle,
        initial_sdk_filters_active=init_sdk_active,
    )
    nbv_hub = None
    if T_hand_eye is not None and not args.dry_run:
        from utils.scene_3d_nbv_core import joint_offset_active
        from utils.scene_3d_nbv_flow import NbvHub

        if joint_offset_active(cfg):
            print("[Scene3D][NBV] hand_eye_joint_offset_deg 非零，实时补看未启用")
        else:
            nbv_hub = NbvHub()
    server = Scene3DServer(worker, host=eff_s3d.host, port=eff_s3d.port, nbv_controller=nbv_hub)
    try:
        s3d_url = server.start()
    except OSError as exc:
        print(f"[Error] --scene-3d 端口 {eff_s3d.port} 启动失败: {exc}，拒绝上电")
        worker.close()
        return False, None, None, None, None
    print(f"[Scene3D] 实时 3D 建模查看器已启动: {s3d_url}")
    sdk_st = worker.sdk_filter_status()
    print(
        f"[Scene3D] SDK 深度滤波: {'启用' if sdk_st['enabled'] else '关闭'}"
        f" 生效={sdk_st['active'] or '无(原始深度)'}"
    )
    if getattr(args, "scene_3d_log", False):
        lg_st = worker.logging_status()
        print(f"[Scene3D] 诊断录包目录: {lg_st.get('dir') or '(创建失败见 warnings)'}")
    return True, worker, server, nbv_hub, eff_s3d


def close_live_ui_servers(
    scene_3d_server: Optional[Any],
    scene_3d_worker: Optional[Any],
    chat_server: Optional[Any],
    vlm_worker: Optional[Any],
) -> None:
    """Best-effort shutdown for UI servers and VLM background worker."""
    for obj in (scene_3d_server, scene_3d_worker, chat_server, vlm_worker):
        if obj is not None:
            try:
                obj.close()
            except Exception:
                pass


class VlmRuntimeController:
    """Encapsulates VLM advisor state, SoM selection, vocab hot-expand & chat/terminal commands."""

    def __init__(
        self,
        *,
        vlm_client: Any,
        vlm_cfg: Any,
        chat_server: Any,
        model: Any,
        yolo_opts: dict[str, Any],
        grasp_cfg: dict[str, Any],
        cfg: dict[str, Any],
        T_hand_eye: Optional[np.ndarray],
        grasp_driver: Any,
        live_worker: Any,
        run_live_infer: Callable[..., Any],
        initial_prompt: Optional[str],
        state: LiveSessionState,
        ops: Any,
    ) -> None:
        self.vlm_client = vlm_client
        self.vlm_cfg = vlm_cfg
        self.chat_server = chat_server
        self.model = model
        self.yolo_opts = yolo_opts
        self.grasp_cfg = grasp_cfg
        self.cfg = cfg
        self.T_hand_eye = T_hand_eye
        self.grasp_driver = grasp_driver
        self.live_worker = live_worker
        self.run_live_infer = run_live_infer
        self.state = state
        self.ops = ops

        self.target_prompt: Optional[str] = initial_prompt
        self.locked_bbox: Optional[tuple[int, int, int, int]] = None
        self.locked_label: str = ""
        self.worker: Any = None
        self._geom_summary: Any = None
        self._draw_hud: Any = None
        self._som_helpers: dict[str, Any] = {}

        if vlm_client is not None and vlm_cfg is not None:
            from utils.grasp_vlm_advisor import (
                VlmAdvisorWorker,
                build_geom_summary as _vgs,
                deduplicate_grasps_nms as _vlm_nms,
                parse_terminal_semantic_cmd as _vlm_parse_cmd,
                prepare_vlm_som_jpeg as _vlm_som_jpeg,
            )
            from utils.live_ui import (
                draw_vlm_hud as _dvh,
                draw_vlm_target_overlay as _dvto,
            )

            self.worker = VlmAdvisorWorker(vlm_cfg, client=vlm_client)
            self._geom_summary = _vgs
            self._draw_hud = _dvh
            self._som_helpers = {
                "nms": _vlm_nms,
                "som_jpeg": _vlm_som_jpeg,
                "parse_cmd": _vlm_parse_cmd,
                "draw_target": _dvto,
            }
            print(
                "[VLM] 语义指令已就绪：终端直接输入目标（如「抓取黄色方块」「红色」「蓝色」），"
                "输入 g/G 抓取，输入 clear 取消"
                + (f"（当前预设：「{self.target_prompt}」）" if self.target_prompt else "")
            )

    def _safe_cam_to_base(self) -> Any:
        if self.T_hand_eye is None or self.grasp_driver is None:
            return None
        try:
            return self.ops.cam_to_base(self.T_hand_eye, self.grasp_driver, self.cfg)
        except Exception:
            return None

    def geom_for(
        self,
        grasp: Any,
        *,
        reach_m: Any = None,
        others: Any = (),
        T_cb: Any = None,
        table_z_m: Optional[float] = None,
    ) -> dict[str, Any]:
        hint = f"{len(others)} other detection(s)" if others else "isolated target"
        eff_reach = reach_m
        eff_height = None
        pos = getattr(grasp, "position", None)
        if T_cb is not None and pos is not None:
            try:
                T = np.asarray(T_cb, dtype=np.float64)
                p = T[:3, :3] @ np.asarray(pos, dtype=np.float64) + T[:3, 3]
                if eff_reach is None:
                    eff_reach = math.hypot(float(p[0]), float(p[1]))
                if table_z_m is not None and math.isfinite(float(table_z_m)):
                    dh = float(p[2]) - float(table_z_m)
                    if dh > 0.005:
                        eff_height = dh
            except Exception:
                pass
        return self._geom_summary(
            grasp, reach_m=eff_reach, height_m=eff_height, nearby_hint=hint,
        )

    @staticmethod
    def xy_base(grasp: Any, T_cb: Any) -> Optional[tuple[float, float]]:
        pos = getattr(grasp, "position", None)
        if T_cb is None or pos is None:
            return None
        try:
            T = np.asarray(T_cb, dtype=np.float64)
            p = T[:3, :3] @ np.asarray(pos, dtype=np.float64) + T[:3, 3]
            return (float(p[0]), float(p[1]))
        except Exception:
            return None

    def som_select(
        self,
        img_bgr: np.ndarray,
        cands_in: Sequence[Any],
        instruction: str,
        *,
        T_cb: Any = None,
        table_z_m: Optional[float] = None,
    ) -> tuple[Any, list[Any]]:
        deduped = self._som_helpers["nms"](cands_in)
        if not deduped:
            return None, []
        som_jpeg, chosen = self._som_helpers["som_jpeg"](img_bgr, deduped)
        n = len(chosen)
        summaries: list[dict[str, Any]] = []
        for idx, cg in enumerate(chosen, start=1):
            gs = self.geom_for(cg, T_cb=T_cb, table_z_m=table_z_m)
            gs["pos_hint"] = f"左起第{idx}/{n}"
            summaries.append(gs)
        sel = self.vlm_client.select_target(som_jpeg, instruction, summaries)
        return sel, chosen

    def _hot_expand_yolo_vocab(
        self,
        new_classes: Sequence[str],
        img_bgr: np.ndarray,
        d_mm: np.ndarray,
    ) -> list[str]:
        if not new_classes or self.model is None:
            return []
        from utils.grasp_vlm_advisor import expand_yolo_classes as _expand_yc

        if self.live_worker is not None:
            self.live_worker.quiesce()
        try:
            added = _expand_yc(self.model, self.yolo_opts, list(new_classes))
            if added:
                self.state.last_results, self.state.last_grasps = self.run_live_infer(img_bgr, d_mm)
                if self.chat_server is not None:
                    self.chat_server.set_state(
                        vocab_count=len(self.yolo_opts.get("custom_classes") or [])
                    )
        finally:
            if self.live_worker is not None:
                self.live_worker.resume()
        return added

    def handle_semantic_prompt(
        self,
        text: str,
        img_bgr: np.ndarray,
        d_mm: np.ndarray,
        *,
        auto_grasp: bool = False,
    ) -> bool:
        self.target_prompt = str(text or "").strip() or None
        self.locked_bbox = None
        self.locked_label = ""
        if self.target_prompt is None:
            return False
        if self.worker is not None and not self.worker.enabled:
            self.worker.toggle_enabled()
        vT_pre = self._safe_cam_to_base()
        tbl_z = float(self.grasp_cfg.get("table_z_m", 0.04))
        min_mc = float(getattr(self.vlm_cfg, "min_confidence", 0.60))

        pre_cands = [g for g in self.state.last_grasps if getattr(g, "is_valid", False)]
        pre_sel, pre_chosen = (
            self.som_select(img_bgr, pre_cands, self.target_prompt, T_cb=vT_pre, table_z_m=tbl_z)
            if pre_cands else (None, [])
        )
        matched = (
            pre_sel is not None
            and pre_sel.source == "vlm"
            and pre_sel.matched_index is not None
            and pre_sel.match_confidence >= min_mc
        )
        if not matched:
            suggested = (
                list(pre_sel.suggested_classes)
                if (pre_sel is not None and pre_sel.suggested_classes)
                else self.vlm_client.extract_open_vocab(self.target_prompt)
            )
            if suggested:
                added = self._hot_expand_yolo_vocab(suggested, img_bgr, d_mm)
                if added:
                    msg_voc = f"词表已热扩展 +{added}，正在重新检测…"
                    print(f"[YOLO] {msg_voc}")
                    if self.chat_server is not None:
                        self.chat_server.add_message("system", msg_voc)
                    pre_cands = [g for g in self.state.last_grasps if getattr(g, "is_valid", False)]
                    if pre_cands:
                        pre_sel, pre_chosen = self.som_select(
                            img_bgr, pre_cands, self.target_prompt, T_cb=vT_pre, table_z_m=tbl_z,
                        )
                        matched = (
                            pre_sel is not None
                            and pre_sel.source == "vlm"
                            and pre_sel.matched_index is not None
                            and pre_sel.match_confidence >= min_mc
                        )

        if matched:
            pbest = pre_chosen[pre_sel.matched_index]
            self.locked_bbox = getattr(pbest, "bbox_xyxy", None)
            self.locked_label = f"TARGET #{pre_sel.target_id} ({pre_sel.match_confidence:.2f})"
            reply = (
                f"已锁定 #{pre_sel.target_id}/{len(pre_chosen)} "
                f"[{pbest.class_name}] 匹配度={pre_sel.match_confidence:.2f} | "
                f"策略={pre_sel.advice.tilt_band}/{pre_sel.advice.open_axis_pref} | "
                f"{pre_sel.advice.thought}"
            )
            print(f"[VLM] 语义锁定「{self.target_prompt}」-> {reply}（输入 g 或按 G 抓取）")
            if self.chat_server is not None:
                self.chat_server.set_state(
                    prompt=self.target_prompt,
                    locked_label=self.locked_label,
                    vlm_enabled=(self.worker.enabled if self.worker is not None else True),
                )
                self.chat_server.add_message("assistant", reply)
            return bool(auto_grasp and pre_sel.match_confidence >= max(0.75, min_mc))

        pwhy = (pre_sel.reason or pre_sel.advice.thought) if pre_sel is not None else "画面未检出候选"
        miss_reply = f"未找到匹配「{self.target_prompt}」的目标（{pwhy}），已保持指令并拒抓无关物体。"
        print(f"[VLM] {miss_reply}")
        if self.chat_server is not None:
            self.chat_server.set_state(
                prompt=self.target_prompt,
                locked_label="",
                vlm_enabled=(self.worker.enabled if self.worker is not None else True),
            )
            self.chat_server.add_message("assistant", miss_reply)
        return False

    def submit_idle_target(self, color_bgr: np.ndarray, last_grasps: Sequence[Any]) -> None:
        if self.worker is None:
            return
        vb = select_best_grasp(last_grasps)
        if vb is not None and getattr(vb, "is_valid", False) and getattr(vb, "position", None) is not None:
            vT = self._safe_cam_to_base()
            voth = [g for g in last_grasps if g is not vb and getattr(g, "is_valid", False)]
            self.worker.submit(
                color_bgr,
                getattr(vb, "bbox_xyxy", None),
                self.geom_for(vb, others=voth, T_cb=vT, table_z_m=float(self.grasp_cfg.get("table_z_m", 0.04))),
                self.xy_base(vb, vT),
            )

    def decorate_and_push_preview(self, display: np.ndarray) -> None:
        cv2_mod = self.ops.cv2
        if self.locked_bbox is not None and "draw_target" in self._som_helpers:
            self._som_helpers["draw_target"](
                display, self.locked_bbox, self.locked_label or "TARGET", cv2_mod=cv2_mod,
            )
        if self.worker is not None and self._draw_hud is not None:
            hud_txt = self.worker.hud_text()
            if self.target_prompt:
                hud_txt = f"{hud_txt} | [PROMPT] {self.locked_label or 'ready'}"
            self._draw_hud(display, hud_txt, cv2_mod=cv2_mod)
        if self.chat_server is not None:
            self.chat_server.update_frame(display)
            self.chat_server.set_state(
                prompt=self.target_prompt,
                locked_label=self.locked_label,
                vlm_enabled=(self.worker.enabled if self.worker is not None else True),
            )

    def poll_terminal_and_chat(
        self, color_bgr: np.ndarray, depth_mm: np.ndarray, *, frozen: bool,
    ) -> tuple[bool, bool]:
        """Poll terminal semantic commands and ChatUI actions; returns (trigger_grasp, trigger_open)."""
        trigger_grasp = False
        trigger_open = False
        if self.vlm_client is not None and not frozen and "parse_cmd" in self._som_helpers:
            term_line = self.ops.side_stdin_poll()
            if term_line is not None:
                kind, val = self._som_helpers["parse_cmd"](term_line)
                if kind == "clear":
                    self.clear_lock()
                elif kind == "open_gripper":
                    trigger_open = True
                elif kind == "grasp":
                    trigger_grasp = True
                elif kind == "prompt":
                    if self.chat_server is not None:
                        self.chat_server.add_message("user", val)
                    if self.handle_semantic_prompt(val, color_bgr, depth_mm, auto_grasp=False):
                        trigger_grasp = True
        if self.chat_server is not None and not frozen and not trigger_grasp:
            wcmd = self.chat_server.poll_command()
            if wcmd is not None:
                ctype = wcmd.get("type")
                if ctype == "chat":
                    if self.handle_semantic_prompt(
                        str(wcmd.get("text") or ""), color_bgr, depth_mm,
                        auto_grasp=bool(wcmd.get("auto_grasp", False)),
                    ):
                        trigger_grasp = True
                elif ctype == "grasp":
                    trigger_grasp = True
                elif ctype == "open_gripper":
                    trigger_open = True
                elif ctype == "clear":
                    self.clear_lock()
                elif ctype == "toggle_vlm" and self.worker is not None:
                    ven = self.worker.toggle_enabled()
                    if not ven:
                        self.locked_bbox = None
                        self.locked_label = ""
                    self.chat_server.set_state(vlm_enabled=ven, locked_label=self.locked_label)
                    self.chat_server.add_message("system", "VLM 已启用" if ven else "VLM 已暂停（纯几何选解）")
        return trigger_grasp, trigger_open

    def clear_lock(self) -> None:
        self.target_prompt = None
        self.locked_bbox = None
        self.locked_label = ""
        print("[VLM] 已取消语义锁定，恢复自动默认目标选择")
        if self.chat_server is not None:
            self.chat_server.set_state(prompt=None, locked_label="")
            self.chat_server.add_message("system", "已取消语义锁定，恢复默认选择。")

    def handle_v_key(self, color_bgr: np.ndarray, last_grasps: Sequence[Any]) -> None:
        if self.worker is None:
            print("[VLM] 未启用（需 --vlm）")
        elif self.worker.toggle_enabled():
            print("[VLM] 已启用 — 对当前目标强制重想…")
            vvb = select_best_grasp(last_grasps)
            if vvb is not None and getattr(vvb, "is_valid", False) and getattr(vvb, "position", None) is not None:
                vT = self._safe_cam_to_base()
                voth = [g for g in last_grasps if g is not vvb and getattr(g, "is_valid", False)]
                vadv = self.worker.request_sync(
                    color_bgr,
                    getattr(vvb, "bbox_xyxy", None),
                    self.geom_for(vvb, others=voth, T_cb=vT, table_z_m=float(self.grasp_cfg.get("table_z_m", 0.04))),
                    self.xy_base(vvb, vT),
                )
                print("[VLM] advice " + json.dumps(vadv.to_dict(), ensure_ascii=False))
            else:
                print("[VLM] 无有效目标 — 等待预览稳定后自动推理")
        else:
            self.locked_bbox = None
            self.locked_label = ""
            print("[VLM] 已暂停 — 退回纯几何选解")

    def resolve_per_grasp_advice(
        self,
        *,
        som_vlm_advice: Any,
        best: Any,
        best_reach_m: Any,
        snap_color: np.ndarray,
        snap_grasps: Sequence[Any],
        T_cam2base: Any,
        table_z_m: float,
    ) -> Any:
        if som_vlm_advice is not None:
            print(
                f"[VLM] som advice: tilt={som_vlm_advice.tilt_band} "
                f"dir={som_vlm_advice.approach_dir} "
                f"part={som_vlm_advice.target_part} "
                f"axis={som_vlm_advice.open_axis_pref} "
                f"upright={som_vlm_advice.keep_upright} "
                f"force={som_vlm_advice.force_level} "
                f"conf={som_vlm_advice.confidence:.2f} "
                f"lat={som_vlm_advice.latency_ms:.0f}ms "
                f"src={som_vlm_advice.source}"
                + (f" | {som_vlm_advice.thought}" if som_vlm_advice.thought else "")
            )
            return som_vlm_advice
        if self.worker is None:
            return None
        vothers = [g for g in snap_grasps if g is not best and getattr(g, "is_valid", False)]
        vgeom = self.geom_for(best, reach_m=best_reach_m, others=vothers, T_cb=T_cam2base, table_z_m=table_z_m)
        vxy = self.xy_base(best, T_cam2base)
        vlm_advice = self.worker.get_cached(xy_m=vxy, class_name=getattr(best, "class_name", None))
        vsrc = "cache"
        if vlm_advice is None:
            vsrc = "sync"
            vlm_advice = self.worker.request_sync(snap_color, getattr(best, "bbox_xyxy", None), vgeom, vxy)
        if vlm_advice is not None:
            print(
                f"[VLM] {vsrc} advice: tilt={vlm_advice.tilt_band} "
                f"dir={vlm_advice.approach_dir} "
                f"part={vlm_advice.target_part} "
                f"axis={vlm_advice.open_axis_pref} "
                f"upright={vlm_advice.keep_upright} "
                f"force={vlm_advice.force_level} "
                f"conf={vlm_advice.confidence:.2f} "
                f"lat={vlm_advice.latency_ms:.0f}ms "
                f"src={vlm_advice.source}"
                + (f" | {vlm_advice.thought}" if vlm_advice.thought else "")
            )
        return vlm_advice

    def notify_round_done(self, g_res: dict[str, Any], *, phase_label: str) -> None:
        if self.chat_server is None:
            return
        gst = str(g_res.get("status") or "?")
        gcls = str(g_res.get("class_name") or "")
        self.chat_server.add_message(
            "system", f"{phase_label}: status={gst}" + (f" target={gcls}" if gcls else ""),
        )
        self.chat_server.set_state(locked_label="")


def enter_motion_ui(
    state: LiveSessionState,
    *,
    chat_server: Optional[Any],
    live_worker: Optional[Any],
    vlm_worker: Optional[Any],
    scene_3d_worker: Optional[Any],
    ui_ka: Any,
) -> None:
    """Quiesce UI inference workers before arm motion and install safe_exit UI keepalive."""
    state.last_g_submit_ts = -1.0
    if chat_server is not None:
        chat_server.set_state(busy=True, busy_reason="机械臂运动中")
    if live_worker is not None:
        live_worker.quiesce()
    if vlm_worker is not None:
        vlm_worker.quiesce()
    if scene_3d_worker is not None:
        scene_3d_worker.quiesce(clear_temporal=True)
    ui_ka.reset()
    _safe_exit_mod._ui_stage_hook = ui_ka.stage_hook
    _safe_exit_mod._ui_pump_hook = ui_ka.pump_hook


def leave_motion_ui(
    *,
    chat_server: Optional[Any],
    live_worker: Optional[Any],
    vlm_worker: Optional[Any],
    scene_3d_worker: Optional[Any],
    ui_ka: Any,
) -> None:
    """Resume UI inference workers after arm motion ends."""
    _safe_exit_mod._ui_pump_hook = None
    _safe_exit_mod._ui_stage_hook = None
    ui_ka.reset()
    if chat_server is not None:
        chat_server.set_state(busy=False, busy_reason="")
    if live_worker is not None:
        live_worker.resume()
    if vlm_worker is not None:
        vlm_worker.resume()
    if scene_3d_worker is not None:
        scene_3d_worker.resume()


def remount_free_j1(
    state: LiveSessionState,
    *,
    ops: Any,
    controller: Any,
    grasp_driver: Any,
    grasp_cfg: dict[str, Any],
    cur_need_ready: Optional[bool] = None,
) -> None:
    """Re-enable Free-J1 teach lock when the arm is safely at ready pose."""
    nr = state.need_ready if cur_need_ready is None else cur_need_ready
    if not nr:
        state.j1_teach_session, state.q_ready_orig, state.j1_soft_start_t = ops.mount_free_j1(
            controller, grasp_driver, grasp_cfg, log=print,
        )
        state.j1_soft_active = True


def _positive_dim_m(val: Any) -> Optional[float]:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) and f > 1e-4 else None


def _dataset_abort_enum(kind: Any) -> str:
    k = str(kind or "").strip().lower()
    if k == "estop":
        return "estop"
    if k in ("abort", "operator_abort"):
        return "operator_abort"
    if k in ("esc", "quit"):
        return "esc"
    return "operator_abort"


def _dataset_exec_failure_code(exec_report: Optional[dict[str, Any]]) -> str:
    rep = exec_report or {}
    status = str(rep.get("status") or "")
    if status == "empty_grasp":
        return "empty_grasp"
    if status == "wrap_check_fail":
        return "wrap_reject"
    if status in ("servo_target_lost", "target_lost"):
        return "target_lost"
    if status == "gripper_open_failed":
        return "gripper_open_failed"
    if "ik" in status or "plan" in status or status == "grasp_ik_failed":
        return "ik_or_plan_fail"
    close_info = rep.get("close_info") or {}
    if bool(close_info.get("slip", False)):
        return "slip"
    return "unknown"


def _dataset_outcome_from_round(res: dict[str, Any]) -> tuple[Optional[bool], Optional[str], Optional[str]]:
    """Map one round result onto strict ok/failure_code/abort_reason fields."""
    status = str(res.get("status") or "")
    rep = res.get("exec_report") if isinstance(res.get("exec_report"), dict) else {}
    if status == "ok" and bool(res.get("grasp_ok")):
        return True, None, None
    if status == "estop" or bool(res.get("estop_triggered")) or str(rep.get("status") or "") == "estop":
        return False, None, "estop"
    if status == "quit":
        return False, None, "esc"
    if status == "aborted":
        return False, None, _dataset_abort_enum(res.get("dataset_abort_kind"))
    if status == "failed":
        return False, _dataset_exec_failure_code(rep), None
    if status in ("no_target", "no_dynamic_tray", "resnap_no_best"):
        return False, "no_candidate", None
    if status == "resnap_lost":
        return False, "target_lost", None
    if status == "stage_aborted":
        kind = str(res.get("stage_abort_kind") or "")
        if kind:
            return False, None, _dataset_abort_enum(kind)
        if bool(res.get("stage_estop_like")):
            return False, None, "estop"
        reason = str(res.get("stage_reobserve_reason") or "")
        if reason == "resnap_lost":
            return False, "target_lost", None
        if isinstance(res.get("stage_bf_info"), dict):
            return False, "no_candidate", None
        return False, "unknown", None
    if status in ("turn_failed", "resnap_failed", "capture_failed", "no_hand_eye", "need_ready_reset"):
        return False, "unknown", None
    if status == "dry_run":
        return None, None, None
    return False, "unknown", None


def run_single_grasp_round(
    *,
    state: LiveSessionState,
    ops: Any,
    vlm_ctrl: VlmRuntimeController,
    args: Any,
    rt_params: dict[str, Any],
    cfg: dict[str, Any],
    ready_cfg: dict[str, Any],
    yolo_opts: dict[str, Any],
    j1lead_cfg: Any,
    side_reobs_cfg: dict[str, Any],
    side_env: Any,
    place_state: Any,
    global_cam_session: Any,
    att_failed_keys: list[str],
    controller: Any,
    grasp_driver: Any,
    cam: Any,
    model: Any,
    K: np.ndarray,
    T_hand_eye: Optional[np.ndarray],
    estop: Any,
    teach_mask: Any,
    window_name: str,
    display_scale: float,
    predict_live: Callable[..., Any],
    resolved_rt_backend: str,
    resolved_planner_backend: str,
    chat_server: Optional[Any],
    live_worker: Optional[Any],
    scene_3d_worker: Optional[Any],
    ui_ka: Any,
    skip_return_ready: bool = False,
    remount_free_j1_on_done: bool = True,
    allow_refresh_trays: bool = True,
    dataset_recorder: Any = None,
) -> dict[str, Any]:
    """Public round entry; owns the optional immutable episode lifecycle."""
    episode_id = None
    dataset_ctx: Optional[dict[str, Any]] = None
    rec_enabled = bool(
        dataset_recorder is not None and getattr(dataset_recorder, "enabled", False)
    )
    if rec_enabled and not bool(getattr(args, "dry_run", False)):
        try:
            episode_id = dataset_recorder.begin_episode(
                task_mode=("grasp_place" if place_state is not None else "grasp"),
                extra_meta={"side": bool(getattr(args, "side", False))},
            )
        except Exception as exc:
            print(f"[Dataset][WARN] begin_episode failed: {exc}")
            episode_id = None

    if episode_id:
        dataset_ctx = {
            "recorder": dataset_recorder,
            "episode_id": episode_id,
            "T_cam2base": None,
        }

        def _read_q() -> tuple[Optional[np.ndarray], Optional[float]]:
            q = None
            try:
                fn = getattr(ops, "read_arm_joint_positions", None)
                if callable(fn):
                    q = np.asarray(fn(controller), dtype=np.float64)
            except Exception:
                q = None
            return q, time.monotonic()

        def _push_snapshot(
            tag: str,
            *,
            color_bgr: Any,
            depth_mm: Any = None,
            mask: Any = None,
            T_cb: Any = None,
        ) -> bool:
            try:
                q_meas, t_q = _read_q()
                t_cam = time.monotonic()
                return bool(dataset_recorder.push_keyframe(
                    episode_id, tag,
                    color_bgr=color_bgr,
                    depth_mm=depth_mm,
                    mask=mask,
                    K=K,
                    T_cam2base=(T_cb if T_cb is not None else dataset_ctx.get("T_cam2base")),
                    q_meas=q_meas,
                    t_cam_mono=t_cam,
                    t_q_mono=t_q,
                    camera_id="wrist",
                    is_static=True,
                ))
            except Exception as exc:
                print(f"[Dataset][WARN] {tag} enqueue failed: {exc}")
                return False

        def _capture_sync(tag: str) -> bool:
            try:
                # post_lift fires once at rest; pre_close may capture once per
                # retry attempt so retry_2+ gets its adjusted-pose frame too.
                once_key = f"_captured_{tag}"
                if tag == "post_lift" and dataset_ctx.get(once_key):
                    return True
                q_meas, t_q = _read_q()
                color, depth = cam.get_frame()
                t_cam = time.monotonic()
                if color is None:
                    return False
                # Always evaluate live cam_to_base at capture time; never
                # fall back to ready's cached pose.
                T_cb = None
                if T_hand_eye is not None:
                    try:
                        T_cb = ops.cam_to_base(T_hand_eye, grasp_driver, cfg)
                    except Exception:
                        T_cb = None
                pushed = bool(dataset_recorder.push_keyframe(
                    episode_id, tag,
                    color_bgr=color,
                    depth_mm=depth,
                    K=K,
                    T_cam2base=T_cb,
                    q_meas=q_meas,
                    t_cam_mono=t_cam,
                    t_q_mono=t_q,
                    camera_id="wrist",
                    is_static=True,
                ))
                if pushed:
                    dataset_ctx[once_key] = True
                return pushed
            except Exception as exc:
                print(f"[Dataset][WARN] {tag} sync capture failed: {exc}")
                return False

        def _capture_global(tag: str) -> bool:
            try:
                if global_cam_session is None:
                    return False
                if not bool(getattr(getattr(dataset_recorder, "config", None), "save_global_cam", True)):
                    return False
                frame, ts, _err = global_cam_session.cam.latest(max_age_s=2.0)
                if frame is None:
                    return False
                bridge = getattr(global_cam_session, "bridge", None)
                T_gb = getattr(bridge, "T_global2base", None) if bridge is not None else None
                q_meas, t_q = _read_q()
                Kg = getattr(global_cam_session.intr, "K", None)
                try:
                    from utils.global_cam_bridge import adapt_intrinsics_to_frame
                    Kg = adapt_intrinsics_to_frame(
                        global_cam_session.intr, frame.shape, log=lambda _s: None,
                    ).K
                except Exception:
                    pass
                return bool(dataset_recorder.push_keyframe(
                    episode_id, tag,
                    color_bgr=frame,
                    K=Kg,
                    T_cam2base=T_gb,
                    q_meas=q_meas,
                    t_cam_mono=float(ts or time.monotonic()),
                    t_q_mono=t_q,
                    camera_id="global",
                    is_static=True,
                ))
            except Exception as exc:
                print(f"[Dataset][WARN] {tag} global capture failed: {exc}")
                return False

        dataset_ctx.update({
            "push_snapshot": _push_snapshot,
            "capture_sync": _capture_sync,
            "capture_global": _capture_global,
        })

    impl_exc: Optional[BaseException] = None
    try:
        res = _run_single_grasp_round_impl(
            state=state, ops=ops, vlm_ctrl=vlm_ctrl, args=args, rt_params=rt_params,
            cfg=cfg, ready_cfg=ready_cfg, yolo_opts=yolo_opts,
            j1lead_cfg=j1lead_cfg, side_reobs_cfg=side_reobs_cfg,
            side_env=side_env, place_state=place_state,
            global_cam_session=global_cam_session, att_failed_keys=att_failed_keys,
            controller=controller, grasp_driver=grasp_driver,
            cam=cam, model=model, K=K, T_hand_eye=T_hand_eye,
            estop=estop, teach_mask=teach_mask,
            window_name=window_name, display_scale=display_scale,
            predict_live=predict_live, resolved_rt_backend=resolved_rt_backend,
            resolved_planner_backend=resolved_planner_backend,
            chat_server=chat_server, live_worker=live_worker,
            scene_3d_worker=scene_3d_worker, ui_ka=ui_ka,
            skip_return_ready=skip_return_ready,
            remount_free_j1_on_done=remount_free_j1_on_done,
            allow_refresh_trays=allow_refresh_trays,
            dataset_ctx=dataset_ctx,
        )
    except BaseException as exc:
        impl_exc = exc
        res = {"status": "exception", "notes": {"exception": repr(exc)}}

    if episode_id:
        try:
            ok, failure_code, abort_reason = _dataset_outcome_from_round(res)
            rep = res.get("exec_report") if isinstance(res.get("exec_report"), dict) else {}
            attempts = rep.get("attempts") if isinstance(rep.get("attempts"), list) else None
            if attempts is None and rep:
                attempts = [{
                    "attempt": 1,
                    "outcome": rep.get("status"),
                    "ok": rep.get("ok"),
                    "grasp6d": rep.get("final_grasp6d"),
                }]
            trace_rel = res.get("trace_rel")
            servo_rel = res.get("servo_dir_rel")
            trace_src = None
            servo_src = None
            try:
                if trace_rel:
                    trace_src = Path(ops.project_root) / str(trace_rel)
                if servo_rel:
                    servo_src = Path(ops.project_root) / str(servo_rel)
            except Exception:
                trace_src = None
                servo_src = None
            bf_info = res.get("bf_info") if isinstance(res.get("bf_info"), dict) else None
            if bf_info is None and isinstance(res.get("stage_bf_info"), dict):
                bf_info = res.get("stage_bf_info")
            attitude_summary = res.get("attitude_summary")
            if attitude_summary is None and bf_info is not None:
                attitude_summary = bf_info.get("attitude_select")
            notes = {"round_status": res.get("status")}
            if impl_exc is not None:
                notes["exception"] = repr(impl_exc)
                ok, failure_code, abort_reason = False, "unknown", abort_reason
            dataset_recorder.end_episode(
                episode_id,
                ok=ok,
                failure_code=failure_code,
                abort_reason=abort_reason,
                target_class=(str(res.get("class_name") or "") or None),
                attempts=attempts or [],
                close_info=(rep.get("close_info") if isinstance(rep, dict) else None),
                attitude_summary=attitude_summary,
                attitude_full=bf_info,
                trace_src_path=trace_src,
                servo_src_dir=servo_src,
                place_outcome=None,
                notes=notes,
            )
        except Exception as exc:
            print(f"[Dataset][WARN] end_episode failed: {exc}")

    if impl_exc is not None:
        raise impl_exc
    return res


def _run_single_grasp_round_impl(
    *,
    state: LiveSessionState,
    ops: Any,
    vlm_ctrl: VlmRuntimeController,
    args: Any,
    rt_params: dict[str, Any],
    cfg: dict[str, Any],
    ready_cfg: dict[str, Any],
    yolo_opts: dict[str, Any],
    j1lead_cfg: Any,
    side_reobs_cfg: dict[str, Any],
    side_env: Any,
    place_state: Any,
    global_cam_session: Any,
    att_failed_keys: list[str],
    controller: Any,
    grasp_driver: Any,
    cam: Any,
    model: Any,
    K: np.ndarray,
    T_hand_eye: Optional[np.ndarray],
    estop: Any,
    teach_mask: Any,
    window_name: str,
    display_scale: float,
    predict_live: Callable[..., Any],
    resolved_rt_backend: str,
    resolved_planner_backend: str,
    chat_server: Optional[Any],
    live_worker: Optional[Any],
    scene_3d_worker: Optional[Any],
    ui_ka: Any,
    skip_return_ready: bool = False,
    remount_free_j1_on_done: bool = True,
    allow_refresh_trays: bool = True,
    dataset_ctx: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Execute one full capture -> select -> plan -> grasp round cleanly."""
    grasp_cfg = rt_params["grasp_cfg"]
    att_cfg = rt_params["att_cfg"]
    pregrasp_offset_m = rt_params["pregrasp_offset_m"]
    insertion_depth_m = rt_params["insertion_depth_m"]
    depth_quantile = rt_params["depth_quantile"]
    startup_retry_cfg = rt_params["startup_retry_cfg"]
    descend_lin_vel_m_s = rt_params["descend_lin_vel_m_s"]
    to_pregrasp_lin_vel_m_s = rt_params["to_pregrasp_lin_vel_m_s"]
    to_pregrasp_scales = rt_params["to_pregrasp_scales"]
    descend_min_duration_s = rt_params["descend_min_duration_s"]
    descend_ease_out_alpha = rt_params["descend_ease_out_alpha"]
    pregrasp_settle_s = rt_params["pregrasp_settle_s"]
    descend_settle_s = rt_params["descend_settle_s"]
    side_descend = rt_params["side_descend"]
    side_descend_scales = rt_params["side_descend_scales"]

    def _round_res(status: str, **extra: Any) -> dict[str, Any]:
        out = {
            "status": status,
            "should_break": False,
            "grasp_ok": False,
            "holding_at_grasp": False,
            "held_low": False,
            "need_ready": state.need_ready,
            "estop_triggered": False,
            "class_name": "",
            "table_z_m": float(grasp_cfg.get("table_z_m", 0.04)),
            "ready_override_data": state.ready_override_data,
        }
        out.update(extra)
        return out

    def _remount(cur_nr: Optional[bool] = None) -> None:
        remount_free_j1(
            state, ops=ops, controller=controller, grasp_driver=grasp_driver,
            grasp_cfg=grasp_cfg, cur_need_ready=cur_nr,
        )

    enter_motion_ui(
        state, chat_server=chat_server, live_worker=live_worker,
        vlm_worker=vlm_ctrl.worker, scene_3d_worker=scene_3d_worker, ui_ka=ui_ka,
    )
    new_override, ok = ops.stiffen_j1_and_update_ready(
        state.j1_teach_session, controller, grasp_driver, cfg, ready_cfg, state.q_ready_orig,
    )
    if ok:
        state.ready_override_data = new_override
    state.j1_soft_active = False
    state.j1_teach_session = None

    if state.need_ready:
        print("[E-STOP] the arm is not at the ready pose after the e-stop — moving to ready first; press G again")
        ops.estop_ctx("move to ready after e-stop")
        try:
            ops.move_ready(controller, ready_cfg)
            state.need_ready = False
            if remount_free_j1_on_done:
                _remount(state.need_ready)
        except EStopAbort:
            state.need_ready = not ops.estop_recover(estop, controller, cam, window_name, display_scale)
            ops.estop_ctx("idle (live view)")
            return _round_res("estop", estop_triggered=True)
        ops.estop_ctx("idle (live view)")
        return _round_res("need_ready_reset")

    print("\n[G] Capture and estimate grasp")
    g_trace_start_mono = time.monotonic() - 0.5
    snap_color, snap_depth = cam.get_frame()
    if snap_color is None or snap_depth is None:
        print("[G] Frame capture failed")
        return _round_res("capture_failed")

    snap_results = model.predict(
        snap_color, verbose=False,
        device=yolo_opts.get("device", "cpu"),
        conf=float(yolo_opts.get("conf", 0.25)),
        iou=float(yolo_opts.get("iou", 0.45)),
    )
    snap_grasps = ops.estimate_grasps(snap_results, snap_depth, K, depth_quantile=depth_quantile)
    stop_record: dict[str, Any] = {}
    side_dir = None
    side_images: list[str] = []
    servo_dir_rel: Optional[str] = None
    side_record: Optional[dict[str, Any]] = None
    exec_report: dict[str, Any] = {}

    T_cam2base = ops.cam_to_base(T_hand_eye, grasp_driver, cfg) if T_hand_eye is not None else None
    j1_lo = float(grasp_driver._model.lowerPositionLimit[0]) if (grasp_driver and hasattr(grasp_driver, "_model")) else -2.8
    j1_hi = float(grasp_driver._model.upperPositionLimit[0]) if (grasp_driver and hasattr(grasp_driver, "_model")) else 2.8
    j1_limits = (j1_lo, j1_hi)
    end_margin_deg = get_end_margin_deg(cfg)
    j1_margin_rad = math.radians(end_margin_deg)
    max_reach, fallback_max_reach = resolve_reach_limits(
        grasp_cfg.get("max_reach_m", 0.45), grasp_cfg.get("fallback_max_reach_m"),
    )
    steepest_max_tilt = float(grasp_cfg.get("steepest_max_tilt_deg", 40.0))

    if allow_refresh_trays and place_state is not None and place_state.place_cfg.mode == "dynamic":
        dyn = refresh_dynamic_drop_zones(
            place_state, global_cam_session=global_cam_session, model=model,
            yolo_opts=yolo_opts, grasp_cfg=grasp_cfg, j1_limits=j1_limits,
            j1_margin_rad=j1_margin_rad, wrist_grasps=snap_grasps,
            T_cam2base=T_cam2base, log=print,
        )
        if not dyn.get("ok"):
            print("[Place][Dyn] 未检出视觉托盘，中止本轮抓取")
            if remount_free_j1_on_done:
                _remount(state.need_ready)
            return _round_res("no_dynamic_tray")

    excl_zones = place_state.active_exclude_zones() if place_state is not None else None
    excl_cls = place_state.active_exclude_classes() if place_state is not None else None
    sel_kw: dict[str, Any] = {}
    if excl_zones:
        sel_kw["exclude_zones"] = excl_zones
    if excl_cls:
        sel_kw["exclude_classes"] = excl_cls

    use_vlm_som = (
        bool(vlm_ctrl.target_prompt)
        and vlm_ctrl.vlm_client is not None
        and vlm_ctrl.vlm_cfg is not None
        and (vlm_ctrl.worker is None or vlm_ctrl.worker.enabled)
    )
    som_vlm_advice = None
    gcam_res: Optional[dict[str, Any]] = None

    if use_vlm_som:
        kept_som, dropped_reach = filter_grasps_within_reach(
            snap_grasps, T_cam2base, max_reach,
            j1_limits=j1_limits, j1_margin_rad=j1_margin_rad, **sel_kw,
        )
        if not kept_som and global_cam_session is not None:
            gcam_res = ops.try_global_blindspot_resnap(
                global_cam_session,
                wrist_cam=cam, model=model, yolo_opts=yolo_opts, K=K,
                depth_quantile=depth_quantile, T_hand_eye=T_hand_eye,
                cfg=cfg, grasp_cfg=grasp_cfg, ready_cfg=ready_cfg,
                j1lead_cfg=j1lead_cfg, max_reach=max_reach,
                j1_limits=j1_limits, j1_margin_rad=j1_margin_rad,
                controller=controller, grasp_driver=grasp_driver,
                estop=estop, window_name=window_name,
                display_scale=display_scale, dry_run=args.dry_run,
                need_ready=state.need_ready, q_ready_orig=state.q_ready_orig,
                ready_override_data=state.ready_override_data, ops=ops,
                args_log=bool(args.log), log=print, **sel_kw,
            )
            state.need_ready = bool(gcam_res["need_ready"])
            state.ready_override_data = gcam_res["ready_override_data"]
            if gcam_res["status"] == "found":
                dropped_reach = gcam_res["dropped_reach"]
                snap_color = gcam_res["snap_color"]
                snap_depth = gcam_res["snap_depth"]
                snap_results = gcam_res["snap_results"]
                snap_grasps = gcam_res["snap_grasps"]
                T_cam2base = gcam_res["T_cam2base"]
                kept_som, dropped_reach = filter_grasps_within_reach(
                    snap_grasps, T_cam2base, max_reach,
                    j1_limits=j1_limits, j1_margin_rad=j1_margin_rad, **sel_kw,
                )
            elif gcam_res["status"] in ("estop", "no_target", "turn_failed", "resnap_failed", "resnap_no_best"):
                if gcam_res["status"] == "estop":
                    state.frozen = False
                    state.last_display = None
                if remount_free_j1_on_done and gcam_res.get("remount_free_j1"):
                    _remount(state.need_ready)
                return _round_res(str(gcam_res["status"]), estop_triggered=(gcam_res["status"] == "estop"))
        best = None
        best_reach_m = None
        if kept_som:
            sel, som_chosen = vlm_ctrl.som_select(
                snap_color, kept_som, str(vlm_ctrl.target_prompt),
                T_cb=T_cam2base, table_z_m=float(grasp_cfg.get("table_z_m", 0.04)),
            )
            min_mc = float(getattr(vlm_ctrl.vlm_cfg, "min_confidence", 0.60))
            if (sel is not None and sel.source == "vlm"
                    and sel.matched_index is not None and sel.match_confidence >= min_mc):
                best = som_chosen[sel.matched_index]
                best_reach_m = grasp_reach_xy(best, T_cam2base) if T_cam2base is not None else None
                som_vlm_advice = sel.advice
                vlm_ctrl.locked_bbox = getattr(best, "bbox_xyxy", None)
                vlm_ctrl.locked_label = f"TARGET #{sel.target_id} ({sel.match_confidence:.2f})"
                print(
                    f"[VLM] 语义选中 #{sel.target_id}/{len(som_chosen)} "
                    f"cls={best.class_name!r} match={sel.match_confidence:.2f} "
                    f"lat={sel.advice.latency_ms:.0f}ms | {sel.advice.thought}"
                )
            else:
                why = (sel.reason or sel.advice.thought) if sel is not None else "no_candidates"
                print(f"[VLM] 未找到匹配「{vlm_ctrl.target_prompt}」的目标（{why}），本次不抓")
                vlm_ctrl.locked_bbox = None
                vlm_ctrl.locked_label = ""
                if remount_free_j1_on_done:
                    _remount(state.need_ready)
                return _round_res("no_target")
    else:
        best, best_reach_m, dropped_reach = select_grasp_within_reach(
            snap_grasps, T_cam2base, max_reach,
            j1_limits=j1_limits, j1_margin_rad=j1_margin_rad, **sel_kw,
        )

    if not use_vlm_som and best is None and global_cam_session is not None:
        gcam_res = ops.try_global_blindspot_resnap(
            global_cam_session,
            wrist_cam=cam, model=model, yolo_opts=yolo_opts, K=K,
            depth_quantile=depth_quantile, T_hand_eye=T_hand_eye,
            cfg=cfg, grasp_cfg=grasp_cfg, ready_cfg=ready_cfg,
            j1lead_cfg=j1lead_cfg, max_reach=max_reach,
            j1_limits=j1_limits, j1_margin_rad=j1_margin_rad,
            controller=controller, grasp_driver=grasp_driver,
            estop=estop, window_name=window_name,
            display_scale=display_scale, dry_run=args.dry_run,
            need_ready=state.need_ready, q_ready_orig=state.q_ready_orig,
            ready_override_data=state.ready_override_data, ops=ops,
            args_log=bool(args.log), log=print, **sel_kw,
        )
        state.need_ready = bool(gcam_res["need_ready"])
        state.ready_override_data = gcam_res["ready_override_data"]
        if gcam_res["status"] == "found":
            best = gcam_res["best"]
            best_reach_m = gcam_res["best_reach_m"]
            dropped_reach = gcam_res["dropped_reach"]
            snap_color = gcam_res["snap_color"]
            snap_depth = gcam_res["snap_depth"]
            snap_results = gcam_res["snap_results"]
            snap_grasps = gcam_res["snap_grasps"]
            T_cam2base = gcam_res["T_cam2base"]
        elif gcam_res["status"] in ("estop", "no_target", "turn_failed", "resnap_failed", "resnap_no_best"):
            if gcam_res["status"] == "estop":
                state.frozen = False
                state.last_display = None
            if remount_free_j1_on_done and gcam_res.get("remount_free_j1"):
                _remount(state.need_ready)
            return _round_res(str(gcam_res["status"]), estop_triggered=(gcam_res["status"] == "estop"))

    # 20261201-04: capture the wrist ready keyframe only after any global
    # blind-spot turn/resnap has refreshed snap_color/snap_depth/T_cam2base.
    if dataset_ctx is not None and dataset_ctx.get("episode_id"):
        dataset_ctx["T_cam2base"] = T_cam2base
        try:
            _push = dataset_ctx.get("push_snapshot")
            if callable(_push):
                _push(
                    "ready",
                    color_bgr=snap_color,
                    depth_mm=snap_depth,
                    mask=(getattr(best, "mask", None) if best is not None else None),
                    T_cb=T_cam2base,
                )
            _pg = dataset_ctx.get("capture_global")
            if callable(_pg):
                _pg("global_ready")
        except Exception as exc:
            print(f"[Dataset][WARN] ready capture failed: {exc}")

    if best is None:
        ops.print_no_valid_grasp_diag(
            snap_grasps, T_cam2base, j1_limits, j1_margin_rad,
            end_margin_deg, max_reach, steepest_max_tilt, dropped_reach,
        )
        if remount_free_j1_on_done and gcam_res is not None and gcam_res.get("remount_free_j1"):
            _remount(state.need_ready)
        return _round_res("no_target")
    if dropped_reach:
        print(f"[G] Dropped {dropped_reach} detection(s) beyond reach / J1 limits")

    ops.print_best_grasp(best)
    snap_display = ops.render_display(
        snap_color, snap_grasps, best, "SNAPSHOT",
        T_cam2base=T_cam2base, j1_limits=j1_limits, j1_margin_rad=j1_margin_rad,
    )
    state.frozen = True
    state.last_display = snap_display
    state.last_results = snap_results
    state.last_grasps = snap_grasps
    ops.show_scaled(snap_display)

    if T_hand_eye is None or T_cam2base is None:
        print("[G] Hand-eye calibration unavailable")
        return _round_res("no_hand_eye")

    table_z_m = float(grasp_cfg.get("table_z_m", 0.04))
    plane_fit: Optional[dict[str, Any]] = None
    plane_corr: Optional[dict[str, Any]] = None
    if grasp_cfg.get("plane_correction"):
        T_cam2base, plane_fit, plane_corr = ops.fit_plane_and_correct(
            snap_depth, K, T_cam2base, snap_grasps, table_z_m, grasp_cfg,
        )
        if plane_corr["applied"]:
            print(f"[G] Plane correction: rot {plane_corr['rot_deg']:.2f}deg  dz {plane_corr['dz_m']*1000:+.1f}mm")
        else:
            print(f"[G] Plane correction skipped: {plane_corr.get('reason', '?')}")
    table_plane = plane_fit if (plane_fit is not None and not (plane_corr or {}).get("applied")) else None

    vlm_advice = vlm_ctrl.resolve_per_grasp_advice(
        som_vlm_advice=som_vlm_advice, best=best, best_reach_m=best_reach_m,
        snap_color=snap_color, snap_grasps=snap_grasps, T_cam2base=T_cam2base, table_z_m=table_z_m,
    )

    approach_mode = str(grasp_cfg.get("approach_mode", "camera_ray")).strip().lower()
    measure_mode = str(grasp_cfg.get("measure_mode", "center_pixel")).strip().lower()
    if approach_mode not in ("camera_ray", "top_down", "fixed_pitch", "steepest") or measure_mode not in ("center_pixel", "top_surface"):
        print(f"[G] Unknown approach_mode={approach_mode!r}/measure_mode={measure_mode!r}; using legacy path")
        approach_mode, measure_mode = "camera_ray", "center_pixel"

    reobs = grasp_cfg.get("reobserve") or {}
    att_scored = att_cfg is not None and att_cfg.mode == "scored" and approach_mode == "steepest"
    side_obs_tilt = float(reobs.get("side_observe_tilt_deg") or 0.0) if att_scored else None
    side_preplan = bool(
        side_env is not None and att_scored and reobs.get("enabled")
        and bool(reobs.get("side_preplan_enabled", True))
        and not args.dry_run and not args.stop and controller is not None
    )
    ready_obs = capture_ready_observation(
        snap_color=snap_color, snap_depth=snap_depth, T_cam2base=T_cam2base,
        best=best, dry_run=args.dry_run, controller=controller,
        read_q_fn=ops.read_arm_joint_positions,
    )
    stage_base = dict(
        ops=ops, best=best, best_reach_m=best_reach_m,
        snap_color=snap_color, snap_depth=snap_depth, snap_grasps=snap_grasps,
        T_cam2base=T_cam2base, last_results=state.last_results, last_grasps=state.last_grasps,
        snap_display=snap_display, last_display=state.last_display, frozen=state.frozen,
        plane_fit=plane_fit, plane_corr=plane_corr, table_plane=table_plane,
        ready_obs=ready_obs, side_dir=side_dir, side_images=side_images,
        side_record=side_record, need_ready=state.need_ready,
        ready_override_data=state.ready_override_data,
        controller=controller, grasp_driver=grasp_driver, cam=cam, model=model,
        yolo_opts=yolo_opts, K=K, T_hand_eye=T_hand_eye, depth_quantile=depth_quantile,
        max_reach=max_reach, j1_limits=j1_limits, j1_margin_rad=j1_margin_rad,
        att_cfg=att_cfg, grasp_cfg=grasp_cfg, att_failed_keys=att_failed_keys,
        cfg=cfg, approach_mode=approach_mode, measure_mode=measure_mode,
        ready_cfg=ready_cfg, pregrasp_offset_m=pregrasp_offset_m,
        insertion_depth_m=insertion_depth_m, table_z_m=table_z_m,
        steepest_max_tilt=steepest_max_tilt, side_env=side_env,
        vlm_advice=vlm_advice, vlm_cfg=vlm_ctrl.vlm_cfg,
        estop=estop, window_name=window_name, display_scale=display_scale,
        dry_run=args.dry_run, args_log=bool(args.log),
        remount_free_j1_fn=(_remount if remount_free_j1_on_done else (lambda _nr: None)),
    )
    if side_preplan and side_reobs_cfg["side_mode"] in ("j1_aim_direct", "continuous_retarget"):
        st = run_direct_aim_stage(
            **stage_base, stop_record=stop_record, servo_dir_rel=servo_dir_rel,
            q_ready_orig=state.q_ready_orig, side_reobs_cfg=side_reobs_cfg,
            j1lead_cfg=j1lead_cfg, **sel_kw,
        )
    elif side_preplan:
        st = run_side_reobserve_preplan(
            **stage_base, stop_record=stop_record, servo_dir_rel=servo_dir_rel,
            reobs=reobs, side_obs_tilt=side_obs_tilt,
            startup_retry_cfg=startup_retry_cfg, j1lead_cfg=j1lead_cfg,
            stop_flag=bool(args.stop),
        )
    else:
        st = run_legacy_select_stage(
            **stage_base, fallback_max_reach=fallback_max_reach,
            att_scored=att_scored, reobs=reobs, side_obs_tilt=side_obs_tilt,
            j1lead_cfg=j1lead_cfg, stop_flag=bool(args.stop), stop_record=stop_record,
        )

    best, best_reach_m = st.best, st.best_reach_m
    snap_color, snap_depth = st.snap_color, st.snap_depth
    snap_grasps, T_cam2base = st.snap_grasps, st.T_cam2base
    state.last_results, state.last_grasps = st.last_results, st.last_grasps
    snap_display, state.last_display = st.snap_display, st.last_display
    state.frozen, plane_fit = st.frozen, st.plane_fit
    plane_corr, table_plane = st.plane_corr, st.table_plane
    reobserve_record = st.reobserve_record
    ik_check, q_seed = st.ik_check, st.q_seed
    grasp6d, pre6d, bf_info = st.grasp6d, st.pre6d, st.bf_info
    tabletop_rpy, asel = st.tabletop_rpy, st.att_sel
    side_skip_confirm = st.side_skip_confirm
    side_dir, side_images = st.side_dir, st.side_images
    side_record = st.side_record
    state.need_ready, state.ready_override_data = st.need_ready, st.ready_override_data
    # A successful side reobserve replaces the wrist snapshot. Keep the first
    # ready frame and append the refreshed one as wrist_ready_2 (immutable log).
    if dataset_ctx is not None and dataset_ctx.get("episode_id"):
        dataset_ctx["T_cam2base"] = T_cam2base
        try:
            if getattr(ready_obs, "overwritten", False):
                _push = dataset_ctx.get("push_snapshot")
                if callable(_push):
                    _push(
                        "ready",
                        color_bgr=snap_color,
                        depth_mm=snap_depth,
                        mask=(getattr(best, "mask", None) if best is not None else None),
                        T_cb=T_cam2base,
                    )
        except Exception as exc:
            print(f"[Dataset][WARN] refreshed ready capture failed: {exc}")
    if st.outcome == "continue":
        _stage_abort_kind = ""
        try:
            _stage_abort_kind = str(
                ((st.side_record or {}).get("execution") or {}).get("status")
                or (st.side_record or {}).get("side_confirm")
                or ""
            )
        except Exception:
            _stage_abort_kind = ""
        return _round_res(
            "stage_aborted",
            class_name=str(getattr(best, "class_name", "")),
            table_z_m=table_z_m,
            stage_abort_kind=_stage_abort_kind,
            stage_estop_like=bool(st.frozen is False and st.last_display is None),
            stage_reobserve_reason=str((st.reobserve_record or {}).get("reason") or ""),
            stage_bf_info=(st.bf_info if isinstance(st.bf_info, dict) else None),
        )

    stop_dir, stop_hook = prepare_stop_inspection_hook(
        ops=ops, args_stop=bool(args.stop), args_teach=bool(args.teach),
        args_log=bool(args.log), dry_run=bool(args.dry_run), teach_mask=teach_mask,
        stop_record=stop_record, ready_obs=ready_obs, side_images=side_images,
        best=best, bf_info=bf_info, grasp6d=grasp6d, pre6d=pre6d,
        approach_mode=approach_mode, measure_mode=measure_mode,
        best_reach_m=best_reach_m, plane_fit=plane_fit, plane_corr=plane_corr,
        reobserve_record=reobserve_record, grasp_cfg=grasp_cfg, ready_cfg=ready_cfg,
        cfg=cfg, K=K, T_hand_eye=T_hand_eye, T_cam2base=T_cam2base,
        snap_color=snap_color, snap_depth=snap_depth, snap_display=snap_display,
        pregrasp_offset_m=pregrasp_offset_m, insertion_depth_m=insertion_depth_m,
        table_z_m=table_z_m, table_plane=table_plane, model=model,
        yolo_opts=yolo_opts, depth_quantile=depth_quantile, cam=cam,
        controller=controller, grasp_driver=grasp_driver,
        window_name=window_name, display_scale=display_scale,
    )
    if not (args.stop and not args.dry_run) and side_env is not None and not args.dry_run:
        side_dir, side_images = begin_side_stop_record(
            side_dir=side_dir, side_images=side_images, stop_record=stop_record,
            ready_obs=ready_obs, best=best, bf_info=bf_info,
            grasp6d=grasp6d, pre6d=pre6d, approach_mode=approach_mode,
            measure_mode=measure_mode, best_reach_m=best_reach_m,
            plane_fit=plane_fit, plane_corr=plane_corr,
            reobserve_record=reobserve_record, grasp_cfg=grasp_cfg,
            K=K, T_hand_eye=T_hand_eye, T_cam2base=T_cam2base,
            cfg=cfg, snap_color=snap_color, snap_depth=snap_depth,
            snap_display=snap_display, args_log=bool(args.log),
            project_root=ops.project_root, side_write_images_fn=ops.side_write_images,
            planning_fields_fn=ops.planning_fields, cv2_mod=ops.cv2,
        )

    def _set_active_obs_rec(rec: Any) -> None:
        state.active_obs_recorder = rec

    def _set_last_disp(img: np.ndarray) -> None:
        state.last_display = img

    prep = prepare_grasp_execution_prep(
        ops=ops, args=args, best=best, bf_info=bf_info, grasp6d=grasp6d,
        pre6d=pre6d, ik_check=ik_check, q_seed=q_seed, att_scored=att_scored,
        att_cfg=att_cfg, side_preplan=side_preplan, side_dir=side_dir,
        stop_dir=stop_dir, stop_record=stop_record, table_z_m=table_z_m,
        pregrasp_offset_m=pregrasp_offset_m, insertion_depth_m=insertion_depth_m,
        K=K, T_hand_eye=T_hand_eye, T_cam2base=T_cam2base,
        depth_quantile=depth_quantile, j1_limits=j1_limits,
        j1_margin_rad=j1_margin_rad, cfg=cfg, grasp_cfg=grasp_cfg,
        ready_cfg=ready_cfg, j1lead_cfg=j1lead_cfg, side_reobs_cfg=side_reobs_cfg,
        descend_lin_vel_m_s=descend_lin_vel_m_s,
        to_pregrasp_lin_vel_m_s=to_pregrasp_lin_vel_m_s,
        descend_min_duration_s=descend_min_duration_s,
        descend_ease_out_alpha=descend_ease_out_alpha,
        descend_settle_s=descend_settle_s, ready_override_data=state.ready_override_data,
        controller=controller, grasp_driver=grasp_driver, cam=cam,
        model=model, yolo_opts=yolo_opts, window_name=window_name,
        display_scale=display_scale,
    )
    run_top_wrap_retry = bool(prep["vs_cfg"].enabled and not prep["att_non_top"])
    sv_bundle = (
        build_servo_adjust_hook(
            **prep["servo_kw"], run_top_wrap_retry=run_top_wrap_retry, on_display_update=_set_last_disp,
        )
        if prep["run_s6_servo"] else None
    )
    exec_stage_kw: dict[str, Any] = {}
    if skip_return_ready or not remount_free_j1_on_done:
        exec_stage_kw["skip_return_ready"] = bool(skip_return_ready)
        exec_stage_kw["remount_free_j1_on_done"] = bool(remount_free_j1_on_done)
    exec_res = execute_planned_grasp_stage(
        ops=ops, args=args, prep=prep, sv_bundle=sv_bundle,
        best=best, bf_info=bf_info, grasp6d=grasp6d, pre6d=pre6d,
        tabletop_rpy=tabletop_rpy, reobserve_record=reobserve_record,
        att_scored=att_scored, att_cfg=att_cfg, att_failed_keys=att_failed_keys,
        asel=asel, side_skip_confirm=side_skip_confirm,
        side_env=side_env, side_dir=side_dir, side_images=side_images,
        side_record=side_record, servo_dir_rel=servo_dir_rel,
        stop_hook=stop_hook, stop_record=stop_record, exec_report=exec_report,
        table_z_m=table_z_m, pregrasp_offset_m=pregrasp_offset_m,
        K=K, T_hand_eye=T_hand_eye, T_cam2base=T_cam2base,
        cfg=cfg, grasp_cfg=grasp_cfg, ready_cfg=ready_cfg,
        j1lead_cfg=j1lead_cfg, side_reobs_cfg=side_reobs_cfg,
        descend_lin_vel_m_s=descend_lin_vel_m_s,
        to_pregrasp_lin_vel_m_s=to_pregrasp_lin_vel_m_s,
        to_pregrasp_scales=to_pregrasp_scales,
        descend_min_duration_s=descend_min_duration_s,
        descend_ease_out_alpha=descend_ease_out_alpha,
        pregrasp_settle_s=pregrasp_settle_s, descend_settle_s=descend_settle_s,
        side_descend=side_descend, side_descend_scales=side_descend_scales,
        controller=controller, grasp_driver=grasp_driver, cam=cam,
        predict_live=predict_live, resolved_rt_backend=resolved_rt_backend,
        resolved_planner_backend=resolved_planner_backend,
        estop=estop, window_name=window_name, display_scale=display_scale,
        need_ready=state.need_ready, frozen=state.frozen, last_display=state.last_display,
        g_trace_start_mono=g_trace_start_mono,
        set_active_obs_recorder=_set_active_obs_rec,
        remount_free_j1_fn=_remount,
        dataset_ctx=dataset_ctx,
        **exec_stage_kw,
    )
    state.need_ready = exec_res["need_ready"]
    state.frozen = exec_res["frozen"]
    state.last_display = exec_res["last_display"]
    grasp_ok = bool(exec_res.get("grasp_ok", False))
    if exec_res.get("should_break"):
        round_status = "quit"
    elif exec_res.get("estop_triggered"):
        round_status = "estop"
    elif exec_res.get("aborted"):
        round_status = "aborted"
    elif args.dry_run:
        round_status = "dry_run"
    else:
        round_status = "ok" if grasp_ok else "failed"

    c2_rt = exec_report.get("c2_retarget") if isinstance(exec_report, dict) else None
    final_grasp6d = exec_report.get("final_grasp6d")
    if final_grasp6d is None and isinstance(c2_rt, dict) and c2_rt.get("applied"):
        final_grasp6d = c2_rt.get("grasp6d_new")
    if final_grasp6d is None:
        final_grasp6d = grasp6d
    servo_result = (prep.get("servo_state") or {}).get("result") if isinstance(prep, dict) else None
    live_table_z = c2_rt.get("live_table_z_m") if (isinstance(c2_rt, dict) and c2_rt.get("applied")) else None
    if live_table_z is None:
        live_table_z = getattr(servo_result, "live_table_z_m", None)
    if live_table_z is None and isinstance(bf_info, dict):
        live_table_z = bf_info.get("z_floor_table_m")
    if live_table_z is None or not math.isfinite(float(live_table_z)):
        live_table_z = table_z_m

    place_ctx = PlaceGraspContext(
        final_grasp6d=tuple(float(v) for v in final_grasp6d) if final_grasp6d is not None else None,
        grasp_tilt_deg=grasp_tilt_from_pose6d(final_grasp6d),
        grasp_z_m=float(final_grasp6d[2]) if final_grasp6d is not None else None,
        live_table_z_m=float(live_table_z),
        jaw_width_m=_positive_dim_m(getattr(best, "jaw_width_m", None)),
        object_length_m=_positive_dim_m(getattr(best, "object_length_m", None)),
    )
    return _round_res(
        round_status,
        should_break=bool(exec_res.get("should_break", False)),
        grasp_ok=grasp_ok,
        holding_at_grasp=bool(exec_res.get("holding_at_grasp", False)),
        held_low=bool(exec_res.get("held_low", False)),
        estop_triggered=bool(exec_res.get("estop_triggered", False)),
        dataset_abort_kind=exec_res.get("dataset_abort_kind"),
        class_name=str(exec_res.get("class_name") or getattr(best, "class_name", "")),
        table_z_m=table_z_m,
        place_grasp_context=place_ctx,
        trace_rel=exec_res.get("trace_rel"),
        servo_dir_rel=exec_res.get("servo_dir_rel"),
        exec_report=(exec_res.get("exec_report") if isinstance(exec_res.get("exec_report"), dict) else {}),
        bf_info=(bf_info if isinstance(bf_info, dict) else None),
        attitude_summary=(asel or ((bf_info or {}).get("attitude_select") if isinstance(bf_info, dict) else None)),
    )


def handle_nbv_request(
    state: LiveSessionState,
    *,
    ops: Any,
    nbv_hub: Any,
    nbv_req: Any,
    robot_ready: bool,
    controller: Any,
    grasp_driver: Any,
    cam: Any,
    cfg: dict[str, Any],
    ready_cfg: dict[str, Any],
    grasp_cfg: dict[str, Any],
    T_hand_eye: Any,
    eff_s3d: Any,
    estop: Any,
    window_name: str,
    display_scale: float,
    chat_server: Optional[Any],
    live_worker: Optional[Any],
    vlm_worker: Optional[Any],
    scene_3d_worker: Optional[Any],
    ui_ka: Any,
) -> None:
    """Service a queued Scene3D next-best-view request when idle."""
    if controller is None or state.need_ready or not robot_ready:
        nbv_hub.set("failed", "机械臂未就绪（急停后需先 G 回 ready），未运动。")
        return
    from utils.scene_3d_nbv_flow import (
        first_frame_objects,
        make_hardware_live_factory,
        nbv_scene_config,
        run_embedded_request,
    )

    enter_motion_ui(
        state, chat_server=chat_server, live_worker=live_worker,
        vlm_worker=vlm_worker, scene_3d_worker=scene_3d_worker, ui_ka=ui_ka,
    )
    new_override, ok = ops.stiffen_j1_and_update_ready(
        state.j1_teach_session, controller, grasp_driver, cfg, ready_cfg, state.q_ready_orig,
    )
    if ok:
        state.ready_override_data = new_override
    state.j1_soft_active = False
    state.j1_teach_session = None
    ops.estop_ctx("N: 实时补看")
    try:
        nbv_cfg = nbv_scene_config(cfg)
        nbv_capture, nbv_make = make_hardware_live_factory(
            controller=controller, cam=cam, T_hand_eye=T_hand_eye, config=cfg, nbv_cfg=nbv_cfg,
            max_joint_vel=float(ready_cfg.get("max_joint_vel", 0.9)),
            trace=lambda seg: ops.trace_mark(grasp_driver, seg),
        )
        if not run_embedded_request(
            nbv_hub, nbv_req, live_cfg=eff_s3d, config=cfg, T_hand_eye=T_hand_eye,
            capture=nbv_capture, first_objects=lambda v: first_frame_objects(v, nbv_cfg),
            make_live=nbv_make,
        ):
            state.need_ready = True
    except EStopAbort:
        nbv_hub.set("failed", "急停触发：保持当前姿态，不再下发补看运动。")
        state.need_ready = not ops.estop_recover(estop, controller, cam, window_name, display_scale)
    except Exception as exc:
        nbv_hub.set("failed", f"补看异常中止（{type(exc).__name__}: {exc}），机械臂保持当前姿态。")
        print(f"[NBV][WARN] {exc}")
        state.need_ready = True
    finally:
        ops.estop_ctx("idle (live view)")
    if not state.need_ready:
        remount_free_j1(
            state, ops=ops, controller=controller, grasp_driver=grasp_driver,
            grasp_cfg=grasp_cfg, cur_need_ready=state.need_ready,
        )
    state.frozen = False
    state.last_display = None


def handle_grasp_trigger(
    state: LiveSessionState,
    *,
    ops: Any,
    vlm_ctrl: VlmRuntimeController,
    place_state: Any,
    global_cam_session: Any,
    args: Any,
    cfg: dict[str, Any],
    ready_cfg: dict[str, Any],
    grasp_cfg: dict[str, Any],
    j1lead_cfg: Any,
    controller: Any,
    grasp_driver: Any,
    cam: Any,
    K: np.ndarray,
    T_hand_eye: Any,
    depth_mm: np.ndarray,
    estop: Any,
    window_name: str,
    display_scale: float,
    run_round_fn: Callable[..., dict[str, Any]],
) -> bool:
    """Run G-key grasp (plus pick-and-place when enabled); returns True to exit main loop."""
    vlm_ctrl.locked_bbox = None
    vlm_ctrl.locked_label = ""
    if bool(getattr(args, "place_teach", False)):
        g_res = run_round_fn(skip_return_ready=False, remount_free_j1_on_done=True)
        if g_res.get("grasp_ok") and not g_res.get("held_low"):
            state.last_grasped_class = str(g_res.get("class_name", "") or "")
            print(
                f"[PlaceTeach] 已抓取 {state.last_grasped_class!r} 并回到 ready，"
                "按 T 开始柔顺示教放入并快速复现（按 U 手动松爪）"
            )
        vlm_ctrl.notify_round_done(g_res, phase_label="本轮抓取结束（待按 T 示教放入）")
        return bool(g_res.get("should_break"))

    if place_state is None:
        g_res = run_round_fn(skip_return_ready=False, remount_free_j1_on_done=True)
        vlm_ctrl.notify_round_done(g_res, phase_label="本轮抓取结束")
        return bool(g_res.get("should_break"))

    ready_depth_snap: Optional[np.ndarray] = None
    ready_T_cam2base_snap: Optional[np.ndarray] = None
    if (
        getattr(getattr(place_state, "place_cfg", None), "container_enabled", False)
        and not args.dry_run
        and not args.stop
        and T_hand_eye is not None
        and depth_mm is not None
        and grasp_driver is not None
    ):
        try:
            T_tcp_rdy = np.asarray(grasp_driver.get_tcp_pose(), dtype=np.float64)
            if T_tcp_rdy.shape == (4, 4) and np.all(np.isfinite(T_tcp_rdy)):
                ready_T_cam2base_snap = compose_cam_to_base_transform(
                    T_tcp_rdy, np.asarray(T_hand_eye, dtype=np.float64), cfg,
                )
                ready_depth_snap = np.asarray(depth_mm).copy()
        except Exception:
            ready_depth_snap = None
            ready_T_cam2base_snap = None

    g_res = run_round_fn(
        skip_return_ready=not args.dry_run and not args.stop,
        remount_free_j1_on_done=False,
    )
    vlm_ctrl.notify_round_done(g_res, phase_label="本轮抓取阶段结束")
    if g_res.get("should_break"):
        return True
    if (
        (g_res.get("grasp_ok") or (args.dry_run and g_res.get("status") == "dry_run"))
        and not args.stop
        and not g_res.get("held_low")
    ):
        place_ctx = g_res.get("place_grasp_context")
        if (
            place_ctx is not None
            and ready_depth_snap is not None
            and ready_T_cam2base_snap is not None
        ):
            place_ctx.ready_depth_mm = ready_depth_snap
            place_ctx.ready_T_cam2base = ready_T_cam2base_snap
        try:
            pres = execute_place_sequence(
                controller, grasp_driver, ready_cfg, cfg, grasp_cfg,
                place_state, str(g_res.get("class_name", "")),
                holding_at_grasp=bool(g_res.get("holding_at_grasp", False)),
                table_z_m=float(g_res.get("table_z_m", grasp_cfg.get("table_z_m", 0.0))),
                j1lead_cfg=j1lead_cfg,
                dry_run=bool(args.dry_run),
                ops=ops,
                wrist_cam=cam,
                K=K,
                T_hand_eye=T_hand_eye,
                wrist_image_shape=(int(depth_mm.shape[0]), int(depth_mm.shape[1])),
                grasp_context=place_ctx,
                log=print,
            )
            if not pres.get("ok") and pres.get("held_low"):
                state.need_ready = True
        except EStopAbort:
            state.need_ready = not ops.estop_recover(estop, controller, cam, window_name, display_scale)
    if not state.need_ready and not g_res.get("held_low"):
        remount_free_j1(
            state, ops=ops, controller=controller, grasp_driver=grasp_driver,
            grasp_cfg=grasp_cfg, cur_need_ready=state.need_ready,
        )
    state.frozen = False
    state.last_display = None
    return False


def handle_auto_clear_key(
    state: LiveSessionState,
    *,
    ops: Any,
    place_state: Any,
    run_round_fn: Callable[..., dict[str, Any]],
    controller: Any,
    grasp_driver: Any,
    ready_cfg: dict[str, Any],
    cfg: dict[str, Any],
    grasp_cfg: dict[str, Any],
    j1lead_cfg: Any,
    estop: Any,
    cam: Any,
    window_name: str,
    display_scale: float,
    global_cam_session: Any,
    model: Any,
    yolo_opts: dict[str, Any],
    j1_limits: tuple[float, float],
    j1_margin_rad: float,
    args: Any,
    K: np.ndarray,
    T_hand_eye: Any,
    depth_mm: np.ndarray,
    chat_server: Optional[Any],
    live_worker: Optional[Any],
    vlm_worker: Optional[Any],
    scene_3d_worker: Optional[Any],
    ui_ka: Any,
) -> bool:
    """Run ``A``-key continuous table clearing; returns True when operator quits."""
    if place_state is None:
        print("[A] 连续清桌未启用（请加 --place 或 --auto-clear）")
        return False
    enter_motion_ui(
        state, chat_server=chat_server, live_worker=live_worker,
        vlm_worker=vlm_worker, scene_3d_worker=scene_3d_worker, ui_ka=ui_ka,
    )
    ac_res = run_auto_clear_loop(
        place_state=place_state,
        run_grasp_round=lambda **kw: run_round_fn(
            allow_refresh_trays=(global_cam_session is None), **kw,
        ),
        controller=controller,
        grasp_driver=grasp_driver,
        ready_cfg=ready_cfg,
        cfg=cfg,
        grasp_cfg=grasp_cfg,
        j1lead_cfg=j1lead_cfg,
        estop=estop,
        cam=cam,
        window_name=window_name,
        display_scale=display_scale,
        global_cam_session=global_cam_session,
        model=model,
        yolo_opts=yolo_opts,
        j1_limits=j1_limits,
        j1_margin_rad=j1_margin_rad,
        need_ready=state.need_ready,
        j1_soft_active=state.j1_soft_active,
        j1_teach_session=state.j1_teach_session,
        q_ready_orig=state.q_ready_orig,
        ready_override_data=state.ready_override_data,
        dry_run=bool(args.dry_run),
        args_log=bool(args.log),
        project_root=ops.project_root,
        ops=ops,
        cv2_mod=ops.cv2,
        wrist_K=K,
        T_hand_eye=T_hand_eye,
        wrist_image_shape=(int(depth_mm.shape[0]), int(depth_mm.shape[1])),
        log=print,
    )
    state.need_ready = bool(ac_res["need_ready"])
    state.j1_soft_active = bool(ac_res["j1_soft_active"])
    state.j1_teach_session = ac_res["j1_teach_session"]
    state.q_ready_orig = ac_res["q_ready_orig"]
    state.j1_soft_start_t = float(ac_res["j1_soft_start_t"])
    state.ready_override_data = ac_res["ready_override_data"]
    state.frozen = False
    state.last_display = None
    return ac_res.get("stop_reason") == "operator_quit"


def handle_place_key_p(
    state: LiveSessionState,
    *,
    ops: Any,
    place_state: Any,
    cam: Any,
    controller: Any,
    grasp_driver: Any,
    cfg: dict[str, Any],
    ready_cfg: dict[str, Any],
    grasp_cfg: dict[str, Any],
    j1lead_cfg: Any,
    max_reach: float,
    j1_limits: tuple[float, float],
    j1_margin_rad: float,
    window_name: str,
    display_scale: float,
    estop: Any,
    K: np.ndarray,
    T_hand_eye: Any,
    chat_server: Optional[Any],
    live_worker: Optional[Any],
    vlm_worker: Optional[Any],
    scene_3d_worker: Optional[Any],
    ui_ka: Any,
) -> None:
    """Handle ``P``-key drop-zone teaching safely under motion UI quiesce."""
    enter_motion_ui(
        state, chat_server=chat_server, live_worker=live_worker,
        vlm_worker=vlm_worker, scene_3d_worker=scene_3d_worker, ui_ka=ui_ka,
    )
    try:
        p_res = teach_drop_zone_key_p(
            place_state,
            wrist_cam=cam,
            controller=controller,
            grasp_driver=grasp_driver,
            cfg=cfg,
            ready_cfg=ready_cfg,
            grasp_cfg=grasp_cfg,
            j1lead_cfg=j1lead_cfg,
            need_ready=state.need_ready,
            j1_soft_active=state.j1_soft_active,
            j1_teach_session=state.j1_teach_session,
            q_ready_orig=state.q_ready_orig,
            ready_override_data=state.ready_override_data,
            max_reach=max_reach,
            j1_limits=j1_limits,
            j1_margin_rad=j1_margin_rad,
            window_name=window_name,
            display_scale=display_scale,
            project_root=ops.project_root,
            ops=ops,
            K=K,
            T_hand_eye=T_hand_eye,
            log=print,
        )
        state.j1_soft_active = p_res["j1_soft_active"]
        state.j1_teach_session = p_res["j1_teach_session"]
        state.q_ready_orig = p_res["q_ready_orig"]
        state.j1_soft_start_t = p_res["j1_soft_start_t"]
        state.ready_override_data = p_res["ready_override_data"]
    except EStopAbort:
        state.j1_soft_active = False
        state.j1_teach_session = None
        state.need_ready = not ops.estop_recover(estop, controller, cam, window_name, display_scale)
    state.frozen = False
    state.last_display = None


def handle_place_teach_key_t(
    state: LiveSessionState,
    *,
    ops: Any,
    cam: Any,
    controller: Any,
    grasp_driver: Any,
    cfg: dict[str, Any],
    ready_cfg: dict[str, Any],
    grasp_cfg: dict[str, Any],
    j1lead_cfg: Any,
    window_name: str,
    display_scale: float,
    estop: Any,
    K: np.ndarray,
    T_hand_eye: Any,
    global_cam_session: Any,
    dataset_recorder: Any,
    chat_server: Optional[Any],
    live_worker: Optional[Any],
    vlm_worker: Optional[Any],
    scene_3d_worker: Optional[Any],
    ui_ka: Any,
) -> None:
    """Handle ``T``-key compliant placement demonstration and fast replay under UI quiesce."""
    enter_motion_ui(
        state, chat_server=chat_server, live_worker=live_worker,
        vlm_worker=vlm_worker, scene_3d_worker=scene_3d_worker, ui_ka=ui_ka,
    )
    try:
        t_res = teach_and_replay_place_key_t(
            wrist_cam=cam,
            controller=controller,
            grasp_driver=grasp_driver,
            cfg=cfg,
            ready_cfg=ready_cfg,
            grasp_cfg=grasp_cfg,
            j1lead_cfg=j1lead_cfg,
            need_ready=state.need_ready,
            j1_soft_active=state.j1_soft_active,
            j1_teach_session=state.j1_teach_session,
            q_ready_orig=state.q_ready_orig,
            ready_override_data=state.ready_override_data,
            target_class=state.last_grasped_class,
            global_cam_session=global_cam_session,
            dataset_recorder=dataset_recorder,
            window_name=window_name,
            display_scale=display_scale,
            project_root=ops.project_root,
            ops=ops,
            K=K,
            T_hand_eye=T_hand_eye,
            log=print,
        )
        state.j1_soft_active = t_res["j1_soft_active"]
        state.j1_teach_session = t_res["j1_teach_session"]
        state.q_ready_orig = t_res["q_ready_orig"]
        state.j1_soft_start_t = t_res["j1_soft_start_t"]
        state.ready_override_data = t_res["ready_override_data"]
    except EStopAbort:
        state.j1_soft_active = False
        state.j1_teach_session = None
        state.need_ready = not ops.estop_recover(estop, controller, cam, window_name, display_scale)
    state.frozen = False
    state.last_display = None


def handle_open_gripper_key(
    state: LiveSessionState,
    *,
    ops: Any,
    grasp_driver: Any,
    controller: Any,
    estop: Any,
    cam: Any,
    window_name: str,
    display_scale: float,
    chat_server: Optional[Any],
) -> None:
    """Handle ``U``-key manual gripper open with estop protection."""
    if grasp_driver is not None:
        ops.estop_ctx("U: open gripper")
        try:
            grasp_driver.open_gripper()
            print("[U] 夹爪已松开，可继续 G 抓取或 Q 回家")
            if chat_server is not None:
                chat_server.add_message("system", "夹爪已松开。")
        except EStopAbort:
            state.need_ready = not ops.estop_recover(estop, controller, cam, window_name, display_scale)
        except Exception as exc:
            print(f"[U] {exc}")
        finally:
            ops.estop_ctx("idle (live view)")
    state.frozen = False
    state.last_display = None


def run_live_event_loop(
    *,
    state: LiveSessionState,
    ops_factory: Callable[[Callable[..., None]], Any],
    args: Any,
    rt_params: dict[str, Any],
    cfg: dict[str, Any],
    ready_cfg: dict[str, Any],
    yolo_opts: dict[str, Any],
    j1lead_cfg: Any,
    side_reobs_cfg: dict[str, Any],
    side_env: Any,
    place_state: Any,
    global_cam_session: Any,
    att_failed_keys: list[str],
    controller: Any,
    grasp_driver: Any,
    cam: Any,
    model: Any,
    K: np.ndarray,
    T_hand_eye: Optional[np.ndarray],
    estop: Any,
    estop_warn: str,
    teach_mask: Any,
    window_name: str,
    display_scale: float,
    predict_live: Callable[..., Any],
    run_live_infer: Callable[..., Any],
    resolved_rt_backend: str,
    resolved_planner_backend: str,
    chat_server: Optional[Any],
    scene_3d_worker: Optional[Any],
    nbv_hub: Optional[Any],
    eff_s3d: Optional[Any],
    vlm_client: Any,
    vlm_cfg: Any,
    robot_ready: bool,
    workers_ref: Optional[dict[str, Any]] = None,
    dataset_recorder: Any = None,
) -> tuple[Any, Any]:
    """Run the main interactive OpenCV/WebGL/VLM event loop; returns (live_worker, vlm_worker)."""
    from utils.global_cam_flow import compose_dual_live_preview, predict_global_frame, run_bridge_calibration_key_b
    from utils.live_ui import _LiveInferWorker, _MotionUIKeepalive, log_free_j1_periodic, render_live_preview

    cv2_mod = ops_factory(lambda *_a, **_k: None).cv2
    grasp_cfg = rt_params["grasp_cfg"]
    infer_every = int(rt_params["infer_every"])

    if global_cam_session is not None and bool(global_cam_session.cfg.get("preview_dual_view", True)):
        g_hz = max(0.5, float(global_cam_session.cfg.get("preview_infer_hz", 4.0)))
        live_worker = _LiveInferWorker(
            run_live_infer,
            global_runner=lambda gb, _m=model, _yo=yolo_opts, _gc=global_cam_session.cfg: predict_global_frame(
                _m, gb, _yo, _gc, use_fp16=True,
            ),
            global_min_interval_s=1.0 / g_hz,
        )
    else:
        live_worker = _LiveInferWorker(run_live_infer)

    ui_ka = _MotionUIKeepalive(window_name, display_scale, display_fn=lambda: state.last_display)
    ops = ops_factory(ui_ka.show_scaled)
    vlm_ctrl = VlmRuntimeController(
        vlm_client=vlm_client, vlm_cfg=vlm_cfg, chat_server=chat_server,
        model=model, yolo_opts=yolo_opts, grasp_cfg=grasp_cfg, cfg=cfg,
        T_hand_eye=T_hand_eye, grasp_driver=grasp_driver,
        live_worker=live_worker, run_live_infer=run_live_infer,
        initial_prompt=getattr(args, "prompt", None), state=state, ops=ops,
    )
    vlm_worker = vlm_ctrl.worker
    if workers_ref is not None:
        workers_ref["live_worker"] = live_worker
        workers_ref["vlm_worker"] = vlm_worker

    j1_lo = float(grasp_driver._model.lowerPositionLimit[0]) if (grasp_driver and hasattr(grasp_driver, "_model")) else -2.8
    j1_hi = float(grasp_driver._model.upperPositionLimit[0]) if (grasp_driver and hasattr(grasp_driver, "_model")) else 2.8
    j1_limits = (j1_lo, j1_hi)
    j1_margin_rad = math.radians(get_end_margin_deg(cfg))
    max_reach, _ = resolve_reach_limits(
        grasp_cfg.get("max_reach_m", 0.45), grasp_cfg.get("fallback_max_reach_m"),
    )

    def _run_round(**kw: Any) -> dict[str, Any]:
        return run_single_grasp_round(
            state=state, ops=ops, vlm_ctrl=vlm_ctrl, args=args, rt_params=rt_params,
            cfg=cfg, ready_cfg=ready_cfg, yolo_opts=yolo_opts,
            j1lead_cfg=j1lead_cfg, side_reobs_cfg=side_reobs_cfg,
            side_env=side_env, place_state=place_state,
            global_cam_session=global_cam_session, att_failed_keys=att_failed_keys,
            controller=controller, grasp_driver=grasp_driver,
            cam=cam, model=model, K=K, T_hand_eye=T_hand_eye,
            estop=estop, teach_mask=teach_mask,
            window_name=window_name, display_scale=display_scale,
            predict_live=predict_live, resolved_rt_backend=resolved_rt_backend,
            resolved_planner_backend=resolved_planner_backend,
            chat_server=chat_server, live_worker=live_worker,
            scene_3d_worker=scene_3d_worker, ui_ka=ui_ka,
            dataset_recorder=dataset_recorder, **kw,
        )

    frame_index = 0
    fps_counter = 0
    fps_timer = time.perf_counter()
    fps_value = 0.0
    while True:
        leave_motion_ui(
            chat_server=chat_server, live_worker=live_worker,
            vlm_worker=vlm_worker, scene_3d_worker=scene_3d_worker, ui_ka=ui_ka,
        )
        state.j1_last_diag_t = log_free_j1_periodic(
            state.j1_soft_active, state.j1_last_diag_t, state.j1_teach_session, controller,
            read_q_fn=ops.read_arm_joint_positions,
        )
        if estop is not None and estop.latched:
            if state.j1_soft_active:
                grasp_driver.attach_teach_lock(None)
                state.j1_soft_active = False
                state.j1_teach_session = None
            state.need_ready = not ops.estop_recover(estop, controller, cam, window_name, display_scale) and state.need_ready
            state.frozen = False
            state.last_display = None
            ops.estop_ctx("idle (live view)")
            continue

        color_bgr, depth_mm = cam.get_frame()
        if color_bgr is None or depth_mm is None:
            continue

        frame_index += 1
        fps_counter += 1
        now = time.perf_counter()
        if now - fps_timer >= 1.0:
            fps_value = fps_counter / (now - fps_timer)
            fps_counter = 0
            fps_timer = now

        if not state.frozen:
            if not state.last_results:
                state.last_results, state.last_grasps = run_live_infer(color_bgr, depth_mm)
            else:
                done = live_worker.poll()
                if done is not None:
                    state.last_results, state.last_grasps = done
                if frame_index % infer_every == 0:
                    live_worker.submit(color_bgr, depth_mm)
            if global_cam_session is not None and bool(global_cam_session.cfg.get("preview_dual_view", True)):
                g_done = live_worker.poll_global()
                if g_done is not None:
                    state.last_global_results = g_done
                g_bgr, g_ts, _g_err = global_cam_session.cam.latest()
                if g_bgr is not None and g_ts != state.last_g_submit_ts:
                    live_worker.submit_global(g_bgr)
                    state.last_g_submit_ts = g_ts
            if frame_index % 2 == 0:
                vlm_ctrl.submit_idle_target(color_bgr, state.last_grasps)
            if scene_3d_worker is not None:
                s3d_q = None
                if controller is not None:
                    try:
                        s3d_q = ops.read_arm_joint_positions(controller)
                    except Exception:
                        s3d_q = None
                s3d_Tcb = None
                if T_hand_eye is not None and grasp_driver is not None:
                    try:
                        s3d_Tcb = ops.cam_to_base(T_hand_eye, grasp_driver, cfg)
                    except Exception:
                        s3d_Tcb = None
                scene_3d_worker.submit(
                    color_bgr, depth_mm, K, s3d_Tcb, s3d_q,
                    grasps=state.last_grasps, T_hand_eye=T_hand_eye,
                )

        display = render_live_preview(
            color_bgr=color_bgr, last_grasps=state.last_grasps,
            best_live=select_best_grasp(state.last_grasps),
            frozen=state.frozen, last_display=state.last_display,
            need_ready=state.need_ready, j1_soft_active=state.j1_soft_active,
            j1_teach_session=state.j1_teach_session, fps_value=fps_value,
            T_hand_eye=T_hand_eye, grasp_driver=grasp_driver, cfg=cfg,
            estop_warn=estop_warn, display_scale=display_scale,
            cam_to_base_fn=ops.cam_to_base, render_display_fn=ops.render_display, cv2_mod=cv2_mod,
        )
        if global_cam_session is not None:
            pp_kw = (
                dict(
                    exclude_zones=place_state.active_exclude_zones(),
                    exclude_classes=place_state.active_exclude_classes(),
                    drop_zones=list(place_state.active_zones.values()),
                    zone_counts=place_state.slot_counts,
                )
                if place_state is not None else {}
            )
            display = compose_dual_live_preview(
                display, global_cam_session, state.last_global_results,
                grasp_cfg=grasp_cfg, max_reach=max_reach,
                j1_limits=j1_limits, j1_margin_rad=j1_margin_rad,
                cv2_mod=cv2_mod, **pp_kw,
            )
        vlm_ctrl.decorate_and_push_preview(display)
        cv2_mod.imshow(window_name, display)
        key = cv2_mod.waitKey(1) & 0xFF
        ui_trigger_grasp, ui_trigger_open = vlm_ctrl.poll_terminal_and_chat(
            color_bgr, depth_mm, frozen=state.frozen,
        )
        if cv2_mod.getWindowProperty(window_name, cv2_mod.WND_PROP_VISIBLE) < 1:
            break
        if key == 27:
            if state.j1_soft_active:
                print("[Free-J1] 用户按 Esc，中止放柔并恢复刚性")
                new_override, ok = ops.stiffen_j1_and_update_ready(
                    state.j1_teach_session, controller, grasp_driver, cfg, ready_cfg, state.q_ready_orig,
                )
                if ok:
                    state.ready_override_data = new_override
                state.j1_soft_active = False
                state.j1_teach_session = None
                continue
            break
        if key in (ord("q"), ord("Q")):
            break
        if key in (ord("u"), ord("U")) or ui_trigger_open:
            handle_open_gripper_key(
                state, ops=ops, grasp_driver=grasp_driver, controller=controller,
                estop=estop, cam=cam, window_name=window_name,
                display_scale=display_scale, chat_server=chat_server,
            )
            continue
        if key in (ord("r"), ord("R")):
            state.frozen = False
            state.last_display = None
            continue
        if key in (ord("b"), ord("B")):
            b_res = run_bridge_calibration_key_b(
                global_cam_session, wrist_cam=cam, T_hand_eye=T_hand_eye,
                grasp_driver=grasp_driver, controller=controller, cfg=cfg,
                ready_cfg=ready_cfg, grasp_cfg=grasp_cfg, need_ready=state.need_ready,
                j1_soft_active=state.j1_soft_active, j1_teach_session=state.j1_teach_session,
                q_ready_orig=state.q_ready_orig, ready_override_data=state.ready_override_data,
                ops=ops, args_log=bool(args.log), log=print,
            )
            state.j1_soft_active = b_res["j1_soft_active"]
            state.j1_teach_session = b_res["j1_teach_session"]
            state.q_ready_orig = b_res["q_ready_orig"]
            state.j1_soft_start_t = b_res["j1_soft_start_t"]
            state.ready_override_data = b_res["ready_override_data"]
            continue
        if key in (ord("p"), ord("P")):
            handle_place_key_p(
                state, ops=ops, place_state=place_state, cam=cam, controller=controller,
                grasp_driver=grasp_driver, cfg=cfg, ready_cfg=ready_cfg, grasp_cfg=grasp_cfg,
                j1lead_cfg=j1lead_cfg, max_reach=max_reach, j1_limits=j1_limits,
                j1_margin_rad=j1_margin_rad, window_name=window_name,
                display_scale=display_scale, estop=estop, K=K, T_hand_eye=T_hand_eye,
                chat_server=chat_server, live_worker=live_worker, vlm_worker=vlm_worker,
                scene_3d_worker=scene_3d_worker, ui_ka=ui_ka,
            )
            continue
        if key in (ord("t"), ord("T")):
            handle_place_teach_key_t(
                state, ops=ops, cam=cam, controller=controller, grasp_driver=grasp_driver,
                cfg=cfg, ready_cfg=ready_cfg, grasp_cfg=grasp_cfg, j1lead_cfg=j1lead_cfg,
                window_name=window_name, display_scale=display_scale, estop=estop,
                K=K, T_hand_eye=T_hand_eye, global_cam_session=global_cam_session,
                dataset_recorder=dataset_recorder, chat_server=chat_server,
                live_worker=live_worker, vlm_worker=vlm_worker,
                scene_3d_worker=scene_3d_worker, ui_ka=ui_ka,
            )
            continue
        if key in (ord("a"), ord("A")):
            if handle_auto_clear_key(
                state, ops=ops, place_state=place_state, run_round_fn=_run_round,
                controller=controller, grasp_driver=grasp_driver, ready_cfg=ready_cfg,
                cfg=cfg, grasp_cfg=grasp_cfg, j1lead_cfg=j1lead_cfg, estop=estop,
                cam=cam, window_name=window_name, display_scale=display_scale,
                global_cam_session=global_cam_session, model=model, yolo_opts=yolo_opts,
                j1_limits=j1_limits, j1_margin_rad=j1_margin_rad, args=args,
                K=K, T_hand_eye=T_hand_eye, depth_mm=depth_mm, chat_server=chat_server,
                live_worker=live_worker, vlm_worker=vlm_worker,
                scene_3d_worker=scene_3d_worker, ui_ka=ui_ka,
            ):
                break
            continue
        if key in (ord("v"), ord("V")):
            vlm_ctrl.handle_v_key(color_bgr, state.last_grasps)
            continue

        nbv_req = nbv_hub.take() if nbv_hub is not None else None
        if nbv_req is not None:
            handle_nbv_request(
                state, ops=ops, nbv_hub=nbv_hub, nbv_req=nbv_req,
                robot_ready=robot_ready, controller=controller, grasp_driver=grasp_driver,
                cam=cam, cfg=cfg, ready_cfg=ready_cfg, grasp_cfg=grasp_cfg,
                T_hand_eye=T_hand_eye, eff_s3d=eff_s3d, estop=estop,
                window_name=window_name, display_scale=display_scale,
                chat_server=chat_server, live_worker=live_worker, vlm_worker=vlm_worker,
                scene_3d_worker=scene_3d_worker, ui_ka=ui_ka,
            )
            continue

        if key in (ord("g"), ord("G")) or ui_trigger_grasp:
            if handle_grasp_trigger(
                state, ops=ops, vlm_ctrl=vlm_ctrl, place_state=place_state,
                global_cam_session=global_cam_session, args=args, cfg=cfg,
                ready_cfg=ready_cfg, grasp_cfg=grasp_cfg, j1lead_cfg=j1lead_cfg,
                controller=controller, grasp_driver=grasp_driver, cam=cam,
                K=K, T_hand_eye=T_hand_eye, depth_mm=depth_mm, estop=estop,
                window_name=window_name, display_scale=display_scale,
                run_round_fn=_run_round,
            ):
                break
            continue
    return live_worker, vlm_worker
