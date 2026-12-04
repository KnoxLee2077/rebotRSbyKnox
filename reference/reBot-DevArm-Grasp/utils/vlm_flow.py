"""L4 VLM runtime controller & chat UI launcher (D2, 2026-12-02).

Main event loop, UI server lifecycle & round runner moved to
``utils/live_loop.py``; re-exports kept below for compatibility.
"""

from __future__ import annotations

import json
import math
from typing import Any, Callable, Optional, Sequence

import numpy as np

from utils.ordinary_grasp import select_best_grasp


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



from utils.live_loop import (  # noqa: E402,F401 — compatibility re-exports
    LiveSessionState,
    _dataset_abort_enum,
    _dataset_exec_failure_code,
    _dataset_outcome_from_round,
    _positive_dim_m,
    _run_single_grasp_round_impl,
    close_live_ui_servers,
    enter_motion_ui,
    handle_auto_clear_key,
    handle_grasp_trigger,
    handle_nbv_request,
    handle_open_gripper_key,
    handle_place_key_p,
    handle_place_teach_key_t,
    leave_motion_ui,
    remount_free_j1,
    run_live_event_loop,
    run_single_grasp_round,
    start_scene_3d_server,
    warmup_global_cam_yolo,
)
from utils.place_flow import (  # noqa: E402,F401 — test patch targets
    execute_place_sequence,
    run_auto_clear_loop,
    teach_and_replay_place_key_t,
    teach_drop_zone_key_p,
)
