"""L3 VLM grasp-strategy advisor (20261128-02 task book).

Local rig code — NOT part of the upstream snapshot.

A lightweight local VLM (D-drive Ollama, ``qwen3-vl:4b-instruct`` fast /
``qwen3-vl:4b`` deep) acts as a System-2 slow advisor: it looks at a wrist
crop of the current target and emits a 6-dim *strategy* JSON (tilt band,
approach direction, target part, jaw open-axis preference, keep-upright,
grip force). The advice NEVER produces 3D coordinates or joint angles and
never enters the 60 Hz servo / 500 Hz real-time loops — it is consumed once
per G press as a soft bias on the scored attitude selection
(``apply_vlm_advice_to_att_cfg`` -> ``AttitudeConfig`` soft-bias fields ->
``ScorePolicy`` terms). ``IkPlannerCore`` / ``side_gates`` keep the final
veto on every candidate.

Fail-closed by construction: Ollama down / timeout / malformed JSON /
confidence below ``min_confidence`` all degrade to
``fallback_auto_advice`` (``source="fallback"``), which
``apply_vlm_advice_to_att_cfg`` maps back to the untouched ``att_cfg`` —
the geometric selection stays bit-identical.
"""

from __future__ import annotations

import base64
import json
import math
import threading
import time
from dataclasses import dataclass, replace
from typing import Any, Optional, Sequence

import cv2
import numpy as np

try:
    from .attitude_candidates import AttitudeConfig
except ImportError:  # pragma: no cover - flat import when run from utils/
    from attitude_candidates import AttitudeConfig


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

TILT_BANDS = ("vertical", "steep_oblique", "shallow_oblique", "lateral", "auto")
APPROACH_DIRS = ("radial_out", "from_left", "from_right", "auto")
TARGET_PARTS = ("center", "body", "handle", "edge")
OPEN_AXIS_PREFS = ("short", "long", "auto")
FORCE_LEVELS = ("gentle", "normal", "firm")

# In-memory open-vocab extension merged ONLY when --vlm / --prompt is active
# (never written into config/default.yaml so bare baseline stays bit-identical).
VLM_SEMANTIC_EXTRA_CLASSES: tuple[str, ...] = (
    "yellow block",
    "yellow cube",
    "yellow rectangular block",
    "blue block",
    "blue cube",
    "blue rectangular block",
    "green block",
    "green cube",
    "white block",
    "black block",
    "rectangular block",
    "colored block",
    "cube",
)


@dataclass
class VlmAdvisorConfig:
    """Parsed ``vlm_advisor`` yaml block (config/default.yaml)."""

    enabled: bool = False
    base_url: str = "http://127.0.0.1:11434"
    mode: str = "fast"                       # fast | deep
    fast_model: str = "qwen3-vl:4b-instruct"
    deep_model: str = "qwen3-vl:4b"
    num_ctx: int = 2048
    max_image_side_px: int = 448
    crop_expand_ratio: float = 1.8
    jpeg_quality: int = 85
    timeout_s: float = 2.8
    deep_timeout_s: float = 35.0
    min_confidence: float = 0.60
    idle_stable_s: float = 0.40
    cache_pos_tol_m: float = 0.015
    cache_ttl_s: float = 15.0
    keep_alive: str = "10m"
    fast_num_predict: int = 180
    deep_num_predict: int = 1024
    require_server_on_startup: bool = False

    @property
    def active_model(self) -> str:
        return self.deep_model if self.mode == "deep" else self.fast_model

    @property
    def active_num_predict(self) -> int:
        return self.deep_num_predict if self.mode == "deep" else self.fast_num_predict


def _cfg_bool(raw: dict[str, Any], key: str, default: bool, where: str) -> bool:
    v = raw.get(key, default)
    if not isinstance(v, bool):
        raise ValueError(f"{where}.{key} must be a bool, got {v!r}")
    return v


def _cfg_num(raw: dict[str, Any], key: str, default: float, *,
             lo: Optional[float], hi: Optional[float], where: str,
             integer: bool = False) -> Any:
    v = raw.get(key, default)
    if isinstance(v, bool) or not isinstance(v, (int, float)) \
            or not math.isfinite(float(v)):
        raise ValueError(f"{where}.{key} must be a finite number, got {v!r}")
    f = float(v)
    if lo is not None and f < lo:
        raise ValueError(f"{where}.{key} must be >= {lo}, got {v!r}")
    if hi is not None and f > hi:
        raise ValueError(f"{where}.{key} must be <= {hi}, got {v!r}")
    return int(f) if integer else f


def _cfg_str(raw: dict[str, Any], key: str, default: str, where: str) -> str:
    v = raw.get(key, default)
    if not isinstance(v, str) or not v.strip():
        raise ValueError(f"{where}.{key} must be a non-empty string, got {v!r}")
    return v.strip()


def parse_vlm_advisor_config(cfg: Optional[dict[str, Any]]) -> VlmAdvisorConfig:
    """Parse the root-level ``vlm_advisor`` block. Absent -> defaults
    (``enabled=False``). Present but malformed -> ValueError (fail-closed
    before motor power)."""
    raw = (cfg or {}).get("vlm_advisor")
    if raw is None:
        return VlmAdvisorConfig()
    if not isinstance(raw, dict):
        raise ValueError("vlm_advisor must be a mapping")
    where = "vlm_advisor"
    out = VlmAdvisorConfig()
    out.enabled = _cfg_bool(raw, "enabled", False, where)
    out.base_url = _cfg_str(raw, "base_url", out.base_url, where).rstrip("/")
    mode = str(raw.get("mode", "fast")).strip().lower()
    if mode not in ("fast", "deep"):
        raise ValueError(f"{where}.mode must be fast|deep, got {mode!r}")
    out.mode = mode
    out.fast_model = _cfg_str(raw, "fast_model", out.fast_model, where)
    out.deep_model = _cfg_str(raw, "deep_model", out.deep_model, where)
    out.num_ctx = _cfg_num(raw, "num_ctx", out.num_ctx, lo=512, hi=None,
                           where=where, integer=True)
    out.max_image_side_px = _cfg_num(raw, "max_image_side_px",
                                     out.max_image_side_px, lo=128, hi=None,
                                     where=where, integer=True)
    out.crop_expand_ratio = _cfg_num(raw, "crop_expand_ratio",
                                     out.crop_expand_ratio, lo=1.0, hi=None,
                                     where=where)
    out.jpeg_quality = _cfg_num(raw, "jpeg_quality", out.jpeg_quality,
                                lo=1, hi=100, where=where, integer=True)
    out.timeout_s = _cfg_num(raw, "timeout_s", out.timeout_s, lo=0.05,
                             hi=None, where=where)
    out.deep_timeout_s = _cfg_num(raw, "deep_timeout_s", out.deep_timeout_s,
                                  lo=0.05, hi=None, where=where)
    out.min_confidence = _cfg_num(raw, "min_confidence", out.min_confidence,
                                  lo=0.0, hi=1.0, where=where)
    out.idle_stable_s = _cfg_num(raw, "idle_stable_s", out.idle_stable_s,
                                 lo=0.0, hi=None, where=where)
    out.cache_pos_tol_m = _cfg_num(raw, "cache_pos_tol_m", out.cache_pos_tol_m,
                                   lo=1e-4, hi=None, where=where)
    out.cache_ttl_s = _cfg_num(raw, "cache_ttl_s", out.cache_ttl_s,
                               lo=0.1, hi=None, where=where)
    out.keep_alive = _cfg_str(raw, "keep_alive", out.keep_alive, where)
    out.fast_num_predict = _cfg_num(raw, "fast_num_predict",
                                    out.fast_num_predict, lo=1, hi=None,
                                    where=where, integer=True)
    out.deep_num_predict = _cfg_num(raw, "deep_num_predict",
                                    out.deep_num_predict, lo=1, hi=None,
                                    where=where, integer=True)
    out.require_server_on_startup = _cfg_bool(
        raw, "require_server_on_startup", False, where)
    return out


# ---------------------------------------------------------------------------
# 6-dim strategy advice
# ---------------------------------------------------------------------------

@dataclass
class GraspStrategyAdvice:
    """One VLM grasp-strategy verdict (or the geometric fallback)."""

    thought: str = ""
    tilt_band: str = "auto"                # TILT_BANDS
    approach_dir: str = "auto"             # APPROACH_DIRS
    target_part: str = "center"            # TARGET_PARTS
    open_axis_pref: str = "auto"           # OPEN_AXIS_PREFS
    keep_upright: bool = False
    force_level: str = "normal"            # FORCE_LEVELS
    confidence: float = 0.0
    source: str = "fallback"               # "vlm" | "fallback"
    model: str = ""
    mode: str = ""
    latency_ms: float = 0.0
    cache_hit: bool = False
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "thought": self.thought,
            "tilt_band": self.tilt_band,
            "approach_dir": self.approach_dir,
            "target_part": self.target_part,
            "open_axis_pref": self.open_axis_pref,
            "keep_upright": bool(self.keep_upright),
            "force_level": self.force_level,
            "confidence": float(self.confidence),
            "source": self.source,
            "model": self.model,
            "mode": self.mode,
            "latency_ms": float(self.latency_ms),
            "cache_hit": bool(self.cache_hit),
            "reason": self.reason,
        }


def fallback_auto_advice(reason: str = "fallback", *, model: str = "",
                         mode: str = "",
                         latency_ms: float = 0.0) -> GraspStrategyAdvice:
    """The 'no advice' verdict — apply_vlm_advice_to_att_cfg maps it back to
    the untouched geometric config."""
    return GraspStrategyAdvice(
        thought="", tilt_band="auto", approach_dir="auto",
        target_part="center", open_axis_pref="auto", keep_upright=False,
        force_level="normal", confidence=0.0, source="fallback",
        model=model, mode=mode, latency_ms=float(latency_ms),
        cache_hit=False, reason=str(reason))


@dataclass
class SemanticTargetSelection:
    """Result of Set-of-Mark semantic target grounding + 6-dim strategy."""

    instruction: str = ""
    target_id: int = 0                     # 0 = no match, 1..N = chosen box
    matched_index: Optional[int] = None    # 0..N-1 when target_id >= 1
    match_confidence: float = 0.0
    advice: GraspStrategyAdvice = None     # type: ignore[assignment]
    source: str = "fallback"               # "vlm" | "fallback"
    reason: str = ""
    suggested_classes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.advice is None:
            self.advice = fallback_auto_advice(self.reason or "semantic_fallback")


def parse_terminal_semantic_cmd(line: str) -> tuple[str, str]:
    """Classify one non-blocking terminal line in --vlm mode.

    Returns ("noop"|"grasp"|"open_gripper"|"clear"|"prompt", payload).
    """
    text = str(line or "").strip()
    if not text:
        return ("noop", "")
    low = text.lower()
    if low in ("g", "grasp", "抓", "执行", "抓取"):
        return ("grasp", "")
    if low in ("u", "open", "松爪", "松开", "放开", "张开"):
        return ("open_gripper", "")
    if low in ("clear", "reset", "auto", "清除", "取消", "重置", "自动"):
        return ("clear", "")
    return ("prompt", text)


# ---------------------------------------------------------------------------
# Set-of-Mark (SoM) candidate dedup + numbered visual frame builder
# ---------------------------------------------------------------------------

def _bbox_from_grasp(g: Any) -> Optional[tuple[float, float, float, float]]:
    bb = getattr(g, "bbox_xyxy", None)
    if bb is None or len(bb) < 4:
        return None
    try:
        x1, y1, x2, y2 = (float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3]))
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(x1) and math.isfinite(y1)
            and math.isfinite(x2) and math.isfinite(y2)):
        return None
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


def _bbox_iou(a: tuple[float, float, float, float],
              b: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(1e-6, area_a + area_b - inter)


def _center_x(g: Any) -> float:
    cp = getattr(g, "center_px", None)
    if cp is not None and len(cp) >= 2:
        try:
            return float(cp[0])
        except (TypeError, ValueError):
            pass
    bb = _bbox_from_grasp(g)
    if bb is not None:
        return 0.5 * (bb[0] + bb[2])
    return 0.0


def deduplicate_grasps_nms(grasps: Sequence[Any], *,
                           iou_thresh: float = 0.55) -> list[Any]:
    """Deduplicate overlapping open-vocab detections on the same object
    (keep highest confidence), then sort left-to-right for stable [1]..[N]."""
    valid = [g for g in grasps if getattr(g, "is_valid", True)]
    ranked = sorted(valid, key=lambda g: float(getattr(g, "conf", 0.0) or 0.0),
                    reverse=True)
    kept: list[Any] = []
    kept_boxes: list[Optional[tuple[float, float, float, float]]] = []
    for g in ranked:
        bb = _bbox_from_grasp(g)
        if bb is not None and any(
            kb is not None and _bbox_iou(bb, kb) >= float(iou_thresh)
            for kb in kept_boxes
        ):
            continue
        kept.append(g)
        kept_boxes.append(bb)
    kept.sort(key=lambda g: (_center_x(g),
                             float((getattr(g, "bbox_xyxy", None) or (0, 0))[1])))
    return kept


def prepare_vlm_som_jpeg(
    color_bgr: np.ndarray,
    candidates: Sequence[Any],
    *,
    max_side_px: int = 640,
    jpeg_quality: int = 85,
    max_candidates: int = 12,
) -> tuple[bytes, list[Any]]:
    """Render numbered Set-of-Mark boxes [1..N] onto a COPY of ``color_bgr``.

    Badges sit at the top-left corner exterior (when space permits) so the
    interior pixels — true color & texture — remain unoccluded for VLM.
    """
    if color_bgr is None or getattr(color_bgr, "size", 0) == 0:
        raise ValueError("empty color image")
    img = color_bgr.copy()
    h, w = int(img.shape[0]), int(img.shape[1])
    chosen = list(candidates)[:max(1, int(max_candidates))]
    for idx, g in enumerate(chosen, start=1):
        bb = _bbox_from_grasp(g)
        if bb is None:
            cp = getattr(g, "center_px", None)
            if cp is not None and len(cp) >= 2:
                cx, cy = int(round(cp[0])), int(round(cp[1]))
                bb = (float(max(0, cx - 24)), float(max(0, cy - 24)),
                      float(min(w - 1, cx + 24)), float(min(h - 1, cy + 24)))
        if bb is None:
            continue
        x1 = max(0, min(w - 1, int(round(bb[0]))))
        y1 = max(0, min(h - 1, int(round(bb[1]))))
        x2 = max(0, min(w - 1, int(round(bb[2]))))
        y2 = max(0, min(h - 1, int(round(bb[3]))))
        if x2 <= x1 or y2 <= y1:
            continue
        # High-contrast outline: dark halo + bright cyan box (clear on red/yellow/blue)
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 0), 4)
        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 255, 0), 2)
        tag = str(idx)
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
        bx1 = max(0, min(w - tw - 10, x1))
        by2 = y1 if y1 >= th + 10 else min(h - 1, y1 + th + 10)
        by1 = max(0, by2 - th - 8)
        cv2.rectangle(img, (bx1, by1), (bx1 + tw + 8, by2), (20, 20, 20), -1)
        cv2.rectangle(img, (bx1, by1), (bx1 + tw + 8, by2), (255, 255, 0), 1)
        cv2.putText(img, tag, (bx1 + 4, by2 - 4), cv2.FONT_HERSHEY_SIMPLEX,
                    0.75, (255, 255, 255), 2, cv2.LINE_AA)
    scale = min(1.0, float(max_side_px) / float(max(h, w)))
    if scale < 1.0:
        img = cv2.resize(
            img, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(
        ".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
    if not ok:
        raise ValueError("cv2.imencode(.jpg) failed")
    return bytes(buf), chosen


# ---------------------------------------------------------------------------
# Image crop + prompt
# ---------------------------------------------------------------------------

def prepare_vlm_crop_jpeg(
    color_bgr: np.ndarray,
    bbox_xyxy: Optional[Sequence[float]],
    *,
    max_side_px: int = 448,
    expand_ratio: float = 1.8,
    jpeg_quality: int = 85,
) -> bytes:
    """Detection-box crop (expand_ratio x linear context, edge-clipped),
    target rectangle highlighted, long side <= max_side_px, JPEG bytes."""
    img = np.asarray(color_bgr)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"color_bgr must be HxWx3, got {img.shape}")
    h, w = int(img.shape[0]), int(img.shape[1])
    if bbox_xyxy is not None:
        try:
            x1, y1, x2, y2 = (float(v) for v in bbox_xyxy)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"bbox_xyxy must be 4 numbers, got {bbox_xyxy!r}") from exc
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        bw = max(abs(x2 - x1), 1.0) * float(expand_ratio)
        bh = max(abs(y2 - y1), 1.0) * float(expand_ratio)
        xa = int(max(0.0, math.floor(cx - bw * 0.5)))
        xb = int(min(float(w), math.ceil(cx + bw * 0.5)))
        ya = int(max(0.0, math.floor(cy - bh * 0.5)))
        yb = int(min(float(h), math.ceil(cy + bh * 0.5)))
        crop = img[ya:yb, xa:xb].copy()
        if crop.size == 0:
            crop = img
        else:
            # Highlight the ORIGINAL detection box inside the crop.
            rx1 = int(round(min(x1, x2) - xa))
            ry1 = int(round(min(y1, y2) - ya))
            rx2 = int(round(max(x1, x2) - xa))
            ry2 = int(round(max(y1, y2) - ya))
            ch, cw = crop.shape[:2]
            rx1, ry1 = max(0, min(rx1, cw - 1)), max(0, min(ry1, ch - 1))
            rx2, ry2 = max(0, min(rx2, cw - 1)), max(0, min(ry2, ch - 1))
            if rx2 > rx1 and ry2 > ry1:
                cv2.rectangle(crop, (rx1, ry1), (rx2, ry2), (0, 255, 255), 2)
    else:
        crop = img
    ch, cw = int(crop.shape[0]), int(crop.shape[1])
    scale = min(1.0, float(max_side_px) / float(max(ch, cw)))
    if scale < 1.0:
        crop = cv2.resize(
            crop, (max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))),
            interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(
        ".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
    if not ok:
        raise ValueError("cv2.imencode(.jpg) failed")
    return bytes(buf)


def build_grasp_strategy_prompt(geom_summary: dict[str, Any]) -> str:
    """Chinese strategy prompt. Deliberately NO hard numeric inequalities —
    small VLMs mis-copy them; morphology/semantics only."""
    g = geom_summary or {}
    cls = str(g.get("class_name") or "object")
    parts = [f"图中黄色框内是目标物体（类别：{cls}）。"]
    dims: list[str] = []
    for key, label in (("jaw_width_mm", "窄边"), ("object_length_mm", "长边"),
                       ("height_mm", "高度"), ("reach_mm", "距机械臂")):
        v = g.get(key)
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(fv) and fv > 0.0:
            dims.append(f"{label}约{fv:.0f}mm")
    if dims:
        parts.append("参考尺寸：" + "、".join(dims) + "。")
    if g.get("nearby_hint"):
        parts.append(f"邻域情况：{g['nearby_hint']}。")
    parts.append(
        "请只依据图像中目标形态与周围环境判断最稳妥的夹爪接近策略，不要输出任何坐标或角度数值。"
        "字段语义（均指机械臂夹爪的抓取动作，而非物体朝向）："
        "tilt_band（夹爪接近方向）：vertical=夹爪从正上方垂直向下抓（最适合扁平、矮小、平躺贴桌的方块/板状物，或四周紧邻障碍物时），"
        "steep_oblique=夹爪较陡斜向下抓（适合偏矮或略偏边物体），"
        "shallow_oblique=夹爪中倾角斜向抓（适合中等高度或半遮挡物体），"
        "lateral=夹爪从侧面水平伸入抓（最适合高瘦立放物体、水瓶、水杯等直立目标），"
        "auto=无明显倾向交给规划器；"
        "approach_dir（水平切入方位）：radial_out=无侧邻遮挡正面直入，from_left/from_right=侧方有障碍需从左/右侧切入，auto=无偏好；"
        "open_axis_pref（夹爪开口夹哪条边）：short=夹物体较窄的一边（最稳妥，长方体优先选short），long=夹较宽边，auto=均可。")
    parts.append(
        "输出 JSON：thought（<=35字中文理由）、tilt_band∈{vertical,"
        "steep_oblique,shallow_oblique,lateral,auto}、approach_dir∈{radial_out,"
        "from_left,from_right,auto}、target_part∈{center,body,handle,edge}、"
        "open_axis_pref∈{short,long,auto}、keep_upright(bool)、"
        "force_level∈{gentle,normal,firm}、confidence(0~1)。")
    return "".join(parts)


def build_semantic_target_prompt(
    instruction: str,
    candidate_summaries: Sequence[dict[str, Any]],
) -> str:
    """Prompt for Set-of-Mark target grounding + 6-dim strategy in one call."""
    n = len(candidate_summaries)
    lines: list[str] = []
    for idx, g in enumerate(candidate_summaries, start=1):
        desc: list[str] = [f"[{idx}]"]
        pos_hint = str(g.get("pos_hint") or "").strip()
        if pos_hint:
            desc.append(pos_hint)
        dims: list[str] = []
        for k, lb in (("jaw_width_mm", "窄边"), ("object_length_mm", "长边"),
                      ("height_mm", "高度"), ("reach_mm", "距离")):
            v = g.get(k)
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            if math.isfinite(fv) and fv > 0.0:
                dims.append(f"{lb}约{fv:.0f}mm")
        if dims:
            desc.append(" ".join(dims))
        lines.append(" ".join(desc))
    cand_txt = "；".join(lines) if lines else "（无候选）"
    return (
        f"用户指令：「{str(instruction).strip()}」。"
        f"图中有 {n} 个编号边框（按画面从左到右编号：{cand_txt}）。"
        "请直接观察每个数字编号框内物体的真实颜色、形状和位置（不要轻信检测类别文字）："
        f"若其中某个编号最符合用户指令，请将 target_id 设为该编号（1..{n}）并给出 match_confidence(0~1)；"
        "若画面里没有任何框符合用户想要的颜色、物体或方位，必须严格将 target_id 设为 0、match_confidence 设为 0.0（严禁凑数乱抓其他颜色）。"
        "同时为选中目标给出机械臂夹爪接近策略："
        "tilt_band（夹爪接近方向）：vertical=正上方垂直向下抓扁平贴桌物，steep_oblique=较陡斜抓，"
        "shallow_oblique=中倾角斜抓，lateral=侧面水平抓高瘦立放/瓶杯，auto=无偏好；"
        "approach_dir：radial_out=无遮挡正面直入，from_left/from_right=侧有障碍从左/右切，auto=无偏好；"
        "open_axis_pref：short=夹窄边最稳，long=夹宽边，auto=均可。"
        "若 target_id=0（目标物体不在现有边框中），请在 suggested_classes 中给出 1~3 个简短英文开放词表名词（如 [\"computer mouse\", \"mouse\"] 或 [\"scissors\"]），否则设为 []。"
        f"输出 JSON：target_id(0..{n}整数)、match_confidence(0~1)、suggested_classes(英文数组)、"
        "thought(<=35字中文理由，说明选中或未找到原因)、"
        "tilt_band、approach_dir、target_part、open_axis_pref、"
        "keep_upright(bool)、force_level、confidence(0~1)。"
    )


def build_geom_summary(grasp: Any, *, reach_m: Any = None,
                       height_m: Any = None,
                       nearby_hint: Optional[str] = None) -> dict[str, Any]:
    """GraspPose-like -> prompt geom dict (dims converted m -> mm)."""
    def _mm(v: Any) -> Optional[float]:
        try:
            f = float(v)
        except (TypeError, ValueError):
            return None
        return round(f * 1000.0, 1) if math.isfinite(f) and f > 0.0 else None

    eff_h = height_m if height_m is not None else getattr(grasp, "height_m", None)
    out: dict[str, Any] = {
        "class_name": str(getattr(grasp, "class_name", "") or ""),
        "height_mm": _mm(eff_h),
        "jaw_width_mm": _mm(getattr(grasp, "jaw_width_m", None)),
        "object_length_mm": _mm(getattr(grasp, "object_length_m", None)),
        "reach_mm": None,
        "nearby_hint": nearby_hint,
    }
    try:
        rm = float(reach_m)
        if math.isfinite(rm) and rm > 0.0:
            out["reach_mm"] = round(rm * 1000.0, 1)
    except (TypeError, ValueError):
        pass
    return out


# ---------------------------------------------------------------------------
# Ollama client (httpx trust_env=False — never through the system proxy)
# ---------------------------------------------------------------------------

_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "thought": {"type": "string"},
        "tilt_band": {"type": "string", "enum": list(TILT_BANDS)},
        "approach_dir": {"type": "string", "enum": list(APPROACH_DIRS)},
        "target_part": {"type": "string", "enum": list(TARGET_PARTS)},
        "open_axis_pref": {"type": "string", "enum": list(OPEN_AXIS_PREFS)},
        "keep_upright": {"type": "boolean"},
        "force_level": {"type": "string", "enum": list(FORCE_LEVELS)},
        "confidence": {"type": "number"},
    },
    "required": ["thought", "tilt_band", "approach_dir", "target_part",
                 "open_axis_pref", "keep_upright", "force_level",
                 "confidence"],
}

_SOM_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "target_id": {"type": "integer"},
        "match_confidence": {"type": "number"},
        "suggested_classes": {"type": "array", "items": {"type": "string"}},
        **_JSON_SCHEMA["properties"],
    },
    "required": ["target_id", "match_confidence", *_JSON_SCHEMA["required"]],
}


def _clean_suggested_classes(raw: Any) -> tuple[str, ...]:
    if not isinstance(raw, (list, tuple)):
        return ()
    out: list[str] = []
    seen: set[str] = set()
    for item in raw:
        s = " ".join(str(item or "").strip().lower().split())
        if not (2 <= len(s) <= 40):
            continue
        if not all(ch.isascii() and (ch.isalnum() or ch in " -_") for ch in s):
            continue
        if s not in seen:
            seen.add(s)
            out.append(s)
        if len(out) >= 4:
            break
    return tuple(out)


def expand_yolo_classes(
    model: Any,
    yolo_opts: dict[str, Any],
    new_classes: Sequence[str],
    *,
    max_total: int = 48,
) -> list[str]:
    """Safely hot-append English open-vocab classes via ``model.set_classes()``.

    Caller should quiesce any background inference thread before calling.
    Never raises on non-open-vocab models; returns newly appended classes.
    """
    if model is None or not callable(getattr(model, "set_classes", None)):
        return []
    existing = list(yolo_opts.get("custom_classes") or [])
    seen = {str(c).strip().lower() for c in existing if str(c).strip()}
    added: list[str] = []
    cap = max(len(existing), int(max_total))
    for raw in new_classes or ():
        if len(existing) + len(added) >= cap:
            break
        s = " ".join(str(raw or "").strip().lower().split())
        if not (2 <= len(s) <= 40):
            continue
        if not all(ch.isascii() and (ch.isalnum() or ch in " -_") for ch in s):
            continue
        if s in seen:
            continue
        seen.add(s)
        added.append(s)
    if not added:
        return []
    merged = existing + added
    try:
        model.set_classes(merged)
    except Exception:
        return []
    yolo_opts["custom_classes"] = merged
    return added


def _selection_from_json(
    obj: Any,
    *,
    instruction: str,
    n_candidates: int,
    model: str,
    mode: str,
    latency_ms: float,
) -> SemanticTargetSelection:
    if not isinstance(obj, dict):
        return SemanticTargetSelection(
            instruction=instruction, target_id=0, matched_index=None,
            match_confidence=0.0,
            advice=fallback_auto_advice("som_json_not_object", model=model,
                                        mode=mode, latency_ms=latency_ms),
            source="fallback", reason="som_json_not_object")
    try:
        tid = int(obj["target_id"])
        mconf = float(obj["match_confidence"])
    except (KeyError, TypeError, ValueError) as exc:
        return SemanticTargetSelection(
            instruction=instruction, target_id=0, matched_index=None,
            match_confidence=0.0,
            advice=fallback_auto_advice(f"som_fields:{exc}", model=model,
                                        mode=mode, latency_ms=latency_ms),
            source="fallback", reason=f"som_fields:{exc}")
    if (isinstance(obj.get("target_id"), bool)
            or tid < 0 or tid > int(n_candidates)
            or not math.isfinite(mconf) or not (0.0 <= mconf <= 1.0)):
        return SemanticTargetSelection(
            instruction=instruction, target_id=0, matched_index=None,
            match_confidence=0.0,
            advice=fallback_auto_advice("som_range", model=model,
                                        mode=mode, latency_ms=latency_ms),
            source="fallback", reason="som_range")
    adv = _advice_from_json(obj, model=model, mode=mode, latency_ms=latency_ms)
    if adv.source != "vlm":
        return SemanticTargetSelection(
            instruction=instruction, target_id=0, matched_index=None,
            match_confidence=0.0, advice=adv, source="fallback",
            reason=adv.reason or "som_advice_invalid")
    sug = _clean_suggested_classes(obj.get("suggested_classes"))
    return SemanticTargetSelection(
        instruction=instruction,
        target_id=tid,
        matched_index=(tid - 1) if tid >= 1 else None,
        match_confidence=mconf,
        advice=adv,
        source="vlm",
        reason="" if tid >= 1 else "target_not_found",
        suggested_classes=sug,
    )


def _advice_from_json(obj: Any, *, model: str, mode: str,
                      latency_ms: float) -> GraspStrategyAdvice:
    if not isinstance(obj, dict):
        return fallback_auto_advice("json_not_object", model=model, mode=mode,
                                    latency_ms=latency_ms)
    try:
        tilt = str(obj["tilt_band"]).strip().lower()
        app = str(obj["approach_dir"]).strip().lower()
        part = str(obj["target_part"]).strip().lower()
        oax = str(obj["open_axis_pref"]).strip().lower()
        force = str(obj["force_level"]).strip().lower()
        conf = float(obj["confidence"])
        ku = obj["keep_upright"]
        thought = str(obj.get("thought") or "")
    except (KeyError, TypeError, ValueError) as exc:
        return fallback_auto_advice(f"json_fields:{exc}", model=model,
                                    mode=mode, latency_ms=latency_ms)
    if (tilt not in TILT_BANDS or app not in APPROACH_DIRS
            or part not in TARGET_PARTS or oax not in OPEN_AXIS_PREFS
            or force not in FORCE_LEVELS or not isinstance(ku, bool)
            or not (0.0 <= conf <= 1.0)):
        return fallback_auto_advice("json_enum_or_conf", model=model,
                                    mode=mode, latency_ms=latency_ms)
    return GraspStrategyAdvice(
        thought=thought[:160], tilt_band=tilt, approach_dir=app,
        target_part=part, open_axis_pref=oax, keep_upright=bool(ku),
        force_level=force, confidence=conf, source="vlm", model=model,
        mode=mode, latency_ms=float(latency_ms), cache_hit=False, reason="")


class OllamaGraspAdvisorClient:
    """Thin /api/chat client. NEVER raises — every failure path returns
    ``fallback_auto_advice`` so a dead VLM can never stall a grasp."""

    def __init__(self, cfg: VlmAdvisorConfig, *, transport: Any = None,
                 http_client: Any = None) -> None:
        self._cfg = cfg
        if http_client is not None:
            self._client = http_client
            return
        import httpx
        kwargs: dict[str, Any] = {
            "trust_env": False,   # bypass ALL_PROXY/socks — loopback only
            "timeout": httpx.Timeout(float(cfg.timeout_s), connect=1.0),
        }
        if transport is not None:
            kwargs["transport"] = transport
        self._client = httpx.Client(**kwargs)

    @property
    def config(self) -> VlmAdvisorConfig:
        return self._cfg

    def close(self) -> None:
        try:
            self._client.close()
        except Exception:
            pass

    def health_check(self, timeout_s: float = 0.8) -> tuple[bool, str]:
        """GET /api/tags — True when the ACTIVE mode's model is listed."""
        try:
            r = self._client.get(f"{self._cfg.base_url}/api/tags",
                                 timeout=float(timeout_s))
            if r.status_code != 200:
                return False, f"tags http {r.status_code}"
            names = [str(m.get("name") or "")
                     for m in (r.json().get("models") or [])]
            model = self._cfg.active_model
            if not any(n == model or n == f"{model}:latest" for n in names):
                return False, f"model {model} not in /api/tags: {names}"
            return True, f"ok model={model}"
        except Exception as exc:
            return False, f"{type(exc).__name__}: {exc}"

    def infer(self, image_jpeg: bytes, geom_summary: dict[str, Any], *,
              mode_override: Optional[str] = None) -> GraspStrategyAdvice:
        t0 = time.perf_counter()
        mode = str(mode_override or self._cfg.mode).strip().lower()
        if mode not in ("fast", "deep"):
            mode = "fast"
        model = self._cfg.deep_model if mode == "deep" else self._cfg.fast_model
        num_predict = (self._cfg.deep_num_predict if mode == "deep"
                       else self._cfg.fast_num_predict)
        payload = {
            "model": model,
            "messages": [{
                "role": "user",
                "content": build_grasp_strategy_prompt(geom_summary or {}),
                "images": [base64.b64encode(bytes(image_jpeg)).decode("ascii")],
            }],
            "stream": False,
            "format": _JSON_SCHEMA,
            "keep_alive": self._cfg.keep_alive,
            "options": {
                "num_ctx": int(self._cfg.num_ctx),
                "num_predict": int(num_predict),
                "temperature": 0.2,
            },
        }
        req_timeout = float(self._cfg.deep_timeout_s if mode == "deep"
                            else self._cfg.timeout_s)
        try:
            r = self._client.post(f"{self._cfg.base_url}/api/chat",
                                  json=payload, timeout=req_timeout)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            if r.status_code != 200:
                return fallback_auto_advice(f"http_{r.status_code}", model=model,
                                            mode=mode, latency_ms=latency_ms)
            data = r.json()
            msg = data.get("message") or {}
            content = msg.get("content")
            if content is None:
                ch = (data.get("choices") or [{}])[0]
                content = ((ch.get("message") or {}).get("content"))
            if isinstance(content, str):
                try:
                    obj = json.loads(content)
                except json.JSONDecodeError:
                    # tolerate ```json fences / surrounding prose
                    s = content.strip()
                    if s.startswith("```"):
                        s = s.strip("`").lstrip("json").strip()
                    a, b = s.find("{"), s.rfind("}")
                    obj = json.loads(s[a:b + 1]) if a >= 0 and b > a else None
            else:
                obj = content
            return _advice_from_json(obj, model=model, mode=mode,
                                     latency_ms=latency_ms)
        except Exception as exc:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return fallback_auto_advice(f"{type(exc).__name__}:{exc}",
                                        model=model, mode=mode,
                                        latency_ms=latency_ms)

    def select_target(
        self,
        som_jpeg: bytes,
        instruction: str,
        candidate_summaries: Sequence[dict[str, Any]],
        *,
        mode_override: Optional[str] = None,
    ) -> SemanticTargetSelection:
        """Ground a natural-language instruction onto numbered SoM boxes
        and emit the 6-dim strategy JSON in one round-trip (fail-closed)."""
        t0 = time.perf_counter()
        instr = str(instruction or "").strip()
        mode = str(mode_override or self._cfg.mode).strip().lower()
        if mode not in ("fast", "deep"):
            mode = "fast"
        model = self._cfg.deep_model if mode == "deep" else self._cfg.fast_model
        if not instr or not candidate_summaries:
            reason = "empty_instruction" if not instr else "no_candidates"
            return SemanticTargetSelection(
                instruction=instr, target_id=0, matched_index=None,
                match_confidence=0.0,
                advice=fallback_auto_advice(reason, model=model, mode=mode),
                source="fallback", reason=reason)
        num_predict = (self._cfg.deep_num_predict if mode == "deep"
                       else max(240, int(self._cfg.fast_num_predict)))
        payload = {
            "model": model,
            "messages": [{
                "role": "user",
                "content": build_semantic_target_prompt(
                    instr, candidate_summaries),
                "images": [base64.b64encode(bytes(som_jpeg)).decode("ascii")],
            }],
            "stream": False,
            "format": _SOM_JSON_SCHEMA,
            "keep_alive": self._cfg.keep_alive,
            "options": {
                "num_ctx": int(self._cfg.num_ctx),
                "num_predict": int(num_predict),
                "temperature": 0.1,
            },
        }
        req_timeout = float(self._cfg.deep_timeout_s if mode == "deep"
                            else max(float(self._cfg.timeout_s), 5.0))
        try:
            r = self._client.post(f"{self._cfg.base_url}/api/chat",
                                  json=payload, timeout=req_timeout)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            if r.status_code != 200:
                reason = f"http_{r.status_code}"
                return SemanticTargetSelection(
                    instruction=instr, target_id=0, matched_index=None,
                    match_confidence=0.0,
                    advice=fallback_auto_advice(reason, model=model, mode=mode,
                                                latency_ms=latency_ms),
                    source="fallback", reason=reason)
            data = r.json()
            msg = data.get("message") or {}
            content = msg.get("content")
            if content is None:
                ch = (data.get("choices") or [{}])[0]
                content = ((ch.get("message") or {}).get("content"))
            if isinstance(content, str):
                try:
                    obj = json.loads(content)
                except json.JSONDecodeError:
                    s = content.strip()
                    if s.startswith("```"):
                        s = s.strip("`").lstrip("json").strip()
                    a, b = s.find("{"), s.rfind("}")
                    obj = json.loads(s[a:b + 1]) if a >= 0 and b > a else None
            else:
                obj = content
            return _selection_from_json(
                obj, instruction=instr,
                n_candidates=len(candidate_summaries),
                model=model, mode=mode, latency_ms=latency_ms)
        except Exception as exc:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            reason = f"{type(exc).__name__}:{exc}"
            return SemanticTargetSelection(
                instruction=instr, target_id=0, matched_index=None,
                match_confidence=0.0,
                advice=fallback_auto_advice(reason, model=model, mode=mode,
                                            latency_ms=latency_ms),
                source="fallback", reason=reason)

    def extract_open_vocab(
        self,
        instruction: str,
        image_jpeg: Optional[bytes] = None,
        *,
        mode_override: Optional[str] = None,
    ) -> list[str]:
        """Translate a Chinese/natural-language request into 1..3 concise
        English open-vocab labels for YOLOE hot-expansion. Never raises."""
        instr = str(instruction or "").strip()
        if not instr:
            return []
        mode = str(mode_override or self._cfg.mode).strip().lower()
        if mode not in ("fast", "deep"):
            mode = "fast"
        model = self._cfg.deep_model if mode == "deep" else self._cfg.fast_model
        msg: dict[str, Any] = {
            "role": "user",
            "content": (
                f"用户想抓取：「{instr}」。"
                "请将用户目标转成 1 到 3 个简短英文物体检测词（适合开放词表目标检测，"
                "如 [\"computer mouse\", \"mouse\"] 或 [\"scissors\"]），"
                "若同时提到颜色可带英文颜色前缀。只输出 JSON：{\"classes\": [...]}。"
            ),
        }
        if image_jpeg:
            msg["images"] = [base64.b64encode(bytes(image_jpeg)).decode("ascii")]
        payload = {
            "model": model,
            "messages": [msg],
            "stream": False,
            "format": {
                "type": "object",
                "properties": {
                    "classes": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["classes"],
            },
            "keep_alive": self._cfg.keep_alive,
            "options": {
                "num_ctx": int(self._cfg.num_ctx),
                "num_predict": 96 if mode == "fast" else int(self._cfg.deep_num_predict),
                "temperature": 0.1,
            },
        }
        req_timeout = float(self._cfg.deep_timeout_s if mode == "deep"
                            else max(float(self._cfg.timeout_s), 4.0))
        try:
            r = self._client.post(f"{self._cfg.base_url}/api/chat",
                                  json=payload, timeout=req_timeout)
            if r.status_code != 200:
                return []
            data = r.json()
            content = (data.get("message") or {}).get("content")
            if content is None:
                content = (((data.get("choices") or [{}])[0].get("message") or {}).get("content"))
            if isinstance(content, str):
                s = content.strip()
                a, b = s.find("{"), s.rfind("}")
                obj = json.loads(s[a:b + 1]) if a >= 0 and b > a else json.loads(s)
            else:
                obj = content
            if not isinstance(obj, dict):
                return []
            return list(_clean_suggested_classes(obj.get("classes")))
        except Exception:
            return []


# ---------------------------------------------------------------------------
# Background worker — capacity-1 latest-slot, mirrors _LiveInferWorker
# ---------------------------------------------------------------------------

def _xy_dist(a: Any, b: Any) -> float:
    try:
        return float(np.linalg.norm(
            np.asarray(a, dtype=np.float64)[:2] - np.asarray(b, dtype=np.float64)[:2]))
    except Exception:
        return float("inf")


class VlmAdvisorWorker:
    """Single-thread VLM advisor with idle-stability gating and a
    position-tolerance result cache.

    ``submit`` only stores the NEWEST frame payload (never queues). The
    worker fires one inference only after the target xy has stayed within
    ``cache_pos_tol_m`` for ``idle_stable_s`` AND no fresh cache entry
    covers it — so a 1.4-2.3 s VLM pass never stacks up behind the preview
    loop, and ``quiesce()`` parks it at zero GPU during arm motion.
    """

    def __init__(self, cfg: VlmAdvisorConfig, *, client: Any = None) -> None:
        self._cfg = cfg
        self._client = client if client is not None else OllamaGraspAdvisorClient(cfg)
        self._cv = threading.Condition()
        self._run_lock = threading.Lock()
        self._pending: Optional[tuple[Any, Any, dict[str, Any], Any]] = None
        self._last_item: Optional[tuple[Any, Any, dict[str, Any], Any]] = None
        self._cache: Optional[tuple[Any, Optional[str], GraspStrategyAdvice, float]] = None
        self._latest: Optional[GraspStrategyAdvice] = None
        self._stable_xy: Optional[np.ndarray] = None
        self._stable_since = 0.0
        self._paused = False
        self._closed = False
        self._enabled = True
        self._th = threading.Thread(target=self._run, name="vlm-advisor",
                                    daemon=True)
        self._th.start()

    # -- producer side -----------------------------------------------------

    def submit(self, color_bgr: np.ndarray, bbox_xyxy: Any,
               geom_summary: dict[str, Any], xy_m: Any) -> None:
        with self._cv:
            if self._paused or self._closed or not self._enabled:
                return
            self._pending = (color_bgr, bbox_xyxy, geom_summary or {}, xy_m)
            self._last_item = self._pending
            self._cv.notify()

    def get_cached(self, xy_m: Any = None,
                   class_name: Optional[str] = None) -> Optional[GraspStrategyAdvice]:
        """0 ms G-key read: fresh valid VLM cache entry matching position/class."""
        with self._cv:
            if not self._enabled or self._closed or self._cache is None:
                return None
            c_xy, c_cls, adv, ts = self._cache
            if adv.source != "vlm":
                return None
            if time.monotonic() - ts > self._cfg.cache_ttl_s:
                return None
            if (xy_m is not None and c_xy is not None
                    and _xy_dist(xy_m, c_xy) > self._cfg.cache_pos_tol_m):
                return None
            if (class_name is not None and c_cls is not None
                    and str(class_name) != str(c_cls)):
                return None
            return replace(adv, cache_hit=True)

    def request_sync(self, color_bgr: np.ndarray, bbox_xyxy: Any,
                     geom_summary: dict[str, Any],
                     xy_m: Any = None) -> GraspStrategyAdvice:
        """G-key miss path: ONE short-timeout synchronous inference; every
        failure degrades to fallback — never raises, never blocks forever."""
        if not self._enabled or self._closed:
            return fallback_auto_advice("disabled")
        try:
            jpeg = prepare_vlm_crop_jpeg(
                color_bgr, bbox_xyxy,
                max_side_px=self._cfg.max_image_side_px,
                expand_ratio=self._cfg.crop_expand_ratio,
                jpeg_quality=self._cfg.jpeg_quality)
        except Exception as exc:
            return fallback_auto_advice(f"crop:{exc}")
        with self._run_lock:
            try:
                advice = self._client.infer(jpeg, geom_summary or {})
            except Exception as exc:
                advice = fallback_auto_advice(f"sync:{exc}")
        with self._cv:
            self._cache = (xy_m, (geom_summary or {}).get("class_name"),
                           advice, time.monotonic())
            self._latest = advice
        return advice

    # -- worker thread -----------------------------------------------------

    def _infer_item(self, item: tuple[Any, Any, dict[str, Any], Any]
                    ) -> GraspStrategyAdvice:
        _color, bbox, geom, _xy = item
        jpeg = prepare_vlm_crop_jpeg(
            _color, bbox,
            max_side_px=self._cfg.max_image_side_px,
            expand_ratio=self._cfg.crop_expand_ratio,
            jpeg_quality=self._cfg.jpeg_quality)
        return self._client.infer(jpeg, geom or {})

    def _run(self) -> None:
        while True:
            item: Optional[tuple[Any, Any, dict[str, Any], Any]] = None
            with self._cv:
                while not self._closed:
                    if self._paused or not self._enabled or self._pending is None:
                        self._cv.wait()
                        continue
                    pend = self._pending
                    xy = pend[3]
                    geom = pend[2] or {}
                    cls = geom.get("class_name")
                    now = time.monotonic()
                    # Fresh-cache short-circuit: same spot + same class within
                    # ttl -> drop the frame, no second inference.
                    if self._cache is not None:
                        c_xy, c_cls, c_adv, c_ts = self._cache
                        eff_ttl = (self._cfg.cache_ttl_s
                                   if c_adv.source == "vlm"
                                   else min(3.0, self._cfg.cache_ttl_s))
                        if ((now - c_ts) < eff_ttl
                                and (cls is None or c_cls in (None, cls))
                                and (xy is None or c_xy is None
                                     or _xy_dist(xy, c_xy)
                                     <= self._cfg.cache_pos_tol_m)):
                            self._pending = None
                            continue
                    # Idle-stability gate: only infer a target that has held
                    # still within cache_pos_tol_m for idle_stable_s.
                    if xy is not None:
                        if (self._stable_xy is None
                                or _xy_dist(xy, self._stable_xy)
                                > self._cfg.cache_pos_tol_m):
                            self._stable_xy = np.asarray(xy, dtype=np.float64)
                            self._stable_since = now
                        remain = (self._cfg.idle_stable_s
                                  - (now - self._stable_since))
                        if remain > 0.0:
                            self._cv.wait(timeout=remain)
                            continue
                    item = pend
                    self._pending = None
                    break
                if self._closed:
                    return
            if item is None:
                continue
            try:
                with self._run_lock:
                    advice = self._infer_item(item)
            except Exception as exc:
                advice = fallback_auto_advice(f"worker:{exc}")
            with self._cv:
                if not self._paused and not self._closed:
                    self._cache = (item[3],
                                   ((item[2] or {}).get("class_name")),
                                   advice, time.monotonic())
                    self._latest = advice

    # -- lifecycle / UI ----------------------------------------------------

    def quiesce(self) -> None:
        """Freeze background inference during ANY arm motion (same contract
        as _LiveInferWorker.quiesce — zero GPU contention with the grasp)."""
        with self._cv:
            self._paused = True
            self._pending = None
            self._cv.notify_all()
        with self._run_lock:
            pass
        with self._cv:
            self._latest = None

    def resume(self) -> None:
        with self._cv:
            self._paused = False
            self._cv.notify_all()

    def close(self) -> None:
        with self._cv:
            self._closed = True
            self._pending = None
            self._cv.notify_all()
        th = self._th
        if th.is_alive() and th is not threading.current_thread():
            th.join(timeout=1.0)
        try:
            self._client.close()
        except Exception:
            pass

    def toggle_enabled(self) -> bool:
        """V-key switch: returns the NEW enabled state."""
        with self._cv:
            self._enabled = not self._enabled
            if not self._enabled:
                self._pending = None
            self._cv.notify_all()
            return self._enabled

    @property
    def enabled(self) -> bool:
        return self._enabled

    def request_force_refresh(self) -> None:
        """Invalidate the cache and re-arm the last submitted target so the
        worker re-infers on its next pass (V-key 'think again')."""
        with self._cv:
            self._cache = None
            self._latest = None
            if self._last_item is not None:
                item = self._last_item
                xy = item[3]
                self._stable_xy = (None if xy is None
                                   else np.asarray(xy, dtype=np.float64))
                # Pretend the stability window already elapsed.
                self._stable_since = (time.monotonic()
                                      - self._cfg.idle_stable_s)
                self._pending = item
                self._cv.notify()

    def hud_text(self) -> str:
        """ASCII-only one-line status for the preview HUD."""
        with self._cv:
            adv = self._latest
            paused, enabled = self._paused, self._enabled
        mode = str(self._cfg.mode)
        if not enabled:
            return "[VLM:off]"
        if paused:
            return f"[VLM:{mode}:paused]"
        if adv is None:
            return f"[VLM:{mode}] thinking..."
        if adv.source != "vlm":
            return f"[VLM:{mode}] fallback:{adv.reason or '?'}"
        strat = "/".join(s for s in (
            adv.tilt_band if adv.tilt_band != "auto" else "",
            adv.approach_dir if adv.approach_dir != "auto" else "",
        ) if s) or "auto"
        return (f"[VLM:{mode}] {strat} ({adv.confidence:.2f}) | OK"
                + ("*" if adv.cache_hit else ""))


# ---------------------------------------------------------------------------
# 6-dim advice -> AttitudeConfig soft bias (per-G temporary effective copy)
# ---------------------------------------------------------------------------

# tilt_band -> (target_tilt_deg, base weight). "auto" maps to no bias.
_TILT_BAND_MAP = {
    "vertical": (5.0, 0.70),
    "steep_oblique": (30.0, 0.55),
    "shallow_oblique": (48.0, 0.65),
    "lateral": (60.0, 0.90),
}
_HEADING_PREF_W = 0.25
_OPEN_AXIS_PREF_W = 0.20
_RADIAL_ALIGN_GAIN = 1.5          # radial_out: amplify the negative radial_align weight
_LATERAL_HEADING_DEG = 15.0       # appended param_sweep heading when locked to [0]


def apply_vlm_advice_to_att_cfg(
    att_cfg: Optional[AttitudeConfig],
    advice: Optional[GraspStrategyAdvice],
    vlm_cfg: Optional[VlmAdvisorConfig],
) -> Optional[AttitudeConfig]:
    """Derive a per-G effective AttitudeConfig carrying the VLM soft bias.

    Returns ``att_cfg`` UNCHANGED (same object) when there is nothing safe
    to apply: no config, fallback advice, or confidence below
    ``vlm_cfg.min_confidence``. Otherwise a shallow copy with the three
    inert-by-default bias fields set, weights scaled by confidence.
    ``param_sweep``/``weights`` dicts are copied before mutation so the
    shared parsed config is never touched."""
    if att_cfg is None or advice is None or vlm_cfg is None:
        return att_cfg
    if getattr(advice, "source", None) != "vlm":
        return att_cfg
    try:
        conf = float(getattr(advice, "confidence", 0.0) or 0.0)
    except (TypeError, ValueError):
        return att_cfg
    if conf < float(getattr(vlm_cfg, "min_confidence", 0.60)):
        return att_cfg
    scale = min(1.0, max(0.0, conf))

    eff = replace(att_cfg)
    eff.weights = dict(att_cfg.weights or {})
    eff.param_sweep = (None if att_cfg.param_sweep is None
                       else dict(att_cfg.param_sweep))

    # --- tilt_band -> continuous tilt anchor ------------------------------
    tb = str(getattr(advice, "tilt_band", "auto") or "auto")
    if tb in _TILT_BAND_MAP:
        tgt, w = _TILT_BAND_MAP[tb]
        eff.target_tilt_deg = float(tgt)
        eff.tilt_target_weight = float(w) * scale
        # Dampen static preset tilt_pref (e.g. presets.auto +0.60 or
        # prefer_side -0.30) so it does not fight the explicit VLM band.
        if "tilt_pref" in eff.weights:
            eff.weights["tilt_pref"] = float(eff.weights["tilt_pref"]) * (1.0 - scale)
    else:
        eff.target_tilt_deg = None
        eff.tilt_target_weight = 0.0

    # --- approach_dir -> heading / radial soft bias ------------------------
    ad = str(getattr(advice, "approach_dir", "auto") or "auto")
    eff.heading_pref_weight = 0.0
    eff.preferred_heading_sign = 0
    if ad in ("from_left", "from_right"):
        sign = -1 if ad == "from_left" else 1
        eff.preferred_heading_sign = sign
        eff.heading_pref_weight = _HEADING_PREF_W * scale
        ps = eff.param_sweep
        if ps is not None:
            heads = [float(h) for h in (ps.get("heading_offset_deg") or [])]
            # Only when the sweep is locked to a single 0 deg heading do we
            # gently append the advised side as EXTRA candidates — the
            # side_gates / IkPlannerCore still veto anything unsafe.
            if len(heads) == 1 and abs(heads[0]) < 1e-9:
                extra = -_LATERAL_HEADING_DEG if sign < 0 else _LATERAL_HEADING_DEG
                ps["heading_offset_deg"] = [0.0, extra]
    elif ad == "radial_out":
        # Amplify the existing NEGATIVE radial_align preference (same sign
        # convention as presets: negative weight prefers radial approach).
        rw = float(eff.weights.get("radial_align", 0.0) or 0.0)
        if rw < 0.0:
            eff.weights["radial_align"] = max(-1.0, rw * _RADIAL_ALIGN_GAIN)

    # --- open_axis_pref ----------------------------------------------------
    oa = str(getattr(advice, "open_axis_pref", "auto") or "auto")
    if oa in ("short", "long"):
        eff.preferred_open_axis = oa
        eff.open_axis_pref_weight = _OPEN_AXIS_PREF_W * scale
    else:
        eff.preferred_open_axis = None
        eff.open_axis_pref_weight = 0.0

    return eff
