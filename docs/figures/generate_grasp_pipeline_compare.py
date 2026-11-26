#!/usr/bin/env python3
"""Generate a clean, row-aligned SVG & PNG comparison diagram for the full
11-step grasp pipeline: ordinary vertical grasp (top) vs --side lateral grasp
(side / oblique), verified against the 2026-11-22 codebase.

Output:
  docs/figures/grasp_pipeline_normal_vs_side_20261122.svg
  docs/figures/grasp_pipeline_normal_vs_side_20261122.png
"""
from __future__ import annotations

from dataclasses import dataclass
from html import escape
from pathlib import Path
from typing import Optional

import cairosvg


OUT_DIR = Path(__file__).resolve().parent
SVG_PATH = OUT_DIR / "grasp_pipeline_normal_vs_side_20261122.svg"
PNG_PATH = OUT_DIR / "grasp_pipeline_normal_vs_side_20261122.png"

FONT_FAMILY = "'Noto Sans CJK SC', 'Microsoft YaHei', 'PingFang SC', sans-serif"
MONO_FAMILY = "'JetBrains Mono', 'Noto Sans Mono CJK SC', monospace"

W = 1480
H = 1560

STYLES = {
    "shared": {
        "fill": "#F1F5F9",
        "stroke": "#64748B",
        "stroke_w": 1.8,
        "title_color": "#0F172A",
        "body_color": "#334155",
        "badge_bg": "#E2E8F0",
        "badge_fg": "#334155",
    },
    "normal": {
        "fill": "#EFF6FF",
        "stroke": "#3B82F6",
        "stroke_w": 1.8,
        "title_color": "#1E3A8A",
        "body_color": "#1E40AF",
        "badge_bg": "#DBEAFE",
        "badge_fg": "#1D4ED8",
    },
    "side_opt": {
        "fill": "#ECFDF5",
        "stroke": "#10B981",
        "stroke_w": 2.0,
        "title_color": "#065F46",
        "body_color": "#047857",
        "badge_bg": "#D1FAE5",
        "badge_fg": "#047857",
    },
    "side_warn": {
        "fill": "#FEF2F2",
        "stroke": "#EF4444",
        "stroke_w": 2.4,
        "title_color": "#991B1B",
        "body_color": "#B91C1C",
        "badge_bg": "#FEE2E2",
        "badge_fg": "#B91C1C",
    },
    "decision": {
        "fill": "#F8FAFC",
        "stroke": "#475569",
        "stroke_w": 2.0,
        "title_color": "#0F172A",
        "body_color": "#334155",
        "badge_bg": "#E2E8F0",
        "badge_fg": "#1E293B",
    },
}


@dataclass
class Box:
    x: float
    y: float
    w: float
    h: float
    step: str
    title: str
    lines: list[str]
    kind: str
    badge: Optional[str] = None
    rx: float = 10.0

    @property
    def cx(self) -> float:
        return self.x + self.w / 2.0

    @property
    def top(self) -> float:
        return self.y

    @property
    def bottom(self) -> float:
        return self.y + self.h


def render_box(b: Box) -> str:
    st = STYLES[b.kind]
    parts: list[str] = []
    # Soft drop shadow
    parts.append(
        f'<rect x="{b.x + 2:.1f}" y="{b.y + 3:.1f}" width="{b.w:.1f}" height="{b.h:.1f}" '
        f'rx="{b.rx}" fill="#0F172A" fill-opacity="0.06"/>'
    )
    parts.append(
        f'<rect x="{b.x:.1f}" y="{b.y:.1f}" width="{b.w:.1f}" height="{b.h:.1f}" '
        f'rx="{b.rx}" fill="{st["fill"]}" stroke="{st["stroke"]}" '
        f'stroke-width="{st["stroke_w"]}"/>'
    )

    # Step pill inside top-left
    pill_w = max(36, len(b.step) * 9 + 14)
    parts.append(
        f'<rect x="{b.x + 12:.1f}" y="{b.y + 10:.1f}" width="{pill_w}" height="22" '
        f'rx="6" fill="{st["badge_bg"]}"/>'
    )
    parts.append(
        f'<text x="{b.x + 12 + pill_w / 2:.1f}" y="{b.y + 25.5:.1f}" '
        f'text-anchor="middle" font-family="{MONO_FAMILY}" font-size="12" '
        f'font-weight="700" fill="{st["badge_fg"]}">{escape(b.step)}</text>'
    )

    # Optional status badge on top-right
    if b.badge:
        bw = sum(11.5 if ord(ch) > 127 else 7.2 for ch in b.badge) + 20
        bx = b.x + b.w - bw - 12
        parts.append(
            f'<rect x="{bx:.1f}" y="{b.y + 10:.1f}" width="{bw:.1f}" height="22" '
            f'rx="11" fill="{st["badge_bg"]}" stroke="{st["stroke"]}" stroke-width="0.9"/>'
        )
        parts.append(
            f'<text x="{bx + bw / 2:.1f}" y="{b.y + 25.0:.1f}" '
            f'text-anchor="middle" font-family="{FONT_FAMILY}" font-size="11.5" '
            f'font-weight="700" fill="{st["badge_fg"]}">{escape(b.badge)}</text>'
        )

    # Title
    title_x = b.x + 12 + pill_w + 10
    parts.append(
        f'<text x="{title_x:.1f}" y="{b.y + 26.0:.1f}" '
        f'font-family="{FONT_FAMILY}" font-size="15.5" font-weight="700" '
        f'fill="{st["title_color"]}">{escape(b.title)}</text>'
    )

    # Body lines
    line_y = b.y + 49.0
    for ln in b.lines:
        parts.append(
            f'<text x="{b.x + 14:.1f}" y="{line_y:.1f}" '
            f'font-family="{FONT_FAMILY}" font-size="13.0" '
            f'fill="{st["body_color"]}">{escape(ln)}</text>'
        )
        line_y += 20.0

    return "\n".join(parts)


def arrow_v(x: float, y1: float, y2: float, *, color: str = "#475569", dashed: bool = False) -> str:
    dash = ' stroke-dasharray="5 4"' if dashed else ""
    return (
        f'<line x1="{x:.1f}" y1="{y1:.1f}" x2="{x:.1f}" y2="{y2 - 2:.1f}" '
        f'stroke="{color}" stroke-width="2.0"{dash} marker-end="url(#arr-{color.lstrip("#")})"/>'
    )


def build_svg() -> str:
    # Layout coordinates
    axis_x = 46.0
    left_x = 110.0
    col_w = 570.0
    gap_w = 120.0
    right_x = left_x + col_w + gap_w  # 800
    full_w = right_x + col_w - left_x  # 1260
    left_cx = left_x + col_w / 2.0     # 395
    right_cx = right_x + col_w / 2.0   # 1085
    mid_cx = left_x + full_w / 2.0     # 740

    # Row Y positions
    y_header = 24
    y_lane_hdr = 112
    y_s0 = 154
    y_s1 = 232
    y_s2 = 310
    y_s2p = 408
    y_s3 = 510
    y_s4 = 636
    y_s5 = 740
    y_s6 = 868
    y_s7 = 994
    y_s8 = 1120
    y_s9 = 1222
    y_s10 = 1322
    y_summary = 1424

    boxes: list[Box] = [
        # Shared top
        Box(left_x, y_s0, full_w, 58, "S0", "开机上电：折叠支撑位 rest → 待命位 ready",
            ["走笛卡尔 move_to_traj（2.0 s），就位后准备进入待命（scripts/main.py#L810-L813）"],
            "shared"),
        Box(left_x, y_s1, full_w, 58, "S1", "ready 待命：挂载 Free-J1 柔顺模式",
            ["J2..6 刚性保持；J1 零刚度跟随手推（TeachLock，1 Hz 打印角度/速度诊断）"],
            "shared"),
        Box(left_x, y_s2, full_w, 64, "S2", "按下 G：锁紧 J1 + 采首帧 RGB-D + 按命令行分支分流",
            ["左路：普通抓取（未加 --side，vertical top 基准闭环）    |    右路：--side 模式（prefer_side 权重 + side_gates 安全门禁）"],
            "decision", badge="分支入口"),

        # S2+ (right only)
        Box(right_x, y_s2p, col_w, 78, "S2+", "ready 原地全池预规划 + [Side] 人工确认",
            ["机械臂 0 运动：用 q_obs_est 种子评估 steepest(0~55°)+3模板+param_sweep(55~65°)",
             "原地弹 [Side] 确认；操作员取消/放弃 = 全程零运动直接重挂 Free-J1"],
            "side_opt", badge="11-22 新增"),

        # S3
        Box(left_x, y_s3, col_w, 100, "S3", "ready → 正俯视 observe（0°，距物 32 cm）",
            ["① 先跑 _j1_lead 单轴预转 J1 并刹停",
             "② 再走笛卡尔 move_to_traj（2.0 s）飞正上方俯视",
             "特点：含单轴预转停顿"],
            "normal"),
        Box(right_x, y_s3, col_w, 100, "S3", "ready → 斜视 observe（35°，距物 30 cm）",
            ["① 已剔除冗余 _j1_lead！observe_joint_ptp=True",
             "② 直接 1 段 6 轴关节空间 min-jerk PTP 顺滑飞向斜视位",
             "仅 PTP 校验失败回退笛卡尔时才补跑 J1-lead"],
            "side_opt", badge="11-22 已优化"),

        # S4
        Box(left_x, y_s4, col_w, 80, "S4", "observe 近距重拍 RGB-D + steepest 全搜",
            ["重测物体 top_surface 基座坐标与高度",
             "单链搜索最小倾角 steepest（0~55°, max_reach=0.65m）"],
            "normal"),
        Box(right_x, y_s4, col_w, 80, "S4", "observe 近距重拍 RGB-D + Top-3 短名单精修",
            ["以实测关节作种子仅重验 S2+ 预选 Top-3（~30~50 ms）",
             "关节分支变化 ≤25° 免二次确认（全挂回退全池重选）"],
            "side_opt", badge="11-22 已优化"),

        # S5
        Box(left_x, y_s5, col_w, 102, "S5", "observe → 正上方 pregrasp（退刀 80 mm）",
            ["跳过 _j1_lead（观察位已对齐 J1 方位）",
             "1 段笛卡尔直飞上方 pregrasp；to_pregrasp 0.10 m/s 规划",
             "+ 6 轴分轴限速 [0.9,0.9,0.9,1.5,1.5,1.5] 兜底"],
            "normal"),
        Box(right_x, y_s5, col_w, 102, "S5", "observe → 侧后方 pregrasp（退刀 45~50 mm）",
            ["同样已剔除冗余 _j1_lead！直接 1 段 6 轴关节空间 PTP 大翻腕",
             "退刀由 80mm 缩至 45mm(模板) / 50mm(param) + 前推 12mm 对心",
             "仅 PTP 失败回退笛卡尔时才恢复 J1-lead"],
            "side_opt", badge="11-22 已优化"),

        # S6
        Box(left_x, y_s6, col_w, 100, "S6", "pregrasp 近距视觉闭环微调（visual_servo）",
            ["静置 0.3s 后最多跑 3 轮：测顶面基座偏差 (dx, dy)",
             "每步 0.35s 迭代平移 pre6d + grasp6d，收敛到 < 3 mm",
             "彻底吃掉翻腕/标定投影误差"],
            "normal", badge="闭环校准"),
        Box(right_x, y_s6, col_w, 100, "S6", "完全跳过视觉伺服！翻腕后直接盲推",
            ["servo_non_top=false → pregrasp_adjust_hook=None",
             "大翻腕 (60°~110°) 引入的 6~12 mm 投影/挠度偏差未修",
             "仅静置 pregrasp_settle_s = 0.15s 后直接进入推入段"],
            "side_warn", badge="核心精度短板"),

        # S7
        Box(left_x, y_s7, col_w, 102, "S7", "推入下降 80 mm → wrap_check 门禁 → 合爪",
            ["笛卡尔下降 80mm（68mm/s, 对称五次 alpha=0）+ 0.15s 停稳",
             "执行 wrap_check 像素/深度包络检查（当前 retry=false）",
             "通过后闭爪抓取（grasp_driver.grasp）"],
            "normal", badge="有闭爪门禁"),
        Box(right_x, y_s7, col_w, 102, "S7", "关节 PTP 推入 45~50 mm → 无门禁直抓",
            ["运动段已优化：descend_joint_ptp（3mm 偏差门禁, 68mm/s, ≥0.75s）",
             "短板：无 wrap_check 包络检查、无空抓重试（retry 未启用）",
             "停稳 0.15s 后拍 at_grasp.jpg（--log）直接合爪"],
            "side_warn", badge="无门禁 / 缺重试"),

        # S8 (right only)
        Box(right_x, y_s8, col_w, 78, "S8", "post_grasp_lift：抓后保持横抓姿态竖直上抬",
            ["先直上抬升 +45~80mm（plan_safe_duration 限速）避开桌面拖刮",
             "上抬不可行则原位保持（held_low），禁止盲目斜拉回 ready"],
            "side_opt", badge="安全防护"),

        # Shared bottom
        Box(left_x, y_s9, full_w, 78, "S9", "return_ready 两段式安全回位 + 重挂 Free-J1",
            ["① 保持 J1 不动先收折 J2..6 降臂展刹停 → ② 单转 J1 回 ready 方位 → 重挂 Free-J1 待命",
             "（任一步安全校验不过则自动回退笛卡尔 _move_ready 兜底）"],
            "shared"),
        Box(left_x, y_s10, full_w, 80, "S10", "按 Q / Esc 退出：direct 一段 S 曲线回折叠位 rest → 校验断电",
            ["沿 home→rest 一段 Jerk 限幅 S 曲线归位（校验不过退回 continuous/legs 示教走廊）",
             "执行 0.5s 静止校验（still_deg=0.5°）→ 确认托住后渐松 MIT 增益至 0 并断开"],
            "shared"),
    ]

    svg_parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<defs>",
    ]
    for col in ("475569", "3B82F6", "10B981", "EF4444", "94A3B8"):
        svg_parts.append(
            f'<marker id="arr-{col}" viewBox="0 0 10 10" refX="8.5" refY="5" '
            f'markerWidth="7" markerHeight="7" orient="auto">'
            f'<path d="M 0 1.2 L 9.5 5 L 0 8.8 z" fill="#{col}"/></marker>'
        )
    svg_parts.append("</defs>")

    # Background
    svg_parts.append(f'<rect width="{W}" height="{H}" fill="#F8FAFC"/>')

    # Header card
    svg_parts.append(
        f'<rect x="24" y="{y_header}" width="{W - 48}" height="74" rx="12" '
        f'fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.2"/>'
    )
    svg_parts.append(
        f'<text x="44" y="{y_header + 32}" font-family="{FONT_FAMILY}" font-size="22" '
        f'font-weight="700" fill="#0F172A">普通竖抓（top） vs --side 横/斜抓（side / oblique）全链路 11 步执行对比</text>'
    )
    svg_parts.append(
        f'<text x="44" y="{y_header + 56}" font-family="{FONT_FAMILY}" font-size="13.5" '
        f'fill="#475569">基线：2026-11-22 本地实码（scripts/main.py + utils/grasp_flow.py + config/default.yaml）— 已同步剔除过时的旧图节点</text>'
    )

    # Legend pills on top right
    lx = 995
    for lbl, k in (
        ("共用段", "shared"),
        ("普通闭环基准", "normal"),
        ("11-22 已优化", "side_opt"),
        ("现存短板", "side_warn"),
    ):
        st = STYLES[k]
        lw = sum(12.2 if ord(ch) > 127 else 7.5 for ch in lbl) + 22
        svg_parts.append(
            f'<rect x="{lx:.1f}" y="{y_header + 22}" width="{lw:.1f}" height="28" rx="14" '
            f'fill="{st["fill"]}" stroke="{st["stroke"]}" stroke-width="1.6"/>'
        )
        svg_parts.append(
            f'<text x="{lx + lw / 2:.1f}" y="{y_header + 40.5}" text-anchor="middle" '
            f'font-family="{FONT_FAMILY}" font-size="12.5" font-weight="700" '
            f'fill="{st["title_color"]}">{escape(lbl)}</text>'
        )
        lx += lw + 10

    # Swimlane headers
    svg_parts.append(
        f'<rect x="{left_x}" y="{y_lane_hdr}" width="{col_w}" height="30" rx="8" '
        f'fill="#DBEAFE" stroke="#93C5FD" stroke-width="1"/>'
        f'<text x="{left_cx}" y="{y_lane_hdr + 20}" text-anchor="middle" '
        f'font-family="{FONT_FAMILY}" font-size="14" font-weight="700" fill="#1E3A8A">'
        f'左泳道：普通抓取（竖直 top，两级视觉闭环）</text>'
    )
    svg_parts.append(
        f'<rect x="{right_x}" y="{y_lane_hdr}" width="{col_w}" height="30" rx="8" '
        f'fill="#D1FAE5" stroke="#6EE7B7" stroke-width="1"/>'
        f'<text x="{right_cx}" y="{y_lane_hdr + 20}" text-anchor="middle" '
        f'font-family="{FONT_FAMILY}" font-size="14" font-weight="700" fill="#065F46">'
        f'右泳道：当前 --side 横/斜抓（2026-11-22 实码态）</text>'
    )

    # Left stage axis pills
    stage_rows = [
        ("S0", y_s0 + 29), ("S1", y_s1 + 29), ("S2", y_s2 + 32),
        ("S2+", y_s2p + 39), ("S3", y_s3 + 50), ("S4", y_s4 + 40),
        ("S5", y_s5 + 51), ("S6", y_s6 + 50), ("S7", y_s7 + 51),
        ("S8", y_s8 + 39), ("S9", y_s9 + 39), ("S10", y_s10 + 40),
    ]
    svg_parts.append(
        f'<line x1="{axis_x}" y1="{y_s0 + 29}" x2="{axis_x}" y2="{y_s10 + 40}" '
        f'stroke="#CBD5E1" stroke-width="2"/>'
    )
    for sid, sy in stage_rows:
        is_warn = sid == "S6"
        bg = "#FEE2E2" if is_warn else "#E2E8F0"
        fg = "#B91C1C" if is_warn else "#334155"
        bd = "#EF4444" if is_warn else "#94A3B8"
        svg_parts.append(
            f'<rect x="{axis_x - 22}" y="{sy - 13}" width="44" height="26" rx="13" '
            f'fill="{bg}" stroke="{bd}" stroke-width="1.2"/>'
        )
        svg_parts.append(
            f'<text x="{axis_x}" y="{sy + 4.5}" text-anchor="middle" '
            f'font-family="{MONO_FAMILY}" font-size="12.5" font-weight="700" fill="{fg}">{sid}</text>'
        )

    # Connectors
    svg_parts.append(arrow_v(mid_cx, y_s0 + 58, y_s1))
    svg_parts.append(arrow_v(mid_cx, y_s1 + 58, y_s2))

    # Branch S2 -> left S3 (straight through S2+) & S2 -> right S2+
    s2_bot = y_s2 + 64
    # Left branch line
    svg_parts.append(
        f'<path d="M {mid_cx - 120:.1f} {s2_bot:.1f} L {mid_cx - 120:.1f} {s2_bot + 16:.1f} '
        f'L {left_cx:.1f} {s2_bot + 16:.1f} L {left_cx:.1f} {y_s3 - 2:.1f}" '
        f'fill="none" stroke="#3B82F6" stroke-width="2.2" marker-end="url(#arr-3B82F6)"/>'
    )
    svg_parts.append(
        f'<rect x="{left_cx - 72:.1f}" y="{y_s2p + 25:.1f}" width="144" height="28" rx="14" '
        f'fill="#EFF6FF" stroke="#93C5FD" stroke-width="1.2" stroke-dasharray="4 3"/>'
    )
    svg_parts.append(
        f'<text x="{left_cx:.1f}" y="{y_s2p + 43.5:.1f}" text-anchor="middle" '
        f'font-family="{FONT_FAMILY}" font-size="12.5" fill="#1E40AF">普通模式直入 S3</text>'
    )

    # Right branch line
    svg_parts.append(
        f'<path d="M {mid_cx + 120:.1f} {s2_bot:.1f} L {mid_cx + 120:.1f} {s2_bot + 16:.1f} '
        f'L {right_cx:.1f} {s2_bot + 16:.1f} L {right_cx:.1f} {y_s2p - 2:.1f}" '
        f'fill="none" stroke="#10B981" stroke-width="2.2" marker-end="url(#arr-10B981)"/>'
    )
    svg_parts.append(arrow_v(right_cx, y_s2p + 78, y_s3, color="#10B981"))

    # Left lane vertical arrows S3->S4->S5->S6->S7->S9
    svg_parts.append(arrow_v(left_cx, y_s3 + 100, y_s4, color="#3B82F6"))
    svg_parts.append(arrow_v(left_cx, y_s4 + 80, y_s5, color="#3B82F6"))
    svg_parts.append(arrow_v(left_cx, y_s5 + 102, y_s6, color="#3B82F6"))
    svg_parts.append(arrow_v(left_cx, y_s6 + 100, y_s7, color="#3B82F6"))

    # Left S7 -> S9 passing through S8 row
    svg_parts.append(
        f'<path d="M {left_cx:.1f} {y_s7 + 102:.1f} L {left_cx:.1f} {y_s9 - 14:.1f} '
        f'L {mid_cx - 120:.1f} {y_s9 - 14:.1f} L {mid_cx - 120:.1f} {y_s9 - 2:.1f}" '
        f'fill="none" stroke="#3B82F6" stroke-width="2.2" marker-end="url(#arr-3B82F6)"/>'
    )
    svg_parts.append(
        f'<rect x="{left_cx - 78:.1f}" y="{y_s8 + 25:.1f}" width="156" height="28" rx="14" '
        f'fill="#EFF6FF" stroke="#93C5FD" stroke-width="1.2" stroke-dasharray="4 3"/>'
    )
    svg_parts.append(
        f'<text x="{left_cx:.1f}" y="{y_s8 + 43.5:.1f}" text-anchor="middle" '
        f'font-family="{FONT_FAMILY}" font-size="12.5" fill="#1E40AF">竖直抓无需 S8 抬升</text>'
    )

    # Right lane vertical arrows S3->S4->S5->S6->S7->S8->S9
    svg_parts.append(arrow_v(right_cx, y_s3 + 100, y_s4, color="#10B981"))
    svg_parts.append(arrow_v(right_cx, y_s4 + 80, y_s5, color="#10B981"))
    svg_parts.append(arrow_v(right_cx, y_s5 + 102, y_s6, color="#EF4444"))
    svg_parts.append(arrow_v(right_cx, y_s6 + 100, y_s7, color="#EF4444"))
    svg_parts.append(arrow_v(right_cx, y_s7 + 102, y_s8, color="#10B981"))
    svg_parts.append(
        f'<path d="M {right_cx:.1f} {y_s8 + 78:.1f} L {right_cx:.1f} {y_s9 - 14:.1f} '
        f'L {mid_cx + 120:.1f} {y_s9 - 14:.1f} L {mid_cx + 120:.1f} {y_s9 - 2:.1f}" '
        f'fill="none" stroke="#10B981" stroke-width="2.2" marker-end="url(#arr-10B981)"/>'
    )

    # S9 -> S10
    svg_parts.append(arrow_v(mid_cx, y_s9 + 78, y_s10))

    # Center comparison callouts between columns at S3, S5, S6, S7
    mid_gap_x = left_x + col_w + gap_w / 2.0
    callouts = [
        (y_s3 + 50, "左路有刹停\n右路无刹停", "#ECFDF5", "#10B981", "#065F46"),
        (y_s5 + 51, "80mm 笛卡尔\nvs 50mm PTP", "#ECFDF5", "#10B981", "#065F46"),
        (y_s6 + 50, "关键精度\n分水岭!", "#FEF2F2", "#EF4444", "#B91C1C"),
        (y_s7 + 51, "门禁与重试\n仍仅左路有", "#FEF2F2", "#EF4444", "#B91C1C"),
    ]
    for cy, txt, bg, bd, fg in callouts:
        lines = txt.split("\n")
        svg_parts.append(
            f'<line x1="{left_x + col_w + 4:.1f}" y1="{cy:.1f}" '
            f'x2="{right_x - 4:.1f}" y2="{cy:.1f}" stroke="{bd}" '
            f'stroke-width="1.3" stroke-dasharray="3 3"/>'
        )
        svg_parts.append(
            f'<rect x="{mid_gap_x - 46:.1f}" y="{cy - 22:.1f}" width="92" height="44" rx="8" '
            f'fill="{bg}" stroke="{bd}" stroke-width="1.4"/>'
        )
        svg_parts.append(
            f'<text x="{mid_gap_x:.1f}" y="{cy - 3:.1f}" text-anchor="middle" '
            f'font-family="{FONT_FAMILY}" font-size="11.5" font-weight="700" fill="{fg}">'
            f'{escape(lines[0])}</text>'
        )
        svg_parts.append(
            f'<text x="{mid_gap_x:.1f}" y="{cy + 13:.1f}" text-anchor="middle" '
            f'font-family="{FONT_FAMILY}" font-size="11.5" font-weight="700" fill="{fg}">'
            f'{escape(lines[1])}</text>'
        )

    # Render all boxes
    for b in boxes:
        svg_parts.append(render_box(b))

    # Bottom diagnosis summary banner (2 cards)
    sum_w = (full_w - 20) / 2.0
    svg_parts.append(
        f'<rect x="{left_x}" y="{y_summary}" width="{sum_w:.1f}" height="114" rx="10" '
        f'fill="#ECFDF5" stroke="#10B981" stroke-width="1.8"/>'
    )
    svg_parts.append(
        f'<text x="{left_x + 16}" y="{y_summary + 28}" font-family="{FONT_FAMILY}" '
        f'font-size="15" font-weight="700" fill="#065F46">已解决（2026-11-22 代码核实）：平顺度与侧推过低问题</text>'
    )
    for idx, sln in enumerate([
        "1. S3 与 S5 的 2 次冗余单轴 _j1_lead 刹停已在 T5 移除（改由 6 轴关节 PTP 一体完成）",
        "2. S5/S7 退刀由 80mm 缩至 45~50mm + 前推 12mm，推入改走 6 轴 PTP（68mm/s, ≥0.75s）",
        "3. param_sweep 倾角压到 55~65° + min_base_z=0.020m，消除 75° 掌壳擦桌",
    ]):
        svg_parts.append(
            f'<text x="{left_x + 16}" y="{y_summary + 54 + idx * 21}" font-family="{FONT_FAMILY}" '
            f'font-size="13" fill="#047857">{escape(sln)}</text>'
        )

    rx2 = left_x + sum_w + 20
    svg_parts.append(
        f'<rect x="{rx2:.1f}" y="{y_summary}" width="{sum_w:.1f}" height="114" rx="10" '
        f'fill="#FEF2F2" stroke="#EF4444" stroke-width="1.8"/>'
    )
    svg_parts.append(
        f'<text x="{rx2 + 16:.1f}" y="{y_summary + 28}" font-family="{FONT_FAMILY}" '
        f'font-size="15" font-weight="700" fill="#991B1B">唯一剩余核心结构短板：S6 翻腕后闭环缺失</text>'
    )
    for idx, sln in enumerate([
        "1. 现状：S4 看完最后一眼后 S5 大翻腕 60°~110°，引入 6~12mm 偏差却直接开环盲推",
        "2. 实据：at_grasp.jpg 已证实哪怕最贴近位腕部相机仍正对清晰拍到整块积木",
        "3. 建议：单开 S6 1 步 top_surface 基座系 xy 微调（不跑竖直像素 wrap_check）",
    ]):
        svg_parts.append(
            f'<text x="{rx2 + 16:.1f}" y="{y_summary + 54 + idx * 21}" font-family="{FONT_FAMILY}" '
            f'font-size="13" fill="#B91C1C">{escape(sln)}</text>'
        )

    svg_parts.append("</svg>")
    return "\n".join(svg_parts)


def main() -> None:
    svg_text = build_svg()
    SVG_PATH.write_text(svg_text, encoding="utf-8")
    cairosvg.svg2png(bytestring=svg_text.encode("utf-8"), write_to=str(PNG_PATH), scale=2.0)
    print(f"Wrote {SVG_PATH}")
    print(f"Wrote {PNG_PATH} ({PNG_PATH.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
