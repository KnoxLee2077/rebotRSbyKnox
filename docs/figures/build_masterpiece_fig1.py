#!/usr/bin/env python3
"""
Masterpiece Re-implementation of Figure 1:
Faithfully reproduces the user-uploaded reference design with:
- 4 Main functional sections (Inputs, Module 1, Module 2, Module 3 + Output)
- Embedded technical mini-diagrams (YOLOE feature maps, text embeddings, pixel mask, depth histogram with quantile cutoffs, curved point-cloud PCA slice, multi-tilt gripper icons)
- Publication-grade typography (Noto Serif CJK + TeX mathtext)
- Zero text-box overlap, ultra-compact and aesthetic layout.
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.font_manager as fm
import numpy as np
from pathlib import Path

DIR = Path("/mnt/rebot/rebotRS/docs/figures")
PDF_OUT = DIR / "fig1-lang-grasp-arch.pdf"
PNG_OUT = DIR / "fig1-lang-grasp-arch.png"

# Setup fonts
cjk_reg_path = "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc"
cjk_bold_path = "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc"

prop_reg = fm.FontProperties(fname=cjk_reg_path)
prop_bold = fm.FontProperties(fname=cjk_bold_path)

plt.rcParams['mathtext.fontset'] = 'cm'
plt.rcParams['font.family'] = 'serif'
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42

# Create figure (aspect ratio ~ 2.22 : 1)
fig, ax = plt.subplots(figsize=(15.2, 6.8), dpi=300)
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis('off')

# Palette
C_BORDER_MODULE = "#475569"   # Slate gray dashed borders
C_BG_MODULE = "#FCFDFF"       # Very subtle clean background
C_TEXT = "#0F172A"            # Dark charcoal text

def draw_module_container(x, y, w, h, title):
    """Draw a large dashed container with top header pill."""
    rect = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0,rounding_size=1.2",
        ec=C_BORDER_MODULE, fc=C_BG_MODULE, lw=1.3, linestyle=(0, (5, 4)), zorder=1
    )
    ax.add_patch(rect)
    # Header title
    ax.text(x + w/2, y + h - 2.8, title, fontproperties=prop_bold, fontsize=11.5, ha='center', va='center', zorder=5)

def draw_card(x, y, w, h, bg="#FFFFFF", ec="#000000", lw=1.2, radius=0.6):
    """Draw a rounded card."""
    rect = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        ec=ec, fc=bg, lw=lw, zorder=2
    )
    ax.add_patch(rect)
    return rect

def draw_arrow(x1, y1, x2, y2, color="#000000", lw=1.3, style="-|>"):
    """Draw a crisp directed arrow."""
    arr = patches.FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=style, mutation_scale=10, color=color, lw=lw, zorder=6
    )
    ax.add_patch(arr)

# ==============================================================================
# SECTION 1: INPUT COLUMN (x from 1.0 to 11.0, w=10.0)
# ==============================================================================
ax.text(6.0, 95.8, "输入", fontproperties=prop_bold, fontsize=12.5, ha='center', va='center')

# 1.1 语言指令 L
card_l = draw_card(1.2, 74.0, 9.6, 17.5, bg="#FEFCE8", ec="#CA8A04")
ax.text(6.0, 87.5, r"语言指令 $L$", fontproperties=prop_bold, fontsize=10.5, ha='center', va='center')
ax.text(6.0, 80.5, "“yellow\nbanana”", fontname="DejaVu Serif", fontstyle="italic", fontsize=9.2, ha='center', va='center', color="#854D0E")

# 1.2 彩色图像 I
card_rgb = draw_card(1.2, 51.0, 9.6, 20.0, bg="#F0F9FF", ec="#0284C7")
ax.text(6.0, 67.5, r"彩色图像 $I$", fontproperties=prop_bold, fontsize=10.5, ha='center', va='center')
# Draw a cute realistic curved yellow banana
t = np.linspace(0.1, 0.9, 30)
bx = 3.2 + t * 5.6
by = 59.0 - 2.8 * np.sin(t * np.pi)
ax.plot(bx, by, color="#CA8A04", lw=4.2, solid_capstyle="round", zorder=4)
ax.plot(bx, by, color="#FACC15", lw=2.8, solid_capstyle="round", zorder=5)
ax.plot([bx[0], bx[0]-0.3], [by[0], by[0]+0.4], color="#713F12", lw=2.0, zorder=6) # tip

# 1.3 深度图 D
card_d = draw_card(1.2, 28.0, 9.6, 20.0, bg="#F8FAFC", ec="#64748B")
ax.text(6.0, 44.5, r"深度图 $D$", fontproperties=prop_bold, fontsize=10.5, ha='center', va='center')
# Draw depth map gradient visualization
depth_box = patches.Rectangle((3.0, 31.5), 6.0, 9.5, ec="#94A3B8", fc="#E2E8F0", lw=1.0, zorder=3)
ax.add_patch(depth_box)
# Depth contours
d_t = np.linspace(0.15, 0.85, 20)
d_bx = 3.6 + d_t * 4.8
d_by = 36.5 - 1.8 * np.sin(d_t * np.pi)
ax.plot(d_bx, d_by, color="#3B82F6", lw=3.0, solid_capstyle="round", zorder=4)
ax.plot(d_bx, d_by, color="#93C5FD", lw=1.6, solid_capstyle="round", zorder=5)

# 1.4 驻停关节角 q0
card_q0 = draw_card(1.2, 5.0, 9.6, 20.0, bg="#F0FDF4", ec="#16A34A")
ax.text(6.0, 15.0, r"驻停关节角 $q_0$", fontproperties=prop_bold, fontsize=10.5, ha='center', va='center')

# Arrows from Input column to Module 1
draw_arrow(10.8, 82.5, 13.8, 82.5) # L -> MobileCLIP
draw_arrow(10.8, 61.0, 13.8, 61.0) # I -> YOLOE

# ==============================================================================
# SECTION 2: MODULE 1 (x from 12.6 to 43.4, w=30.8)
# ==============================================================================
draw_module_container(12.6, 2.0, 30.8, 95.0, "模块1 语言引导开放词汇定位（2.1节）")

# 2.1 语义分支 (Semantic branch)
ax.text(14.8, 90.0, "语义分支", fontproperties=prop_reg, fontsize=9.0, color="#475569")
# MobileCLIP 文本编码器
draw_card(14.6, 75.5, 11.2, 12.5, bg="#FEFCE8", ec="#EAB308")
ax.text(20.2, 83.0, "MobileCLIP", fontname="DejaVu Serif", fontsize=9.2, ha='center', va='center')
ax.text(20.2, 79.0, "文本编码器", fontproperties=prop_bold, fontsize=9.5, ha='center', va='center')

# Arrow to Text embedding
draw_arrow(25.8, 81.75, 27.5, 81.75)

# 文本嵌入条形图 (Colored text embedding vector)
ax.text(29.8, 86.8, "文本嵌入", fontproperties=prop_reg, fontsize=8.0, ha='center', va='center')
emb_colors = ["#F59E0B", "#10B981", "#3B82F6", "#8B5CF6", "#EC4899"]
for idx, col in enumerate(emb_colors):
    ax.add_patch(patches.Rectangle((27.6 + idx*0.9, 79.8), 0.9, 4.0, ec="#475569", fc=col, lw=0.8, zorder=4))

# Arrow to RepRTA
draw_arrow(32.2, 81.75, 33.6, 81.75)

# RepRTA 区域-文本对齐
draw_card(33.8, 75.5, 8.8, 12.5, bg="#EFF6FF", ec="#3B82F6")
ax.text(38.2, 83.2, "RepRTA", fontname="DejaVu Serif", fontsize=9.2, ha='center', va='center')
ax.text(38.2, 79.2, "区域-文本对齐", fontproperties=prop_bold, fontsize=9.0, ha='center', va='center')

# 2.2 图像分支 (Visual branch)
ax.text(14.8, 71.5, "图像分支", fontproperties=prop_reg, fontsize=9.0, color="#475569")
# YOLOE 视觉主干
draw_card(14.6, 48.0, 11.2, 21.0, bg="#F0F9FF", ec="#0284C7")
ax.text(20.2, 65.5, "YOLOE 视觉主干", fontproperties=prop_bold, fontsize=9.5, ha='center', va='center')
# Draw 3 multi-scale pyramid feature maps (blue perspective trapezoids)
for i, (py, pw, ph) in enumerate([(59.0, 6.0, 2.2), (54.5, 4.6, 2.0), (50.5, 3.2, 1.8)]):
    px = 20.2 - pw/2
    poly = patches.Polygon([
        [px, py], [px + pw, py], [px + pw + 0.8, py + ph], [px + 0.8, py + ph]
    ], ec="#0284C7", fc="#BAE6FD", lw=1.0, zorder=4)
    ax.add_patch(poly)

# Route from YOLOE to RepRTA (upward elbow arrow)
ax.plot([25.8, 38.2], [58.5, 58.5], color="#000000", lw=1.3, zorder=6)
draw_arrow(38.2, 58.5, 38.2, 75.5)

# 2.3 实例分割头
draw_arrow(38.2, 75.5, 38.2, 67.5) # downward arrow from RepRTA
draw_card(33.8, 55.0, 8.8, 12.5, bg="#FFFFFF", ec="#475569")
ax.text(38.2, 62.5, "实例分割头", fontproperties=prop_bold, fontsize=9.5, ha='center', va='center')
ax.text(38.2, 58.2, r"置信度 $\geq \tau_c$", fontproperties=prop_reg, fontsize=9.0, ha='center', va='center')

# Arrow from Segmentation head to Mask
draw_arrow(38.2, 55.0, 38.2, 47.0)

# 2.4 掩膜 ML (Pixel grid mask)
mask_card = draw_card(34.2, 33.5, 8.0, 13.0, bg="#FFFFFF", ec="#94A3B8", lw=1.0)
ax.text(38.2, 35.5, r"掩膜 $M_L$", fontproperties=prop_bold, fontsize=9.5, ha='center', va='center')
# 5x5 grid with banana mask
grid_x, grid_y = 35.2, 38.0
gw, gh = 6.0 / 5, 6.0 / 5
banana_cells = {(0,2), (1,1), (1,2), (2,1), (2,2), (3,2), (3,3), (4,3)}
for r in range(5):
    for c in range(5):
        is_banana = (r, c) in banana_cells
        fc = "#3B82F6" if is_banana else "#F1F5F9"
        ax.add_patch(patches.Rectangle((grid_x + c*gw, grid_y + (4-r)*gh), gw, gh, ec="#CBD5E1", fc=fc, lw=0.6, zorder=4))

# 2.5 动态外参反投影 (Bottom module 1)
# Box for dynamic extrinsics
draw_card(14.6, 5.0, 27.6, 23.5, bg="#FFFFFF", ec="#334155")
ax.text(28.4, 24.5, "动态外参反投影", fontproperties=prop_bold, fontsize=10.5, ha='center', va='center')
ax.text(28.4, 18.5, r"$T_{BC}(q_0) = T_{BE}(q_0) \cdot T_{EC}$", fontsize=10.5, ha='center', va='center')
ax.text(28.4, 11.5, r"初始点云 $P_0$（基座系 $B$）", fontproperties=prop_bold, fontsize=9.5, ha='center', va='center', color="#1E293B")

# Arrows entering Dynamic Extrinsics:
# From q0 (bottom left)
draw_arrow(10.8, 15.0, 14.6, 15.0)
# From Mask ML (downward)
draw_arrow(38.2, 33.5, 38.2, 28.5)

# Module 1 Output arrow (P0 -> Module 2)
draw_arrow(42.2, 15.0, 46.2, 15.0)
ax.text(44.2, 17.5, r"$P_0$", fontsize=10.5, ha='center', va='center', fontweight="bold")

# ==============================================================================
# SECTION 3: MODULE 2 (x from 45.4 to 71.8, w=26.4)
# ==============================================================================
draw_module_container(45.4, 2.0, 26.4, 95.0, "模块2 分位数滤波与截面精修（2.2节）")

# 3.1 双侧深度分位数滤波 (Top half of Module 2)
ax.text(58.6, 90.0, "双侧深度分位数滤波", fontproperties=prop_bold, fontsize=10.5, ha='center', va='center')

# Draw Histogram
hist_x, hist_y = 48.0, 61.0
hist_w, hist_h = 21.0, 24.0

# Base axis
ax.plot([hist_x, hist_x + hist_w], [hist_y, hist_y], color="#475569", lw=1.2, zorder=3)
ax.text(hist_x + hist_w + 0.5, hist_y, r"$z$", fontsize=10.5, ha='left', va='center')

# Histogram bars
np.random.seed(42)
bin_centers = np.linspace(hist_x + 2.0, hist_x + hist_w - 4.5, 9)
bin_w = 1.4
# Gaussian-like heights
d_heights = [3.5, 7.0, 12.5, 17.0, 15.0, 9.5, 5.0, 2.5, 1.2]
for bx_pos, bh in zip(bin_centers, d_heights):
    ax.add_patch(patches.Rectangle((bx_pos - bin_w/2, hist_y), bin_w, bh, ec="#0284C7", fc="#7DD3FC", lw=1.0, zorder=4))

# Quantile dashed lines: Q_alpha and Q_beta
q_alpha_x = bin_centers[1] - 0.2
q_beta_x = bin_centers[6] + 0.2
ax.plot([q_alpha_x, q_alpha_x], [hist_y - 1.5, hist_y + 19.5], color="#DC2626", lw=1.3, linestyle="--", zorder=5)
ax.text(q_alpha_x, hist_y - 3.2, r"$Q_\alpha$", fontsize=9.8, ha='center', va='top', color="#DC2626", fontweight="bold")

ax.plot([q_beta_x, q_beta_x], [hist_y - 1.5, hist_y + 19.5], color="#DC2626", lw=1.3, linestyle="--", zorder=5)
ax.text(q_beta_x, hist_y - 3.2, r"$Q_\beta$", fontsize=9.8, ha='center', va='top', color="#DC2626", fontweight="bold")

# Outliers (远端飞点)
outlier_pts = [(hist_x + hist_w - 2.5, hist_y + 1.8), (hist_x + hist_w - 1.2, hist_y + 2.4), (hist_x + hist_w - 0.4, hist_y + 0.8)]
for ox, oy in outlier_pts:
    ax.scatter(ox, oy, color="#DC2626", s=14, zorder=6)
ax.annotate("远端飞点", xy=(hist_x + hist_w - 1.8, hist_y + 2.2), xytext=(hist_x + hist_w - 4.5, hist_y + 16.5),
            fontproperties=prop_reg, fontsize=8.2, color="#475569",
            arrowprops=dict(arrowstyle="->", color="#94A3B8", lw=0.9), zorder=7)

# Arrow from Histogram to PCA: 有效点云 P
draw_arrow(58.6, 54.5, 58.6, 47.0)
ax.text(61.2, 51.0, r"有效点云 $P$", fontproperties=prop_bold, fontsize=9.2, ha='left', va='center')

# 3.2 PCA 中段短轴截面精修 (Bottom half of Module 2)
ax.text(58.6, 45.0, "PCA 中段短轴截面精修", fontproperties=prop_bold, fontsize=10.5, ha='center', va='center')

# Draw Curved Point Cloud (Curved banana-shaped points)
pca_cx, pca_cy = 58.6, 21.0
t_pts = np.linspace(-1.2, 1.2, 60)
curve_x = pca_cx + t_pts * 7.5
curve_y = pca_cy + 4.5 * (t_pts**2 - 0.6)

# Add noise for scatter
np.random.seed(123)
noise_x = np.random.normal(0, 0.45, len(t_pts))
noise_y = np.random.normal(0, 0.45, len(t_pts))
pts_x = curve_x + noise_x
pts_y = curve_y + noise_y

# Slice band: |u - tau_m| <= delta_l
band_w = 3.6
band_h = 16.5
slice_rect = patches.Rectangle((pca_cx - band_w/2, pca_cy - 7.5), band_w, band_h,
                               ec="#F97316", fc="#FFEDD5", lw=1.2, linestyle="--", alpha=0.85, zorder=3)
ax.add_patch(slice_rect)

# Draw points: blue outside band, orange/red inside band
for px, py in zip(pts_x, pts_y):
    is_inside = abs(px - pca_cx) <= band_w/2
    col = "#EA580C" if is_inside else "#3B82F6"
    sz = 14 if is_inside else 9
    ax.scatter(px, py, color=col, s=sz, zorder=4)

# PCA Axes
# Long axis e_l (tangent, mostly horizontal)
draw_arrow(pca_cx, pca_cy - 2.8, pca_cx + 7.5, pca_cy - 2.8, color="#000000", lw=1.6)
ax.text(pca_cx + 8.4, pca_cy - 2.8, r"$e_l$", fontsize=11.0, ha='left', va='center', fontweight="bold")

# Short axis e_s (normal, vertical)
draw_arrow(pca_cx, pca_cy - 2.8, pca_cx, pca_cy + 6.8, color="#000000", lw=1.6)
ax.text(pca_cx + 0.6, pca_cy + 7.6, r"$e_s$", fontsize=11.0, ha='left', va='center', fontweight="bold")

# Grasp center pg (marked with red cross/dot)
ax.scatter(pca_cx, pca_cy - 2.8, color="#DC2626", s=32, zorder=7)
ax.text(pca_cx - 1.2, pca_cy - 4.5, r"$p_g$", fontsize=10.5, ha='right', va='center', color="#DC2626", fontweight="bold")

# Grasp span wg (horizontal dashed dimension)
ax.plot([pca_cx - band_w/2, pca_cx + band_w/2], [pca_cy - 4.2, pca_cy - 4.2], color="#EA580C", lw=1.2, zorder=6)
ax.text(pca_cx + 1.2, pca_cy - 4.5, r"$w_g$", fontsize=10.0, ha='left', va='center', color="#EA580C", fontweight="bold")

# Annotation for slice band
ax.annotate(r"截面带 $|u - \tau_m| \leq \delta_l$", xy=(pca_cx - band_w/2, pca_cy - 6.5), xytext=(pca_cx - 9.8, pca_cy - 6.8),
            fontproperties=prop_reg, fontsize=8.5, color="#475569",
            arrowprops=dict(arrowstyle="->", color="#94A3B8", lw=0.9), zorder=7)

ax.text(70.0, 7.5, "几何示意", fontproperties=prop_reg, fontsize=8.0, color="#94A3B8", ha='right')

# Module 2 Output arrow: pg, es, wg -> Module 3
draw_arrow(71.8, 25.0, 74.8, 25.0)
ax.text(73.3, 28.5, r"$p_g$", fontsize=10.0, ha='center', va='center')
ax.text(73.3, 25.0, r"$e_s$", fontsize=10.0, ha='center', va='center')
ax.text(73.3, 21.5, r"$w_g$", fontsize=10.0, ha='center', va='center')

# ==============================================================================
# SECTION 4: MODULE 3 (x from 74.8 to 93.6, w=18.8) + OUTPUT (x: 94.6 to 99.0)
# ==============================================================================
draw_module_container(74.8, 2.0, 18.8, 95.0, "模块3 多候选安全规划（2.3节）")

# 4.1 多候选 6D 位姿生成
draw_card(76.2, 70.0, 16.0, 18.5, bg="#F5F3FF", ec="#8B5CF6")
ax.text(84.2, 85.5, "多候选 6D 位姿生成", fontproperties=prop_bold, fontsize=10.2, ha='center', va='center')

# Draw Gripper Icons (Multi-tilt representations)
def draw_mini_gripper(cx_g, cy_g, angle_deg):
    """Draw a schematic 2-finger parallel gripper."""
    rad = np.radians(angle_deg)
    ca, sa = np.cos(rad), np.sin(rad)
    # Palm line
    p_len = 1.6
    ax.plot([cx_g - ca*p_len, cx_g + ca*p_len], [cy_g - sa*p_len, cy_g + sa*p_len], color="#0F172A", lw=1.6, zorder=5)
    # Stem
    stem_len = 1.4
    ax.plot([cx_g, cx_g - sa*stem_len], [cy_g, cy_g + ca*stem_len], color="#0F172A", lw=1.6, zorder=5)
    # Fingers
    f_len = 1.8
    for f_side in [-1, 1]:
        fx0 = cx_g + f_side * ca * p_len
        fy0 = cy_g + f_side * sa * p_len
        ax.plot([fx0, fx0 + sa*f_len], [fy0, fy0 - ca*f_len], color="#0F172A", lw=1.6, zorder=5)

draw_mini_gripper(78.2, 78.5, -30)
draw_mini_gripper(82.2, 78.5, 0)
draw_mini_gripper(86.2, 78.5, 35)
draw_mini_gripper(90.2, 78.5, 90)

ax.text(84.2, 72.8, r"$\pm e_s$  /  倾角  /  滚转角", fontproperties=prop_reg, fontsize=8.6, ha='center', va='center')

# Arrow to Hard constraints
draw_arrow(84.2, 70.0, 84.2, 63.5)

# 4.2 硬约束筛选
draw_card(76.2, 51.5, 16.0, 12.0, bg="#F0FDF4", ec="#22C55E")
ax.text(84.2, 59.5, "硬约束筛选", fontproperties=prop_bold, fontsize=10.2, ha='center', va='center')
ax.text(84.2, 54.8, "IK / 离桌 / 碰撞 / 近奇异", fontproperties=prop_reg, fontsize=8.8, ha='center', va='center')

# Arrow to Feasible Set Decision
draw_arrow(84.2, 51.5, 84.2, 44.5)
ax.text(85.8, 48.0, r"可行集 $Q_f$", fontproperties=prop_bold, fontsize=8.8, ha='left', va='center')

# 4.3 菱形决策判断: Qf = ∅ ?
dim_w, dim_h = 10.5, 6.2
dim_pts = [
    [84.2, 41.5 + dim_h/2],
    [84.2 + dim_w/2, 41.5],
    [84.2, 41.5 - dim_h/2],
    [84.2 - dim_w/2, 41.5]
]
poly_dim = patches.Polygon(dim_pts, ec="#000000", fc="#FFFFFF", lw=1.3, zorder=4)
ax.add_patch(poly_dim)
ax.text(84.2, 41.5, r"$Q_f = \varnothing \;?$", fontsize=9.2, ha='center', va='center', zorder=5)

# Branch YES (是) -> 安全拒绝保持驻停
draw_arrow(84.2 + dim_w/2, 41.5, 93.6, 41.5)
ax.text(91.0, 43.0, "是", fontproperties=prop_reg, fontsize=8.5, ha='center', va='bottom')

# Reject card
draw_card(93.8, 37.0, 5.8, 9.0, bg="#FEF2F2", ec="#EF4444")
ax.text(96.7, 42.5, "安全拒绝", fontproperties=prop_bold, fontsize=8.8, ha='center', va='center', color="#B91C1C")
ax.text(96.7, 39.0, "保持驻停", fontproperties=prop_reg, fontsize=8.2, ha='center', va='center', color="#B91C1C")

# Branch NO (否) -> 代价择优
draw_arrow(84.2, 41.5 - dim_h/2, 84.2, 30.5)
ax.text(85.6, 34.5, "否", fontproperties=prop_reg, fontsize=8.5, ha='left', va='center')

# 4.4 代价择优
draw_card(76.2, 19.5, 16.0, 11.0, bg="#FFF7ED", ec="#F97316")
ax.text(84.2, 26.5, "代价择优", fontproperties=prop_bold, fontsize=10.2, ha='center', va='center')
ax.text(84.2, 22.2, r"$q^\ast = \arg\min J(q)$", fontsize=10.0, ha='center', va='center')

# Arrow to Execution
draw_arrow(84.2, 19.5, 84.2, 14.5)
ax.text(85.8, 17.0, r"$q^\ast, w_g$", fontsize=9.0, ha='left', va='center')

# 4.5 抓取执行
draw_card(76.2, 4.5, 16.0, 10.0, bg="#EFF6FF", ec="#3B82F6")
ax.text(84.2, 11.0, "抓取执行", fontproperties=prop_bold, fontsize=10.0, ha='center', va='center')
ax.text(84.2, 7.2, r"接近 $\rightarrow$ 夹持 $\rightarrow$ 抬升 $\rightarrow$ 放置", fontproperties=prop_reg, fontsize=8.0, ha='center', va='center')

# 4.6 最右侧: 输出 (Output)
draw_arrow(92.2, 9.5, 94.6, 9.5)
draw_card(94.8, 4.5, 4.8, 10.0, bg="#FFFFFF", ec="#000000")
ax.text(97.2, 11.2, "输出", fontproperties=prop_bold, fontsize=9.5, ha='center', va='center')
ax.text(97.2, 7.2, r"$q^\ast, w_g$", fontsize=9.2, ha='center', va='center', fontweight="bold")

# Save publication outputs
plt.savefig(PDF_OUT, format="pdf", dpi=300, bbox_inches='tight')
plt.savefig(PNG_OUT, format="png", dpi=300, bbox_inches='tight')
print(f"Masterpiece successfully generated at:\n{PDF_OUT}\n{PNG_OUT}")
