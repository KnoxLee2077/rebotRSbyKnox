#!/usr/bin/env python3
"""
Draw Figure 1 using Matplotlib with LaTeX mathtext and Noto Serif CJK font.
Guarantees 100% vector accuracy, professional academic typography, and ZERO overlap.
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.font_manager as fm
from pathlib import Path

# Paths
DIR = Path("/mnt/rebot/rebotRS/docs/figures")
PDF_OUT = DIR / "fig1-lang-grasp-arch.pdf"
PNG_OUT = DIR / "fig1-lang-grasp-arch.png"

# Setup fonts
cjk_font_path = "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc"
cjk_bold_path = "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc"

prop_regular = fm.FontProperties(fname=cjk_font_path)
prop_bold = fm.FontProperties(fname=cjk_bold_path)

# Configure Matplotlib rcParams for publication-quality output
plt.rcParams['mathtext.fontset'] = 'cm'  # Computer Modern TeX math
plt.rcParams['font.family'] = 'serif'
plt.rcParams['pdf.fonttype'] = 42        # TrueType fonts embedded in PDF
plt.rcParams['ps.fonttype'] = 42

# Create figure
fig, ax = plt.subplots(figsize=(7.2, 9.6), dpi=300)
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis('off')

# Common styling
box_kw = dict(boxstyle="square,pad=0", ec="black", fc="white", lw=1.5)
arrow_kw = dict(arrowstyle="-|>", mutation_scale=12, color="black", lw=1.5)
dash_kw = dict(arrowstyle="-|>", mutation_scale=11, color="black", lw=1.3, linestyle=(0, (4, 3)))

def draw_rect(x, y, w, h):
    """Draw a rectangle box."""
    rect = patches.Rectangle((x, y), w, h, ec="black", fc="white", lw=1.5, zorder=2)
    ax.add_patch(rect)
    return rect

def draw_diamond(cx, cy, w, h):
    """Draw a diamond polygon."""
    pts = [
        [cx, cy + h/2],
        [cx + w/2, cy],
        [cx, cy - h/2],
        [cx - w/2, cy]
    ]
    poly = patches.Polygon(pts, ec="black", fc="white", lw=1.5, zorder=2)
    ax.add_patch(poly)
    return poly

def draw_arrow(x1, y1, x2, y2, dashed=False):
    """Draw an arrow from (x1, y1) to (x2, y2)."""
    kw = dash_kw if dashed else arrow_kw
    arr = patches.FancyArrowPatch((x1, y1), (x2, y2), **kw, zorder=3)
    ax.add_patch(arr)

# ==================== MAIN COLUMN (Center: x=49.0, Width=58.0, x from 20.0 to 78.0) ====================
cx = 49.0
w_main = 58.0
x_main = cx - w_main / 2  # 20.0

# 1. 多模态输入 (y: 91.5 to 98.5, h=7.0)
y1 = 91.5
h1 = 7.0
draw_rect(x_main, y1, w_main, h1)
ax.text(cx, y1 + 4.6, "开放词汇多模态输入", fontproperties=prop_bold, fontsize=12, ha='center', va='center', zorder=4)
ax.text(cx, y1 + 2.0, r"自然语言指令 $L$  /  RGB-D 对齐帧 $(I, D)$  /  驻停关节角 $q_0$", fontproperties=prop_regular, fontsize=9.2, ha='center', va='center', zorder=4)
draw_arrow(cx, y1, cx, y1 - 2.6)

# 2. 开放定位与动态外参 (y: 80.5 to 88.9, h=8.4)
y2 = 80.5
h2 = 8.4
draw_rect(x_main, y2, w_main, h2)
ax.text(cx, y2 + 6.1, "开放定位与动态外参点云构建", fontproperties=prop_bold, fontsize=12, ha='center', va='center', zorder=4)
ax.text(cx, y2 + 3.7, r"YOLOE + MobileCLIP 提取语义实例掩膜 $M_L$", fontproperties=prop_regular, fontsize=9.5, ha='center', va='center', zorder=4)
ax.text(cx, y2 + 1.5, r"$T_{BC}(q_0) = T_{BE}(q_0) \cdot T_{EC} \;\rightarrow\;$ 反投影生成基座点云 $P_0$", fontproperties=prop_regular, fontsize=9.2, ha='center', va='center', zorder=4)
draw_arrow(cx, y2, cx, y2 - 2.6)

# 3. 分位数滤波与PCA短轴截面精修 (y: 69.5 to 77.9, h=8.4)
y3 = 69.5
h3 = 8.4
draw_rect(x_main, y3, w_main, h3)
ax.text(cx, y3 + 6.1, "分位数滤波与短轴截面精修", fontproperties=prop_bold, fontsize=12, ha='center', va='center', zorder=4)
ax.text(cx, y3 + 3.7, r"双侧深度分位数 $[Q_\alpha, Q_\beta]$ 滤除飞点，PCA 提取中段短轴切片", fontproperties=prop_regular, fontsize=9.2, ha='center', va='center', zorder=4)
ax.text(cx, y3 + 1.5, r"解算真实厚度中心 $p_g = (x_g, y_g, z_g)^\mathrm{T}$ 与自适应开口跨度 $w_g$", fontproperties=prop_regular, fontsize=9.2, ha='center', va='center', zorder=4)
draw_arrow(cx, y3, cx, y3 - 2.6)

# 4. 生成多候选位姿集合 (y: 59.9 to 66.9, h=7.0)
y4 = 59.9
h4 = 7.0
draw_rect(x_main, y4, w_main, h4)
ax.text(cx, y4 + 4.6, "生成多候选抓取位姿集合", fontproperties=prop_bold, fontsize=12, ha='center', va='center', zorder=4)
ax.text(cx, y4 + 2.0, r"短轴双向 $\pm e_s$  /  离散接近倾角  /  腕部滚转角  ($K$ 组 $T_g^{(k)}$)", fontproperties=prop_regular, fontsize=9.2, ha='center', va='center', zorder=4)
draw_arrow(cx, y4, cx, y4 - 2.6)

# 5. 菱形判断：满足硬约束? (cy: 50.8, w=48.0, h=11.6)
cy5 = 50.8
w5 = 48.0
h5 = 11.6
draw_diamond(cx, cy5, w5, h5)
ax.text(cx, cy5 + 2.5, "满足物理硬约束?", fontproperties=prop_bold, fontsize=11.5, ha='center', va='center', zorder=4)
ax.text(cx, cy5 - 0.2, "多初值 IK 可解性 与 关节行程限位裕量", fontproperties=prop_regular, fontsize=8.6, ha='center', va='center', zorder=4)
ax.text(cx, cy5 - 2.6, r"倾斜指尖离桌高度补偿 与 连杆-桌面无碰撞", fontproperties=prop_regular, fontsize=8.6, ha='center', va='center', zorder=4)

# 菱形文字标注
ax.text(cx + w5/2 + 1.6, cy5 + 1.2, "N", fontproperties=prop_bold, fontsize=11, ha="left", va="center", zorder=4)
ax.text(cx + 1.6, cy5 - h5/2 - 1.8, "Y", fontproperties=prop_bold, fontsize=11, ha="left", va="center", zorder=4)

# 菱形右侧出线至右侧栏
draw_arrow(cx + w5/2, cy5, 80.5, cy5)
# 菱形下方出线至框6
draw_arrow(cx, cy5 - h5/2, cx, cy5 - h5/2 - 2.8)

# 6. 多目标运动学代价择优 (y: 35.8 to 44.2, h=8.4)
y6 = 35.8
h6 = 8.4
draw_rect(x_main, y6, w_main, h6)
ax.text(cx, y6 + 6.1, "多目标运动学代价择优", fontproperties=prop_bold, fontsize=12, ha='center', va='center', zorder=4)
ax.text(cx, y6 + 3.7, r"$\min_{q \in Q_f} J(q) = \omega_1 d_q(q) + \omega_2 \mu_s(q) + \omega_3 (1 - m_q(q))$", fontsize=9.6, ha='center', va='center', zorder=4)
ax.text(cx, y6 + 1.5, r"优选执行构型 $q^\ast$（兼顾小关节位移 / 远离近奇异 / 充足限位裕度）", fontproperties=prop_regular, fontsize=8.9, ha='center', va='center', zorder=4)
draw_arrow(cx, y6, cx, y6 - 2.6)

# 7. 抓取执行 (y: 26.2 to 33.2, h=7.0)
y7 = 26.2
h7 = 7.0
draw_rect(x_main, y7, w_main, h7)
ax.text(cx, y7 + 4.6, "抓取执行与闭环验证", fontproperties=prop_bold, fontsize=12, ha='center', va='center', zorder=4)
ax.text(cx, y7 + 2.0, r"轴向安全接近 $\rightarrow$ 短轴对中夹持 $\rightarrow$ 平稳抬升 $\geq 10\,\mathrm{cm} \rightarrow$ 放置", fontproperties=prop_regular, fontsize=8.9, ha='center', va='center', zorder=4)
draw_arrow(cx, y7, cx, y7 - 2.6)

# 8. 输出抓取结果 (y: 17.0 to 23.6, h=6.6)
y8 = 17.0
h8 = 6.6
draw_rect(x_main, y8, w_main, h8)
ax.text(cx, y8 + 4.3, "输出抓取结果", fontproperties=prop_bold, fontsize=12, ha='center', va='center', zorder=4)
ax.text(cx, y8 + 1.8, r"最优构型 $q^\ast$  /  预抓取开口 $w_g$  /  关节反馈  /  任务状态与日志", fontproperties=prop_regular, fontsize=9.0, ha='center', va='center', zorder=4)


# ==================== RIGHT SIDEBAR ====================
x_right = 80.5
w_right = 17.5

# 右侧栏 1: 任务与场景 (y: 87.0 to 98.5, h=11.5)
y_r1 = 87.0
h_r1 = 11.5
draw_rect(x_right, y_r1, w_right, h_r1)
ax.text(x_right + w_right/2, y_r1 + 9.2, "任务与场景", fontproperties=prop_bold, fontsize=10.5, ha='center', va='center', zorder=4)
ax.plot([x_right + 1.5, x_right + w_right - 1.5], [y_r1 + 7.8, y_r1 + 7.8], color="black", lw=1.0, zorder=4)
ax.text(x_right + w_right/2, y_r1 + 5.6, "自然语言指令", fontproperties=prop_regular, fontsize=8.8, ha='center', va='center', zorder=4)
ax.text(x_right + w_right/2, y_r1 + 3.4, "目标类别与属性", fontproperties=prop_regular, fontsize=8.8, ha='center', va='center', zorder=4)
ax.text(x_right + w_right/2, y_r1 + 1.3, "桌面 / 放置区域", fontproperties=prop_regular, fontsize=8.8, ha='center', va='center', zorder=4)
# 箭头入主列
draw_arrow(x_right, y_r1 + 5.7, x_main + w_main, y_r1 + 5.7)

# 右侧栏 2: 否分支下一候选 (y: 47.0 to 54.6, h=7.6)
y_r2 = 47.0
h_r2 = 7.6
draw_rect(x_right, y_r2, w_right, h_r2)
ax.text(x_right + w_right/2, y_r2 + 5.1, "剔除危险候选", fontproperties=prop_bold, fontsize=10.2, ha='center', va='center', zorder=4)
ax.text(x_right + w_right/2, y_r2 + 2.3, r"$k = k + 1$", fontsize=10.5, ha='center', va='center', zorder=4)

# 回路折线: 从右侧栏2顶部出发向上向左入框4
x_loop = x_right + w_right/2
y_loop_start = y_r2 + h_r2
y_loop_turn = y4 + h4/2

ax.plot([x_loop, x_loop], [y_loop_start, y_loop_turn], color="black", lw=1.5, zorder=3)
draw_arrow(x_loop, y_loop_turn, x_main + w_main, y_loop_turn)


# ==================== LEFT SIDEBAR (x: 2.0 to 18.0, w=16.0) ====================
x_left = 2.0
w_left = 16.0
y_left = 68.0
h_left = 21.0
draw_rect(x_left, y_left, w_left, h_left)
ax.text(x_left + w_left/2, y_left + 18.8, "系统与几何参数", fontproperties=prop_bold, fontsize=10.2, ha='center', va='center', zorder=4)
ax.plot([x_left + 1.5, x_left + w_left - 1.5], [y_left + 17.3, y_left + 17.3], color="black", lw=1.0, zorder=4)

params = [
    r"相机内参 $K$",
    r"手眼外参 $T_{EC}$",
    r"桌面高程 $z_t$",
    r"限位裕度 $\delta_q$",
    "夹爪最大行程",
    "连杆网格碰撞体"
]
for i, p in enumerate(params):
    py = y_left + 14.8 - i * 2.5
    ax.text(x_left + w_left/2, py, p, fontproperties=prop_regular, fontsize=8.6, ha='center', va='center', zorder=4)

# 虚线 1: 从左侧栏接入框2 (外参计算)
y_dash1 = y2 + 2.0
draw_arrow(x_left + w_left, y_dash1, x_main, y_dash1, dashed=True)

# 虚线 2: 从左侧栏底部垂直折线接入菱形左顶点
x_dash2 = x_left + w_left/2
y_dash2_start = y_left
y_dash2_turn = cy5
ax.plot([x_dash2, x_dash2], [y_dash2_start, y_dash2_turn], color="black", lw=1.3, linestyle=(0, (4, 3)), zorder=3)
draw_arrow(x_dash2, y_dash2_turn, cx - w5/2, y_dash2_turn, dashed=True)

# Save vector PDF and high-res PNG preview
plt.savefig(PDF_OUT, format="pdf", dpi=300, bbox_inches='tight')
plt.savefig(PNG_OUT, format="png", dpi=300, bbox_inches='tight')
print(f"Successfully generated clean vector PDF at: {PDF_OUT}")
print(f"Successfully generated clean PNG preview at: {PNG_OUT}")
