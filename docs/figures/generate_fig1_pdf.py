#!/usr/bin/env python3
"""
Generate ultra-clean, perfectly-padded single-column flowchart and convert to true vector PDF.
Guarantees zero text-box overlap, generous padding, crisp vector typography,
and full alignment with paper sections 2.1 - 2.3.
"""

from pathlib import Path
import cairosvg
import subprocess

DIR = Path("/mnt/rebot/rebotRS/docs/figures")
SVG_FILE = DIR / "fig1-lang-grasp-arch.svg"
PDF_FILE = DIR / "fig1-lang-grasp-arch.pdf"
PNG_FILE = DIR / "fig1-lang-grasp-arch-preview.png"

# Canvas dimensions: 720 x 780 for generous vertical & horizontal breathing room
W, H = 720, 780

# Main column: x=150, width=420, center=360
# Left sidebar: x=14, width=122, center=75
# Right sidebar: x=584, width=122, center=645

svg_code = f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-labelledby="title desc" lang="zh-CN">
  <title id="title">语言引导的机械臂鲁棒抓取处理流程</title>
  <desc id="desc">由自然语言指令与腕载RGB-D图像提取目标并更新动态外参，经分位数滤波与PCA截面精修后生成多候选解，经物理硬约束剪枝与运动学代价择优后执行。</desc>
  <defs>
    <marker id="arr" viewBox="0 0 12 10" refX="11" refY="5" markerWidth="8" markerHeight="7" orient="auto" markerUnits="userSpaceOnUse">
      <path d="M0,0.5 L11,5 L0,9.5 Z" fill="#000000"/>
    </marker>
    <style>
      .box {{ fill: #ffffff; stroke: #000000; stroke-width: 1.5; }}
      .flow {{ fill: none; stroke: #000000; stroke-width: 1.5; marker-end: url(#arr); }}
      .dash {{ fill: none; stroke: #000000; stroke-width: 1.3; stroke-dasharray: 5 4; marker-end: url(#arr); }}
      .rule {{ fill: none; stroke: #000000; stroke-width: 1.0; }}
      
      /* 字体统一为标准学报宋体与Times数学字体 */
      .h {{ font-family: 'Noto Serif CJK SC', 'SimSun', 'Songti SC', serif; font-size: 15.5px; font-weight: bold; fill: #000000; }}
      .b {{ font-family: 'Noto Serif CJK SC', 'SimSun', 'Songti SC', serif; font-size: 12px; fill: #000000; }}
      .b-sm {{ font-family: 'Noto Serif CJK SC', 'SimSun', 'Songti SC', serif; font-size: 11.5px; fill: #111111; }}
      .s {{ font-family: 'Noto Serif CJK SC', 'SimSun', 'Songti SC', serif; font-size: 13.5px; font-weight: bold; fill: #000000; }}
      .m {{ font-family: 'Times New Roman', 'Nimbus Roman', 'DejaVu Serif', serif; font-style: italic; fill: #000000; }}
      .yn {{ font-family: 'Times New Roman', 'Nimbus Roman', serif; font-size: 14px; font-weight: bold; fill: #000000; }}
    </style>
  </defs>

  <!-- 白色底板 -->
  <rect width="{W}" height="{H}" fill="#ffffff"/>

  <!-- ==================== 主列 (x=150, w=420, 中心 360) ==================== -->

  <!-- 1. 多模态输入 (y: 16 ~ 78, h=62) -->
  <rect x="150" y="16" width="420" height="62" class="box"/>
  <text x="360" y="39" text-anchor="middle" class="h">开放词汇多模态输入</text>
  <text x="360" y="60" text-anchor="middle" class="b">自然语言指令 <tspan class="m">L</tspan> / RGB-D 对齐帧 <tspan class="m">(I, D)</tspan> / 驻停关节角 <tspan class="m">q</tspan><tspan class="m" font-size="9" dy="2">0</tspan></text>
  <path d="M360 78 V100" class="flow"/>

  <!-- 2. 开放定位与动态外参 (y: 102 ~ 178, h=76) -->
  <rect x="150" y="102" width="420" height="76" class="box"/>
  <text x="360" y="124" text-anchor="middle" class="h">开放定位与动态外参点云构建</text>
  <text x="360" y="145" text-anchor="middle" class="b">YOLOE + MobileCLIP 提取语义实例掩膜 <tspan class="m">M</tspan><tspan class="m" font-size="9" dy="2">L</tspan></text>
  <text x="360" y="165" text-anchor="middle" class="b">
    <tspan class="m" font-size="13.5">T<tspan font-size="9" dy="2">BC</tspan><tspan dy="-2">(q</tspan><tspan font-size="9" dy="2">0</tspan><tspan dy="-2">) = T</tspan><tspan font-size="9" dy="2">BE</tspan><tspan dy="-2">(q</tspan><tspan font-size="9" dy="2">0</tspan><tspan dy="-2">) · T</tspan><tspan font-size="9" dy="2">EC</tspan></tspan>
    <tspan font-style="normal" font-size="11.5"> → 反投影基座点云 </tspan>
    <tspan class="m" font-size="13">P<tspan font-size="9" dy="2">0</tspan></tspan>
  </text>
  <path d="M360 178 V200" class="flow"/>

  <!-- 3. 自适应分位数滤波与截面精修 (y: 202 ~ 278, h=76) -->
  <rect x="150" y="202" width="420" height="76" class="box"/>
  <text x="360" y="224" text-anchor="middle" class="h">分位数滤波与短轴截面精修</text>
  <text x="360" y="245" text-anchor="middle" class="b">双侧深度分位数 [<tspan class="m">Q<tspan font-size="9" dy="2">α</tspan></tspan>, <tspan class="m">Q<tspan font-size="9" dy="2">β</tspan></tspan>] 滤除飞点，PCA 提取中段短轴切片</text>
  <text x="360" y="265" text-anchor="middle" class="b">解算真实厚度中心 <tspan class="m">p<tspan font-size="9" dy="2">g</tspan></tspan> 与自适应开口跨度 <tspan class="m">w<tspan font-size="9" dy="2">g</tspan></tspan></text>
  <path d="M360 278 V300" class="flow"/>

  <!-- 4. 生成多候选抓取位姿 (y: 302 ~ 364, h=62) -->
  <rect x="150" y="302" width="420" height="62" class="box"/>
  <text x="360" y="325" text-anchor="middle" class="h">生成多候选抓取位姿集合</text>
  <text x="360" y="347" text-anchor="middle" class="b">短轴双向 <tspan class="m">±e<tspan font-size="9" dy="2">s</tspan></tspan> / 离散接近倾角 / 腕部滚转角 (<tspan class="m">K</tspan> 组 <tspan class="m">T<tspan font-size="9" dy="2">g</tspan><tspan font-size="9" dy="-3">(k)</tspan></tspan>)</text>
  <path d="M360 364 V386" class="flow"/>

  <!-- 5. 菱形判断：满足硬约束? (中心 360, 436, 宽 340, 高 96) -->
  <polygon points="360,388 530,436 360,484 190,436" class="box"/>
  <text x="360" y="423" text-anchor="middle" class="h">满足物理硬约束?</text>
  <text x="360" y="443" text-anchor="middle" class="b-sm">多初值 IK 可解性 &amp; 行程裕量</text>
  <text x="360" y="459" text-anchor="middle" class="b-sm">倾斜指尖离桌高度补偿 &amp; 连杆防撞</text>
  <text x="538" y="428" class="yn">N</text>
  <text x="368" y="501" class="yn">Y</text>
  <path d="M530 436 H584" class="flow"/>
  <path d="M360 484 V506" class="flow"/>

  <!-- 6. 多目标运动学代价择优 (y: 508 ~ 582, h=74) -->
  <rect x="150" y="508" width="420" height="74" class="box"/>
  <text x="360" y="530" text-anchor="middle" class="h">多目标运动学代价择优</text>
  <text x="360" y="551" text-anchor="middle" class="b">
    <tspan class="m" font-size="13">min J(q) = ω<tspan font-size="9" dy="2">1</tspan><tspan dy="-2">d</tspan><tspan font-size="9" dy="2">q</tspan><tspan dy="-2">(q) + ω</tspan><tspan font-size="9" dy="2">2</tspan><tspan dy="-2">μ</tspan><tspan font-size="9" dy="2">s</tspan><tspan dy="-2">(q) + ω</tspan><tspan font-size="9" dy="2">3</tspan><tspan dy="-2">(1 - m</tspan><tspan font-size="9" dy="2">q</tspan><tspan dy="-2">(q))</tspan></tspan>
  </text>
  <text x="360" y="570" text-anchor="middle" class="b">优选执行构型 <tspan class="m">q<tspan font-size="9" dy="-3">*</tspan><tspan dy="3"> ∈ Q<tspan font-size="9" dy="2">f</tspan></tspan></tspan>（综合位移 / 近奇异 / 限位裕度）</text>
  <path d="M360 582 V604" class="flow"/>

  <!-- 7. 抓取执行 (y: 606 ~ 668, h=62) -->
  <rect x="150" y="606" width="420" height="62" class="box"/>
  <text x="360" y="629" text-anchor="middle" class="h">抓取执行与闭环验证</text>
  <text x="360" y="651" text-anchor="middle" class="b">轴向安全接近 → 短轴夹持 → 平稳抬升 ≥10cm → 放置</text>
  <path d="M360 668 V690" class="flow"/>

  <!-- 8. 输出抓取结果 (y: 692 ~ 750, h=58) -->
  <rect x="150" y="692" width="420" height="58" class="box"/>
  <text x="360" y="715" text-anchor="middle" class="h">输出抓取结果</text>
  <text x="360" y="736" text-anchor="middle" class="b">最优构型 <tspan class="m">q<tspan font-size="9" dy="-3">*</tspan></tspan> / 开口 <tspan class="m">w<tspan font-size="9" dy="2">g</tspan></tspan> / 关节反馈 / 任务状态与日志</text>

  <!-- ==================== 侧栏 ==================== -->

  <!-- 右侧栏 1：任务与场景 (y: 20 ~ 116, w=122, h=96) -->
  <rect x="584" y="20" width="122" height="96" class="box"/>
  <text x="645" y="43" text-anchor="middle" class="s">任务与场景</text>
  <line x1="594" y1="52" x2="696" y2="52" class="rule"/>
  <text x="645" y="70" text-anchor="middle" class="b">自然语言描述</text>
  <text x="645" y="88" text-anchor="middle" class="b">目标类别与属性</text>
  <text x="645" y="104" text-anchor="middle" class="b">桌面 / 放置区</text>
  <path d="M584 68 H570" class="flow"/>

  <!-- 右侧栏 2：否分支下一候选 (y: 406 ~ 466, w=122, h=60) -->
  <rect x="584" y="406" width="122" height="60" class="box"/>
  <text x="645" y="429" text-anchor="middle" class="s">剔除危险候选</text>
  <text x="645" y="450" text-anchor="middle" class="m" font-size="14">k = k + 1</text>
  <!-- 回路从顶部 (645, 406) 向上折线接入框 4 (570, 333) -->
  <path d="M645 406 V333 H570" class="flow"/>

  <!-- 左侧栏：系统与几何参数 (y: 130 ~ 310, w=122, h=180) -->
  <rect x="14" y="130" width="122" height="180" class="box"/>
  <text x="75" y="153" text-anchor="middle" class="s">系统与几何参数</text>
  <line x1="24" y1="162" x2="126" y2="162" class="rule"/>
  <text x="75" y="182" text-anchor="middle" class="b">相机内参 <tspan class="m">K</tspan></text>
  <text x="75" y="202" text-anchor="middle" class="b">手眼矩阵 <tspan class="m">T<tspan font-size="9" dy="2">EC</tspan></tspan></text>
  <text x="75" y="223" text-anchor="middle" class="b">桌面高程 <tspan class="m">z<tspan font-size="9" dy="2">t</tspan></tspan></text>
  <text x="75" y="244" text-anchor="middle" class="b">限位裕度 <tspan class="m">δ<tspan font-size="9" dy="2">q</tspan></tspan></text>
  <text x="75" y="265" text-anchor="middle" class="b">夹爪最大行程</text>
  <text x="75" y="286" text-anchor="middle" class="b">连杆网格碰撞体</text>
  <!-- 虚线 1：接入框 2 (外参计算) -->
  <path d="M136 154 H150" class="dash"/>
  <!-- 虚线 2：接入菱形 5 左顶点 (硬约束判断) -->
  <path d="M75 310 V436 H190" class="dash"/>

</svg>
'''

SVG_FILE.write_text(svg_code, encoding="utf-8")
print(f"Written SVG to {SVG_FILE}")

# Convert SVG to vector PDF using cairosvg
cairosvg.svg2pdf(url=str(SVG_FILE), write_to=str(PDF_FILE))
print(f"Generated Vector PDF at {PDF_FILE}")

# Render PDF to PNG using pdftoppm to verify visual layout
cmd = ["pdftoppm", "-png", "-r", "150", "-singlefile", str(PDF_FILE), str(DIR / "fig1-preview")]
subprocess.run(cmd, check=True)
print(f"Generated preview PNG at {DIR / 'fig1-preview.png'}")
