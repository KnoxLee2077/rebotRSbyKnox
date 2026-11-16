#!/usr/bin/env python3
"""
Generate single-column journal-style Figure 1 following user's original layout and aesthetic.
Maintains pure black-and-white print standard with central column and dual sidebars,
while updating content to fully reflect paper sections 2.1 - 2.3.
"""

from pathlib import Path
import xml.etree.ElementTree as ET

OUT_SVG = Path(__file__).parent / "fig1-lang-grasp-arch.svg"

SVG_CONTENT = '''<?xml version="1.0" encoding="UTF-8"?>
<!-- 单栏抓取处理流程（黑白学报标准风格）。侧栏与所指步骤精准对齐，公式与正文严格呼应。 -->
<svg xmlns="http://www.w3.org/2000/svg" width="700" height="748" viewBox="0 0 700 748" role="img" aria-labelledby="title desc" lang="zh-CN">
  <title id="title">语言引导的机械臂鲁棒抓取处理流程</title>
  <desc id="desc">由自然语言指令与腕载RGB-D图像提取目标并更新动态外参，经分位数滤波与PCA截面精修后生成多候选解，经物理硬约束剪枝与运动学代价择优后执行。</desc>
  <defs>
    <marker id="arr" viewBox="0 0 12 10" refX="11" refY="5" markerWidth="9" markerHeight="8" orient="auto" markerUnits="userSpaceOnUse">
      <path d="M0,0 L12,5 L0,10 Z" fill="#000"/>
    </marker>
    <style>
      .box { fill:#fff; stroke:#000; stroke-width:1.6; }
      .flow { fill:none; stroke:#000; stroke-width:1.6; marker-end:url(#arr); }
      .dash { fill:none; stroke:#000; stroke-width:1.5; stroke-dasharray:6 4; marker-end:url(#arr); }
      .rule { fill:none; stroke:#000; stroke-width:1; }
      .h { font-family:'SimSun','Songti SC','Noto Serif CJK SC',serif; font-size:16.5px; font-weight:bold; fill:#000; }
      .b { font-family:'SimSun','Songti SC','Noto Serif CJK SC',serif; font-size:13px; fill:#000; }
      .s { font-family:'SimSun','Songti SC','Noto Serif CJK SC',serif; font-size:14.5px; font-weight:bold; fill:#000; }
      .m { font-family:'Times New Roman','Cambria Math',serif; font-style:italic; fill:#000; }
      .m-norm { font-family:'Times New Roman',serif; font-style:normal; fill:#000; }
      .yn { font-family:'Times New Roman',serif; font-size:15px; font-weight:700; fill:#000; }
    </style>
  </defs>
  <rect width="700" height="748" fill="#fff"/>

  <!-- ==================== 主列 (x=156, w=380, 中心 346) ==================== -->

  <!-- 1. 开放词汇多模态输入 (y: 16 ~ 78, h=62) -->
  <rect x="156" y="16" width="380" height="62" class="box"/>
  <text x="346" y="41" text-anchor="middle" class="h">开放词汇多模态输入</text>
  <text x="346" y="62" text-anchor="middle" class="b">自然语言指令 <tspan class="m">L</tspan> / RGB-D 对齐帧 <tspan class="m">(I, D)</tspan> / 驻停角 <tspan class="m">q</tspan><tspan class="m" font-size="10" dy="2">0</tspan></text>
  <path d="M346 78 V100" class="flow"/>

  <!-- 2. 开放定位与动态外参投影 (y: 102 ~ 174, h=72) -->
  <rect x="156" y="102" width="380" height="72" class="box"/>
  <text x="346" y="126" text-anchor="middle" class="h">开放定位与动态外参点云构建</text>
  <text x="346" y="146" text-anchor="middle" class="b">YOLOE + MobileCLIP 提取语义掩膜 <tspan class="m">M</tspan><tspan class="m" font-size="10" dy="2">L</tspan></text>
  <text class="m" font-size="15" text-anchor="middle">
    <tspan x="346" y="164">T<tspan font-size="10" dy="2">BC</tspan><tspan dy="-2">(q</tspan><tspan font-size="10" dy="2">0</tspan><tspan dy="-2">) = T</tspan><tspan font-size="10" dy="2">BE</tspan><tspan dy="-2">(q</tspan><tspan font-size="10" dy="2">0</tspan><tspan dy="-2">) T</tspan><tspan font-size="10" dy="2">EC</tspan><tspan font-style="normal" font-family="'SimSun'" font-size="12"> → 反投影点云 </tspan><tspan font-size="14">P</tspan><tspan font-size="10" dy="2">0</tspan></tspan>
  </text>
  <path d="M346 174 V196" class="flow"/>

  <!-- 3. 自适应滤波与PCA短轴截面精修 (y: 198 ~ 270, h=72) -->
  <rect x="156" y="198" width="380" height="72" class="box"/>
  <text x="346" y="222" text-anchor="middle" class="h">分位数滤波与短轴截面精修</text>
  <text x="346" y="242" text-anchor="middle" class="b">[<tspan class="m">Q<tspan font-size="10" dy="2">α</tspan></tspan>, <tspan class="m">Q<tspan font-size="10" dy="2">β</tspan></tspan>] 滤除飞点，PCA 提取中段短轴切片</text>
  <text x="346" y="261" text-anchor="middle" class="b">精修抓取中心 <tspan class="m">p<tspan font-size="10" dy="2">g</tspan></tspan> 与自适应预抓取开口 <tspan class="m">w<tspan font-size="10" dy="2">g</tspan></tspan></text>
  <path d="M346 270 V292" class="flow"/>

  <!-- 4. 生成多候选抓取位姿 (y: 294 ~ 356, h=62) -->
  <rect x="156" y="294" width="380" height="62" class="box"/>
  <text x="346" y="318" text-anchor="middle" class="h">生成多候选抓取位姿集合</text>
  <text x="346" y="340" text-anchor="middle" class="b">双向闭合 <tspan class="m">±e<tspan font-size="10" dy="2">s</tspan></tspan> / 离散接近倾角 / 腕部滚转角 (<tspan class="m">K</tspan> 组)</text>
  <path d="M346 356 V376" class="flow"/>

  <!-- 5. 菱形判断：满足硬约束? (中心 346, 426, 宽 330, 高 96) -->
  <polygon points="346,378 511,426 346,474 181,426" class="box"/>
  <text x="346" y="420" text-anchor="middle" class="h">满足物理硬约束?</text>
  <text x="346" y="442" text-anchor="middle" class="b">多初值 IK / 指尖离桌补偿 / 连杆桌面无碰撞</text>
  <text x="522" y="418" class="yn">N</text>
  <text x="354" y="492" class="yn">Y</text>
  <path d="M511 426 H552" class="flow"/>
  <path d="M346 474 V496" class="flow"/>

  <!-- 6. 多目标运动学代价择优 (y: 498 ~ 570, h=72) -->
  <rect x="156" y="498" width="380" height="72" class="box"/>
  <text x="346" y="521" text-anchor="middle" class="h">多目标运动学代价择优</text>
  <text class="m" font-size="15" text-anchor="middle">
    <tspan x="346" y="542">min J(q) = ω<tspan font-size="10" dy="2">1</tspan><tspan dy="-2">d</tspan><tspan font-size="10" dy="2">q</tspan><tspan dy="-2">(q) + ω</tspan><tspan font-size="10" dy="2">2</tspan><tspan dy="-2">μ</tspan><tspan font-size="10" dy="2">s</tspan><tspan dy="-2">(q) + ω</tspan><tspan font-size="10" dy="2">3</tspan><tspan dy="-2">(1 - m</tspan><tspan font-size="10" dy="2">q</tspan><tspan dy="-2">(q))</tspan></tspan>
  </text>
  <text x="346" y="560" text-anchor="middle" class="b">优选解 <tspan class="m">q<tspan font-size="10" dy="-3">*</tspan><tspan dy="3"> ∈ Q<tspan font-size="10" dy="2">f</tspan></tspan></tspan>（平衡关节位移 / 近奇异 / 限位裕度）</text>
  <path d="M346 570 V592" class="flow"/>

  <!-- 7. 抓取执行 (y: 594 ~ 654, h=60) -->
  <rect x="156" y="594" width="380" height="60" class="box"/>
  <text x="346" y="618" text-anchor="middle" class="h">抓取执行与闭环验证</text>
  <text x="346" y="639" text-anchor="middle" class="b">轴向安全接近 → 短轴夹持 → 平稳抬升 ≥10cm → 放置</text>
  <path d="M346 654 V676" class="flow"/>

  <!-- 8. 输出抓取结果 (y: 678 ~ 732, h=54) -->
  <rect x="156" y="678" width="380" height="54" class="box"/>
  <text x="346" y="701" text-anchor="middle" class="h">输出抓取结果</text>
  <text x="346" y="721" text-anchor="middle" class="b">最优构型 <tspan class="m">q<tspan font-size="10" dy="-3">*</tspan></tspan> / 开口 <tspan class="m">w<tspan font-size="10" dy="2">g</tspan></tspan> / 关节反馈 / 任务状态与日志</text>

  <!-- ==================== 侧栏 ==================== -->

  <!-- 右侧栏 1：任务与场景 (y: 20 ~ 114, w=134, h=94) -->
  <rect x="552" y="20" width="134" height="94" class="box"/>
  <text x="619" y="44" text-anchor="middle" class="s">任务与场景</text>
  <line x1="564" y1="54" x2="674" y2="54" class="rule"/>
  <text x="619" y="73" text-anchor="middle" class="b">自然语言描述</text>
  <text x="619" y="91" text-anchor="middle" class="b">目标类别与属性</text>
  <text x="619" y="107" text-anchor="middle" class="b">桌面 / 放置区域</text>
  <path d="M552 67 H536" class="flow"/>

  <!-- 右侧栏 2：否分支下一候选 (y: 396 ~ 456, w=134, h=60) -->
  <rect x="552" y="396" width="134" height="60" class="box"/>
  <text x="619" y="420" text-anchor="middle" class="s">剔除并下一候选</text>
  <text x="619" y="440" text-anchor="middle" class="m" font-size="15">k = k + 1</text>
  <!-- 回路从顶部 (619, 396) 向上折线接入框 4 (536, 325) -->
  <path d="M619 396 V325 H536" class="flow"/>

  <!-- 左侧栏：系统与先验参数 (y: 130 ~ 300, w=124, h=170) -->
  <rect x="14" y="130" width="124" height="170" class="box"/>
  <text x="76" y="154" text-anchor="middle" class="s">系统与几何参数</text>
  <line x1="26" y1="164" x2="126" y2="164" class="rule"/>
  <text x="76" y="184" text-anchor="middle" class="b">相机内参 <tspan class="m">K</tspan></text>
  <text x="76" y="204" text-anchor="middle" class="b">手眼矩阵 <tspan class="m">T<tspan font-size="10" dy="2">EC</tspan></tspan></text>
  <text x="76" y="224" text-anchor="middle" class="b">桌面高程 <tspan class="m">z<tspan font-size="10" dy="2">t</tspan></tspan></text>
  <text x="76" y="244" text-anchor="middle" class="b">限位裕度 <tspan class="m">δ<tspan font-size="10" dy="2">q</tspan></tspan></text>
  <text x="76" y="264" text-anchor="middle" class="b">夹爪最大行程</text>
  <text x="76" y="284" text-anchor="middle" class="b">连杆网格模型</text>
  <!-- 虚线 1：接入框 2 (外参计算) -->
  <path d="M138 152 H156" class="dash"/>
  <!-- 虚线 2：接入菱形 5 左顶点 (硬约束判断) -->
  <path d="M76 300 V426 H181" class="dash"/>
</svg>
'''

OUT_SVG.write_text(SVG_CONTENT, encoding="utf-8")
print(f"Successfully generated single-column SVG at {OUT_SVG}")

tree = ET.parse(OUT_SVG)
root = tree.getroot()
print(f"XML is well-formed! root={root.tag}, size={root.attrib.get('width')}x{root.attrib.get('height')}")
