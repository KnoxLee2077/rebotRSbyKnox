#!/usr/bin/env python3
"""
Generate Figure 1: Overall architecture of the language-guided robust grasping
and safe planning system for the manuscript.
Conforms to Chinese academic journal standards and paper sections 2.1 - 2.3.
"""

from pathlib import Path
import xml.etree.ElementTree as ET

OUT_SVG = Path(__file__).parent / "fig1-lang-grasp-arch.svg"

SVG_CONTENT = '''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="470" viewBox="0 0 1000 470" role="img" aria-labelledby="title desc" lang="zh-CN">
  <title id="title">语言引导的机械臂鲁棒抓取与安全规划系统总体架构</title>
  <desc id="desc">系统分为开放词汇目标定位与动态外参投影、点云分位数滤波与PCA短轴截面精修、感知-运动学协同多候选安全规划三大模块。</desc>
  <defs>
    <marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto" markerUnits="userSpaceOnUse">
      <path d="M0,1.5 L9,5 L0,8.5 Z" fill="#2c3e50"/>
    </marker>
    <marker id="arr-sub" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto" markerUnits="userSpaceOnUse">
      <path d="M0,2 L8,5 L0,8 Z" fill="#7f8c8d"/>
    </marker>
    <marker id="arr-red" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto" markerUnits="userSpaceOnUse">
      <path d="M0,2 L8,5 L0,8 Z" fill="#c0392b"/>
    </marker>
    <marker id="arr-green" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto" markerUnits="userSpaceOnUse">
      <path d="M0,1.5 L9,5 L0,8.5 Z" fill="#1e824c"/>
    </marker>
    
    <filter id="card-shadow" x="-3%" y="-3%" width="106%" height="108%" filterUnits="userSpaceOnUse">
      <feDropShadow dx="0" dy="2" stdDeviation="3" flood-color="#000000" flood-opacity="0.06"/>
    </filter>

    <style>
      /* 基础字体定义：优先宋体/楷体/Times */
      .font-zh { font-family: 'SimSun', 'Songti SC', 'Noto Serif CJK SC', serif; }
      .font-sans { font-family: 'PingFang SC', 'Noto Sans CJK SC', 'Microsoft YaHei', sans-serif; }
      .font-math { font-family: 'Times New Roman', 'Cambria Math', serif; font-style: italic; }
      .font-code { font-family: 'Consolas', 'Courier New', monospace; }

      /* 卡片背景与边框 */
      .stage-card { fill: #fcfdfd; stroke: #cbd5e1; stroke-width: 1.4; rx: 8px; filter: url(#card-shadow); }
      .stage-hdr-1 { fill: #f0f7ff; stroke: #b9d5f3; stroke-width: 1.2; rx: 5px; }
      .stage-hdr-2 { fill: #f4fbf7; stroke: #b7e4c7; stroke-width: 1.2; rx: 5px; }
      .stage-hdr-3 { fill: #fbf5ff; stroke: #decbf7; stroke-width: 1.2; rx: 5px; }

      .box-input { fill: #f8fafc; stroke: #94a3b8; stroke-width: 1.2; rx: 4px; }
      .box-proc { fill: #ffffff; stroke: #64748b; stroke-width: 1.2; rx: 4px; }
      .box-opt { fill: #eff6ff; stroke: #3b82f6; stroke-width: 1.3; rx: 4px; }
      .box-exec { fill: #f0fdf4; stroke: #16a34a; stroke-width: 1.4; rx: 5px; }
      .box-cond { fill: #fffbeb; stroke: #d97706; stroke-width: 1.3; }

      /* 文字层级 */
      .t-stage-title { font-size: 14.5px; font-weight: bold; fill: #1e293b; }
      .t-stage-tag { font-size: 11.5px; font-weight: normal; fill: #64748b; }
      .t-box-title { font-size: 13.5px; font-weight: bold; fill: #0f172a; }
      .t-box-body { font-size: 12px; fill: #334155; }
      .t-box-note { font-size: 11px; fill: #64748b; }
      .t-math { font-size: 13px; font-family: 'Times New Roman', serif; font-style: italic; fill: #0f172a; }
      .t-math-bold { font-size: 13px; font-family: 'Times New Roman', serif; font-weight: bold; fill: #0f172a; }
      .t-flow-label { font-size: 11px; fill: #475569; font-weight: bold; }

      /* 连接线 */
      .flow-main { fill: none; stroke: #2c3e50; stroke-width: 1.8; marker-end: url(#arr); }
      .flow-sub { fill: none; stroke: #7f8c8d; stroke-width: 1.3; marker-end: url(#arr-sub); }
      .flow-dash { fill: none; stroke: #94a3b8; stroke-width: 1.2; stroke-dasharray: 4 3; marker-end: url(#arr-sub); }
      .flow-reject { fill: none; stroke: #dc2626; stroke-width: 1.3; stroke-dasharray: 4 3; marker-end: url(#arr-red); }
      .flow-green { fill: none; stroke: #16a34a; stroke-width: 2.0; marker-end: url(#arr-green); }
    </style>
  </defs>

  <!-- 全局白色背景 -->
  <rect width="1000" height="470" fill="#ffffff"/>

  <!-- ==================== 顶部多模态输入栏 ==================== -->
  <g id="input-layer">
    <!-- 指令输入 -->
    <rect x="25" y="14" width="220" height="42" class="box-input"/>
    <text x="35" y="32" class="font-zh t-box-title">自然语言指令 <tspan class="font-math">L</tspan></text>
    <text x="35" y="47" class="font-zh t-box-note">开放词汇描述（颜色 / 形状 / 类别）</text>

    <!-- 视觉输入 -->
    <rect x="260" y="14" width="240" height="42" class="box-input"/>
    <text x="270" y="32" class="font-zh t-box-title">腕载 RGB-D 对齐观测 <tspan class="font-math">(I, D)</tspan></text>
    <text x="270" y="47" class="font-zh t-box-note">分辨率 1280×720 @ 30 fps (Gemini 305)</text>

    <!-- 关节输入 -->
    <rect x="515" y="14" width="225" height="42" class="box-input"/>
    <text x="525" y="32" class="font-zh t-box-title">机械臂驻停状态 <tspan class="font-math">q</tspan><tspan class="font-math" font-size="10" dy="2">0</tspan><tspan dy="-2" font-size="12">, </tspan><tspan class="font-math">K, T</tspan><tspan class="font-math" font-size="10" dy="2">EC</tspan></text>
    <text x="525" y="47" class="font-zh t-box-note">实测关节角 + 相机内参 + 手眼标定外参</text>

    <!-- 硬件底座指示 -->
    <rect x="755" y="14" width="220" height="42" class="box-input"/>
    <text x="765" y="32" class="font-zh t-box-title">目标硬件与物理约束</text>
    <text x="765" y="47" class="font-zh t-box-note">ArmD6-RS (6-DoF) + 二指夹爪 + 桌面</text>
  </g>

  <!-- 输入导引线 -->
  <path d="M135 56 V78" class="flow-sub"/>
  <path d="M380 56 V78" class="flow-sub"/>
  <path d="M625 56 V78" class="flow-sub"/>
  <path d="M865 56 V78" class="flow-sub"/>

  <!-- ==================== 模块一：开放词汇目标定位与基座点云构建 (2.1节) ==================== -->
  <g id="module-1">
    <rect x="20" y="80" width="295" height="315" class="stage-card"/>
    <rect x="25" y="85" width="285" height="30" class="stage-hdr-1"/>
    <text x="167" y="105" text-anchor="middle" class="font-zh t-stage-title">阶段 1：开放定位与基座点云构建</text>

    <!-- 步骤1: 跨模态分割 -->
    <rect x="32" y="125" width="271" height="64" class="box-proc"/>
    <text x="42" y="145" class="font-zh t-box-title">YOLOE + MobileCLIP 跨模态对齐</text>
    <text x="42" y="163" class="font-zh t-box-body">重参数化区域-文本对齐 (RepRTA)</text>
    <text x="42" y="179" class="font-zh t-box-note">提取语义实例二值掩膜 <tspan class="font-math">M</tspan><tspan class="font-math" font-size="10" dy="2">L</tspan><tspan dy="-2">（置信度 </tspan><tspan class="font-math">&gt; τ</tspan><tspan class="font-math" font-size="10" dy="2">c</tspan><tspan dy="-2">）</tspan></text>

    <!-- 步骤1到步骤2箭头 -->
    <path d="M167 189 V210" class="flow-sub"/>

    <!-- 步骤2: 动态外参计算 -->
    <rect x="32" y="210" width="271" height="52" class="box-proc"/>
    <text x="42" y="229" class="font-zh t-box-title">在线动态外参更新 (手眼模型)</text>
    <text x="42" y="249" class="font-math t-math">T<tspan font-size="10" dy="3">BC</tspan><tspan dy="-3">(q</tspan><tspan font-size="10" dy="3">0</tspan><tspan dy="-3">) = T</tspan><tspan font-size="10" dy="3">BE</tspan><tspan dy="-3">(q</tspan><tspan font-size="10" dy="3">0</tspan><tspan dy="-3">) · T</tspan><tspan font-size="10" dy="3">EC</tspan></text>
    <text x="195" y="248" class="font-zh t-box-note">正运动学 FK(q<tspan font-size="9" dy="2">0</tspan><tspan dy="-2">)</tspan></text>

    <!-- 步骤2到步骤3箭头 -->
    <path d="M167 262 V282" class="flow-sub"/>

    <!-- 步骤3: 反投影点云生成 -->
    <rect x="32" y="282" width="271" height="66" class="box-proc"/>
    <text x="42" y="302" class="font-zh t-box-title">基座坐标系反投影点云</text>
    <text x="42" y="322" class="font-math t-math">p<tspan font-size="10" dy="2">i</tspan><tspan dy="-2"> = T</tspan><tspan font-size="10" dy="2">BC</tspan><tspan dy="-2">(q</tspan><tspan font-size="10" dy="2">0</tspan><tspan dy="-2">) · K</tspan><tspan font-size="10" dy="-3">-1</tspan><tspan dy="3">ũ</tspan><tspan font-size="10" dy="2">i</tspan><tspan dy="-2"> · z</tspan><tspan font-size="10" dy="2">i</tspan></text>
    <text x="42" y="339" class="font-zh t-box-note">生成基座系未滤波局部点云 <tspan class="font-math">P</tspan><tspan class="font-math" font-size="10" dy="2">0</tspan><tspan dy="-2"> = {p</tspan><tspan class="font-math" font-size="10" dy="2">i</tspan><tspan dy="-2">}</tspan></text>
  </g>

  <!-- 阶段1到阶段2跨阶段主箭头 -->
  <path d="M315 237 H348" class="flow-main"/>
  <text x="332" y="231" text-anchor="middle" class="font-math t-flow-label">P<tspan font-size="9" dy="2">0</tspan></text>

  <!-- ==================== 模块二：自适应深度滤波与PCA短轴截面精修 (2.2节) ==================== -->
  <g id="module-2">
    <rect x="350" y="80" width="300" height="315" class="stage-card"/>
    <rect x="355" y="85" width="290" height="30" class="stage-hdr-2"/>
    <text x="500" y="105" text-anchor="middle" class="font-zh t-stage-title">阶段 2：点云分位数滤波与截面精修</text>

    <!-- 步骤1: 双侧深度分位数滤波 -->
    <rect x="362" y="125" width="276" height="64" class="box-proc"/>
    <text x="372" y="145" class="font-zh t-box-title">双侧自适应深度分位数滤波</text>
    <text x="372" y="163" class="font-math t-math">Q<tspan font-size="10" dy="2">α</tspan><tspan dy="-2">(Z) ≤ z</tspan><tspan font-size="10" dy="2">i</tspan><tspan dy="-2"> ≤ Q</tspan><tspan font-size="10" dy="2">β</tspan><tspan dy="-2">(Z)</tspan><tspan font-family="'SimSun'" font-style="normal" font-size="11.5">，滤除边缘飞点</tspan></text>
    <text x="372" y="179" class="font-zh t-box-note">提取有效主体点云 <tspan class="font-math">P</tspan> 与基准深度 <tspan class="font-math">z</tspan><tspan class="font-math" font-size="10" dy="2">rep</tspan></text>

    <!-- 步骤1到步骤2箭头 -->
    <path d="M500 189 V210" class="flow-sub"/>

    <!-- 步骤2: PCA长短轴分解 -->
    <rect x="362" y="210" width="276" height="52" class="box-proc"/>
    <text x="372" y="229" class="font-zh t-box-title">2D 水平投影与 PCA 特征分解</text>
    <text x="372" y="248" class="font-zh t-box-body">协方差分析解算延伸主轴 <tspan class="font-math">e</tspan><tspan class="font-math" font-size="10" dy="2">l</tspan><tspan dy="-2"> 与夹持短轴 </tspan><tspan class="font-math">e</tspan><tspan class="font-math" font-size="10" dy="2">s</tspan></text>

    <!-- 步骤2到步骤3箭头 -->
    <path d="M500 262 V282" class="flow-sub"/>

    <!-- 步骤3: 中段正交截面精修 -->
    <rect x="362" y="282" width="276" height="98" class="box-proc"/>
    <text x="372" y="301" class="font-zh t-box-title">中段正交截面切片精修 (5%~95%)</text>
    <text x="372" y="319" class="font-zh t-box-body">长轴中位数 <tspan class="font-math">τ</tspan><tspan class="font-math" font-size="10" dy="2">m</tspan><tspan dy="-2"> 处取切片带 </tspan><tspan class="font-math">S</tspan><tspan class="font-math" font-size="10" dy="2">B</tspan><tspan dy="-2">，求真实截面</tspan></text>
    <text x="372" y="337" class="font-math t-math">c<tspan font-size="10" dy="2">xy</tspan><tspan font-size="10" dy="-3">*</tspan><tspan dy="1"> = p̄</tspan><tspan font-size="10" dy="2">xy</tspan><tspan dy="-2"> + τ</tspan><tspan font-size="10" dy="2">m</tspan><tspan dy="-2">e</tspan><tspan font-size="10" dy="2">l</tspan><tspan dy="-2"> + ½(s</tspan><tspan font-size="10" dy="2">-</tspan><tspan dy="-2"> + s</tspan><tspan font-size="10" dy="2">+</tspan><tspan dy="-2">)e</tspan><tspan font-size="10" dy="2">s</tspan></text>
    <text x="372" y="356" class="font-math t-math">w<tspan font-size="10" dy="2">g</tspan><tspan dy="-2"> = (s</tspan><tspan font-size="10" dy="2">+</tspan><tspan dy="-2"> - s</tspan><tspan font-size="10" dy="2">-</tspan><tspan dy="-2">) + Δw</tspan><tspan font-family="'SimSun'" font-style="normal" font-size="11.5">（自适应开口）</tspan></text>
    <text x="372" y="372" class="font-zh t-box-note">输出：3D 抓取中心 <tspan class="font-math">p</tspan><tspan class="font-math" font-size="10" dy="2">g</tspan><tspan dy="-2">、夹持轴 </tspan><tspan class="font-math">e</tspan><tspan class="font-math" font-size="10" dy="2">s</tspan><tspan dy="-2">、预抓取开口 </tspan><tspan class="font-math">w</tspan><tspan class="font-math" font-size="10" dy="2">g</tspan></text>
  </g>

  <!-- 阶段2到阶段3跨阶段主箭头 -->
  <path d="M650 237 H683" class="flow-main"/>
  <text x="666" y="231" text-anchor="middle" class="font-math t-flow-label">p<tspan font-size="9" dy="2">g</tspan><tspan dy="-2">, e</tspan><tspan font-size="9" dy="2">s</tspan><tspan dy="-2">, w</tspan><tspan font-size="9" dy="2">g</tspan></text>

  <!-- ==================== 模块三：感知-运动学协同的多候选安全规划 (2.3节) ==================== -->
  <g id="module-3">
    <rect x="685" y="80" width="295" height="315" class="stage-card"/>
    <rect x="690" y="85" width="285" height="30" class="stage-hdr-3"/>
    <text x="832" y="105" text-anchor="middle" class="font-zh t-stage-title">阶段 3：感知-运动学协同安全规划</text>

    <!-- 步骤1: 候选位姿生成 -->
    <rect x="696" y="125" width="273" height="52" class="box-proc"/>
    <text x="706" y="144" class="font-zh t-box-title">多候选 6D 抓取位姿离散采样</text>
    <text x="706" y="162" class="font-zh t-box-body">双向闭合 <tspan class="font-math">±e</tspan><tspan class="font-math" font-size="10" dy="2">s</tspan><tspan dy="-2"> + 多接近倾角 + 滚转角 (</tspan><tspan class="font-math">K</tspan> 组 <tspan class="font-math">T</tspan><tspan class="font-math" font-size="10" dy="2">g</tspan><tspan font-size="10" dy="-3">(k)</tspan><tspan dy="1">)</tspan></text>

    <!-- 步骤1到步骤2箭头 -->
    <path d="M832 177 V195" class="flow-sub"/>

    <!-- 步骤2: 三重硬约束剪枝 -->
    <rect x="696" y="195" width="273" height="78" class="box-cond"/>
    <text x="706" y="213" class="font-zh t-box-title" fill="#b45309">三重物理与几何硬约束剪枝</text>
    <text x="706" y="230" class="font-zh t-box-note">① 多初值 IK 可解性 &amp; 行程裕量：<tspan class="font-math">q</tspan><tspan class="font-math" font-size="9" dy="2">min</tspan><tspan dy="-2">+δ</tspan><tspan class="font-math" font-size="9" dy="2">q</tspan><tspan dy="-2"> ≤ q ≤ q</tspan><tspan class="font-math" font-size="9" dy="2">max</tspan><tspan dy="-2">-δ</tspan><tspan class="font-math" font-size="9" dy="2">q</tspan></text>
    <text x="706" y="246" class="font-zh t-box-note">② 倾斜指尖离桌高度补偿：<tspan class="font-math">z</tspan><tspan class="font-math" font-size="9" dy="2">tcp</tspan><tspan dy="-2"> - ½w</tspan><tspan class="font-math" font-size="9" dy="2">o</tspan><tspan dy="-2">|n</tspan><tspan class="font-math" font-size="9" dy="2">y,z</tspan><tspan dy="-2">| ≥ z</tspan><tspan class="font-math" font-size="9" dy="2">t</tspan><tspan dy="-2"> + ε</tspan><tspan class="font-math" font-size="9" dy="2">z</tspan></text>
    <text x="706" y="262" class="font-zh t-box-note">③ Pinocchio+FCL 连杆桌面碰撞校验：<tspan class="font-math">C</tspan><tspan class="font-math" font-size="9" dy="2">col</tspan><tspan dy="-2"> = 0</tspan></text>

    <!-- 剪枝分流：不满足则拒绝 -->
    <path d="M969 234 H984 V315 H965" class="flow-reject"/>
    <text x="980" y="278" text-anchor="middle" class="font-zh" font-size="10.5" fill="#dc2626">剪枝剔除</text>

    <!-- 剪枝通过到步骤3箭头 -->
    <path d="M832 273 V292" class="flow-sub"/>
    <text x="846" y="285" class="font-math" font-size="11" fill="#1e293b">Q<tspan font-size="9" dy="2">f</tspan><tspan dy="-2"> ≠ ∅</tspan></text>

    <!-- 步骤3: 多目标代价择优 -->
    <rect x="696" y="292" width="273" height="92" class="box-opt"/>
    <text x="706" y="311" class="font-zh t-box-title" fill="#1d4ed8">多目标运动学代价择优</text>
    <text x="706" y="330" class="font-math t-math" fill="#1e40af">J(q) = ω<tspan font-size="9" dy="2">1</tspan><tspan dy="-2">d</tspan><tspan font-size="9" dy="2">q</tspan><tspan dy="-2">(q) + ω</tspan><tspan font-size="9" dy="2">2</tspan><tspan dy="-2">μ</tspan><tspan font-size="9" dy="2">s</tspan><tspan dy="-2">(q) + ω</tspan><tspan font-size="9" dy="2">3</tspan><tspan dy="-2">(1 - m</tspan><tspan font-size="9" dy="2">q</tspan><tspan dy="-2">(q))</tspan></text>
    <text x="706" y="347" class="font-zh t-box-note">平衡：小关节位移 / 远离近奇异 / 充足限位裕度</text>
    <text x="706" y="367" class="font-math t-math-bold" fill="#047857">q<tspan font-size="10" dy="-3">*</tspan><tspan dy="3"> = arg min </tspan><tspan font-style="normal" font-size="11">J(q)</tspan><tspan font-style="italic" font-size="11"> (q ∈ Q</tspan><tspan font-size="9" dy="2">f</tspan><tspan dy="-2">)</tspan></text>
    <text x="850" y="367" class="font-zh t-box-note">（无解时触发安全拒绝驻停）</text>
  </g>

  <!-- ==================== 底部输出与执行闭环 ==================== -->
  <g id="output-layer">
    <!-- 阶段3输出箭头到底部执行 -->
    <path d="M832 384 V412" class="flow-green"/>

    <rect x="350" y="412" width="630" height="46" class="box-exec"/>
    <text x="365" y="433" class="font-zh t-box-title" fill="#15803d">鲁棒抓取执行与闭环验证：</text>
    <text x="515" y="433" class="font-zh t-box-body">最优执行构型 <tspan class="font-math">q</tspan><tspan class="font-math" font-size="10" dy="-3">*</tspan><tspan dy="3"> + 预抓取开口 </tspan><tspan class="font-math">w</tspan><tspan class="font-math" font-size="10" dy="2">g</tspan></text>
    <text x="365" y="449" class="font-zh t-box-note">平滑插值路径执行：驻停观测位姿 → 轴向安全接近 → 短轴对称夹持 → 平稳抬升 ≥10cm → 目标区放置</text>

    <!-- 回路指示线（状态与重观测） -->
    <path d="M350 435 H167 V395" class="flow-dash"/>
    <text x="245" y="428" text-anchor="middle" class="font-zh t-box-note">任务完成 / 归位重观测</text>
  </g>

</svg>
'''

OUT_SVG.write_text(SVG_CONTENT, encoding="utf-8")
print(f"Successfully generated {OUT_SVG}")

# Verify XML well-formedness
tree = ET.parse(OUT_SVG)
root = tree.getroot()
print(f"XML is well-formed! Root tag: {root.tag}, viewBox: {root.attrib.get('viewBox')}")
