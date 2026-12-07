#!/usr/bin/env python3
"""Render publication-grade Figure 2 (fig2_architecture, 516x198 pt).

Architecture narrative (7 clean blocks, guardrail-band layout):
  - Top breadcrumb bar: Stage 0 12 cm Handoff (C++) -> Skill 1 VLA Pick (handoff_grasp)
    -> C++ 90-deg Lift & Transit -> Skill 2 VLA Insert (handoff_insert) + (2) Release Gate;
  - Row 1: Manifest-driven P1/P2 inputs + SmolVLA Flow-Matching (16-step ensemble inset)
    + C++ Handoff & 90-deg Transit planner;
  - Row 2 (30 Hz): Mandatory horizontal guardrail band (1) Continuous Whole-Chunk Floor &
    Kinematic Shield (every SmolVLA & C++ motion passes through (1), with cropped clay URDF
    V(g)/z_safe inset) + side-gated (2) Tip-Rim Gate (gates ONLY Open Jaw via Frame {C} P3);
  - Row 3 (500 Hz): C++ RtLoopCore (C^2 quintic stream + Pinocchio RNEA alpha_in=0.80 +
    120 g wrist payload + MIT impedance; NO Coulomb friction) -> 6-DoF ReBot-Arm RS & Gripper;
  - Row 4: (3) Observation-Pose Partial Retreat (re-aimed d_obs=0.30 m, theta=25 deg @ r=0.35 m)
    routing faults cleanly back to 12 cm Re-handoff without crossing boxes.

Strictly control-env compatible (never imports torch, lerobot, or transformers).
"""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Optional

import numpy as np

_REPO = Path(__file__).resolve().parents[3]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from papers.vla_pick_insert.eval.render_fig1_motivation import (  # noqa: E402
    DEFAULT_HAND_EYE,
    DEFAULT_INTRINSICS,
    DEFAULT_MANIFEST,
    DEFAULT_URDF,
    PENDING_HATCH_PATTERN_SVG,
    ReBotClayRenderer,
    _rgba_to_data_uri,
    load_manifest_slot,
    placeholder_box_svg,
    render_cropped_gripper_side_rgba,
)

DEFAULT_OUT_DIR = _REPO / "papers" / "vla_pick_insert" / "manuscript" / "figs"
PT_W = 516
PT_H = 198
SVG_W = 1032
SVG_H = 396


def _build_stage1_gripper_inset(
    urdf_path: Path,
    hand_eye_path: Path,
    intrinsics_path: Path,
) -> tuple[str, float, float, float, float, list[tuple[float, float]]]:
    """Render cropped link6+jaws side view (122x80 px) using exact Fig.1 shader."""
    cad = ReBotClayRenderer(urdf_path=urdf_path, hand_eye_path=hand_eye_path, intrinsics_path=intrinsics_path)
    seed_pick = np.array([0.0, 1.15, 0.70, -0.45, 0.0, 0.0], dtype=np.float64)
    q_shield = cad.solve_tcp([0.262, 0.0, 0.044], pitch_deg=54.0, seed=seed_pick)
    rgba, proj = render_cropped_gripper_side_rgba(
        cad, q_shield, jaw_open_m=0.068, width_px=122, height_px=80, px_per_m=520.0,
    )
    uri = _rgba_to_data_uri(rgba)

    T_tcp = cad.fk_tcp(q_shield)
    v_tip_lo = T_tcp[:3, 3] + T_tcp[:3, :3] @ np.array([0.005, 0.034, -0.008])
    v_tip_hi = T_tcp[:3, 3] + T_tcp[:3, :3] @ np.array([0.005, 0.034, +0.008])
    v_palm = T_tcp[:3, 3] + T_tcp[:3, :3] @ np.array([-0.046, 0.045, -0.024])
    pts_uv = proj(np.vstack([v_tip_lo, v_tip_hi, v_palm]))
    z_low = min(float(v_tip_lo[2]), float(v_tip_hi[2]), float(v_palm[2]))
    z_safe = z_low - 0.012
    safe_uv = proj(np.array([
        [T_tcp[0, 3] - 0.11, 0.0, z_safe],
        [T_tcp[0, 3] + 0.09, 0.0, z_safe],
    ]))
    lowest_uv = pts_uv[int(np.argmin([v_tip_lo[2], v_tip_hi[2], v_palm[2]]))]
    return (
        uri,
        float(safe_uv[0, 1]),
        float(lowest_uv[0]),
        float(lowest_uv[1]),
        float(safe_uv[1, 1]),
        [(float(u), float(v)) for u, v in pts_uv],
    )


def build_fig2_svg(
    *,
    urdf_path: Path = DEFAULT_URDF,
    hand_eye_path: Path = DEFAULT_HAND_EYE,
    intrinsics_path: Path = DEFAULT_INTRINSICS,
    manifest_path: Optional[Path] = DEFAULT_MANIFEST,
) -> str:
    """Build 516pt x 198pt (1032 x 396 px) guardrail-band Fig. 2 SVG."""
    wrist_in_uri, wrist_slot = load_manifest_slot(manifest_path, "fig2_input_wrist", (192, 90))
    global_in_uri, global_slot = load_manifest_slot(manifest_path, "fig2_input_global", (192, 90))
    stage2_uri, stage2_slot = load_manifest_slot(manifest_path, "fig2_stage2_rim", (192, 160))

    s1_uri, s1_z_y, s1_lo_x, s1_lo_y, _, s1_pts = _build_stage1_gripper_inset(
        urdf_path, hand_eye_path, intrinsics_path,
    )

    S1_X, S1_Y = 636.0, 141.0
    s1_dots = "\n    ".join(
        f'<circle cx="{S1_X+u:.1f}" cy="{S1_Y+v:.1f}" r="2.7" fill="#1F6E6C" stroke="#FFFFFF" stroke-width="0.9"/>'
        for u, v in s1_pts
    )
    z_line_y = min(S1_Y + 73.0, S1_Y + s1_z_y)
    lo_px = S1_X + s1_lo_x
    lo_py = S1_Y + s1_lo_y

    if wrist_in_uri:
        p1_svg = (
            f'<rect x="14" y="42" width="96" height="44" fill="#000000" stroke="#111111" stroke-width="1.4"/>'
            f'<image x="15" y="43" width="94" height="42" href="{wrist_in_uri}" xlink:href="{wrist_in_uri}" preserveAspectRatio="xMidYMid slice"/>'
        )
    else:
        p1_svg = placeholder_box_svg(
            14, 42, 96, 44,
            wrist_slot.get("title", "P1 · Wrist RGB"),
            wrist_slot.get("pending_note", "pending: pen, handoff"),
            title_size=10.2, sub_size=8.8,
        )

    if global_in_uri:
        p2_svg = (
            f'<rect x="116" y="42" width="96" height="44" fill="#000000" stroke="#111111" stroke-width="1.4"/>'
            f'<image x="117" y="43" width="94" height="42" href="{global_in_uri}" xlink:href="{global_in_uri}" preserveAspectRatio="xMidYMid slice"/>'
        )
    else:
        p2_svg = placeholder_box_svg(
            116, 42, 96, 44,
            global_slot.get("title", "P2 · Global RGB"),
            global_slot.get("pending_note", "pending: pen, 3×3 grid"),
            title_size=10.2, sub_size=8.8,
        )

    if stage2_uri:
        s2_inset_svg = (
            f'<rect x="926" y="141" width="86" height="80" fill="#000000" stroke="#111111" stroke-width="1.4"/>'
            f'<image x="927" y="142" width="84" height="78" href="{stage2_uri}" xlink:href="{stage2_uri}" preserveAspectRatio="xMidYMid slice"/>'
            f'<circle cx="969" cy="176" r="17" fill="none" stroke="#2DD4BF" stroke-width="1.5" stroke-dasharray="4 2"/>'
            f'<circle cx="969" cy="176" r="2.4" fill="#2DD4BF" stroke="#111111" stroke-width="0.6"/>'
            f'<circle cx="960" cy="190" r="2.6" fill="#EA580C" stroke="#FFFFFF" stroke-width="0.7"/>'
            f'<line x1="961" y1="188" x2="968" y2="178" stroke="#2DD4BF" stroke-width="1.4" marker-end="url(#arr-cyan)"/>'
        )
    else:
        s2_inset_svg = placeholder_box_svg(
            926, 141, 86, 80,
            stage2_slot.get("title", "P3 · Wrist {C}"),
            stage2_slot.get("pending_note", "pending: pen tip & rim"),
            title_size=10.0, sub_size=8.6,
        )

    svg = f"""<?xml version="1.0" encoding="UTF-8" standalone="no"?>
<svg xmlns="http://www.w3.org/2000/svg"
     xmlns:xlink="http://www.w3.org/1999/xlink"
     viewBox="0 0 {SVG_W} {SVG_H}" width="{PT_W}pt" height="{PT_H}pt">
  <defs>
    {PENDING_HATCH_PATTERN_SVG}
    <marker id="arr-blk" viewBox="0 0 10 8" refX="8.4" refY="4" markerWidth="5.4" markerHeight="4.2" orient="auto">
      <path d="M 0.5,0.8 L 9.0,4 L 0.5,7.2 L 2.2,4 Z" fill="#1E293B"/>
    </marker>
    <marker id="arr-gry" viewBox="0 0 10 8" refX="8.4" refY="4" markerWidth="5.0" markerHeight="4.0" orient="auto">
      <path d="M 0.5,0.8 L 9.0,4 L 0.5,7.2 L 2.2,4 Z" fill="#64748B"/>
    </marker>
    <marker id="arr-teal" viewBox="0 0 10 8" refX="8.4" refY="4" markerWidth="5.4" markerHeight="4.2" orient="auto">
      <path d="M 0.5,0.8 L 9.0,4 L 0.5,7.2 L 2.2,4 Z" fill="#1F6E6C"/>
    </marker>
    <marker id="arr-cyan" viewBox="0 0 10 8" refX="8.4" refY="4" markerWidth="4.6" markerHeight="3.6" orient="auto">
      <path d="M 0.5,0.8 L 9.0,4 L 0.5,7.2 L 2.2,4 Z" fill="#2DD4BF"/>
    </marker>
    <marker id="arr-red" viewBox="0 0 10 8" refX="8.4" refY="4" markerWidth="5.4" markerHeight="4.2" orient="auto">
      <path d="M 0.5,0.8 L 9.0,4 L 0.5,7.2 L 2.2,4 Z" fill="#A62626"/>
    </marker>
    <pattern id="mini-pre-hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
      <line x1="0" y1="0" x2="0" y2="6" stroke="#A62626" stroke-opacity="0.28" stroke-width="1.0"/>
    </pattern>
    <style>
      .phase     {{ font-family: 'Nimbus Roman', 'Times New Roman', 'Liberation Serif', serif; font-size: 13.0px; font-weight: 700; fill: #1E293B; }}
      .badge-t   {{ font-family: 'Nimbus Roman', 'Times New Roman', 'Liberation Serif', serif; font-size: 11.4px; font-weight: 700; fill: #1E293B; }}
      .badge-tl  {{ font-family: 'Nimbus Roman', 'Times New Roman', 'Liberation Serif', serif; font-size: 11.4px; font-weight: 700; fill: #1F6E6C; }}
      .blk-h     {{ font-family: 'Nimbus Roman', 'Times New Roman', 'Liberation Serif', serif; font-size: 14.0px; font-weight: 700; fill: #111111; }}
      .blk-ht    {{ font-family: 'Nimbus Roman', 'Times New Roman', 'Liberation Serif', serif; font-size: 14.0px; font-weight: 700; fill: #1F6E6C; }}
      .blk-s     {{ font-family: 'Nimbus Roman', 'Times New Roman', 'Liberation Serif', serif; font-size: 12.6px; font-weight: 400; fill: #334155; }}
      .sig       {{ font-family: 'Nimbus Roman', 'Times New Roman', 'Liberation Serif', serif; font-size: 12.2px; font-weight: 700; fill: #1E293B; }}
      .sig-gry   {{ font-family: 'Nimbus Roman', 'Times New Roman', 'Liberation Serif', serif; font-size: 12.0px; font-weight: 400; fill: #475569; }}
      .sig-teal  {{ font-family: 'Nimbus Roman', 'Times New Roman', 'Liberation Serif', serif; font-size: 12.2px; font-weight: 700; fill: #1F6E6C; }}
      .sig-red   {{ font-family: 'Nimbus Roman', 'Times New Roman', 'Liberation Serif', serif; font-size: 12.2px; font-weight: 700; fill: #9B2226; }}
      .math      {{ font-family: 'Nimbus Roman', 'Times New Roman', 'Liberation Serif', serif; font-style: italic; font-weight: 400; }}
      .math-b    {{ font-family: 'Nimbus Roman', 'Times New Roman', 'Liberation Serif', serif; font-style: italic; font-weight: 700; }}
      .sub       {{ font-size: 74%; baseline-shift: sub; }}
      .sup       {{ font-size: 74%; baseline-shift: super; }}
    </style>
  </defs>

  <rect x="0" y="0" width="{SVG_W}" height="{SVG_H}" fill="#FFFFFF"/>

  <!-- Swimlane bands (clean alternating stripes, zero table vertical dividers) -->
  <rect x="8" y="30"  width="1016" height="90"  fill="#F8FAFC"/>
  <rect x="8" y="120" width="1016" height="114" fill="#FFFFFF"/>
  <rect x="8" y="234" width="1016" height="74"  fill="#F8FAFC"/>
  <rect x="8" y="308" width="1016" height="82"  fill="#FFFFFF"/>

  <line x1="8" y1="4"   x2="1024" y2="4"   stroke="#111111" stroke-width="1.5"/>
  <line x1="8" y1="30"  x2="1024" y2="30"  stroke="#111111" stroke-width="0.9"/>
  <line x1="8" y1="120" x2="1024" y2="120" stroke="#CBD5E1" stroke-width="0.8"/>
  <line x1="8" y1="234" x2="1024" y2="234" stroke="#CBD5E1" stroke-width="0.8"/>
  <line x1="8" y1="308" x2="1024" y2="308" stroke="#CBD5E1" stroke-width="0.8"/>
  <line x1="8" y1="390" x2="1024" y2="390" stroke="#111111" stroke-width="1.35"/>

  <!-- ======================================================================= -->
  <!-- TOP TASK SEQUENCE BREADCRUMB BAR                                        -->
  <!-- ======================================================================= -->
  <text x="115" y="21" text-anchor="middle" class="phase">1. Stage 0: 12 cm Handoff</text>
  <line x1="204" y1="17" x2="228" y2="17" stroke="#64748B" stroke-width="1.2" marker-end="url(#arr-gry)"/>
  <text x="358" y="21" text-anchor="middle" class="phase">2. VLA Pick (<tspan class="math">handoff_grasp</tspan>)</text>
  <line x1="472" y1="17" x2="496" y2="17" stroke="#64748B" stroke-width="1.2" marker-end="url(#arr-gry)"/>
  <text x="612" y="21" text-anchor="middle" class="phase">3. C++ 90° Lift &amp; Transit</text>
  <line x1="712" y1="17" x2="736" y2="17" stroke="#64748B" stroke-width="1.2" marker-end="url(#arr-gry)"/>
  <text x="878" y="21" text-anchor="middle" class="phase">4. VLA Insert + ② Release Gate</text>

  <!-- ======================================================================= -->
  <!-- ROW 1: OBSERVATIONS (P1/P2) -> BOX 1 (SMOLVLA) & BOX 2 (C++ TRANSIT)    -->
  <!-- ======================================================================= -->
  {p1_svg}
  {p2_svg}
  <text x="113" y="102" text-anchor="middle" class="sig-gry"><tspan class="math-b">q</tspan><tspan class="sub">t</tspan>, <tspan class="math">g</tspan><tspan class="sub">t</tspan>, prompt <tspan class="math">ℓ</tspan></text>
  <line x1="212" y1="64" x2="232" y2="64" stroke="#475569" stroke-width="1.3" marker-end="url(#arr-gry)"/>

  <!-- Box 1: SmolVLA Dual-Handoff Policy -->
  <rect x="234" y="36" width="448" height="78" rx="3" fill="#FFFFFF" stroke="#334155" stroke-width="1.15"/>
  <rect x="242" y="42" width="118" height="17" rx="2.5" fill="#F1F5F9" stroke="#94A3B8" stroke-width="0.8"/>
  <text x="301" y="54" text-anchor="middle" class="badge-t">Async VLA · replan /4</text>
  <text x="368" y="55" class="blk-h">SmolVLA Flow-Matching</text>
  <text x="246" y="76" class="blk-s">Frozen VLM + 100M expert (99.9 ms p50)</text>
  <text x="246" y="96" class="blk-s">Skills: <tspan class="math">handoff_grasp</tspan> &amp; <tspan class="math">handoff_insert</tspan> (<tspan class="math">H</tspan>=16, <tspan class="math">H</tspan><tspan class="sub">exec</tspan>=8)</text>

  <!-- Vector Inset inside Box 1: 16-Step Trajectory & Temporal Ensembling -->
  <rect x="540" y="42" width="134" height="66" rx="2" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="0.85"/>
  <rect x="541" y="43" width="66"  height="64" fill="#1F6E6C" fill-opacity="0.13"/>
  <line x1="607" y1="43" x2="607" y2="107" stroke="#1F6E6C" stroke-width="0.9" stroke-dasharray="3 2"/>
  <path d="M 544,96 C 564,93 582,66 607,59 C 630,55 648,53 670,51" fill="none" stroke="#94A3B8" stroke-width="1.2"/>
  <path d="M 549,99 C 568,90 586,70 612,62 C 634,58 652,55 671,54" fill="none" stroke="#64748B" stroke-width="1.4"/>
  <path d="M 544,100 C 564,87 584,72 607,61 C 631,54 651,50 671,49" fill="none" stroke="#1E293B" stroke-width="2.0"/>

  <!-- Box 2: C++ Handoff & 90-deg Lift/Transit Planner -->
  <rect x="702" y="36" width="316" height="78" rx="3" fill="#FFFFFF" stroke="#334155" stroke-width="1.15"/>
  <text x="860" y="57" text-anchor="middle" class="blk-h">C++ Handoff &amp; 90° Transit</text>
  <text x="860" y="78" text-anchor="middle" class="blk-s">Stage 0: 12 cm pickup handoff (PTP)</text>
  <text x="860" y="98" text-anchor="middle" class="blk-s">Jaw frozen → 90° lift → cell pre-insert</text>

  <!-- ALL motion trajectories converge DOWN into Box 3 Mandatory Guardrail Band ① -->
  <line x1="458" y1="114" x2="458" y2="134" stroke="#1E293B" stroke-width="1.5" marker-end="url(#arr-blk)"/>
  <text x="466" y="131" class="sig"><tspan class="math-b">A</tspan><tspan class="sub">t</tspan><tspan class="sup">ens</tspan> (Pick &amp; Insert)</text>

  <path d="M 744,114 L 744,126 L 600,126 L 600,134" fill="none" stroke="#1E293B" stroke-width="1.45" marker-end="url(#arr-blk)"/>
  <text x="676" y="122.5" text-anchor="middle" class="sig"><tspan class="math-b">Q</tspan><tspan class="sub">PTP</tspan> (Stage 0 &amp; Transit)</text>

  <!-- ======================================================================= -->
  <!-- ROW 2 (30 HZ): BOX 3 GUARDRAIL BAND ① + BOX 4 SIDE RELEASE GATE ②       -->
  <!-- ======================================================================= -->
  <!-- Box 3: Mandatory Horizontal Guardrail Band ① -->
  <rect x="180" y="136" width="590" height="92" rx="3" fill="#EDF7F6" stroke="#1F6E6C" stroke-width="1.4"/>
  <rect x="190" y="143" width="108" height="17" rx="2.5" fill="#FFFFFF" stroke="#1F6E6C" stroke-width="0.85"/>
  <text x="244" y="155" text-anchor="middle" class="badge-tl">30 Hz Supervisor</text>
  <text x="308" y="157" class="blk-ht">① Whole-Chunk Floor &amp; Kinematic Guardrail</text>
  <text x="192" y="180" class="blk-s">Extremal <tspan class="math">V</tspan>(<tspan class="math">g</tspan>) drop + camera <tspan class="math">z</tspan><tspan class="sub">C</tspan> across all phases</text>
  <text x="192" y="199" class="blk-s">Joint, speed &amp; corridor check · atomic chunk reject</text>
  <text x="192" y="218" class="sig-teal">→ Every VLA &amp; C++ chunk enters RT only via ①</text>

  <!-- Unframed Shared-Shader Clay Gripper Inset inside Box 3 -->
  <image x="{S1_X:.1f}" y="{S1_Y:.1f}" width="122" height="80" href="{s1_uri}" xlink:href="{s1_uri}"/>
  <line x1="638" y1="{z_line_y:.1f}" x2="756" y2="{z_line_y:.1f}" stroke="#1F6E6C" stroke-width="1.5" stroke-dasharray="4 2.5"/>
  <line x1="{lo_px:.1f}" y1="{lo_py:.1f}" x2="{lo_px:.1f}" y2="{z_line_y:.1f}" stroke="#A62626" stroke-width="1.4"/>
  {s1_dots}

  <!-- Box 4: Stage-2 Side Gate ② (Triggers at z_C <= 0.24 m, Gates Open Jaw ONLY) -->
  <rect x="796" y="136" width="222" height="92" rx="3" fill="#EDF7F6" stroke="#1F6E6C" stroke-width="1.35"/>
  <text x="804" y="156" class="blk-ht">② Tip–Rim Gate</text>
  <text x="804" y="176" class="blk-s">Trigger: <tspan class="math">z</tspan><tspan class="sub">C</tspan> ≤ 0.24 m</text>
  <text x="804" y="195" class="blk-s">Frame {{<tspan class="math">C</tspan>}} Huber fit</text>
  <text x="804" y="214" class="blk-s">Cancels <tspan class="math">ε</tspan><tspan class="sub">HE</tspan> (jaw only)</text>
  {s2_inset_svg}

  <!-- Single-step visual refine Δp_xy IK goes from ② into Guardrail ① (not bypassing!) -->
  <line x1="796" y1="180" x2="774" y2="180" stroke="#1F6E6C" stroke-width="1.35" stroke-dasharray="3 2" marker-end="url(#arr-teal)"/>

  <!-- Wrist RGB-D close-range trigger path into ② (from C++ transit/insert boundary) -->
  <line x1="907" y1="114" x2="907" y2="134" stroke="#475569" stroke-width="1.2" stroke-dasharray="3 2" marker-end="url(#arr-gry)"/>
  <text x="914" y="128" class="sig-gry">Insert <tspan class="math">D</tspan><tspan class="sub">t</tspan><tspan class="sup">wrist</tspan></text>

  <!-- Guarded trajectory -> Box 5 (500 Hz RT Core) -->
  <line x1="475" y1="228" x2="475" y2="250" stroke="#1F6E6C" stroke-width="1.6" marker-end="url(#arr-teal)"/>
  <text x="484" y="245" class="sig-teal">Accepted (<tspan class="math-b">q</tspan><tspan class="sub">d</tspan>, <tspan class="math-b">q̇</tspan><tspan class="sub">d</tspan>, <tspan class="math-b">q̈</tspan><tspan class="sub">d</tspan>)</text>

  <!-- Gate ② controls ONLY Open Jaw on Gripper in Box 6 -->
  <line x1="956" y1="228" x2="956" y2="250" stroke="#1F6E6C" stroke-width="1.6" marker-end="url(#arr-teal)"/>
  <text x="949" y="245" text-anchor="end" class="sig-teal">Pass → Open Jaw</text>

  <!-- ======================================================================= -->
  <!-- ROW 3 (500 HZ): BOX 5 RT CORE -> BOX 6 ARM & GRIPPER                    -->
  <!-- ======================================================================= -->
  <!-- Box 5: 500 Hz C++ RtLoopCore -->
  <rect x="180" y="252" width="590" height="48" rx="3" fill="#FFFFFF" stroke="#334155" stroke-width="1.15"/>
  <rect x="190" y="258" width="136" height="17" rx="2.5" fill="#F1F5F9" stroke="#94A3B8" stroke-width="0.8"/>
  <text x="258" y="270" text-anchor="middle" class="badge-t">500 Hz RT · 2.0 ms CAN</text>
  <text x="546" y="272" text-anchor="middle" class="blk-h">RtLoopCore: C² Quintic + RNEA &amp; MIT Impedance</text>
  <text x="475" y="291" text-anchor="middle" class="blk-s">Phase-sync stream (<tspan class="math-b">q</tspan><tspan class="sub">d</tspan>, <tspan class="math-b">q̇</tspan><tspan class="sub">d</tspan>, <tspan class="math-b">q̈</tspan><tspan class="sub">d</tspan>) · gravity + <tspan class="math">α</tspan><tspan class="sub">in</tspan>=0.80 inertial ff. + 120 g wrist payload</text>

  <!-- Arrow RT -> Robot -->
  <line x1="770" y1="276" x2="794" y2="276" stroke="#1E293B" stroke-width="1.5" marker-end="url(#arr-blk)"/>
  <text x="782" y="268" text-anchor="middle" class="sig"><tspan class="math-b">τ</tspan><tspan class="sub">cmd</tspan></text>

  <!-- Box 6: Robot Arm & Gripper -->
  <rect x="796" y="252" width="222" height="48" rx="3" fill="#FFFFFF" stroke="#334155" stroke-width="1.15"/>
  <text x="907" y="272" text-anchor="middle" class="blk-h">6-DoF RS Arm &amp; Gripper</text>
  <text x="907" y="291" text-anchor="middle" class="blk-s">90 mm impedance jaw · empty/slip monitor</text>

  <!-- ======================================================================= -->
  <!-- ROW 4: ③ OBSERVATION-POSE PARTIAL RETREAT + CLEAN FAULT ROUTING         -->
  <!-- ======================================================================= -->
  <!-- Reject x3 routes cleanly on LEFT gutter of ① (zero box crossing!) -->
  <path d="M 180,192 L 146,192 L 146,342 L 232,342" fill="none" stroke="#A62626" stroke-width="1.4" stroke-dasharray="3.5 2.2" marker-end="url(#arr-red)"/>
  <text x="140" y="274" text-anchor="end" class="sig-red">Reject ×3</text>

  <!-- Hardware faults (Empty grasp / target lost / slip / abort_no_release) from ② & Box 6 enter Box 7 cleanly -->
  <path d="M 806,228 L 806,243 L 783,243 L 783,344 L 774,344" fill="none" stroke="#A62626" stroke-width="1.3" stroke-dasharray="3.5 2.2"/>
  <path d="M 907,300 L 907,354 L 774,354" fill="none" stroke="#A62626" stroke-width="1.4" marker-end="url(#arr-red)"/>
  <rect x="788" y="328" width="226" height="22" rx="2" fill="#FFFFFF" fill-opacity="0.94"/>
  <text x="901" y="343" text-anchor="middle" class="sig-red">Empty grasp / target lost / abort_no_release</text>

  <!-- Box 7: ③ Observation-Pose Partial Retreat -->
  <rect x="234" y="320" width="538" height="62" rx="3" fill="#EDF7F6" stroke="#1F6E6C" stroke-width="1.35"/>
  <text x="246" y="340" class="blk-ht">③ Observation-Pose Partial Retreat (<tspan class="math">k</tspan><tspan class="sub">ret</tspan> ≤ <tspan class="math">K</tspan><tspan class="sub">max</tspan> = 2)</text>
  <text x="246" y="358" class="blk-s">Re-aim optical axis at anchor (<tspan class="math">d</tspan><tspan class="sub">obs</tspan>=0.30 m, <tspan class="math">θ</tspan>=25° @ <tspan class="math">r</tspan>=0.35 m; opt. global Δ<tspan class="math">q</tspan><tspan class="sub">1</tspan>)</text>
  <text x="246" y="375" class="blk-s">Hold jaw if carrying object · safe abort (<tspan class="math">ready</tspan>) only if <tspan class="math">k</tspan><tspan class="sub">ret</tspan> &gt; <tspan class="math">K</tspan><tspan class="sub">max</tspan></text>

  <!-- Minimal 2-Frustum Side-View Icon matching Fig. 3 geometry (pre at +x, ret re-aimed from -x) -->
  <rect x="656" y="325" width="108" height="52" rx="2" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="0.85"/>
  <line x1="662" y1="370" x2="758" y2="370" stroke="#334155" stroke-width="1.15"/>
  <!-- Teal obs.-pose retreat frustum (-x side -> wider ground reach) -->
  <polygon points="694,332 686,370 748,370" fill="#1F6E6C" fill-opacity="0.16" stroke="#1F6E6C" stroke-width="1.2"/>
  <!-- Red pregrasp frustum (+x side -> tilted left, hatched) -->
  <polygon points="722,350 692,370 721,370" fill="url(#mini-pre-hatch)" stroke="#A62626" stroke-width="1.1"/>
  <path d="M 720,347 Q 710,333 697,332" fill="none" stroke="#1F6E6C" stroke-width="1.2" marker-end="url(#arr-teal)"/>

  <!-- Clean return rail back to Stage 0 / 12 cm Re-handoff -->
  <path d="M 234,362 L 26,362 L 26,182 L 178,182" fill="none" stroke="#1F6E6C" stroke-width="1.5" marker-end="url(#arr-teal)"/>
  <rect x="34" y="349" width="136" height="16" fill="#FFFFFF"/>
  <text x="102" y="361" text-anchor="middle" class="sig-teal">Re-handoff (12 cm) → ①</text>
</svg>
"""
    return svg


def _export_pdf_and_png_via_chrome(svg_text: str, pdf_path: Path, png_path: Path) -> None:
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    pdftoppm = shutil.which("pdftoppm")
    if not chrome or not pdftoppm:
        raise RuntimeError("google-chrome and pdftoppm are required for vector PDF/PNG export")

    with tempfile.TemporaryDirectory(prefix="fig2_chrome_") as td:
        html_path = Path(td) / "fig2.html"
        html_doc = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8"/>
<style>
  @page {{ size: {PT_W}pt {PT_H}pt; margin: 0; }}
  html, body {{ margin: 0; padding: 0; width: {PT_W}pt; height: {PT_H}pt; overflow: hidden; background: #ffffff; }}
  svg {{ display: block; width: {PT_W}pt; height: {PT_H}pt; }}
</style>
</head>
<body>
{svg_text}
</body>
</html>"""
        html_path.write_text(html_doc, encoding="utf-8")
        subprocess.run(
            [
                chrome,
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                "--no-pdf-header-footer",
                f"--print-to-pdf={pdf_path}",
                html_path.as_uri(),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        subprocess.run(
            [pdftoppm, "-png", "-r", "360", "-singlefile", str(pdf_path), str(png_path.with_suffix(""))],
            check=True,
        )


def render_fig2(
    out_dir: Path = DEFAULT_OUT_DIR,
    *,
    urdf_path: Path = DEFAULT_URDF,
    hand_eye_path: Path = DEFAULT_HAND_EYE,
    intrinsics_path: Path = DEFAULT_INTRINSICS,
    manifest_path: Optional[Path] = DEFAULT_MANIFEST,
) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    svg_text = build_fig2_svg(
        urdf_path=urdf_path,
        hand_eye_path=hand_eye_path,
        intrinsics_path=intrinsics_path,
        manifest_path=manifest_path,
    )
    svg_path = out_dir / "fig2_architecture.svg"
    pdf_path = out_dir / "fig2_architecture.pdf"
    png_path = out_dir / "fig2_architecture.png"

    svg_path.write_text(svg_text, encoding="utf-8")
    _export_pdf_and_png_via_chrome(svg_text, pdf_path, png_path)
    return {"svg": svg_path, "pdf": pdf_path, "png": png_path}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    ap.add_argument("--hand-eye", type=Path, default=DEFAULT_HAND_EYE)
    ap.add_argument("--intrinsics", type=Path, default=DEFAULT_INTRINSICS)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    return ap


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    paths = render_fig2(
        args.out_dir,
        urdf_path=args.urdf,
        hand_eye_path=args.hand_eye,
        intrinsics_path=args.intrinsics,
        manifest_path=args.manifest,
    )
    print({k: str(v) for k, v in paths.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
