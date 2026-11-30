#!/usr/bin/env python3
"""Static two-viewpoint raw-FK + hand-eye overlap check (L5 calib/diagnostic)."""

from __future__ import annotations

import argparse
import http.server
import json
import math
from pathlib import Path
import select
import socketserver
import sys
import threading
import time
from typing import Any, Optional
import urllib.request

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
_CONTROL_PY = ROOT.parent / "reBotArm_control_py"
if _CONTROL_PY.is_dir() and str(_CONTROL_PY) not in sys.path:
    sys.path.insert(0, str(_CONTROL_PY))

from utils.base_frame_grasp import make_controller_ik_check  # noqa: E402
from utils.camera_utils import load_config, load_hand_eye  # noqa: E402
from utils.scene_3d import parse_scene_3d_config  # noqa: E402
from utils.scene_3d_nbv_core import (  # noqa: E402, F401
    OVERLAP_BIN_MAGIC,
    OVERLAP_HEADER_STRUCT,
    PT7_DTYPE,
    CapturedView,
    _build_synthetic_pair,
    _config_joint_offset_deg,
    _deg_array_to_rad,
    _estimate_trimmed_shift_mm,
    _fit_raw_table_plane,
    _get_robot_model,
    _load_view_input,
    _pack_pt7,
    _parse_joint_offset_deg,
    _plane_z_at,
    _print_joint_offset_compare,
    _report_metrics_flat,
    _save_view_npz,
    _stride_K,
    _symmetric_nn_stats,
    _uniform_downsample,
    build_raw_view,
    capture_static_view,
    compute_fk_tcp,
    evaluate_two_view_overlap,
    pack_views_binary,
    print_overlap_report,
    render_overlap_png,
    render_synthetic_boxes,
    save_overlap_session,
    wait_until_still,
)


class _ThreadingHttpServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


_OVERLAP_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>rebotRS 静止两视角红青叠图体检</title>
<style>
  :root {
    --bg:#0b1017; --panel:#121a24; --card:#182331; --line:#29394e;
    --fg:#e4edf7; --muted:#8ea3bd; --accent:#38bdf8;
    --ok:#22c55e; --warn:#f59e0b; --bad:#ef4444;
  }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--fg); height:100vh; display:flex; flex-direction:column;
         overflow:hidden; font-family:"Noto Sans SC",system-ui,sans-serif; font-size:13px; }
  header { height:42px; padding:0 14px; border-bottom:1px solid var(--line); background:#0f1620;
           display:flex; align-items:center; justify-content:space-between; gap:10px; }
  .pill { padding:2px 9px; border-radius:999px; font-size:11.5px; background:#1b2c40; color:var(--accent); border:1px solid #2b4768; }
  .pill.ok { background:#103320; color:var(--ok); border-color:#1f633d; }
  .pill.warn { background:#3b260b; color:var(--warn); border-color:#7c4d12; }
  .pill.bad { background:#3b1215; color:var(--bad); border-color:#7f2127; }
  main { flex:1; display:grid; grid-template-columns:230px 1fr 330px; min-height:0; }
  aside { background:var(--panel); border-right:1px solid var(--line); padding:10px; overflow-y:auto; display:flex; flex-direction:column; gap:10px; }
  aside.right { border-right:none; border-left:1px solid var(--line); }
  .sec { background:var(--card); border:1px solid var(--line); border-radius:8px; padding:9px 10px; }
  .sec-title { font-weight:700; font-size:12px; color:#b7cae0; margin:0 0 7px; display:flex; justify-content:space-between; align-items:center; }
  label.chk { display:flex; align-items:center; gap:7px; padding:3px 0; cursor:pointer; user-select:none; font-size:12.5px; }
  button { border:1px solid var(--line); background:#202d3f; color:var(--fg); padding:6px 10px; border-radius:6px; font-size:12px; cursor:pointer; }
  button:hover { border-color:var(--accent); background:#283950; }
  button.red { background:#7f1d1d; border-color:#ef4444; font-weight:600; }
  button.blue { background:#075985; border-color:#38bdf8; font-weight:600; }
  select { background:#0e141d; color:var(--fg); border:1px solid var(--line); border-radius:5px; padding:4px 6px; font-size:12px; width:100%; }
  input[type=range] { width:100%; accent-color:var(--accent); }
  .row { display:flex; gap:6px; flex-wrap:wrap; margin-top:6px; }
  .kv { display:grid; grid-template-columns:1fr auto; gap:4px 8px; font-size:12px; }
  .kv span.k { color:var(--muted); }
  .kv span.v { font-family:ui-monospace,monospace; }
  .vp { position:relative; background:#070b10; min-width:0; min-height:0; overflow:hidden; }
  canvas { position:absolute; inset:0; width:100%; height:100%; display:block; }
  .cam-bar { position:absolute; top:10px; left:10px; display:flex; gap:6px; z-index:5; flex-wrap:wrap; }
  .cam-bar button { background:rgba(18,26,36,0.86); }
  .legend { position:absolute; bottom:10px; left:10px; background:rgba(15,22,32,0.86); border:1px solid var(--line);
            border-radius:6px; padding:6px 10px; font-size:11.5px; color:var(--muted); pointer-events:none; }
  .verdict-box { padding:8px 10px; border-radius:7px; border:1px solid var(--line); background:#101721; font-size:12px; line-height:1.45; }
  .verdict-box.ok { border-color:#1f633d; background:#0d2818; color:#bbf7d0; }
  .verdict-box.warn { border-color:#7c4d12; background:#2b1b07; color:#fde68a; }
  .verdict-box.bad { border-color:#7f2127; background:#2c0d10; color:#fecaca; }
</style>
</head>
<body>
<header>
  <div style="display:flex;align-items:center;gap:10px;font-weight:700;">
    <span>rebotRS 静止两视角叠图体检（原始 FK(q) × T_hand_eye · 零桌面拉平美颜）</span>
    <span id="hdrVerdict" class="pill">等待抓拍</span>
    <span id="hdrLive" class="pill">--</span>
  </div>
  <div style="color:var(--muted);font-size:12px;">左键旋转 · 右键平移 · 滚轮缩放 · 仅看前景+顶视最容易辨别重影</div>
</header>
<main>
  <aside>
    <div class="sec">
      <div class="sec-title">显示模式与图层</div>
      <div style="margin-bottom:6px;">
        <div style="color:var(--muted);font-size:11px;margin-bottom:3px;">着色方式</div>
        <select id="cMode">
          <option value="add" selected>红青叠加 (重叠发光变白)</option>
          <option value="solid">红蓝实色对比</option>
          <option value="rgb">原始 RGB 真彩</option>
        </select>
      </div>
      <label class="chk"><input id="dV1" type="checkbox" checked /> 显示视角 1 (红)</label>
      <label class="chk"><input id="dV2" type="checkbox" checked /> 显示视角 2 (青/蓝)</label>
      <label class="chk"><input id="dBlink" type="checkbox" /> A/B 交替闪烁 (抓细微跳动)</label>
      <label class="chk"><input id="dFgOnly" type="checkbox" /> 仅看前景物体 (隐藏桌面)</label>
      <label class="chk"><input id="dPts" type="checkbox" checked /> 3D 点云</label>
      <label class="chk"><input id="dMesh" type="checkbox" /> 3D 表面网格</label>
      <label class="chk"><input id="dRob" type="checkbox" checked /> 机械臂与双视角红蓝相机盒</label>
      <label class="chk"><input id="dGrid" type="checkbox" checked /> 10cm 水平标尺网格 (Z=0)</label>
      <div style="display:flex;justify-content:space-between;margin-top:6px;font-size:11.5px;color:var(--muted);">
        <span>点云大小</span><span id="ptSzTxt">3.5 px</span>
      </div>
      <input id="ptSz" type="range" min="1.5" max="8.0" step="0.5" value="3.5" />
    </div>
    <div class="sec">
      <div class="sec-title">判读参考</div>
      <div style="font-size:12px;line-height:1.5;color:#cbd5e1;">
        <div><b style="color:#4ade80;">🟢 严丝合缝 (&lt;5mm)</b>：方块边缘发白重合，无明显红青双边，手眼正常。</div>
        <div style="margin-top:5px;"><b style="color:#f87171;">🔴 重影/双边 (&gt;8mm)</b>：同一物体出现红边+青边错开，或侧视桌面呈 X 形分叉。</div>
      </div>
    </div>
  </aside>

  <section class="vp" id="vpWrap">
    <canvas id="glCanvas"></canvas>
    <div class="cam-bar">
      <button onclick="setView('oblique')">斜俯视</button>
      <button onclick="setView('top')">顶视 XY (查水平重影)</button>
      <button onclick="setView('side')">侧视 (查桌面分叉)</button>
      <button onclick="focusObjects()">自动对准物体</button>
    </div>
    <div class="legend">红 = 视角 1 · 青/蓝 = 视角 2 · 重合 = 亮白 | 红框/蓝框 = 两视角原始相机位置 | 灰格 = 基座 Z=0 水平参考面</div>
  </section>

  <aside class="right">
    <div class="sec" id="ctrlSec">
      <div class="sec-title">抓拍控制 <span id="modeTag" class="pill">--</span></div>
      <div class="kv" style="margin-bottom:6px;">
        <span class="k">当前 J1 / 状态</span><span id="liveJ1" class="v">--</span>
        <span class="k">停稳检测</span><span id="liveStill" class="v">--</span>
      </div>
      <div class="row" id="liveBtns">
        <button class="red" onclick="sendAct('capture_1')">1. 抓拍视角 1 (红)</button>
        <button class="blue" onclick="sendAct('capture_2')">2. 抓拍视角 2 (蓝)</button>
        <button onclick="sendAct('clear')">清空重拍</button>
        <button onclick="sendAct('safe_exit')">安全退出 (Q)</button>
      </div>
    </div>

    <div class="sec">
      <div class="sec-title">体检结论</div>
      <div id="verdictBox" class="verdict-box">请先依次抓拍两个静止不同角度的画面（建议 J1 相差 25°~45°）。</div>
    </div>

    <div class="sec">
      <div class="sec-title">量化指标 (Raw FK × HandEye)</div>
      <div class="kv">
        <span class="k">视角差异 ΔJ1 / 基线</span><span id="mPose" class="v">--</span>
        <span class="k">视角1 原始桌倾角 / 抓拍Δq</span><span id="mV1" class="v">--</span>
        <span class="k">视角2 原始桌倾角 / 抓拍Δq</span><span id="mV2" class="v">--</span>
        <span class="k">两视角桌面法向夹角</span><span id="mAng" class="v">--</span>
        <span class="k">重叠区桌面高差 (中/最大)</span><span id="mTZ" class="v">--</span>
        <span class="k">前景物体 3D 错位 (中/P90)</span><span id="mFg3d" class="v">--</span>
        <span class="k">前景水平 XY 错位 (中/P90)</span><span id="mFgXY" class="v">--</span>
        <span class="k">前景垂直 Z 错位 (中位)</span><span id="mFgZ" class="v">--</span>
        <span class="k">ICP 刚体偏移 (ΔX,ΔY,ΔZ)</span><span id="mIcp" class="v">--</span>
        <span class="k">全场景中位 / P90 错位</span><span id="mScn" class="v">--</span>
      </div>
    </div>

    <div class="sec">
      <div class="sec-title">存档路径</div>
      <div id="saveDir" style="font-family:monospace;font-size:11px;color:var(--muted);word-break:break-all;">--</div>
    </div>
  </aside>
</main>
<script>
function mat4Persp(fov, asp, near, far) {
  const f = 1.0 / Math.tan(fov * 0.5), nf = 1.0 / (near - far);
  return new Float32Array([f/asp,0,0,0, 0,f,0,0, 0,0,(far+near)*nf,-1, 0,0,2*far*near*nf,0]);
}
function norm3(v) { const l = Math.hypot(v[0],v[1],v[2]) || 1; return [v[0]/l, v[1]/l, v[2]/l]; }
function cross3(a,b) { return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]; }
function dot3(a,b) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }
function mat4LookAt(eye, tgt, up) {
  const z = norm3([eye[0]-tgt[0], eye[1]-tgt[1], eye[2]-tgt[2]]);
  let x = cross3(up, z); if (Math.hypot(x[0],x[1],x[2]) < 1e-5) x = [0,1,0];
  x = norm3(x); const y = cross3(z, x);
  return new Float32Array([x[0],y[0],z[0],0, x[1],y[1],z[1],0, x[2],y[2],z[2],0, -dot3(x,eye),-dot3(y,eye),-dot3(z,eye),1]);
}
function mat4Mul(a,b) {
  const o = new Float32Array(16);
  for (let c=0;c<4;c++) for (let r=0;r<4;r++) o[c*4+r]=a[r]*b[c*4]+a[4+r]*b[c*4+1]+a[8+r]*b[c*4+2]+a[12+r]*b[c*4+3];
  return o;
}

const cam = { yaw: -2.45, pitch: 0.72, dist: 0.85, tgt: [0.42, -0.10, 0.04], drag: 0, lx: 0, ly: 0 };
const vpWrap = document.getElementById('vpWrap');
const glCanvas = document.getElementById('glCanvas');
glCanvas.addEventListener('contextmenu', e => e.preventDefault());
glCanvas.addEventListener('mousedown', e => { cam.drag = (e.button===2||e.shiftKey)?2:1; cam.lx=e.clientX; cam.ly=e.clientY; });
window.addEventListener('mouseup', () => { cam.drag = 0; });
window.addEventListener('mousemove', e => {
  if (!cam.drag) return;
  const dx = e.clientX - cam.lx, dy = e.clientY - cam.ly; cam.lx = e.clientX; cam.ly = e.clientY;
  if (cam.drag === 1) { cam.yaw -= dx * 0.007; cam.pitch = Math.max(-1.45, Math.min(1.52, cam.pitch + dy * 0.007)); }
  else {
    const fwd = [Math.cos(cam.yaw), Math.sin(cam.yaw), 0], right = [-Math.sin(cam.yaw), Math.cos(cam.yaw), 0];
    const s = cam.dist * 0.0018;
    cam.tgt[0] -= right[0]*dx*s - fwd[0]*dy*s; cam.tgt[1] -= right[1]*dx*s - fwd[1]*dy*s; cam.tgt[2] += dy*s*0.6;
  }
});
glCanvas.addEventListener('wheel', e => { e.preventDefault(); cam.dist = Math.max(0.15, Math.min(2.6, cam.dist*(1+e.deltaY*0.001))); }, {passive:false});
function setView(k) {
  if (k==='oblique') { cam.yaw=-2.45; cam.pitch=0.72; cam.dist=0.85; }
  else if (k==='top') { cam.yaw=Math.PI-0.001; cam.pitch=1.52; cam.dist=0.85; }
  else if (k==='side') { cam.yaw=-Math.PI/2; cam.pitch=0.10; cam.dist=0.85; }
}
function focusObjects() {
  if (stData && stData.focus_xyz) { cam.tgt = stData.focus_xyz.slice(); cam.dist = 0.55; }
}

const gl = glCanvas.getContext('webgl2', {antialias:true, alpha:false});
function makeProg(vs, fs) {
  const p = gl.createProgram();
  for (const [t, s] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
    const sh = gl.createShader(t); gl.shaderSource(sh, s); gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh));
    gl.attachShader(p, sh);
  }
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
  return p;
}

const ptProg = makeProg(
  `#version 300 es
   layout(location=0) in vec3 a_pos;
   layout(location=1) in vec3 a_rgb;
   layout(location=2) in float a_h;
   uniform mat4 u_mvp;
   uniform float u_size;
   out vec3 v_rgb;
   out float v_h;
   void main() {
     gl_Position = u_mvp * vec4(a_pos, 1.0);
     gl_PointSize = clamp(u_size * (0.65 / max(0.25, gl_Position.w)), 1.5, 11.0);
     v_rgb = a_rgb; v_h = a_h;
   }`,
  `#version 300 es
   precision mediump float;
   in vec3 v_rgb; in float v_h;
   uniform int u_cmode; // 0=add(red/cyan), 1=solid(red/blue), 2=rgb
   uniform int u_view_id; // 1 or 2
   uniform float u_fg_only;
   out vec4 o_col;
   void main() {
     if (u_fg_only > 0.5 && v_h < 0.012) discard;
     vec2 d = gl_PointCoord - 0.5;
     if (dot(d, d) > 0.25) discard;
     float fg = (v_h >= 0.012) ? 1.0 : 0.42;
     if (u_cmode == 2) { o_col = vec4(v_rgb, 1.0); return; }
     if (u_cmode == 0) {
       vec3 c = (u_view_id == 1) ? vec3(0.85, 0.05, 0.05) : vec3(0.05, 0.72, 0.88);
       o_col = vec4(c * fg, 1.0);
     } else {
       vec3 c = (u_view_id == 1) ? vec3(0.95, 0.25, 0.22) : vec3(0.22, 0.68, 0.98);
       o_col = vec4(c * (0.55 + 0.45 * fg), 1.0);
     }
   }`
);

const surfProg = makeProg(
  `#version 300 es
   layout(location=0) in vec3 a_pos;
   layout(location=1) in vec3 a_norm;
   layout(location=2) in vec3 a_rgb;
   uniform mat4 u_mvp;
   out vec3 v_norm; out vec3 v_rgb;
   void main() { v_norm = a_norm; v_rgb = a_rgb; gl_Position = u_mvp * vec4(a_pos, 1.0); }`,
  `#version 300 es
   precision mediump float;
   in vec3 v_norm; in vec3 v_rgb;
   uniform int u_cmode;
   uniform int u_view_id;
   out vec4 o_col;
   void main() {
     vec3 n = normalize(v_norm + vec3(1e-6));
     float light = 0.45 + 0.55 * max(dot(n, normalize(vec3(-0.35,-0.45,0.85))), 0.0);
     if (u_cmode == 2) { o_col = vec4(v_rgb * light, 0.85); return; }
     vec3 c = (u_view_id == 1) ? vec3(0.95, 0.22, 0.20) : vec3(0.15, 0.72, 0.98);
     o_col = vec4(c * light, (u_cmode == 0) ? 0.55 : 0.78);
   }`
);

const lineProg = makeProg(
  `#version 300 es
   layout(location=0) in vec3 a_pos;
   uniform mat4 u_mvp;
   void main() { gl_Position = u_mvp * vec4(a_pos, 1.0); }`,
  `#version 300 es
   precision mediump float;
   uniform vec4 u_col;
   out vec4 o_col;
   void main() { o_col = u_col; }`
);

const vboP1 = gl.createBuffer(), vboP2 = gl.createBuffer();
const vboMV1 = gl.createBuffer(), vboMI1 = gl.createBuffer();
const vboMV2 = gl.createBuffer(), vboMI2 = gl.createBuffer();
const vboLine = gl.createBuffer(), vboGrid = gl.createBuffer();
const gVerts = [];
for (let x=-0.8; x<=1.0001; x+=0.1) gVerts.push(x,-0.9,0, x,0.9,0);
for (let y=-0.9; y<=0.9001; y+=0.1) gVerts.push(-0.8,y,0, 1.0,y,0);
const gridArr = new Float32Array(gVerts);
gl.bindBuffer(gl.ARRAY_BUFFER, vboGrid); gl.bufferData(gl.ARRAY_BUFFER, gridArr, gl.STATIC_DRAW);

let binData = { p1:0, p2:0, mv1:0, mi1:0, mv2:0, mi2:0, lastSeq:-1 };
let stData = null;
let autoFocused = false;

function drawLines(arr, col4, mvp) {
  if (!arr || !arr.length) return;
  gl.useProgram(lineProg);
  gl.uniformMatrix4fv(gl.getUniformLocation(lineProg,'u_mvp'), false, mvp);
  gl.uniform4fv(gl.getUniformLocation(lineProg,'u_col'), col4);
  gl.bindBuffer(gl.ARRAY_BUFFER, vboLine);
  gl.bufferData(gl.ARRAY_BUFFER, arr instanceof Float32Array ? arr : new Float32Array(arr), gl.DYNAMIC_DRAW);
  gl.enableVertexAttribArray(0); gl.disableVertexAttribArray(1); gl.disableVertexAttribArray(2);
  gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
  gl.drawArrays(gl.LINES, 0, arr.length / 3);
}
function boxEdges(c) {
  if (!c || c.length !== 8) return [];
  const e = [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]];
  const o = []; for (const [a,b] of e) o.push(...c[a], ...c[b]); return o;
}

function drawPts(vbo, cnt, viewId, cmode, ptSz, fgOnly, mvp) {
  if (!cnt) return;
  gl.useProgram(ptProg);
  gl.uniformMatrix4fv(gl.getUniformLocation(ptProg,'u_mvp'), false, mvp);
  gl.uniform1f(gl.getUniformLocation(ptProg,'u_size'), ptSz);
  gl.uniform1i(gl.getUniformLocation(ptProg,'u_cmode'), cmode);
  gl.uniform1i(gl.getUniformLocation(ptProg,'u_view_id'), viewId);
  gl.uniform1f(gl.getUniformLocation(ptProg,'u_fg_only'), fgOnly ? 1.0 : 0.0);
  gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
  gl.enableVertexAttribArray(0); gl.enableVertexAttribArray(1); gl.enableVertexAttribArray(2);
  gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 28, 0);
  gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 28, 12);
  gl.vertexAttribPointer(2, 1, gl.FLOAT, false, 28, 24);
  gl.drawArrays(gl.POINTS, 0, cnt);
}

function drawSurf(vboV, vboI, ni, viewId, cmode, mvp) {
  if (!ni) return;
  gl.useProgram(surfProg);
  gl.uniformMatrix4fv(gl.getUniformLocation(surfProg,'u_mvp'), false, mvp);
  gl.uniform1i(gl.getUniformLocation(surfProg,'u_cmode'), cmode);
  gl.uniform1i(gl.getUniformLocation(surfProg,'u_view_id'), viewId);
  gl.bindBuffer(gl.ARRAY_BUFFER, vboV);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, vboI);
  gl.enableVertexAttribArray(0); gl.enableVertexAttribArray(1); gl.enableVertexAttribArray(2);
  gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 20, 0);
  gl.vertexAttribPointer(1, 3, gl.BYTE, true, 20, 12);
  gl.vertexAttribPointer(2, 3, gl.UNSIGNED_BYTE, true, 20, 16);
  gl.drawElements(gl.TRIANGLES, ni, gl.UNSIGNED_INT, 0);
  gl.disableVertexAttribArray(2);
}

function render(nowMs) {
  const rect = vpWrap.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const pw = Math.max(1, Math.round(rect.width * dpr)), ph = Math.max(1, Math.round(rect.height * dpr));
  if (glCanvas.width !== pw || glCanvas.height !== ph) { glCanvas.width = pw; glCanvas.height = ph; }
  gl.viewport(0, 0, pw, ph);
  gl.clearColor(0.025, 0.038, 0.055, 1.0);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  gl.enable(gl.DEPTH_TEST);
  gl.depthMask(true);

  const eye = [
    cam.tgt[0] + cam.dist * Math.cos(cam.pitch) * Math.cos(cam.yaw),
    cam.tgt[1] + cam.dist * Math.cos(cam.pitch) * Math.sin(cam.yaw),
    cam.tgt[2] + cam.dist * Math.sin(cam.pitch),
  ];
  const mvp = mat4Mul(mat4Persp(48*Math.PI/180, pw/ph, 0.02, 10.0), mat4LookAt(eye, cam.tgt, [0,0,1]));

  if (document.getElementById('dGrid').checked) {
    gl.useProgram(lineProg);
    gl.uniformMatrix4fv(gl.getUniformLocation(lineProg,'u_mvp'), false, mvp);
    gl.uniform4fv(gl.getUniformLocation(lineProg,'u_col'), [0.16,0.24,0.34,0.85]);
    gl.bindBuffer(gl.ARRAY_BUFFER, vboGrid);
    gl.enableVertexAttribArray(0); gl.disableVertexAttribArray(1); gl.disableVertexAttribArray(2);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    gl.drawArrays(gl.LINES, 0, gridArr.length/3);
    drawLines([0,0,0, 0.16,0,0], [0.95,0.25,0.25,1], mvp);
    drawLines([0,0,0, 0,0.16,0], [0.22,0.85,0.38,1], mvp);
    drawLines([0,0,0, 0,0,0.16], [0.25,0.65,0.98,1], mvp);
  }

  let show1 = document.getElementById('dV1').checked;
  let show2 = document.getElementById('dV2').checked;
  if (document.getElementById('dBlink').checked) {
    const phase = Math.floor(nowMs / 650) % 2;
    show1 = show1 && (phase === 0);
    show2 = show2 && (phase === 1);
  }
  const cmodeStr = document.getElementById('cMode').value;
  const cmode = cmodeStr === 'add' ? 0 : (cmodeStr === 'solid' ? 1 : 2);
  const fgOnly = document.getElementById('dFgOnly').checked;
  const ptSz = parseFloat(document.getElementById('ptSz').value) * dpr;

  gl.enable(gl.BLEND);
  if (document.getElementById('dMesh').checked) {
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    if (show1) drawSurf(vboMV1, vboMI1, binData.mi1, 1, cmode, mvp);
    if (show2) drawSurf(vboMV2, vboMI2, binData.mi2, 2, cmode, mvp);
  }
  if (document.getElementById('dPts').checked) {
    if (cmode === 0) {
      gl.blendFunc(gl.ONE, gl.ONE);
      gl.depthMask(false);
    } else {
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.depthMask(true);
    }
    if (show1) drawPts(vboP1, binData.p1, 1, cmode, ptSz, fgOnly, mvp);
    if (show2) drawPts(vboP2, binData.p2, 2, cmode, ptSz, fgOnly, mvp);
    gl.depthMask(true);
  }

  if (document.getElementById('dRob').checked && stData) {
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    const drawRob = (rb, colBox, colLink) => {
      if (!rb) return;
      if (rb.links && rb.links.length > 1) {
        const seg = [];
        for (let i=0;i<rb.links.length-1;i++) seg.push(...rb.links[i].xyz_m, ...rb.links[i+1].xyz_m);
        drawLines(seg, colLink, mvp);
      }
      if (rb.camera_box && rb.camera_box.corners_m) drawLines(boxEdges(rb.camera_box.corners_m), colBox, mvp);
      if (rb.frustum && rb.frustum.far_corners_m && rb.frustum.far_corners_m.length===4) {
        const o = rb.frustum.origin_xyz_m, fc = rb.frustum.far_corners_m;
        drawLines([...o,...fc[0],...o,...fc[1],...o,...fc[2],...o,...fc[3],
                   ...fc[0],...fc[1],...fc[1],...fc[2],...fc[2],...fc[3],...fc[3],...fc[0]],
                  [colBox[0],colBox[1],colBox[2],0.35], mvp);
      }
    };
    if (show1) drawRob(stData.robot1, [0.98,0.28,0.28,0.95], [0.95,0.55,0.55,0.8]);
    if (show2) drawRob(stData.robot2, [0.22,0.80,0.98,0.95], [0.55,0.85,0.98,0.8]);
  }
  requestAnimationFrame(render);
}

function parseViewsBin(buf) {
  if (!buf || buf.byteLength < 32) return;
  const dv = new DataView(buf);
  const magic = String.fromCharCode(dv.getUint8(0),dv.getUint8(1),dv.getUint8(2),dv.getUint8(3));
  if (magic !== 'TVO1') return;
  const nP1 = dv.getUint32(8,true), nP2 = dv.getUint32(12,true),
        nMV1 = dv.getUint32(16,true), nMI1 = dv.getUint32(20,true),
        nMV2 = dv.getUint32(24,true), nMI2 = dv.getUint32(28,true);
  let off = 32;
  const szP1 = nP1*28, szP2 = nP2*28, szMV1 = nMV1*20, szMI1 = nMI1*4, szMV2 = nMV2*20, szMI2 = nMI2*4;
  gl.bindBuffer(gl.ARRAY_BUFFER, vboP1); gl.bufferData(gl.ARRAY_BUFFER, buf.slice(off, off+szP1), gl.DYNAMIC_DRAW); off += szP1;
  gl.bindBuffer(gl.ARRAY_BUFFER, vboP2); gl.bufferData(gl.ARRAY_BUFFER, buf.slice(off, off+szP2), gl.DYNAMIC_DRAW); off += szP2;
  gl.bindBuffer(gl.ARRAY_BUFFER, vboMV1); gl.bufferData(gl.ARRAY_BUFFER, buf.slice(off, off+szMV1), gl.DYNAMIC_DRAW); off += szMV1;
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, vboMI1); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, buf.slice(off, off+szMI1), gl.DYNAMIC_DRAW); off += szMI1;
  gl.bindBuffer(gl.ARRAY_BUFFER, vboMV2); gl.bufferData(gl.ARRAY_BUFFER, buf.slice(off, off+szMV2), gl.DYNAMIC_DRAW); off += szMV2;
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, vboMI2); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, buf.slice(off, off+szMI2), gl.DYNAMIC_DRAW);
  binData.p1 = nP1; binData.p2 = nP2; binData.mv1 = nMV1; binData.mi1 = nMI1; binData.mv2 = nMV2; binData.mi2 = nMI2;
}

function updateUI(st) {
  stData = st;
  if (!autoFocused && st.has_v1 && st.has_v2 && st.focus_xyz) {
    cam.tgt = st.focus_xyz.slice();
    autoFocused = true;
  }
  if (!st.has_v1 && !st.has_v2) autoFocused = false;
  const live = st.live || {};
  document.getElementById('modeTag').textContent = live.mode || '--';
  document.getElementById('liveBtns').style.display = live.interactive ? 'flex' : 'none';
  document.getElementById('liveJ1').textContent = live.j1_deg != null ? `${live.j1_deg.toFixed(1)}°` : '离线回放';
  document.getElementById('liveStill').textContent = live.still_text || '--';
  const hp = document.getElementById('hdrLive');
  hp.textContent = `V1:${st.has_v1?'OK':'--'} | V2:${st.has_v2?'OK':'--'}`;

  const rep = st.report;
  const hv = document.getElementById('hdrVerdict');
  const vb = document.getElementById('verdictBox');
  if (!rep) {
    hv.className = 'pill'; hv.textContent = st.has_v1 ? '已拍视角 1，请拍视角 2' : '等待抓拍视角 1';
    vb.className = 'verdict-box';
    vb.textContent = live.status_msg || '请先在角度 1 停稳按 1，再换角度 2 停稳按 2。';
  } else {
    const c = rep.verdict_code;
    const cls = c === 'PASS' ? 'ok' : ((c === 'WARN' || c === 'TABLE_ONLY') ? 'warn' : 'bad');
    hv.className = 'pill ' + cls; hv.textContent = `${c}: ${rep.verdict_title}`;
    vb.className = 'verdict-box ' + cls;
    const warns = (rep.warnings && rep.warnings.length) ? ('<br>⚠ ' + rep.warnings.join('<br>⚠ ')) : '';
    vb.innerHTML = `<b>${rep.verdict_title}</b><br>${rep.verdict_detail}${warns}`;
    const pd = rep.pose_diff || {}, v1 = rep.view1 || {}, v2 = rep.view2 || {};
    const pc = rep.plane_consistency || {}, fg = rep.foreground_overlap || {}, icp = rep.icp_shift || {}, sc = rep.scene_overlap || {};
    document.getElementById('mPose').textContent = `${pd.j1_diff_deg ?? '--'}° / ${pd.cam_baseline_mm ?? '--'}mm`;
    const t1 = v1.plane_raw ? `${v1.plane_raw.raw_tilt_deg.toFixed(2)}°` : 'fail';
    const t2 = v2.plane_raw ? `${v2.plane_raw.raw_tilt_deg.toFixed(2)}°` : 'fail';
    document.getElementById('mV1').textContent = `${t1} / Δ${v1.dq_capture_deg ?? '--'}°`;
    document.getElementById('mV2').textContent = `${t2} / Δ${v2.dq_capture_deg ?? '--'}°`;
    document.getElementById('mAng').textContent = pc.normal_angle_deg != null ? `${pc.normal_angle_deg.toFixed(2)}°` : '--';
    document.getElementById('mTZ').textContent = pc.table_z_diff_center_mm != null ? `${pc.table_z_diff_center_mm.toFixed(1)} / ${(pc.table_z_max_diff_mm??0).toFixed(1)} mm` : '--';
    document.getElementById('mFg3d').textContent = fg.median_3d_mm != null ? `${fg.median_3d_mm.toFixed(1)} / ${fg.p90_3d_mm.toFixed(1)} mm (n=${fg.n_overlap})` : `无 (${fg.n_overlap ?? 0}点)`;
    document.getElementById('mFgXY').textContent = fg.median_xy_mm != null ? `${fg.median_xy_mm.toFixed(1)} / ${fg.p90_xy_mm.toFixed(1)} mm` : '--';
    document.getElementById('mFgZ').textContent = fg.median_z_mm != null ? `${fg.median_z_mm.toFixed(1)} mm` : '--';
    document.getElementById('mIcp').textContent = icp && icp.shift_xyz_mm ? `(${icp.shift_xyz_mm.join(', ')}) = ${icp.shift_norm_mm} mm` : '--';
    document.getElementById('mScn').textContent = sc.median_3d_mm != null ? `${sc.median_3d_mm.toFixed(1)} / ${sc.p90_3d_mm.toFixed(1)} mm` : '--';
  }
  document.getElementById('saveDir').textContent = st.out_dir || '--';
}

async function sendAct(action) {
  await fetch('/api/action', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({action}) }).catch(()=>{});
}
document.getElementById('ptSz').addEventListener('input', e => { document.getElementById('ptSzTxt').textContent = e.target.value + ' px'; });

let polling = false;
async function pollOnce() {
  if (polling) return; polling = true;
  try {
    const r = await fetch('/api/state', {cache:'no-store'});
    if (r.ok) {
      const st = await r.json();
      updateUI(st);
      if (st.seq !== binData.lastSeq) {
        binData.lastSeq = st.seq;
        const br = await fetch('/api/views.bin', {cache:'no-store'});
        if (br.ok) parseViewsBin(await br.arrayBuffer());
      }
    }
  } catch(_) {}
  polling = false;
}
setInterval(pollOnce, 150);
pollOnce();
requestAnimationFrame(render);
</script>
</body>
</html>
"""


class OverlapStateStore:
    """Thread-safe container shared between live capture loop and HTTP UI server."""

    def __init__(self, *, mode: str = "live", interactive: bool = True) -> None:
        self._lock = threading.Lock()
        self._seq = 0
        self.view1: Optional[CapturedView] = None
        self.view2: Optional[CapturedView] = None
        self.report: Optional[dict[str, Any]] = None
        self.out_dir: str = ""
        self.live: dict[str, Any] = {
            "mode": mode,
            "interactive": bool(interactive),
            "j1_deg": None,
            "still_text": "等待连接",
            "status_msg": "请先在角度 1 停稳按 1，再换角度 2 停稳按 2。",
        }
        self._actions: list[str] = []

    def push_action(self, action: str) -> None:
        with self._lock:
            self._actions.append(str(action))

    def pop_action(self) -> Optional[str]:
        with self._lock:
            return self._actions.pop(0) if self._actions else None

    def set_live(self, **kw: Any) -> None:
        with self._lock:
            self.live.update(kw)

    def set_views(
        self,
        view1: Optional[CapturedView],
        view2: Optional[CapturedView],
        report: Optional[dict[str, Any]],
        *,
        out_dir: str = "",
    ) -> None:
        with self._lock:
            self.view1 = view1
            self.view2 = view2
            self.report = report
            if out_dir:
                self.out_dir = out_dir
            self._seq += 1

    def snapshot(self) -> tuple[dict[str, Any], bytes]:
        with self._lock:
            focus = [0.42, -0.10, 0.04]
            fg_pts = [v.pts_fg for v in (self.view1, self.view2) if v is not None and len(v.pts_fg) > 0]
            if fg_pts:
                c = np.mean(np.vstack(fg_pts), axis=0)
                focus = [float(c[0]), float(c[1]), float(c[2])]
            state = {
                "seq": self._seq,
                "has_v1": self.view1 is not None,
                "has_v2": self.view2 is not None,
                "report": self.report,
                "out_dir": self.out_dir,
                "live": dict(self.live),
                "robot1": self.view1.robot_vis if self.view1 is not None else None,
                "robot2": self.view2.robot_vis if self.view2 is not None else None,
                "focus_xyz": focus,
            }
            pkt = pack_views_binary(self._seq, self.view1, self.view2)
            return state, pkt


class TwoViewOverlapServer:
    """Loopback WebGL2 HTTP server for static two-view overlap inspection."""

    def __init__(self, store: OverlapStateStore, host: str = "127.0.0.1", port: int = 8767) -> None:
        self._store = store
        self._host = str(host or "127.0.0.1")
        self._port = int(port)
        self._httpd: Optional[_ThreadingHttpServer] = None
        self._th: Optional[threading.Thread] = None

    @property
    def url(self) -> str:
        return f"http://{self._host}:{self._port}"

    def start(self) -> str:
        if self._httpd is not None:
            return self.url
        srv = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return

            def _send(self, code: int, ctype: str, data: bytes) -> None:
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:
                path = self.path.split("?", 1)[0]
                if path in ("/", "/index.html"):
                    self._send(200, "text/html; charset=utf-8", _OVERLAP_HTML.encode("utf-8"))
                elif path == "/api/state":
                    st, _ = srv._store.snapshot()
                    self._send(200, "application/json; charset=utf-8", json.dumps(st, ensure_ascii=False).encode("utf-8"))
                elif path == "/api/views.bin":
                    _, pkt = srv._store.snapshot()
                    self._send(200, "application/octet-stream", pkt)
                else:
                    self.send_error(404)

            def do_POST(self) -> None:
                if self.path.split("?", 1)[0] != "/api/action":
                    self.send_error(404)
                    return
                try:
                    n = int(self.headers.get("Content-Length") or 0)
                    body = json.loads(self.rfile.read(max(0, min(n, 4096))).decode("utf-8"))
                except Exception:
                    self._send(400, "application/json", b'{"ok":false}')
                    return
                act = str((body or {}).get("action") or "").strip()
                if act in ("capture_1", "capture_2", "clear", "safe_exit"):
                    srv._store.push_action(act)
                    self._send(200, "application/json", b'{"ok":true}')
                else:
                    self._send(400, "application/json", b'{"ok":false,"error":"unknown action"}')

        httpd = _ThreadingHttpServer((self._host, self._port), _Handler)
        self._port = int(httpd.server_address[1])
        self._httpd = httpd
        self._th = threading.Thread(
            target=httpd.serve_forever, kwargs={"poll_interval": 0.15},
            name="two-view-overlap-ui", daemon=True,
        )
        self._th.start()
        return self.url

    def close(self) -> None:
        httpd = self._httpd
        self._httpd = None
        if httpd is not None:
            try:
                httpd.shutdown()
                httpd.server_close()
            except Exception:
                pass
        th = self._th
        self._th = None
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=2.0)


def _run_selftest() -> int:
    import tempfile

    # Case 1: Exact hand-eye -> must PASS (< 3 mm, < 0.3 deg)
    v1_ok, v2_ok, rep_ok = _build_synthetic_pair(err_tilt_deg=0.0, err_shift_m=(0.0, 0.0, 0.0))
    assert rep_ok["verdict_code"] == "PASS", f"expected PASS, got {rep_ok}"
    assert rep_ok["foreground_overlap"]["median_3d_mm"] <= 3.0
    assert rep_ok["plane_consistency"]["normal_angle_deg"] <= 0.3

    # Case 2: Injected 3.5 deg + 14 mm hand-eye error -> must FAIL (> 8 mm / > 1.5 deg)
    v1_bad, v2_bad, rep_bad = _build_synthetic_pair(err_tilt_deg=3.5, err_shift_m=(0.012, -0.008, 0.0))
    assert rep_bad["verdict_code"] == "FAIL", f"expected FAIL, got {rep_bad}"
    assert rep_bad["foreground_overlap"]["median_3d_mm"] > 8.0

    # Save / reload / PNG / WebGL2 HTTP check
    with tempfile.TemporaryDirectory() as td:
        sdir = Path(td) / "sess"
        save_overlap_session(v1_ok, v2_ok, rep_ok, sdir)
        assert (sdir / "view1.npz").is_file()
        assert (sdir / "view2.npz").is_file()
        assert (sdir / "report.json").is_file()
        assert (sdir / "overlap_top_side.png").is_file()
        r1 = _load_view_input(sdir / "view1.npz", {}, None, apply_comp=False, label="view1", robot_model=_get_robot_model())
        r2 = _load_view_input(sdir / "view2.npz", {}, None, apply_comp=False, label="view2", robot_model=_get_robot_model())
        rep_re = evaluate_two_view_overlap(r1, r2)
        assert rep_re["verdict_code"] == "PASS"

        store = OverlapStateStore(mode="selftest", interactive=False)
        store.set_views(v1_ok, v2_ok, rep_ok, out_dir=str(sdir))
        srv = TwoViewOverlapServer(store, port=0)
        try:
            url = srv.start()
            with urllib.request.urlopen(f"{url}/", timeout=2.0) as r:
                assert r.status == 200 and b"TVO1" in r.read()
            with urllib.request.urlopen(f"{url}/api/state", timeout=2.0) as r:
                st = json.loads(r.read().decode("utf-8"))
                assert st["has_v1"] and st["has_v2"] and st["report"]["verdict_code"] == "PASS"
            with urllib.request.urlopen(f"{url}/api/views.bin", timeout=2.0) as r:
                b = r.read()
                assert b[:4] == OVERLAP_BIN_MAGIC and len(b) > 32
        finally:
            srv.close()

    print(
        f"[PASS] two_view_overlap selftest OK | "
        f"clean_med={rep_ok['foreground_overlap']['median_3d_mm']}mm ({rep_ok['verdict_code']}) | "
        f"bad_med={rep_bad['foreground_overlap']['median_3d_mm']}mm "
        f"dAng={rep_bad['plane_consistency']['normal_angle_deg']}deg ({rep_bad['verdict_code']})"
    )
    return 0


def _open_camera_with_args(cfg: dict[str, Any], args: argparse.Namespace) -> Any:
    from drivers.camera import make_camera

    cam_cfg = cfg.setdefault("camera", {})
    if args.cam_res:
        parts = str(args.cam_res).strip().lower().split("@")
        wh = parts[0].split("x")
        if len(wh) != 2 or len(parts) != 2:
            raise ValueError(f"--cam-res must be WxH@FPS, got {args.cam_res!r}")
        cw, ch, cfps = int(wh[0]), int(wh[1]), int(parts[1])
        cam_cfg["color_width"] = cw
        cam_cfg["color_height"] = ch
        cam_cfg["depth_width"] = cw
        cam_cfg["depth_height"] = ch
        cam_cfg["fps"] = cfps
    cam = make_camera(cfg)
    if hasattr(cam, "set_align_mode") and args.cam_align:
        cam.set_align_mode(args.cam_align)
    if hasattr(cam, "set_frame_sync"):
        cam.set_frame_sync(not args.no_cam_sync)
    if hasattr(cam, "set_depth_filters"):
        cam.set_depth_filters(not args.no_sdk_filters)
    cam.open()
    cam.warm_up(12)
    return cam


def _connect_robot(cfg: dict[str, Any]) -> tuple[Any, Any, Any]:
    from drivers.robot.grasp_driver import GraspDriver, ensure_rebot_sdk_in_syspath, selected_arm_config
    from reBotArm_control_py.actuator import RebotArm
    from reBotArm_control_py.controllers import RebotArmEndPose

    robot_cfg = cfg.get("robot") or {}
    ensure_rebot_sdk_in_syspath(robot_cfg.get("repo_root"))
    selected = selected_arm_config(robot_cfg.get("repo_root"))
    rebotarm = RebotArm()
    controller = RebotArmEndPose(rebotarm, arm_control_mode=selected.controller_mode)
    grasp_driver = GraspDriver(
        rebotarm,
        controller,
        gripper_config=robot_cfg.get("gripper"),
        repo_root=robot_cfg.get("repo_root"),
        motion_config=robot_cfg.get("motion_smoothing"),
        monitor_config=(cfg.get("estop") or {}).get("monitor"),
        trace_config=robot_cfg.get("motion_trace"),
        friction_ff=robot_cfg.get("friction_ff"),
        inertia_ff=robot_cfg.get("inertia_ff"),
        payload=robot_cfg.get("payload"),
        deep_check_config=robot_cfg.get("deep_check"),
    )
    grasp_driver.start()
    return rebotarm, controller, grasp_driver


def _run_live(cfg: dict[str, Any], args: argparse.Namespace) -> int:
    from scripts.calib.verify_handeye import rotate_poses_about_base
    from utils.estop import EStopAbort, check_active as _estop_check, get_active as _estop_get, install as _estop_install
    from utils.grasp_flow import _read_arm_joint_positions
    from utils.safe_exit import _move_ready, safe_exit, wait_teach_handover
    from utils.teach_flow import _create_free_j1_teach_lock, _stiffen_teach_lock

    robot_cfg = cfg.get("robot") or {}
    ready_cfg = robot_cfg.get(
        "ready_pose",
        {"x": 0.271892, "y": -0.126785, "z": 0.30, "roll": 0.0, "pitch": 0.7, "yaw": -0.436332313, "duration": 2.0},
    )
    grasp_cfg = ((cfg.get("grasp_pipeline") or {}).get("grasp") or {})
    cam_type = str((cfg.get("camera") or {}).get("type", "orbbec_gemini2"))
    if args.hand_eye:
        he_path = Path(args.hand_eye)
        if not he_path.is_absolute():
            he_path = ROOT / he_path
        T_hand_eye = np.load(str(he_path), allow_pickle=False)["T_result"].astype(np.float64)
    else:
        T_hand_eye, _ = load_hand_eye(ROOT, cam_type)
    if T_hand_eye is None:
        print(f"[Error] 未找到手眼标定文件 (camera={cam_type})", file=sys.stderr)
        return 2

    apply_comp = not args.no_comp
    rm = _get_robot_model()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_dir = ROOT / "Log" / "handeye_overlap" / stamp

    # 视觉软零偏（默认关）：--joint-offset-deg 优先，否则读
    # calibration.hand_eye_joint_offset_deg；非法值在打开相机/上电前 fail-closed。
    # 仅作用于视觉坐标链 FK(q6+offset)@T_hand_eye，绝不写电机零点。
    try:
        if getattr(args, "joint_offset_deg", None):
            offset_deg_live = _parse_joint_offset_deg(args.joint_offset_deg)
        else:
            offset_deg_live = _config_joint_offset_deg(cfg)
    except Exception as exc:
        print(f"[Overlap][Error] joint offset 配置非法: {exc}", file=sys.stderr)
        return 2
    joint_offset_rad = _deg_array_to_rad(offset_deg_live)
    if joint_offset_rad is not None:
        print(f"[Overlap] 视觉软零偏已启用 offset_deg={offset_deg_live.tolist()}（仅视觉坐标链）")

    # 20261130-02 T1: 前景工作区裁剪（--no-ws-crop 回退旧全场景口径）。
    ws_crop = not bool(getattr(args, "no_ws_crop", False))
    _s3d = parse_scene_3d_config(cfg)
    ws_xy = (tuple(_s3d.workspace_x_m), tuple(_s3d.workspace_y_m)) if ws_crop else None

    cam = _open_camera_with_args(cfg, args)
    store = OverlapStateStore(mode=("auto" if args.auto else "free-j1"), interactive=(not args.auto))
    srv = TwoViewOverlapServer(store, port=int(args.port))
    rebotarm = controller = grasp_driver = None
    session = estop_hotkeys = None
    view1: Optional[CapturedView] = None
    view2: Optional[CapturedView] = None
    keep_server_after_exit = False
    window_name = "Two-View Static Overlap (1=Red  2=Blue  C=Clear  Q=Quit)"

    try:
        url = srv.start()
        print(f"[Overlap] WebGL2 3D 叠图查看器已启动: {url}")
        rebotarm, controller, grasp_driver = _connect_robot(cfg)
        if not args.no_estop:
            _, estop_hotkeys = _estop_install(cfg.get("estop"), controller, grasp_driver, ROOT)

        print("[Overlap] 移动至 ready 位姿...")
        _move_ready(controller, ready_cfg)
        _estop_check()

        def _read_q() -> np.ndarray:
            return _read_arm_joint_positions(controller)

        if args.auto:
            base_pose = (
                float(ready_cfg["x"]), float(ready_cfg["y"]), float(ready_cfg["z"]),
                float(ready_cfg.get("roll", 0.0)), float(ready_cfg.get("pitch", 0.7)), float(ready_cfg.get("yaw", 0.0)),
            )
            half_d = abs(float(args.auto_delta_deg)) * 0.5
            p1 = rotate_poses_about_base([base_pose], math.radians(-half_d))[0]
            p2 = rotate_poses_about_base([base_pose], math.radians(+half_d))[0]
            ik_chk = make_controller_ik_check(controller)
            q_seed = _read_q()
            for idx, pose in enumerate((p1, p2), start=1):
                from utils.transforms import pose6d_to_mat4
                q_sol = ik_chk(pose6d_to_mat4(*pose), q_seed)
                if q_sol is None:
                    print(f"[Error] --auto 视角 {idx} IK 不可达或关节余量不足，拒绝运动", file=sys.stderr)
                    return 2
                q_seed = np.asarray(q_sol, dtype=np.float64)

            dur = max(1.8, float(ready_cfg.get("duration", 2.0)))
            print(f"[Auto] 移动至视角 1 (ΔJ1={-half_d:+.1f}°)...")
            if not controller.move_to_traj(*p1, duration=dur):
                print("[Error] 视角 1 运动执行失败", file=sys.stderr)
                return 2
            time.sleep(dur + 0.8)
            view1 = capture_static_view(
                cam, _read_q, T_hand_eye, cfg, label="view1",
                apply_comp=apply_comp, robot_model=rm, abort_check=_estop_check,
                joint_offset_rad=joint_offset_rad,
                crop_fg_to_workspace=ws_crop,
            )
            store.set_views(view1, None, None)

            print(f"[Auto] 移动至视角 2 (ΔJ1={+half_d:+.1f}°)...")
            if not controller.move_to_traj(*p2, duration=dur):
                print("[Error] 视角 2 运动执行失败", file=sys.stderr)
                return 2
            time.sleep(dur + 0.8)
            view2 = capture_static_view(
                cam, _read_q, T_hand_eye, cfg, label="view2",
                apply_comp=apply_comp, robot_model=rm, abort_check=_estop_check,
                joint_offset_rad=joint_offset_rad,
                crop_fg_to_workspace=ws_crop,
            )
            if view1 is not None and view2 is not None:
                report = evaluate_two_view_overlap(view1, view2, workspace_xy=ws_xy)
                save_overlap_session(view1, view2, report, out_dir)
                store.set_views(view1, view2, report, out_dir=str(out_dir))
                print_overlap_report(report, out_dir)
                keep_server_after_exit = not args.no_serve
            return 0

        # Default interactive --free-j1 mode
        session = _create_free_j1_teach_lock(
            controller, grasp_driver, grasp_cfg, timeout_s=600.0, log=print,
        )
        grasp_driver.attach_teach_lock(session)
        session.request_begin()
        print("[Overlap] J1 已放柔 (J2-J6 保持刚性，无断电切换)。")
        print("[Overlap] 操作步骤：")
        print("  1. 轻推 J1 到第 1 个角度（让桌面物体进入画面），松手停稳后按 [1]（或网页按钮）拍红色视角；")
        print("  2. 再轻推 J1 转动 25°~45° 到第 2 个角度（同一物体仍在画面），松手停稳后按 [2] 拍青蓝视角；")
        print(f"  3. 打开浏览器查看 3D 叠图: {url} ；检查完毕按 [Q] 或 [Esc] 安全退出。")

        if not args.headless:
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

        q_hist: list[tuple[float, np.ndarray]] = []
        last_report: Optional[dict[str, Any]] = None

        live_cam_fn = getattr(cam, "get_latest_frame", None) or cam.get_frame
        while True:
            _estop_check()
            bgr, _depth = live_cam_fn()
            q_now = _read_q()
            now = time.monotonic()
            q_hist.append((now, q_now))
            q_hist = [(t, qi) for (t, qi) in q_hist if now - t <= 0.43]
            span_deg = 99.0
            if len(q_hist) >= 4 and (q_hist[-1][0] - q_hist[0][0]) >= 0.32:
                qs = np.stack([qi for _, qi in q_hist], axis=0)
                span_deg = float(np.degrees(np.max(qs.max(axis=0) - qs.min(axis=0))))
            is_still = span_deg <= 0.08
            j1_deg = math.degrees(float(q_now[0]))
            store.set_live(
                j1_deg=j1_deg,
                still_text=(f"STILL OK ({span_deg:.3f}°)" if is_still else f"MOVING ({span_deg:.2f}°)"),
            )

            action = store.pop_action()
            if action is None and sys.stdin is not None and sys.stdin.isatty():
                try:
                    if select.select([sys.stdin], [], [], 0.0)[0]:
                        cmd = sys.stdin.readline().strip().lower()
                        if cmd == "1":
                            action = "capture_1"
                        elif cmd == "2":
                            action = "capture_2"
                        elif cmd == "c":
                            action = "clear"
                        elif cmd in ("q", "quit", "exit"):
                            action = "safe_exit"
                except Exception:
                    pass

            if not args.headless:
                disp = bgr.copy() if bgr is not None else np.zeros((480, 848, 3), dtype=np.uint8)
                still_col = (80, 235, 110) if is_still else (40, 180, 255)
                lines = [
                    (f"J1={j1_deg:+.1f} deg | {'STILL OK' if is_still else 'MOVING'} ({span_deg:.2f} deg)", still_col),
                    (f"V1(Red)={'OK' if view1 else '--'}  V2(Cyan)={'OK' if view2 else '--'}  "
                     + (f"[{last_report['verdict_code']}]" if last_report else ""), (230, 240, 250)),
                    ("Keys: 1=Capture V1(Red)  2=Capture V2(Cyan)  C=Clear  Q/Esc=SafeExit", (180, 210, 235)),
                ]
                for idx_l, (txt, col) in enumerate(lines):
                    y_l = 28 + idx_l * 28
                    cv2.putText(disp, txt, (12, y_l), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 4, cv2.LINE_AA)
                    cv2.putText(disp, txt, (12, y_l), cv2.FONT_HERSHEY_SIMPLEX, 0.62, col, 2, cv2.LINE_AA)
                cv2.imshow(window_name, disp)
                key = cv2.waitKey(15) & 0xFF
                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    action = "safe_exit"
                elif key == 49:  # '1'
                    action = "capture_1"
                elif key == 50:  # '2'
                    action = "capture_2"
                elif key in (ord("c"), ord("C")):
                    action = "clear"
                elif key in (ord("q"), ord("Q"), 27):
                    action = "safe_exit"
            else:
                time.sleep(0.02)

            if action == "safe_exit":
                if args.serve_after and view1 is not None and view2 is not None:
                    keep_server_after_exit = True
                break
            if action == "clear":
                view1 = None
                view2 = None
                last_report = None
                store.set_views(None, None, None)
                print("[Overlap] 已清空两视角缓存，可重新拍 1 / 2。")
                continue
            if action in ("capture_1", "capture_2"):
                v_new = capture_static_view(
                    cam, _read_q, T_hand_eye, cfg,
                    label=("view1" if action == "capture_1" else "view2"),
                    apply_comp=apply_comp, robot_model=rm, abort_check=_estop_check,
                    joint_offset_rad=joint_offset_rad,
                    crop_fg_to_workspace=ws_crop,
                )
                if v_new is not None:
                    if action == "capture_1":
                        view1 = v_new
                    else:
                        view2 = v_new
                    if view1 is not None and view2 is not None:
                        last_report = evaluate_two_view_overlap(view1, view2, workspace_xy=ws_xy)
                        save_overlap_session(view1, view2, last_report, out_dir)
                        store.set_views(view1, view2, last_report, out_dir=str(out_dir))
                        print_overlap_report(last_report, out_dir)
                        print(f"[Overlap] 已刷新 WebGL2 3D 查看器: {url} （可继续改角度重拍 1/2，或按 Q 安全退出）")
                    else:
                        store.set_views(view1, view2, None)
                        print("[Overlap] 已抓拍视角 1，请换角度 (+25°~45°) 停稳后按 2。")

        return 0
    except EStopAbort:
        print("[Overlap][E-STOP] 触发急停，保持当前姿态退出")
        return 2
    except KeyboardInterrupt:
        print("\n[Overlap] 收到中断，准备安全退出...")
        return 0
    finally:
        if session is not None:
            try:
                _stiffen_teach_lock(session, controller, grasp_driver)
            except Exception:
                pass
            wait_teach_handover(session, grasp_driver, controller)
        es = _estop_get()
        if controller is not None and getattr(controller, "_running", False):
            try:
                safe_exit(controller, grasp_driver, ready_cfg, es, cfg)
            except Exception as exc:
                print(f"[Exit][WARN] {exc}")
        elif rebotarm is not None and (es is None or not getattr(es, "latched", False)):
            try:
                rebotarm.disconnect()
            except Exception:
                pass
        if estop_hotkeys is not None:
            try:
                estop_hotkeys.stop()
            except Exception:
                pass
        try:
            cam.close()
        except Exception:
            pass
        if not args.headless:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass

        if (out_dir / "report.json").is_file():
            print(f"[Overlap] 后续可零硬件离线复看: python scripts/calib/two_view_overlap.py --replay Log/handeye_overlap/{stamp}")
        if keep_server_after_exit:
            print(f"[Overlap] 机械臂已安全断开；WebGL2 3D 查看器继续运行: {srv.url} （按 Ctrl+C 关闭）")
            try:
                while True:
                    time.sleep(0.5)
            except KeyboardInterrupt:
                pass
        srv.close()


def _run_replay(cfg: dict[str, Any], args: argparse.Namespace) -> int:
    rm = _get_robot_model()
    T_he_override = None
    if args.hand_eye:
        he_path = Path(args.hand_eye)
        if not he_path.is_absolute():
            he_path = ROOT / he_path
        T_he_override = np.load(str(he_path), allow_pickle=False)["T_result"].astype(np.float64)

    # 视觉软零偏软补偿对比（默认关）：--joint-offset-deg j1..j6（deg）。
    # 非法输入在任何 IO 前 fail-closed。
    offset_deg: Optional[np.ndarray] = None
    if getattr(args, "joint_offset_deg", None):
        try:
            offset_deg = _parse_joint_offset_deg(args.joint_offset_deg)
        except Exception as exc:
            print(f"[Overlap][Error] --joint-offset-deg 非法: {exc}", file=sys.stderr)
            return 2
    offset_rad = _deg_array_to_rad(offset_deg)

    if args.replay:
        rdir = Path(args.replay)
        if not rdir.is_absolute():
            rdir = ROOT / rdir
        p1, p2 = rdir / "view1.npz", rdir / "view2.npz"
        out_dir = rdir
    else:
        p1 = Path(args.view1)
        p2 = Path(args.view2)
        if not p1.is_absolute():
            p1 = ROOT / p1
        if not p2.is_absolute():
            p2 = ROOT / p2
        out_dir = ROOT / "Log" / "handeye_overlap" / f"replay_{time.strftime('%Y%m%d-%H%M%S')}"

    apply_comp = not args.no_comp
    # 20261130-02 T1: 前景工作区裁剪（--no-ws-crop 回退旧全场景口径）。
    ws_crop = not bool(getattr(args, "no_ws_crop", False))
    _s3d = parse_scene_3d_config(cfg)
    ws_xy = (tuple(_s3d.workspace_x_m), tuple(_s3d.workspace_y_m)) if ws_crop else None
    v1 = _load_view_input(p1, cfg, T_he_override, apply_comp=apply_comp, label="view1",
                          robot_model=rm, crop_fg_to_workspace=ws_crop)
    v2 = _load_view_input(p2, cfg, T_he_override, apply_comp=apply_comp, label="view2",
                          robot_model=rm, crop_fg_to_workspace=ws_crop)
    report = evaluate_two_view_overlap(v1, v2, workspace_xy=ws_xy)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    render_overlap_png(v1, v2, report, out_dir / "overlap_top_side.png")
    print_overlap_report(report, out_dir)

    if offset_rad is not None:
        # 补偿前后对比：同一对视角用 FK(q6+offset) @ T_hand_eye 重算。
        v1c = _load_view_input(
            p1, cfg, T_he_override, apply_comp=apply_comp, label="view1",
            robot_model=rm, joint_offset_rad=offset_rad,
            crop_fg_to_workspace=ws_crop,
        )
        v2c = _load_view_input(
            p2, cfg, T_he_override, apply_comp=apply_comp, label="view2",
            robot_model=rm, joint_offset_rad=offset_rad,
            crop_fg_to_workspace=ws_crop,
        )
        rep_c = evaluate_two_view_overlap(v1c, v2c, workspace_xy=ws_xy)
        (out_dir / "report_joint_offset.json").write_text(
            json.dumps(rep_c, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        render_overlap_png(v1c, v2c, rep_c, out_dir / "overlap_joint_offset.png")
        _print_joint_offset_compare(report, rep_c, offset_deg, out_dir)
        v1, v2, report = v1c, v2c, rep_c

    if args.no_serve:
        return 0
    store = OverlapStateStore(mode="replay", interactive=False)
    store.set_views(v1, v2, report, out_dir=str(out_dir))
    srv = TwoViewOverlapServer(store, port=int(args.port))
    try:
        url = srv.start()
        print(f"[Overlap] 离线回放 3D 查看器已就绪: {url} （按 Ctrl+C 退出）")
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n[Overlap] 已退出。")
        return 0
    finally:
        srv.close()


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Static two-view raw FK*HandEye overlap diagnostic")
    ap.add_argument("--config", default="config/default.yaml", help="YAML config path relative to DevArm-Grasp")
    ap.add_argument("--port", type=int, default=8767, help="Loopback WebGL2 HTTP port (default 8767)")
    ap.add_argument("--auto", action="store_true", help="Hands-free automatic two-angle J1 capture")
    ap.add_argument("--auto-delta-deg", type=float, default=30.0, help="Total J1 delta in --auto mode (deg, default 30)")
    ap.add_argument("--headless", action="store_true", help="Disable OpenCV preview window (use Web UI / terminal keys)")
    ap.add_argument("--cam-res", default="848x480@60", help="Camera WxH@FPS (default 848x480@60)")
    ap.add_argument("--cam-align", default="hw", choices=("hw", "sw", "auto"), help="D2C align mode (default hw)")
    ap.add_argument("--no-cam-sync", action="store_true", help="Disable Orbbec frame_sync")
    ap.add_argument("--no-sdk-filters", action="store_true", help="Disable Orbbec SDK depth filter chain")
    ap.add_argument("--hand-eye", default=None, help="Optional override hand_eye.npz path")
    ap.add_argument("--joint-offset-deg", default=None, metavar="J1,J2,J3,J4,J5,J6",
                    help="视觉软零偏软补偿（deg，默认关=不传则全0）；--replay 下与 --hand-eye 联用打印补偿前后对比")
    ap.add_argument("--no-comp", action="store_true", help="Ignore hand_eye_compensation_m from YAML")
    ap.add_argument("--no-ws-crop", action="store_true",
                    help="20261130-02 T1 回退开关：前景统计/桌面采样不裁 scene_3d 工作区（旧全场景口径）")
    ap.add_argument("--no-estop", action="store_true", help="Disable Ctrl+Space global e-stop")
    ap.add_argument("--replay", default=None, metavar="DIR", help="Offline replay Log/handeye_overlap/<stamp>")
    ap.add_argument("--view1", default=None, help="Offline view1 (.npz or Log/stop/* dir)")
    ap.add_argument("--view2", default=None, help="Offline view2 (.npz or Log/stop/* dir)")
    ap.add_argument("--no-serve", action="store_true", help="Print report + save PNG and exit without starting web server")
    ap.add_argument("--serve-after", action="store_true", help="Keep WebGL2 viewer open after safe-exiting the arm")
    ap.add_argument("--selftest", action="store_true", help="Run zero-hardware self-test and exit")
    return ap


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.selftest:
        return _run_selftest()
    if bool(args.view1) ^ bool(args.view2):
        raise SystemExit("require both --view1 and --view2 together")
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = ROOT / cfg_path
    cfg = load_config(cfg_path) if cfg_path.is_file() else {}
    if args.replay or (args.view1 and args.view2):
        return _run_replay(cfg, args)
    return _run_live(cfg, args)


if __name__ == "__main__":
    raise SystemExit(main())
