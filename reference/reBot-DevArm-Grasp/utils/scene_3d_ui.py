"""L4 local WebGL2 RViz-style 3D scene modeling viewer server (20261128-05 Rev.1).

Zero external web dependencies (pure Python stdlib ``http.server`` +
self-contained HTML5 / WebGL2 client) bound strictly to ``127.0.0.1``.

Exposes read-only endpoints for the 3D scene snapshot & binary streams plus
runtime option / calibration actions on ``Scene3DWorker`` without touching
any motor, grasp planner, or control loop.
"""

from __future__ import annotations

import http.server
import json
import secrets
import socketserver
import struct
import threading
from typing import Any, Optional

import cv2
import numpy as np

try:
    from .scene_3d import (
        BIN_MAGIC, Scene3DSnapshot, Scene3DWorker,
        empty_mesh_packet, pack_scene_binary,
    )
except ImportError:  # pragma: no cover - flat import when utils/ is on sys.path
    from scene_3d import (
        BIN_MAGIC, Scene3DSnapshot, Scene3DWorker,
        empty_mesh_packet, pack_scene_binary,
    )


_TEXTURED_MESH_HEADER = struct.Struct('<4sI12f')


def _pack_textured_mesh(snap: Optional[Scene3DSnapshot]) -> bytes:
    mesh = snap.mesh_packet if snap is not None and snap.mesh_packet else empty_mesh_packet(
        snap.seq if snap is not None else 0
    )
    projection = (0.0,) * 12
    png = b''
    if snap is not None and snap.mesh_rgb_source is not None:
        color, p = snap.mesh_rgb_source
        try:
            ok, encoded = cv2.imencode('.png', color, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        except cv2.error:
            ok = False
        if ok:
            projection = p.ravel()
            png = encoded.tobytes()
    return _TEXTURED_MESH_HEADER.pack(b'TXM1', len(mesh), *projection) + mesh + png


class _ThreadingHttpServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


_HTML_PAGE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>rebotRS 实时 3D 桌面建模与 RViz 查看器</title>
<style>
  :root {
    --bg: #0c1118; --panel: #131b26; --card: #182230; --line: #273549;
    --fg: #e2ecf7; --muted: #8ea3bd; --accent: #38bdf8;
    --ok: #22c55e; --warn: #f59e0b; --danger: #ef4444; --cyan: #22d3ee;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; background: var(--bg); color: var(--fg); height: 100vh;
    display: flex; flex-direction: column; overflow: hidden;
    font-family: "Noto Sans SC", system-ui, -apple-system, sans-serif; font-size: 13px;
  }
  header {
    height: 40px; padding: 0 14px; border-bottom: 1px solid var(--line);
    background: #101722; display: flex; align-items: center; justify-content: space-between; gap: 12px;
  }
  .brand { font-weight: 700; display: flex; align-items: center; gap: 8px; }
  .pill {
    padding: 2px 8px; border-radius: 999px; font-size: 11.5px;
    background: #1b2c40; color: var(--accent); border: 1px solid #294666;
  }
  .pill.warn { background: #3b260b; color: var(--warn); border-color: #7c4d12; }
  .pill.ok { background: #103320; color: var(--ok); border-color: #1f633d; }
  .pill.bad { background: #3b1215; color: var(--danger); border-color: #7f2127; }
  main {
    flex: 1; display: grid; grid-template-columns: 226px 1fr 316px; min-height: 0;
  }
  @media (max-width: 1120px) {
    main { grid-template-columns: 196px 1fr 276px; }
  }
  aside {
    background: var(--panel); border-right: 1px solid var(--line); padding: 10px;
    overflow-y: auto; display: flex; flex-direction: column; gap: 10px;
  }
  aside.right { border-right: none; border-left: 1px solid var(--line); }
  .sec {
    background: var(--card); border: 1px solid var(--line); border-radius: 8px; padding: 9px 10px;
  }
  .sec-title {
    font-weight: 700; font-size: 12px; color: #b7cae0; margin: 0 0 7px;
    text-transform: uppercase; letter-spacing: 0.4px; display: flex;
    justify-content: space-between; align-items: center;
  }
  label.chk {
    display: flex; align-items: center; gap: 7px; padding: 3px 0; cursor: pointer;
    user-select: none; color: var(--fg); font-size: 12.5px;
  }
  .row { display: flex; align-items: center; gap: 6px; margin-top: 5px; }
  .row-between { display: flex; align-items: center; justify-content: space-between; gap: 6px; margin-top: 4px; }
  button {
    border: 1px solid var(--line); background: #202d3f; color: var(--fg);
    padding: 5px 9px; border-radius: 6px; font-size: 12px; cursor: pointer;
  }
  button:hover { border-color: var(--accent); background: #283950; }
  button.primary { background: #0369a1; border-color: #0ea5e9; font-weight: 600; }
  button.primary:hover { background: #0284c7; }
  button.warn { background: #78350f; border-color: #d97706; }
  select, input[type=number] {
    background: #0e141d; color: var(--fg); border: 1px solid var(--line);
    border-radius: 5px; padding: 3px 6px; font-size: 12px;
  }
  input[type=range] { width: 100%; accent-color: var(--accent); }
  .viewport-wrap { position: relative; background: #070b10; min-width: 0; min-height: 0; overflow: hidden; }
  canvas { position: absolute; inset: 0; width: 100%; height: 100%; display: block; }
  #overlay { pointer-events: none; }
  .cam-bar {
    position: absolute; top: 10px; left: 10px; display: flex; gap: 6px; z-index: 5; flex-wrap: wrap;
  }
  .cam-bar button { background: rgba(19, 27, 38, 0.85); backdrop-filter: blur(4px); }
  .banner {
    position: absolute; top: 10px; right: 10px; max-width: 420px; z-index: 5;
    padding: 6px 10px; border-radius: 7px; font-size: 12px; display: none;
    background: rgba(120, 53, 15, 0.9); border: 1px solid #f59e0b; color: #fef3c7;
  }
  .kv { display: grid; grid-template-columns: 1fr auto; gap: 3px 8px; font-size: 12px; }
  .kv span.k { color: var(--muted); }
  .kv span.v { font-family: ui-monospace, monospace; color: var(--fg); }
  .obj-list { display: flex; flex-direction: column; gap: 5px; max-height: 210px; overflow-y: auto; }
  .obj-card {
    background: #101721; border: 1px solid var(--line); border-radius: 6px; padding: 5px 7px;
    font-size: 12px;
  }
  .obj-card .top { display: flex; justify-content: space-between; font-weight: 700; }
  .tag {
    display: inline-block; padding: 1px 5px; border-radius: 4px; font-size: 10.5px; margin-left: 4px;
  }
  .tag.clip { background: #451a03; color: #fb923c; border: 1px solid #ea580c; }
  .tag.trans { background: #083344; color: #22d3ee; border: 1px solid #06b6d4; }
  .tag.multi { background: #422006; color: #facc15; border: 1px solid #ca8a04; }
  details summary { cursor: pointer; font-weight: 600; color: #b7cae0; font-size: 12px; }
  .box-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 5px; margin-top: 6px; }
  .box-grid label { font-size: 11px; color: var(--muted); display: flex; flex-direction: column; gap: 2px; }
  .legend {
    position: absolute; bottom: 10px; left: 10px; background: rgba(15, 22, 32, 0.85);
    border: 1px solid var(--line); border-radius: 6px; padding: 5px 9px; font-size: 11px;
    color: var(--muted); pointer-events: none; z-index: 5;
  }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span>rebotRS 实时 3D 桌面建模 & RViz 查看器</span>
    <span id="hdrFps" class="pill">-- Hz | -- ms</span>
    <span id="hdrPlane" class="pill">平面等待中</span>
    <span id="hdrRef" class="pill">空桌基线: 关闭</span>
  </div>
  <div style="color:var(--muted);font-size:12px;">
    左键旋转 · 右键平移 · 滚轮缩放 · 只读建模(Zero Control)
  </div>
</header>
<main>
  <aside>
    <div class="sec">
      <div class="sec-title">Displays 图层显隐</div>
      <label class="chk"><input id="dMesh" type="checkbox" checked /> 真实 3D RGB-D 表面网格</label>
      <div class="row-between" style="margin:2px 0 4px 22px;">
        <span style="color:var(--muted);font-size:11.5px;">着色模式</span>
        <select id="dShade" onchange="onShadeMode(this.value)">
          <option value="rgb_height" selected>RGB+高度叠加</option>
          <option value="rgb">纯真实 RGB</option>
          <option value="clear_rgb">清晰实物（原图贴图）</option>
          <option value="height">纯离桌高度伪彩</option>
          __S3D_SHADE_OPTIONS__
        </select>
      </div>
      <div id="rgbTextureStatus" hidden style="margin-left:22px;color:var(--muted);font-size:11px;"></div>
      <label class="chk" style="padding-left:22px;"><input id="dMeshFg" type="checkbox" /> 仅前景表面(隐藏桌面)</label>
      <label class="chk"><input id="dGrid" type="checkbox" checked /> 10cm 校准桌面标尺网格</label>
      <label class="chk"><input id="dRobot" type="checkbox" checked /> 立体机械臂与夹爪</label>
      <label class="chk"><input id="dCamBox" type="checkbox" checked /> Gemini 305 红盒与视锥</label>
      <label class="chk"><input id="dObj" type="checkbox" checked /> 物体尺寸细框与稳 ID</label>
      <label class="chk"><input id="dDen" type="checkbox" /> 叠加稀疏点云(调试)</label>
      <label class="chk"><input id="dRaw" type="checkbox" /> 原始点云</label>
      <label class="chk"><input id="dOcc" type="checkbox" /> 3D 占据体素</label>
      <label class="chk"><input id="dUnk" type="checkbox" /> 背面阴影盲区 (UNKNOWN)</label>
      <label class="chk"><input id="dEsdf" type="checkbox" /> ESDF 避障热力切片</label>
      <div class="row-between" style="margin-top:8px;">
        <span style="color:var(--muted);font-size:11.5px;">点云尺寸</span>
        <span id="ptSzVal" style="font-family:monospace;">3.0 px</span>
      </div>
      <input id="ptSz" type="range" min="1.5" max="6.0" step="0.5" value="3.0" />
    </div>
    <div class="sec">
      <div class="sec-title">只读状态指标</div>
      <div class="kv">
        <span class="k">去噪有效点</span><span id="cntDen" class="v">0</span>
        <span class="k">飞点剔除</span><span id="cntFly" class="v">0</span>
        <span class="k">夹爪掩码</span><span id="cntSelf" class="v">0 px</span>
        <span class="k">3D 占据格</span><span id="cntOcc" class="v">0</span>
        <span class="k">阴影盲区格</span><span id="cntUnk" class="v">0</span>
        <span class="k">表面网格</span><span id="cntMesh" class="v">--</span>
        <span class="k">起报高度地板</span><span id="minHVal" class="v">-- mm</span>
        <span class="k">视锥天花板 r=0.55</span><span id="ceil55" class="v">-- mm</span>
        <span class="k">视锥天花板 r=0.60</span><span id="ceil60" class="v">-- mm</span>
      </div>
    </div>
  </aside>

  <section class="viewport-wrap" id="vpWrap">
    <canvas id="glCanvas"></canvas>
    <canvas id="overlay"></canvas>
    <div class="cam-bar">
      <button onclick="setView('oblique')">斜俯视</button>
      <button onclick="setView('top')">顶视 (XY)</button>
      <button onclick="setView('side')">侧视 (XZ)</button>
      <button onclick="setView('cam')">腕部相机视角</button>
    </div>
    <div id="warnBanner" class="banner"></div>
    <div class="legend">
      X(红前) · Y(绿左) · Z(蓝上) | 红盒: Gemini 305 | 橙帽: 顶边出画 | 青柱: 透明接地 | ESDF: 红&lt;2cm 黄2-6cm 绿&gt;10cm
    </div>
  </section>

  <aside class="right">
    <div class="sec">
      <div class="sec-title">奥比 SDK 源头滤波</div>
      <label class="chk"><input id="sdkFilt" type="checkbox" onchange="toggleSdkFilt(this.checked)" /> SDK 三联深度滤波 (Spatial+Temporal+Hole)</label>
      <div class="kv" style="margin-top:5px;">
        <span class="k">生效滤波器</span><span id="sdkFiltState" class="v">--</span>
      </div>
    </div>

    <div class="sec">
      <div class="sec-title">真实表面网格</div>
      <label class="chk"><input id="oMesh" type="checkbox" onchange="pushOpt('mesh_enabled', this.checked)" /> 构建 RGB-D 表面网格</label>
      <div class="row-between" style="margin-top:6px;">
        <span style="color:var(--muted);">网格精度 stride</span>
        <select id="oStride" onchange="pushOpt('mesh_stride', parseInt(this.value, 10))">
          <option value="2">2 (超精 ~12万面)</option>
          <option value="3" selected>3 (默认实时 ~5万面)</option>
          <option value="4">4 (极速 ~3万面)</option>
        </select>
      </div>
    </div>

    <div class="sec">
      <div class="sec-title">视觉处理管线控制</div>
      <label class="chk"><input id="oTemp" type="checkbox" onchange="pushOpt('enable_temporal', this.checked)" /> 5 帧软件时序中值</label>
      <label class="chk"><input id="oFly" type="checkbox" onchange="pushOpt('enable_flying', this.checked)" /> 边缘去飞点</label>
      <div class="row-between" style="margin:2px 0 4px 22px;">
        <span style="color:var(--muted);font-size:11.5px;">滤波模式</span>
        <select id="oEdge" onchange="pushOpt('edge_filter_mode', this.value)">
          <option value="neighbor_support" selected>保边8邻域</option>
          <option value="range">旧范围裁剪</option>
          <option value="off">关闭</option>
        </select>
      </div>
      <label class="chk"><input id="oSelf" type="checkbox" onchange="pushOpt('self_mask_enabled', this.checked)" /> 底边连通域夹爪自遮挡</label>
      <label class="chk"><input id="oPlane" type="checkbox" onchange="pushOpt('enable_plane_correction', this.checked)" /> 两遍去物桌面拉平</label>
      <label class="chk"><input id="oHideUnc" type="checkbox" onchange="pushOpt('hide_unconfirmed_tracks', this.checked)" /> 隐藏未确认噪点</label>
      <label class="chk"><input id="oTrack" type="checkbox" onchange="pushOpt('track_enabled', this.checked)" /> 跨帧稳 ID 追踪 (O01)</label>
      <div class="row-between" style="margin-top:6px;">
        <span style="color:var(--muted);">体素分辨率</span>
        <select id="oVox" onchange="pushOpt('voxel_size_m', parseFloat(this.value))">
          <option value="0.005">5 mm (精细)</option>
          <option value="0.008" selected>8 mm (默认实时)</option>
          <option value="0.010">10 mm (极速)</option>
        </select>
      </div>
      <div class="row-between" style="margin-top:6px;">
        <span style="color:var(--muted);">ESDF 切片高度</span>
        <span id="esdfZTxt" style="font-family:monospace;">60 mm</span>
      </div>
      <input id="oEsdfZ" type="range" min="0" max="250" step="5" value="60"
             oninput="document.getElementById('esdfZTxt').textContent=this.value+' mm'"
             onchange="pushOpt('esdf_slice_z_m', parseFloat(this.value)/1000.0)" />
    </div>

    <div class="sec">
      <div class="sec-title">诊断录包 <span id="logPill" class="pill">off</span></div>
      <div class="kv" style="margin-bottom:6px;">
        <span class="k">帧数 / 关键帧</span><span id="logCnt" class="v">0 / 0</span>
        <span class="k">目录</span><span id="logDir" class="v" style="font-size:10.5px;">--</span>
      </div>
      <div class="row">
        <button class="primary" id="btnRec" onclick="toggleRecording()">开始录制</button>
        <button onclick="sendAction('capture_keyframe')">抓拍诊断帧</button>
      </div>
    </div>

    <div class="sec">
      <div class="sec-title">两项一键标定</div>
      <div class="row-between">
        <span style="font-size:12px;">夹爪掩码: <b id="selfCalState">实时自适应</b></span>
        <div class="row" style="margin:0;">
          <button class="primary" onclick="sendAction('calib_self_mask')">标定5帧</button>
          <button onclick="sendAction('clear_self_mask')">清除</button>
        </div>
      </div>
      <div class="row-between" style="margin-top:8px;">
        <span style="font-size:12px;">空桌基线: <b id="refCalState">off</b></span>
        <div class="row" style="margin:0;">
          <button class="primary" onclick="sendAction('calib_empty_table')">标定5帧</button>
          <button onclick="sendAction('clear_empty_table')">清除</button>
        </div>
      </div>
    </div>

    <div class="sec">
      <div class="sec-title">桌面地基体检</div>
      <div class="kv">
        <span class="k">原始 / 拉平倾角</span><span id="plTilt" class="v">--° -> --°</span>
        <span class="k">RMSE / MAD σ</span><span id="plSigma" class="v">-- / -- mm</span>
        <span class="k">内点数 / 双遍</span><span id="plInl" class="v">--</span>
      </div>
    </div>

    <div class="sec">
      <div class="sec-title">无监督 3D 物体表 <span id="objCntPill" class="pill">0</span></div>
      <div id="objList" class="obj-list"></div>
    </div>

    <div class="sec">
      <details>
        <summary>Gemini 305 防撞盒实时微调 (TCP 系 m)</summary>
        <div class="box-grid">
          <label>size_x<input id="bxSx" type="number" step="0.002" value="0.045" /></label>
          <label>size_y<input id="bxSy" type="number" step="0.002" value="0.098" /></label>
          <label>size_z<input id="bxSz" type="number" step="0.002" value="0.042" /></label>
          <label>off_x<input id="bxOx" type="number" step="0.002" value="-0.008" /></label>
          <label>off_y<input id="bxOy" type="number" step="0.002" value="0.000" /></label>
          <label>off_z<input id="bxOz" type="number" step="0.002" value="0.004" /></label>
        </div>
        <div class="row" style="margin-top:7px;">
          <button class="primary" onclick="applyCamBox()">应用微调</button>
          <button onclick="copyCamYaml()">复制 YAML</button>
        </div>
      </details>
    </div>
  </aside>
</main>

<script>
// ---------------------------------------------------------------------------
// Column-major Mat4 math (OpenGL right-handed, Z-up world coordinates)
// ---------------------------------------------------------------------------
function mat4Persp(fovRad, aspect, near, far) {
  const f = 1.0 / Math.tan(fovRad * 0.5), nf = 1.0 / (near - far);
  return new Float32Array([
    f / aspect, 0, 0, 0,
    0, f, 0, 0,
    0, 0, (far + near) * nf, -1,
    0, 0, 2 * far * near * nf, 0,
  ]);
}
function norm3(v) {
  const l = Math.hypot(v[0], v[1], v[2]) || 1.0;
  return [v[0]/l, v[1]/l, v[2]/l];
}
function cross3(a, b) {
  return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
}
function dot3(a, b) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }
function mat4LookAt(eye, tgt, up) {
  const z = norm3([eye[0]-tgt[0], eye[1]-tgt[1], eye[2]-tgt[2]]);
  let x = cross3(up, z);
  if (Math.hypot(x[0], x[1], x[2]) < 1e-5) x = [0, 1, 0];
  x = norm3(x);
  const y = cross3(z, x);
  return new Float32Array([
    x[0], y[0], z[0], 0,
    x[1], y[1], z[1], 0,
    x[2], y[2], z[2], 0,
    -dot3(x, eye), -dot3(y, eye), -dot3(z, eye), 1,
  ]);
}
function mat4Mul(a, b) {
  const out = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      out[c*4 + r] = a[r]*b[c*4] + a[4+r]*b[c*4+1] + a[8+r]*b[c*4+2] + a[12+r]*b[c*4+3];
    }
  }
  return out;
}
function proj2D(mvp, p, w, h) {
  const cx = mvp[0]*p[0] + mvp[4]*p[1] + mvp[8]*p[2] + mvp[12];
  const cy = mvp[1]*p[0] + mvp[5]*p[1] + mvp[9]*p[2] + mvp[13];
  const cw = mvp[3]*p[0] + mvp[7]*p[1] + mvp[11]*p[2] + mvp[15];
  if (cw <= 1e-4) return null;
  return [((cx/cw)*0.5 + 0.5)*w, (1.0 - ((cy/cw)*0.5 + 0.5))*h];
}

// ---------------------------------------------------------------------------
// Orbit Camera & Interaction
// ---------------------------------------------------------------------------
const cam = {
  mode: 'orbit', yaw: -2.45, pitch: 0.68, dist: 0.90, tgt: [0.42, -0.05, 0.05],
  drag: 0, lx: 0, ly: 0,
};
const vpWrap = document.getElementById('vpWrap');
const glCanvas = document.getElementById('glCanvas');
const ovCanvas = document.getElementById('overlay');
const ovCtx = ovCanvas.getContext('2d');

glCanvas.addEventListener('contextmenu', e => e.preventDefault());
glCanvas.addEventListener('mousedown', e => {
  cam.mode = 'orbit';
  cam.drag = (e.button === 2 || e.shiftKey) ? 2 : 1;
  cam.lx = e.clientX; cam.ly = e.clientY;
});
window.addEventListener('mouseup', () => { cam.drag = 0; });
window.addEventListener('mousemove', e => {
  if (!cam.drag) return;
  const dx = e.clientX - cam.lx, dy = e.clientY - cam.ly;
  cam.lx = e.clientX; cam.ly = e.clientY;
  if (cam.drag === 1) {
    cam.yaw -= dx * 0.007;
    cam.pitch = Math.max(-1.45, Math.min(1.48, cam.pitch + dy * 0.007));
  } else {
    const fwd = [Math.cos(cam.yaw), Math.sin(cam.yaw), 0];
    const right = [-Math.sin(cam.yaw), Math.cos(cam.yaw), 0];
    const s = cam.dist * 0.0018;
    cam.tgt[0] -= right[0]*dx*s - fwd[0]*dy*s;
    cam.tgt[1] -= right[1]*dx*s - fwd[1]*dy*s;
    cam.tgt[2] += dy * s * 0.6;
  }
});
glCanvas.addEventListener('wheel', e => {
  e.preventDefault();
  cam.dist = Math.max(0.18, Math.min(2.6, cam.dist * (1.0 + e.deltaY * 0.001)));
}, {passive: false});

function setView(kind) {
  if (kind === 'oblique') {
    cam.mode = 'orbit'; cam.yaw = -2.45; cam.pitch = 0.68; cam.dist = 0.90; cam.tgt = [0.42, -0.05, 0.05];
  } else if (kind === 'top') {
    cam.mode = 'orbit'; cam.yaw = Math.PI - 0.001; cam.pitch = 1.50; cam.dist = 0.95; cam.tgt = [0.44, -0.06, 0.0];
  } else if (kind === 'side') {
    cam.mode = 'orbit'; cam.yaw = -Math.PI/2; cam.pitch = 0.14; cam.dist = 0.88; cam.tgt = [0.42, -0.06, 0.08];
  } else if (kind === 'cam') {
    cam.mode = 'cam';
  }
}

// ---------------------------------------------------------------------------
// WebGL2 Setup
// ---------------------------------------------------------------------------
const gl = glCanvas.getContext('webgl2', {antialias: true, alpha: false});
function compileShader(type, src) {
  const sh = gl.createShader(type);
  gl.shaderSource(sh, src); gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh));
  return sh;
}
function makeProg(vsSrc, fsSrc) {
  const p = gl.createProgram();
  gl.attachShader(p, compileShader(gl.VERTEX_SHADER, vsSrc));
  gl.attachShader(p, compileShader(gl.FRAGMENT_SHADER, fsSrc));
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
  return p;
}

const ptProg = makeProg(
  `#version 300 es
   layout(location=0) in vec3 a_pos;
   layout(location=1) in vec3 a_col;
   uniform mat4 u_mvp;
   uniform float u_size;
   out vec3 v_col;
   out float v_z;
   void main() {
     gl_Position = u_mvp * vec4(a_pos, 1.0);
     gl_PointSize = clamp(u_size * (0.65 / max(0.25, gl_Position.w)), 1.5, 11.0);
     v_col = a_col;
     v_z = a_pos.z;
   }`,
  `#version 300 es
   precision mediump float;
   in vec3 v_col;
   in float v_z;
   uniform int u_mode;
   uniform float u_min_z;
   out vec4 o_col;
   void main() {
     if (v_z < u_min_z) discard;
     if (u_mode == 0) {
       vec2 d = gl_PointCoord - 0.5;
       if (dot(d, d) > 0.25) discard;
     }
     float alpha = (u_mode == 2) ? 0.45 : 1.0;
     o_col = vec4(v_col, alpha);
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

const esdfProg = makeProg(
  `#version 300 es
   layout(location=0) in vec3 a_pos;
   layout(location=1) in vec2 a_uv;
   uniform mat4 u_mvp;
   out vec2 v_uv;
   void main() { gl_Position = u_mvp * vec4(a_pos, 1.0); v_uv = a_uv; }`,
  `#version 300 es
   precision mediump float;
   in vec2 v_uv;
   uniform sampler2D u_tex;
   out vec4 o_col;
   void main() { o_col = texture(u_tex, v_uv); }`
);

// 20261129-02: real RGB-D surface mesh shader (zero fabricated geometry).
// Vertex stride 20B: pos f32x3 @0 | normal i8x3 normalized @12 | rgba u8x4 normalized @16.
const surfProg = makeProg(
  `#version 300 es
   layout(location=0) in vec3 a_pos;
   layout(location=1) in vec3 a_norm;
   layout(location=2) in vec3 a_col;
   uniform mat4 u_mvp;
   uniform vec4 u_rgb_proj[3];
   out vec3 v_pos;
   out vec3 v_norm;
   out vec3 v_col;
   out highp vec3 v_rgb_h;
   void main() {
     v_pos = a_pos; v_norm = a_norm; v_col = a_col;
     vec4 p = vec4(a_pos, 1.0);
     v_rgb_h = vec3(dot(u_rgb_proj[0], p), dot(u_rgb_proj[1], p), dot(u_rgb_proj[2], p));
     gl_Position = u_mvp * vec4(a_pos, 1.0);
   }`,
  `#version 300 es
   precision mediump float;
   in vec3 v_pos;
   in vec3 v_norm;
   in vec3 v_col;
   in highp vec3 v_rgb_h;
   uniform sampler2D u_rgb_tex;
   uniform int u_shade_mode;   // 0=纯真实RGB 1=RGB+离桌高度叠加(默认) 2=纯离桌高度伪彩 3=flat_diag逐面法线诊断
   uniform float u_min_h;      // eff_min_h (m)：桌面起报高度
   uniform float u_h_top;      // 高度伪彩顶部 (m)
   uniform float u_fg_only;    // 1 -> discard z <= u_min_h (隐藏桌面)
   out vec4 o_col;
   vec3 heightColor(float t) {           // 青绿 -> 黄 -> 橙红
     t = clamp(t, 0.0, 1.0);
     vec3 cyan = vec3(0.10, 0.72, 0.90), yel = vec3(1.00, 0.80, 0.12), org = vec3(1.00, 0.26, 0.06);
     vec3 c1 = mix(cyan, yel, smoothstep(0.0, 0.55, t));
     return mix(c1, org, smoothstep(0.55, 1.0, t));
   }
   vec3 heightRamp(float t) {            // 深蓝 -> 青 -> 绿 -> 黄 -> 红
     t = clamp(t, 0.0, 1.0);
     vec3 col = mix(vec3(0.10,0.22,0.62), vec3(0.12,0.62,0.85), smoothstep(0.0, 0.30, t));
     col = mix(col, vec3(0.22,0.78,0.35), smoothstep(0.30, 0.55, t));
     col = mix(col, vec3(0.95,0.78,0.15), smoothstep(0.55, 0.80, t));
     return mix(col, vec3(0.88,0.16,0.10), smoothstep(0.80, 1.0, t));
   }
   void main() {
     if (u_shade_mode == 4 || u_shade_mode == 5) {
       if (u_fg_only > 0.5 && v_pos.z <= u_min_h) discard;
       vec3 rgb = v_col;
       if (u_shade_mode == 4 && v_rgb_h.z > 1e-6) {
         highp vec2 uv = v_rgb_h.xy / v_rgb_h.z;
         if (all(greaterThanEqual(uv, vec2(0.0))) && all(lessThanEqual(uv, vec2(1.0)))) {
           rgb = texture(u_rgb_tex, uv).rgb;
         }
       }
       o_col = vec4(rgb, 1.0);
       return;
     }
     // 20261129-04 flat_diag (mode 3): per-face normal via screen-space
     // derivatives, resolved BEFORE the fragment-varying discard below.
     // GLSL ES 3.00 provides dFdx/dFdy natively (no extension needed).
     vec3 n;
     if (u_shade_mode == 3) {
       vec3 fn = cross(dFdx(v_pos), dFdy(v_pos));
       float fl = length(fn);
       vec3 vn = normalize(v_norm + vec3(1e-6));
       if (fl > 1e-12) {
         fn /= fl;
         n = (dot(fn, vn) < 0.0) ? -fn : fn;   // align with existing winding orientation
       } else {
         n = vn;                               // degenerate -> keep vertex normal
       }
     } else {
       n = normalize(v_norm + vec3(1e-6));
     }
     float z = v_pos.z;
     if (u_fg_only > 0.5 && z <= u_min_h) discard;
     vec3 L = normalize(vec3(-0.35, -0.45, 0.85));
     float ndl = max(dot(n, L), 0.0);
     float light = 0.42 + 0.58 * ndl;
     vec3 rgb = v_col;
     vec3 col;
     if (u_shade_mode == 0) {
       col = rgb * light;
     } else if (u_shade_mode == 1 || u_shade_mode == 3) {
       if (z <= u_min_h) {
         col = rgb * (0.50 + 0.50 * ndl);
       } else {
         float t = clamp((z - u_min_h) / max(0.02, u_h_top - u_min_h), 0.0, 1.0);
         col = mix(rgb, heightColor(t), 0.42) * light;
       }
     } else {
       if (z <= u_min_h) {
         col = vec3(0.10, 0.12, 0.17) * light;
       } else {
         float t = clamp((z - u_min_h) / max(0.02, u_h_top - u_min_h), 0.0, 1.0);
         col = heightRamp(t) * (0.55 + 0.45 * ndl);
       }
     }
     o_col = vec4(col, 1.0);
   }`
);

const vboDen = gl.createBuffer(), vboRaw = gl.createBuffer(), vboOcc = gl.createBuffer(),
      vboUnk = gl.createBuffer(), vboLine = gl.createBuffer(), vboEsdf = gl.createBuffer();
const vboMesh = gl.createBuffer(), vboMeshIdx = gl.createBuffer();
const esdfTex = gl.createTexture();
gl.bindTexture(gl.TEXTURE_2D, esdfTex);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

const rgbMeshTex = gl.createTexture();
gl.activeTexture(gl.TEXTURE1);
gl.bindTexture(gl.TEXTURE_2D, rgbMeshTex);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([0, 0, 0, 255]));
gl.activeTexture(gl.TEXTURE0);
gl.useProgram(surfProg);
gl.uniform1i(gl.getUniformLocation(surfProg, 'u_rgb_tex'), 1);

let scene = {
  denCnt: 0, rawCnt: 0, occCnt: 0, unkCnt: 0,
  esdfBounds: [0.18, -0.46, 0.74, 0.28], esdfZ: 0.06, hasEsdf: false,
  state: null, lastSeq: -1, boxInit: false,
  meshCnt: 0, meshTris: 0, meshEffMinH: 0.0, meshHTop: 0.18,
  meshProjection: null, lastClearRgb: false,
};

// 20261129-04: baked per-page at serve time. Read-only local preview pages
// reject POST /api/options server-side (405) and keep shade selection
// browser-local (flat_diag diagnostic is never sent back).
const S3D_READ_ONLY = __S3D_READ_ONLY__;

// Static floor grid + origin axes
function buildGridVerts() {
  const g = [];
  for (let x = 0.0; x <= 0.9001; x += 0.1) { g.push(x, -0.5, 0, x, 0.4, 0); }
  for (let y = -0.5; y <= 0.4001; y += 0.1) { g.push(0.0, y, 0, 0.9, y, 0); }
  return new Float32Array(g);
}
const gridVerts = buildGridVerts();
const vboGrid = gl.createBuffer();
gl.bindBuffer(gl.ARRAY_BUFFER, vboGrid);
gl.bufferData(gl.ARRAY_BUFFER, gridVerts, gl.STATIC_DRAW);

function drawLines(arr, col4) {
  if (!arr || !arr.length) return;
  gl.useProgram(lineProg);
  gl.uniformMatrix4fv(gl.getUniformLocation(lineProg, 'u_mvp'), false, curMvp);
  gl.uniform4fv(gl.getUniformLocation(lineProg, 'u_col'), col4);
  gl.bindBuffer(gl.ARRAY_BUFFER, vboLine);
  gl.bufferData(gl.ARRAY_BUFFER, arr instanceof Float32Array ? arr : new Float32Array(arr), gl.DYNAMIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.disableVertexAttribArray(1);
  gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
  gl.drawArrays(gl.LINES, 0, arr.length / 3);
}

function drawPts6(vbo, cnt, ptSize, mode, minZ) {
  if (!cnt) return;
  gl.useProgram(ptProg);
  gl.uniformMatrix4fv(gl.getUniformLocation(ptProg, 'u_mvp'), false, curMvp);
  gl.uniform1f(gl.getUniformLocation(ptProg, 'u_size'), ptSize);
  gl.uniform1i(gl.getUniformLocation(ptProg, 'u_mode'), mode);
  gl.uniform1f(gl.getUniformLocation(ptProg, 'u_min_z'), minZ == null ? -1e9 : minZ);
  gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
  gl.enableVertexAttribArray(0);
  gl.enableVertexAttribArray(1);
  gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 24, 0);
  gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 24, 12);
  gl.drawArrays(gl.POINTS, 0, cnt);
}

function drawMesh() {
  if (!scene.meshCnt || !scene.meshTris) return;
  const shadeMap = {rgb_height: 1, rgb: 0, height: 2, flat_diag: 3};
  const shade = document.getElementById('dShade').value;
  const mode = shade === 'clear_rgb' ? (scene.meshProjection ? 4 : 5) : shadeMap[shade];
  const minH = (scene.meshEffMinH > 0) ? scene.meshEffMinH
    : ((scene.state && scene.state.eff_min_h_mm != null) ? scene.state.eff_min_h_mm * 0.001 : 0.013);
  gl.useProgram(surfProg);
  if (mode === 4) gl.uniform4fv(gl.getUniformLocation(surfProg, 'u_rgb_proj[0]'), scene.meshProjection);
  gl.uniformMatrix4fv(gl.getUniformLocation(surfProg, 'u_mvp'), false, curMvp);
  gl.uniform1i(gl.getUniformLocation(surfProg, 'u_shade_mode'), mode == null ? 1 : mode);
  gl.uniform1f(gl.getUniformLocation(surfProg, 'u_min_h'), minH);
  gl.uniform1f(gl.getUniformLocation(surfProg, 'u_h_top'), Math.max(scene.meshHTop, minH + 0.02));
  gl.uniform1f(gl.getUniformLocation(surfProg, 'u_fg_only'), document.getElementById('dMeshFg').checked ? 1.0 : 0.0);
  gl.bindBuffer(gl.ARRAY_BUFFER, vboMesh);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, vboMeshIdx);
  gl.enableVertexAttribArray(0);
  gl.enableVertexAttribArray(1);
  gl.enableVertexAttribArray(2);
  gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 20, 0);
  gl.vertexAttribPointer(1, 3, gl.BYTE, true, 20, 12);
  gl.vertexAttribPointer(2, 3, gl.UNSIGNED_BYTE, true, 20, 16);
  gl.drawElements(gl.TRIANGLES, scene.meshTris * 3, gl.UNSIGNED_INT, 0);
  gl.disableVertexAttribArray(2);
}

function boxEdges(corners) {
  if (!corners || corners.length !== 8) return [];
  const e = [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]];
  const out = [];
  for (const [a, b] of e) {
    out.push(...corners[a], ...corners[b]);
  }
  return out;
}

function aabbCorners(mn, mx) {
  return [
    [mn[0], mn[1], mn[2]], [mx[0], mn[1], mn[2]], [mx[0], mx[1], mn[2]], [mn[0], mx[1], mn[2]],
    [mn[0], mn[1], mx[2]], [mx[0], mn[1], mx[2]], [mx[0], mx[1], mx[2]], [mn[0], mx[1], mx[2]],
  ];
}

function cylinderWire(cyl) {
  const seg = 18, out = [];
  for (let i = 0; i < seg; i++) {
    const a0 = (i / seg) * Math.PI * 2, a1 = ((i + 1) / seg) * Math.PI * 2;
    const x0 = cyl.cx + cyl.radius_m * Math.cos(a0), y0 = cyl.cy + cyl.radius_m * Math.sin(a0);
    const x1 = cyl.cx + cyl.radius_m * Math.cos(a1), y1 = cyl.cy + cyl.radius_m * Math.sin(a1);
    out.push(x0, y0, 0.0, x1, y1, 0.0);
    out.push(x0, y0, cyl.height_m, x1, y1, cyl.height_m);
    if (i % 3 === 0) out.push(x0, y0, 0.0, x0, y0, cyl.height_m);
  }
  return out;
}

function esdfColor(d) {
  if (d <= 0.02) return [239, 68, 68, 175];
  if (d <= 0.06) {
    const t = (d - 0.02) / 0.04;
    return [Math.round(239 + (245-239)*t), Math.round(68 + (158-68)*t), Math.round(68 + (11-68)*t), 155];
  }
  if (d <= 0.12) {
    const t = (d - 0.06) / 0.06;
    return [Math.round(245 + (34-245)*t), Math.round(158 + (197-158)*t), Math.round(11 + (94-11)*t), 115];
  }
  return [56, 189, 248, 55];
}

let curMvp = new Float32Array(16);

function render() {
  const rect = vpWrap.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const pw = Math.max(1, Math.round(rect.width * dpr));
  const ph = Math.max(1, Math.round(rect.height * dpr));
  if (glCanvas.width !== pw || glCanvas.height !== ph) {
    glCanvas.width = pw; glCanvas.height = ph;
    ovCanvas.width = rect.width; ovCanvas.height = rect.height;
  }
  gl.viewport(0, 0, pw, ph);
  gl.clearColor(0.03, 0.045, 0.065, 1.0);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  gl.enable(gl.DEPTH_TEST);
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);

  let eye, tgt, up;
  const st = scene.state;
  if (cam.mode === 'cam' && st && st.robot && st.robot.frustum) {
    const fr = st.robot.frustum;
    eye = fr.origin_xyz_m;
    tgt = [eye[0]+fr.fwd_xyz_m[0]*0.4, eye[1]+fr.fwd_xyz_m[1]*0.4, eye[2]+fr.fwd_xyz_m[2]*0.4];
    up = fr.up_xyz_m;
  } else {
    eye = [
      cam.tgt[0] + cam.dist * Math.cos(cam.pitch) * Math.cos(cam.yaw),
      cam.tgt[1] + cam.dist * Math.cos(cam.pitch) * Math.sin(cam.yaw),
      cam.tgt[2] + cam.dist * Math.sin(cam.pitch),
    ];
    tgt = cam.tgt; up = [0, 0, 1];
  }
  const proj = mat4Persp(48 * Math.PI / 180, pw / ph, 0.02, 10.0);
  const view = mat4LookAt(eye, tgt, up);
  curMvp = mat4Mul(proj, view);

  const ptBase = parseFloat(document.getElementById('ptSz').value) * dpr;

  // 1. Grid + origin triad
  if (document.getElementById('dGrid').checked) {
    gl.useProgram(lineProg);
    gl.uniformMatrix4fv(gl.getUniformLocation(lineProg, 'u_mvp'), false, curMvp);
    gl.uniform4fv(gl.getUniformLocation(lineProg, 'u_col'), [0.16, 0.24, 0.34, 0.85]);
    gl.bindBuffer(gl.ARRAY_BUFFER, vboGrid);
    gl.enableVertexAttribArray(0); gl.disableVertexAttribArray(1);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    gl.drawArrays(gl.LINES, 0, gridVerts.length / 3);
    drawLines([0,0,0, 0.18,0,0], [0.95,0.25,0.25,1]);
    drawLines([0,0,0, 0,0.18,0], [0.22,0.85,0.38,1]);
    drawLines([0,0,0, 0,0,0.18], [0.25,0.65,0.98,1]);
    if (st && st.workspace) {
      const xw = st.workspace.x_m, yw = st.workspace.y_m, zw = st.workspace.z_m;
      drawLines(boxEdges(aabbCorners([xw[0], yw[0], zw[0]], [xw[1], yw[1], zw[1]])), [0.22,0.35,0.48,0.45]);
    }
  }

  // 1b. Real RGB-D surface mesh (primary opaque surface, zero fabricated geometry)
  if (document.getElementById('dMesh').checked) drawMesh();

  // 2. Point clouds & voxels
  const fgMinZ = document.getElementById('dMeshFg').checked
    ? ((st && st.eff_min_h_mm != null) ? (st.eff_min_h_mm * 0.001) : 0.013)
    : -1e9;
  if (document.getElementById('dRaw').checked) drawPts6(vboRaw, scene.rawCnt, ptBase * 0.9, 0, -1e9);
  if (document.getElementById('dDen').checked) drawPts6(vboDen, scene.denCnt, ptBase, 0, fgMinZ);
  if (document.getElementById('dOcc').checked) drawPts6(vboOcc, scene.occCnt, ptBase * 2.1, 1, -1e9);
  if (document.getElementById('dUnk').checked && scene.unkCnt > 0) {
    gl.useProgram(ptProg);
    gl.uniformMatrix4fv(gl.getUniformLocation(ptProg, 'u_mvp'), false, curMvp);
    gl.uniform1f(gl.getUniformLocation(ptProg, 'u_size'), ptBase * 1.9);
    gl.uniform1i(gl.getUniformLocation(ptProg, 'u_mode'), 2);
    gl.uniform1f(gl.getUniformLocation(ptProg, 'u_min_z'), -1e9);
    gl.bindBuffer(gl.ARRAY_BUFFER, vboUnk);
    gl.enableVertexAttribArray(0); gl.disableVertexAttribArray(1);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 12, 0);
    gl.vertexAttrib3f(1, 0.68, 0.36, 0.96);
    gl.drawArrays(gl.POINTS, 0, scene.unkCnt);
  }

  // 3. ESDF slice quad
  if (document.getElementById('dEsdf').checked && scene.hasEsdf) {
    const [x0, y0, x1, y1] = scene.esdfBounds;
    const z = scene.esdfZ;
    const q = new Float32Array([
      x0, y0, z, 0, 0,
      x1, y0, z, 1, 0,
      x0, y1, z, 0, 1,
      x1, y1, z, 1, 1,
    ]);
    gl.useProgram(esdfProg);
    gl.uniformMatrix4fv(gl.getUniformLocation(esdfProg, 'u_mvp'), false, curMvp);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, esdfTex);
    gl.uniform1i(gl.getUniformLocation(esdfProg, 'u_tex'), 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, vboEsdf);
    gl.bufferData(gl.ARRAY_BUFFER, q, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(0); gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 20, 0);
    gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 20, 12);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  }

  // 4. Robot links + Gemini 305 red box + Frustum + Object wireframes
  const labels2D = [];
  const W = rect.width, H = rect.height;

  if (st && st.robot) {
    const rb = st.robot;
    if (document.getElementById('dRobot').checked && rb.links && rb.links.length > 1) {
      const segs = [];
      for (let i = 0; i < rb.links.length - 1; i++) {
        segs.push(...rb.links[i].xyz_m, ...rb.links[i+1].xyz_m);
      }
      drawLines(segs, [0.85, 0.90, 0.96, 0.95]);
      if (rb.fingers && rb.fingers.length === 2) {
        const tcp = rb.links[rb.links.length - 1].xyz_m;
        drawLines([...tcp, ...rb.fingers[0], ...tcp, ...rb.fingers[1]], [0.22, 0.74, 0.97, 0.95]);
      }
      const tcpP = rb.links[rb.links.length - 1].xyz_m;
      const p2 = proj2D(curMvp, tcpP, W, H);
      if (p2) labels2D.push({x: p2[0], y: p2[1], txt: 'TCP', col: '#e2e8f0'});
    }
    if (document.getElementById('dCamBox').checked) {
      if (rb.camera_box && rb.camera_box.corners_m) {
        drawLines(boxEdges(rb.camera_box.corners_m), [0.96, 0.25, 0.25, 0.98]);
        const p2 = proj2D(curMvp, rb.camera_box.center_xyz_m, W, H);
        if (p2) labels2D.push({x: p2[0], y: p2[1], txt: 'Gemini305', col: '#f87171'});
      }
      if (rb.frustum && rb.frustum.far_corners_m && rb.frustum.far_corners_m.length === 4) {
        const o = rb.frustum.origin_xyz_m, fc = rb.frustum.far_corners_m;
        drawLines([
          ...o,...fc[0], ...o,...fc[1], ...o,...fc[2], ...o,...fc[3],
          ...fc[0],...fc[1], ...fc[1],...fc[2], ...fc[2],...fc[3], ...fc[3],...fc[0],
        ], [0.98, 0.75, 0.20, 0.42]);
      }
    }
  }

  if (st && st.objects && document.getElementById('dObj').checked) {
    for (const o of st.objects) {
      const col = o.multi_suspect ? [0.98, 0.80, 0.10, 0.95] : [0.16, 0.88, 0.45, 0.95];
      if (o.n_voxels > 0) drawLines(boxEdges(aabbCorners(o.min_xyz_m, o.max_xyz_m)), col);
      if (o.top_clipped) {
        const mn = o.min_xyz_m, mx = o.max_xyz_m, z = mx[2] + 0.004;
        drawLines([mn[0],mn[1],z, mx[0],mn[1],z, mx[0],mn[1],z, mx[0],mx[1],z,
                   mx[0],mx[1],z, mn[0],mx[1],z, mn[0],mx[1],z, mn[0],mn[1],z], [0.98,0.52,0.12,1.0]);
      }
      if (o.transparent_suspect && o.ground_cylinder) {
        drawLines(cylinderWire(o.ground_cylinder), [0.13, 0.83, 0.93, 0.95]);
      }
      const anchor = [o.center_xyz_m[0], o.center_xyz_m[1], o.max_xyz_m[2] + 0.012];
      const p2 = proj2D(curMvp, anchor, W, H);
      if (p2) {
        const sz = o.size_wlh_m;
        const dim = `${Math.round(sz[0]*1000)}x${Math.round(sz[1]*1000)}x${Math.round(sz[2]*1000)}`;
        const sem = o.semantic_label ? ` ${o.semantic_label}` : '';
        const tag = `${o.id}${o.confirmed ? '' : '?'}${sem} (${dim})`;
        labels2D.push({x: p2[0], y: p2[1], txt: tag, col: o.transparent_suspect ? '#22d3ee' : (o.top_clipped ? '#fb923c' : '#4ade80')});
      }
    }
  }

  // 2D text overlay
  ovCtx.clearRect(0, 0, W, H);
  ovCtx.font = 'bold 12px ui-monospace, sans-serif';
  for (const lb of labels2D) {
    const tw = ovCtx.measureText(lb.txt).width + 8;
    ovCtx.fillStyle = 'rgba(10, 15, 22, 0.78)';
    ovCtx.fillRect(lb.x - tw * 0.5, lb.y - 16, tw, 17);
    ovCtx.fillStyle = lb.col;
    ovCtx.fillText(lb.txt, lb.x - tw * 0.5 + 4, lb.y - 3);
  }
  requestAnimationFrame(render);
}

// ---------------------------------------------------------------------------
// Poll /api/state + /api/scene.bin
// ---------------------------------------------------------------------------
function updateUIState(st) {
  scene.state = st;
  document.getElementById('hdrFps').textContent = `${st.fps ?? 0} Hz | ${st.latency_ms ?? 0} ms`;
  const pl = st.plane || {};
  const hp = document.getElementById('hdrPlane');
  if (pl.plane_ok) {
    hp.className = 'pill ok';
    hp.textContent = `桌面OK (${(pl.raw_tilt_deg||0).toFixed(1)}°→${(pl.corrected_tilt_deg||0).toFixed(2)}°)`;
  } else {
    hp.className = 'pill warn';
    hp.textContent = `桌面受限: ${pl.reason || '等待'}`;
  }
  const rf = st.ref || {};
  const hr = document.getElementById('hdrRef');
  hr.textContent = rf.state === 'collecting' ? `空桌基线: 采集中 ${rf.progress}` : `空桌基线: ${rf.state || 'off'}`;
  hr.className = 'pill' + (rf.state === 'active' ? ' ok' : (rf.state === 'invalidated' ? ' bad' : ''));
  document.getElementById('refCalState').textContent = rf.state === 'collecting' ? `${rf.progress}` : (rf.state || 'off');

  const sm = st.self_mask || {};
  document.getElementById('selfCalState').textContent = sm.calibrating ? `采集中 ${sm.calibrating}` : (sm.calibrated ? '已固化' : '实时自适应');
  document.getElementById('cntSelf').textContent = `${sm.mask_px ?? 0} px`;
  const dn = st.denoiser || {};
  const ct = st.counts || {};
  document.getElementById('cntDen').textContent = `${ct.denoised_pts ?? 0}`;
  document.getElementById('cntFly').textContent = `${dn.flying_removed ?? 0}`;
  document.getElementById('cntOcc').textContent = `${ct.occ_voxels ?? 0}`;
  document.getElementById('cntUnk').textContent = `${ct.unk_voxels ?? 0}`;
  const msh = st.mesh || {};
  document.getElementById('cntMesh').textContent = (msh.n_tris > 0)
    ? `${msh.n_verts}v/${msh.n_tris}t ${msh.build_ms ?? 0}ms` : '--';
  document.getElementById('minHVal').textContent = `${st.eff_min_h_mm ?? '--'} mm`;
  const fr = (st.robot || {}).frustum || {};
  document.getElementById('ceil55').textContent = fr.ceiling_r055_m != null ? `${Math.round(fr.ceiling_r055_m*1000)} mm` : '--';
  document.getElementById('ceil60').textContent = fr.ceiling_r060_m != null ? `${Math.round(fr.ceiling_r060_m*1000)} mm` : '--';

  document.getElementById('plTilt').textContent = pl.raw_tilt_deg != null ? `${pl.raw_tilt_deg.toFixed(2)}° → ${(pl.corrected_tilt_deg||0).toFixed(2)}°` : '--';
  document.getElementById('plSigma').textContent = pl.rmse_mm != null ? `${pl.rmse_mm.toFixed(2)} / ${(pl.resid_sigma_mm||0).toFixed(2)} mm` : '--';
  document.getElementById('plInl').textContent = pl.n_inliers != null ? `${pl.n_inliers} (${pl.refit_two_pass ? '2遍' : '1遍'})` : '--';

  const wb = document.getElementById('warnBanner');
  if (st.warnings && st.warnings.length) {
    wb.style.display = 'block'; wb.textContent = st.warnings.join(' | ');
  } else {
    wb.style.display = 'none';
  }

  const opt = st.options || {};
  document.getElementById('oTemp').checked = !!opt.enable_temporal;
  document.getElementById('oFly').checked = !!opt.enable_flying;
  document.getElementById('oSelf').checked = !!opt.self_mask_enabled;
  document.getElementById('oPlane').checked = !!opt.enable_plane_correction;
  document.getElementById('oTrack').checked = !!opt.track_enabled;
  document.getElementById('oHideUnc').checked = !!opt.hide_unconfirmed_tracks;
  document.getElementById('oMesh').checked = opt.mesh_enabled !== false;
  if (opt.mesh_stride) document.getElementById('oStride').value = String(opt.mesh_stride);
  const shade = document.getElementById('dShade');
  if (opt.mesh_shade_mode && !S3D_READ_ONLY && shade.value !== 'clear_rgb') shade.value = opt.mesh_shade_mode;
  if (opt.edge_filter_mode) document.getElementById('oEdge').value = opt.edge_filter_mode;
  document.getElementById('sdkFilt').checked = !!opt.sdk_depth_filters;
  const sdkAct = opt.sdk_filters_active || [];
  document.getElementById('sdkFiltState').textContent = sdkAct.length
    ? sdkAct.join(' + ') : (opt.sdk_depth_filters ? '挂载中…' : 'off');
  const logOn = !!opt.log_enabled;
  document.getElementById('logPill').textContent = logOn ? 'REC' : 'off';
  document.getElementById('logPill').className = 'pill' + (logOn ? ' bad' : '');
  document.getElementById('btnRec').textContent = logOn ? '停止录制' : '开始录制';
  document.getElementById('logCnt').textContent = `${opt.log_frames ?? 0} / ${opt.log_keyframes ?? 0}`;
  const ld = opt.log_dir || '';
  document.getElementById('logDir').textContent = ld ? ld.split('/').filter(Boolean).slice(-2).join('/') : '--';
  if (opt.voxel_size_m) document.getElementById('oVox').value = String(opt.voxel_size_m.toFixed(3));
  if (!scene.boxInit && opt.camera_box_tcp) {
    const s = opt.camera_box_tcp.size_m, o = opt.camera_box_tcp.center_offset_from_cam_m;
    document.getElementById('bxSx').value = s[0]; document.getElementById('bxSy').value = s[1]; document.getElementById('bxSz').value = s[2];
    document.getElementById('bxOx').value = o[0]; document.getElementById('bxOy').value = o[1]; document.getElementById('bxOz').value = o[2];
    scene.boxInit = true;
  }

  const objs = st.objects || [];
  document.getElementById('objCntPill').textContent = String(objs.length);
  document.getElementById('objList').innerHTML = objs.map(o => {
    const sz = o.size_wlh_m.map(v => Math.round(v * 1000));
    const badges = [
      o.top_clipped ? '<span class="tag clip">TOP_CLIP</span>' : '',
      o.transparent_suspect ? '<span class="tag trans">透明柱体</span>' : '',
      o.multi_suspect ? '<span class="tag multi">多峰</span>' : '',
    ].join('');
    return `<div class="obj-card"><div class="top"><span>${o.id}${o.semantic_label ? ' · ' + o.semantic_label : ''}</span><span>${badges}</span></div>` +
           `<div style="color:var(--muted);margin-top:2px;">W×L×H: ${sz[0]}×${sz[1]}×${sz[2]} mm | 体素:${o.n_voxels}</div></div>`;
  }).join('') || '<div style="color:var(--muted);font-size:12px;">暂无桌面前景物体</div>';
}

function parseSceneBin(buf) {
  if (buf.byteLength < 56) return;
  const dv = new DataView(buf);
  const magic = String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3));
  if (magic !== 'S3D1') return;
  const nDen = dv.getUint32(8, true), nRaw = dv.getUint32(12, true),
        nOcc = dv.getUint32(16, true), nUnk = dv.getUint32(20, true),
        enx = dv.getUint32(24, true), eny = dv.getUint32(28, true);
  scene.esdfZ = dv.getFloat32(32, true);
  scene.esdfBounds = [dv.getFloat32(40, true), dv.getFloat32(44, true), dv.getFloat32(48, true), dv.getFloat32(52, true)];
  let off = 56;
  const denArr = new Float32Array(buf, off, nDen * 6); off += nDen * 24;
  const rawArr = new Float32Array(buf, off, nRaw * 6); off += nRaw * 24;
  const occArr = new Float32Array(buf, off, nOcc * 6); off += nOcc * 24;
  const unkArr = new Float32Array(buf, off, nUnk * 3); off += nUnk * 12;
  const esdfArr = new Float32Array(buf, off, enx * eny);

  gl.bindBuffer(gl.ARRAY_BUFFER, vboDen); gl.bufferData(gl.ARRAY_BUFFER, denArr, gl.DYNAMIC_DRAW); scene.denCnt = nDen;
  gl.bindBuffer(gl.ARRAY_BUFFER, vboRaw); gl.bufferData(gl.ARRAY_BUFFER, rawArr, gl.DYNAMIC_DRAW); scene.rawCnt = nRaw;
  gl.bindBuffer(gl.ARRAY_BUFFER, vboOcc); gl.bufferData(gl.ARRAY_BUFFER, occArr, gl.DYNAMIC_DRAW); scene.occCnt = nOcc;
  gl.bindBuffer(gl.ARRAY_BUFFER, vboUnk); gl.bufferData(gl.ARRAY_BUFFER, unkArr, gl.DYNAMIC_DRAW); scene.unkCnt = nUnk;

  if (enx > 0 && eny > 0) {
    // Texture U=x, V=y: row=iy (0..eny-1), col=ix (0..enx-1)
    const rgba = new Uint8Array(enx * eny * 4);
    for (let iy = 0; iy < eny; iy++) {
      for (let ix = 0; ix < enx; ix++) {
        const d = esdfArr[ix * eny + iy];
        const c = esdfColor(d);
        const p = (iy * enx + ix) * 4;
        rgba[p] = c[0]; rgba[p+1] = c[1]; rgba[p+2] = c[2]; rgba[p+3] = c[3];
      }
    }
    gl.bindTexture(gl.TEXTURE_2D, esdfTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, enx, eny, 0, gl.RGBA, gl.UNSIGNED_BYTE, rgba);
    scene.hasEsdf = true;
  }
}

function parseMeshBin(buf) {
  if (!buf || buf.byteLength < 24) return false;
  const dv = new DataView(buf);
  const magic = String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3));
  if (magic !== 'M3D1') return false;
  const nV = dv.getUint32(8, true), nI = dv.getUint32(12, true);
  const vOff = 24, iOff = 24 + nV * 20;
  if (buf.byteLength < iOff + nI * 4) return false;
  scene.meshEffMinH = dv.getFloat32(16, true);
  scene.meshHTop = dv.getFloat32(20, true);
  gl.bindBuffer(gl.ARRAY_BUFFER, vboMesh);
  gl.bufferData(gl.ARRAY_BUFFER, buf.slice(vOff, iOff), gl.DYNAMIC_DRAW);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, vboMeshIdx);
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, buf.slice(iOff, iOff + nI * 4), gl.DYNAMIC_DRAW);
  scene.meshCnt = nV;
  scene.meshTris = Math.floor(nI / 3);
  scene.meshProjection = null;
  return true;
}

async function parseTexturedMeshBin(buf) {
  const header = 56;
  if (buf.byteLength < header || new DataView(buf).getUint32(0, false) !== 0x54584d31) return false;
  const dv = new DataView(buf);
  const end = header + dv.getUint32(4, true);
  if (end > buf.byteLength) return false;
  const projection = Float32Array.from({length: 12}, (_, i) => dv.getFloat32(8 + 4*i, true));
  let bitmap = null;
  if (end < buf.byteLength && projection.every(Number.isFinite)) {
    try {
      bitmap = await createImageBitmap(new Blob([buf.slice(end)], {type: 'image/png'}), {colorSpaceConversion: 'none'});
    } catch (_) {}
  }
  try {
    if (!parseMeshBin(buf.slice(header, end))) return false;
    if (bitmap) {
      gl.activeTexture(gl.TEXTURE1);
      try {
        gl.bindTexture(gl.TEXTURE_2D, rgbMeshTex);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, bitmap);
        scene.meshProjection = projection;
      } finally {
        gl.activeTexture(gl.TEXTURE0);
      }
    }
    return true;
  } finally {
    if (bitmap) bitmap.close();
  }
}

function updateRgbTextureStatus() {
  const status = document.getElementById('rgbTextureStatus');
  status.hidden = document.getElementById('dShade').value !== 'clear_rgb';
  status.textContent = scene.meshProjection ? '当前帧：原图贴图 · 无光照' : '当前帧暂无贴图，显示无光照顶点色';
}

function onShadeMode(v) {
  // 20261129-04: flat_diag is a browser-local diagnostic on the offline
  // local-ROI page only; it is never POSTed and never overwrites state.
  updateRgbTextureStatus();
  if (v === 'clear_rgb') {
    pollOnce();
    return;
  }
  if (!S3D_READ_ONLY) pushOpt('mesh_shade_mode', v);
}
async function pushOpt(k, v) {
  await fetch('/api/options', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({[k]: v}),
  }).catch(() => {});
}
async function sendAction(action) {
  await fetch('/api/options', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({action}),
  }).catch(() => {});
}
async function toggleSdkFilt(on) {
  try {
    await fetch('/api/options', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({sdk_depth_filters: !!on}),
    });
  } catch (_) {
    document.getElementById('sdkFilt').checked = !on;
  }
}
async function toggleRecording() {
  const rec = document.getElementById('logPill').textContent === 'REC';
  await sendAction(rec ? 'stop_recording' : 'start_recording');
}
async function applyCamBox() {
  const patch = {
    camera_box_tcp: {
      size_m: [parseFloat(bxSx.value), parseFloat(bxSy.value), parseFloat(bxSz.value)],
      center_offset_from_cam_m: [parseFloat(bxOx.value), parseFloat(bxOy.value), parseFloat(bxOz.value)],
    }
  };
  await fetch('/api/options', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(patch)});
}
function copyCamYaml() {
  const txt = `  camera_box_tcp:\\n    size_m: [${bxSx.value}, ${bxSy.value}, ${bxSz.value}]\\n    center_offset_from_cam_m: [${bxOx.value}, ${bxOy.value}, ${bxOz.value}]`;
  navigator.clipboard?.writeText(txt).catch(() => {});
}
document.getElementById('dRaw').addEventListener('change', e => pushOpt('show_raw', !!e.target.checked));
document.getElementById('ptSz').addEventListener('input', e => {
  document.getElementById('ptSzVal').textContent = e.target.value + ' px';
});

// 20261129-04 read-only offline page: disable every control that would POST
// config/recording actions (camera/view buttons stay local and keep working).
if (S3D_READ_ONLY) {
  document.querySelectorAll('aside.right input, aside.right select, aside.right button').forEach(el => { el.disabled = true; });
  const dRawEl = document.getElementById('dRaw');
  if (dRawEl) dRawEl.disabled = true;
  const hdrNote = document.querySelector('header div:last-child');
  if (hdrNote) hdrNote.textContent = '左键旋转 · 右键平移 · 滚轮缩放 · 离线只读 (POST 已禁用)';
}

let polling = false;
async function pollOnce() {
  if (polling) return;
  polling = true;
  try {
    const r = await fetch('/api/state', {cache: 'no-store'});
    if (!r.ok) return;
    const st = await r.json();
    updateUIState(st);
    const clearRgb = document.getElementById('dShade').value === 'clear_rgb';
    if (st.seq !== scene.lastSeq || clearRgb !== scene.lastClearRgb) {
      const path = clearRgb ? '/api/textured-mesh.bin' : '/api/mesh.bin';
      const [br, mr] = await Promise.all([
        fetch('/api/scene.bin', {cache: 'no-store'}),
        fetch(path, {cache: 'no-store'}),
      ]);
      if (br.ok) parseSceneBin(await br.arrayBuffer());
      if (mr.ok) {
        const buf = await mr.arrayBuffer();
        const ok = clearRgb ? await parseTexturedMeshBin(buf) : parseMeshBin(buf);
        if (ok) {
          scene.lastSeq = st.seq;
          scene.lastClearRgb = clearRgb;
        }
        updateRgbTextureStatus();
      }
    }
  } catch (_) {
  } finally {
    polling = false;
  }
}
setInterval(pollOnce, 120);
pollOnce();
requestAnimationFrame(render);
</script>
</body>
</html>
"""


_SHADE_FLAT_DIAG_OPTION = '          <option value="flat_diag">逐面法线诊断 (flat)</option>'

_OFFLINE_NBV_JS = r'''
const nbvStyle = document.createElement('style');
nbvStyle.textContent = `
  body.nbv main { grid-template-columns: minmax(0,1fr); }
  body.nbv aside, body.nbv .legend, body.nbv #warnBanner, body.nbv header .pill { display: none !important; }
  @media (max-width: 650px) { body.nbv header > div:last-child { display:none; } }
`;
document.head.append(nbvStyle);
document.body.classList.add('nbv');
document.title = 'rebotRS 离线补看';
document.querySelector('.brand span').textContent = 'rebotRS · 离线补看';
vpWrap.querySelector('.cam-bar button:last-child').textContent = '首帧相机视角';
const nbvPanel = document.createElement('div');
nbvPanel.style.cssText = 'position:absolute;left:12px;bottom:12px;z-index:8;max-width:calc(100% - 24px);background:#132432;border:1px solid #53798e;border-radius:8px;padding:8px 12px';
nbvPanel.innerHTML = `<div class="row" style="flex-wrap:wrap"><strong>离线补看</strong><select id="nbvTarget" aria-label="选择补看物体"></select><button id="nbvRequest" disabled>申请补看 (N)</button></div><div id="nbvStatus" role="status" style="margin-top:6px;color:#c7dce7">正在加载离线数据…</div><div style="margin-top:5px;color:#adc6d3;font-size:11px">灰底 = 未观测或未绘制 · 蓝点 = 第二帧新测点</div>`;
vpWrap.append(nbvPanel);
const nbvSelect = document.getElementById('nbvTarget');
const nbvButton = document.getElementById('nbvRequest');
const nbvStatus = document.getElementById('nbvStatus');
const nbvVbo = gl.createBuffer();
const nbvMarkers = new Map();
let nbvData = null, nbvResult = null, nbvCount = 0, nbvView = null, nbvDown = null, nbvBusy = false;
const NBV_TOKEN = '__NBV_TOKEN__';

function nbvCenter({bounds_xyz_m: [lo, hi]}) {
  return lo.map((x, i) => (x + hi[i]) * 0.5);
}

function nbvOrbit(from, at) {
  const [x,y,z] = from.map((v,i) => v - at[i]);
  cam.mode = 'orbit';
  cam.tgt = at;
  cam.dist = Math.max(0.24, Math.hypot(x,y,z));
  cam.yaw = Math.atan2(y,x);
  cam.pitch = Math.atan2(z,Math.hypot(x,y));
}

function nbvRayHit(eye, ray, [lo, hi]) {
  let enter = 0.02, leave = 10;
  for (let i = 0; i < 3; i++) {
    if (Math.abs(ray[i]) < 1e-9) {
      if (eye[i] < lo[i] || eye[i] > hi[i]) return Infinity;
      continue;
    }
    const a = (lo[i] - eye[i]) / ray[i], b = (hi[i] - eye[i]) / ray[i];
    enter = Math.max(enter, Math.min(a,b));
    leave = Math.min(leave, Math.max(a,b));
    if (enter > leave) return Infinity;
  }
  return enter;
}

function nbvSelectTarget(id) {
  nbvSelect.value = id;
  nbvCount = 0;
  nbvResult = null;
  nbvButton.disabled = !id || nbvBusy;
  nbvStatus.textContent = id ? `${nbvData.targets[id].label} 已选 · 按 N 或点「申请补看」。` : '点选画面中的物体。';
  for (const [key, marker] of nbvMarkers) {
    marker.setAttribute('aria-pressed', String(id === key));
    marker.style.borderColor = id === key ? '#f6ba61' : '#6593a9';
  }
}

async function nbvLiveRequest() {
  const id = nbvSelect.value;
  if (!id || nbvBusy) return;
  nbvBusy = true;
  nbvButton.disabled = true;
  try {
    const r = await fetch('/api/nbv/request', {method:'POST', cache:'no-store',
      headers:{'Content-Type':'application/json','X-NBV-Token':NBV_TOKEN}, body: JSON.stringify({target:id})});
    const j = await r.json();
    if (!j.ok) { nbvStatus.textContent = j.message || '补看请求被拒绝。'; return; }
    for (;;) {
      await new Promise(res => setTimeout(res, 400));
      const s = await (await fetch('/api/nbv/status', {cache:'no-store'})).json();
      nbvStatus.textContent = s.message;
      if (s.phase === 'failed') return;
      if (s.phase === 'done') {
        const d = await fetch('/api/offline-nbv', {cache:'no-store'});
        if (d.ok) { nbvData = await d.json(); nbvShow(); }
        return;
      }
    }
  } catch (_) {
    nbvStatus.textContent = '补看请求失败。';
  } finally {
    nbvBusy = false;
    nbvButton.disabled = !nbvSelect.value;
  }
}

function nbvRequest() {
  if (!nbvSelect.value) return;
  if (nbvData.live) { nbvLiveRequest(); return; }
  nbvShow();
}

function nbvShow() {
  nbvResult = nbvData.targets[nbvSelect.value];
  const p = new Float32Array(nbvResult.points_xyzrgb);
  gl.bindBuffer(gl.ARRAY_BUFFER, nbvVbo);
  gl.bufferData(gl.ARRAY_BUFFER, p, gl.STATIC_DRAW);
  nbvCount = p.length / 6;
  if (nbvCount && nbvData.second_camera_xyz_m) nbvOrbit(nbvData.second_camera_xyz_m, nbvCenter(nbvResult));
  const s = nbvResult.suggestion;
  const optical = s ? `建议${s.side === 'left' ? '左' : '右'}斜上方（${s.rays} 条潜在视线；未验可达或路径）。` : '无补看视角建议。';
  const evidence = nbvCount ? `蓝点：第二帧新增 ${nbvResult.new_voxels} 个表面体素。` : '';
  nbvStatus.textContent = `${optical} ${evidence} ${nbvResult.reason}`;
}

function drawOfflineNbv(w, h, pointSize, eye, tgt, up) {
  nbvView = {eye, tgt, up};
  const maxY = h - nbvPanel.offsetHeight - 20;
  for (const [key, marker] of nbvMarkers) {
    const p = proj2D(curMvp, nbvData.targets[key].anchor_xyz_m, w, h);
    marker.hidden = !p || p[0] < 20 || p[0] > w - 20 || p[1] < 32 || p[1] > maxY;
    if (!marker.hidden) { marker.style.left = `${p[0]}px`; marker.style.top = `${p[1]}px`; }
  }
  if (nbvCount) drawPts6(nbvVbo, nbvCount, pointSize * 1.5, 0, -1e9);
  if (nbvResult?.suggestion) {
    const s = nbvResult.suggestion;
    const [x, y, z] = s.camera_xyz_m;
    drawLines([...s.camera_xyz_m, ...s.aim_xyz_m, x-0.015,y,z, x+0.015,y,z,
      x,y-0.015,z, x,y+0.015,z, x,y,z-0.015, x,y,z+0.015], [0.99,0.69,0.31,1]);
  }
}

nbvSelect.addEventListener('change', () => {
  nbvSelectTarget(nbvSelect.value);
  if (nbvSelect.value) nbvButton.focus();
});
glCanvas.addEventListener('mousedown', e => { nbvDown = [e.clientX, e.clientY]; });
glCanvas.addEventListener('click', e => {
  if (!nbvData || !nbvView || !nbvDown || e.shiftKey || Math.hypot(e.clientX - nbvDown[0], e.clientY - nbvDown[1]) > 5) return;
  const {eye, tgt, up} = nbvView;
  const r = glCanvas.getBoundingClientRect();
  const k = Math.tan(48 * Math.PI / 360) / r.height;
  const x = (2 * (e.clientX - r.left) - r.width) * k;
  const y = (r.height - 2 * (e.clientY - r.top)) * k;
  const fwd = norm3(tgt.map((v,i) => v - eye[i]));
  const right = norm3(cross3(fwd, up));
  const vertical = cross3(right, fwd);
  const ray = fwd.map((v,i) => v + x * right[i] + y * vertical[i]);
  let selected = '', best = Infinity;
  for (const [id, target] of Object.entries(nbvData.targets)) {
    const hit = nbvRayHit(eye, ray, target.bounds_xyz_m);
    if (hit < best) { selected = id; best = hit; }
  }
  nbvSelectTarget(selected);
});
nbvButton.addEventListener('click', nbvRequest);
window.addEventListener('keydown', e => {
  if (e.code !== 'KeyN' || e.repeat || e.ctrlKey || e.altKey || e.metaKey || nbvButton.disabled ||
      e.target.matches?.('input,textarea,select,[contenteditable]')) return;
  e.preventDefault();
  nbvRequest();
});
for (const id of ['dGrid','dRobot','dCamBox','dObj']) document.getElementById(id).checked = false;
document.getElementById('dShade').value = 'clear_rgb';
(async () => {
  try {
    const r = await fetch('/api/offline-nbv', {cache:'no-store'});
    if (!r.ok) throw Error('missing offline data');
    nbvData = await r.json();
    const title = nbvPanel.querySelector('strong');
    title.textContent = nbvData.live ? '实时补看 · 真机' : nbvData.source === 'synthetic' ? '离线补看 · 合成演示' : '离线补看 · 录包';
    if (nbvData.live) {
      document.title = 'rebotRS 实时补看';
      document.querySelector('.brand span').textContent = 'rebotRS · 实时补看';
    }
    nbvSelect.add(new Option('选择物体', ''));
    for (const [id, target] of Object.entries(nbvData.targets)) {
      nbvSelect.add(new Option(target.label, id));
      const marker = document.createElement('button');
      marker.textContent = target.label;
      marker.type = 'button';
      marker.hidden = true;
      marker.style.cssText = 'position:absolute;z-index:6;transform:translate(-50%,-100%);border-color:#6593a9;background:#183042;white-space:nowrap';
      marker.addEventListener('click', () => nbvSelectTarget(id));
      nbvMarkers.set(id, marker);
      vpWrap.append(marker);
    }
    nbvSelectTarget('');
    const targets = Object.values(nbvData.targets);
    if (targets.length) {
      const at = [0,0,0];
      for (const target of targets) nbvCenter(target).forEach((x,i) => { at[i] += x / targets.length; });
      nbvOrbit(nbvData.first_camera_xyz_m, at);
    }
    if (!nbvMarkers.size) nbvStatus.textContent = '这帧没有可点选的前景物体。';
  } catch (_) { nbvStatus.textContent = '离线补看数据加载失败。'; }
})();
'''


_EMBED_NBV_JS = r'''
const NBV_TOKEN = '__NBV_TOKEN__';
const nbvPanel = document.createElement('div');
nbvPanel.style.cssText = 'position:absolute;left:12px;bottom:12px;z-index:8;max-width:calc(100% - 24px);background:#132432;border:1px solid #53798e;border-radius:8px;padding:8px 12px';
nbvPanel.innerHTML = `<div class="row" style="flex-wrap:wrap"><strong>实时补看 · 真机</strong><select id="nbvTarget" aria-label="选择补看物体"></select><select id="nbvMode" aria-label="补看方式"><option value="top">俯视近看</option><option value="oblique" selected>斜视 30~50°</option><option value="side">侧绕 70~90°</option></select><button id="nbvRequest" disabled>申请补看 (N)</button></div><div id="nbvStatus" role="status" style="margin-top:6px;color:#c7dce7">点选画面中的物体（绿框）。</div><div style="margin-top:5px;color:#adc6d3;font-size:11px">N = 机械臂自动移到斜上方补看并回原位 · 蓝点 = 第二帧新测点 · Ctrl+Space 急停</div>`;
vpWrap.append(nbvPanel);
const nbvSelect = document.getElementById('nbvTarget');
const nbvButton = document.getElementById('nbvRequest');
const nbvStatus = document.getElementById('nbvStatus');
const nbvVbo = gl.createBuffer();
let nbvSel = '', nbvBusy = false, nbvCount = 0, nbvView = null, nbvDown = null, nbvIds = '';

function nbvObjs() { return (scene.state && scene.state.objects) || []; }
function nbvLabel(o) { return o.semantic_label ? `${o.id} ${o.semantic_label}` : o.id; }
function nbvFind(id) { return nbvObjs().find(o => o.id === id); }

function nbvRefresh() {
  const objs = nbvObjs();
  const ids = objs.map(o => o.id).join('|');
  if (ids === nbvIds) return;
  nbvIds = ids;
  nbvSelect.innerHTML = '';
  nbvSelect.add(new Option('选择物体', ''));
  for (const o of objs) nbvSelect.add(new Option(nbvLabel(o), o.id));
  if (nbvSel && !nbvFind(nbvSel)) nbvSelectTarget('');
  nbvSelect.value = nbvSel;
}
setInterval(nbvRefresh, 800);

function nbvSelectTarget(id) {
  nbvSel = id;
  nbvSelect.value = id;
  nbvButton.disabled = !id || nbvBusy;
  if (!nbvBusy) nbvStatus.textContent = id ? `${nbvLabel(nbvFind(id))} 已选 · 按 N 或点「申请补看」。` : '点选画面中的物体（绿框）。';
}

function nbvRayHit(eye, ray, lo, hi) {
  let enter = 0.02, leave = 10;
  for (let i = 0; i < 3; i++) {
    if (Math.abs(ray[i]) < 1e-9) {
      if (eye[i] < lo[i] || eye[i] > hi[i]) return Infinity;
      continue;
    }
    const a = (lo[i] - eye[i]) / ray[i], b = (hi[i] - eye[i]) / ray[i];
    enter = Math.max(enter, Math.min(a,b));
    leave = Math.min(leave, Math.max(a,b));
    if (enter > leave) return Infinity;
  }
  return enter;
}

function nbvOrbit(from, at) {
  const [x,y,z] = from.map((v,i) => v - at[i]);
  cam.mode = 'orbit';
  cam.tgt = at;
  cam.dist = Math.max(0.24, Math.hypot(x,y,z));
  cam.yaw = Math.atan2(y,x);
  cam.pitch = Math.atan2(z,Math.hypot(x,y));
}

async function nbvRequest() {
  const o = nbvFind(nbvSel);
  if (!o || nbvBusy) return;
  nbvBusy = true;
  nbvButton.disabled = true;
  nbvCount = 0;
  try {
    const r = await fetch('/api/nbv/request', {method:'POST', cache:'no-store',
      headers:{'Content-Type':'application/json','X-NBV-Token':NBV_TOKEN},
      body: JSON.stringify({target:o.id, center_xyz_m:o.center_xyz_m, mode:document.getElementById('nbvMode').value})});
    const j = await r.json();
    if (!j.ok) { nbvStatus.textContent = j.message || '补看请求被拒绝。'; return; }
    for (;;) {
      await new Promise(res => setTimeout(res, 400));
      const s = await (await fetch('/api/nbv/status', {cache:'no-store'})).json();
      nbvStatus.textContent = s.message;
      if (s.phase === 'failed') return;
      if (s.phase === 'done') {
        const d = await (await fetch('/api/offline-nbv', {cache:'no-store'})).json();
        const res = d.result;
        if (res) {
          const p = new Float32Array(res.points_xyzrgb);
          gl.bindBuffer(gl.ARRAY_BUFFER, nbvVbo);
          gl.bufferData(gl.ARRAY_BUFFER, p, gl.STATIC_DRAW);
          nbvCount = p.length / 6;
          if (nbvCount && res.second_camera_xyz_m) nbvOrbit(res.second_camera_xyz_m, res.center_xyz_m);
          nbvStatus.textContent = `${s.message} ${res.reason}`;
        }
        return;
      }
    }
  } catch (_) {
    nbvStatus.textContent = '补看请求失败。';
  } finally {
    nbvBusy = false;
    nbvButton.disabled = !nbvSel;
  }
}

function drawOfflineNbv(w, h, pointSize, eye, tgt, up) {
  nbvView = {eye, tgt, up};
  if (nbvCount) drawPts6(nbvVbo, nbvCount, pointSize * 1.5, 0, -1e9);
}

nbvSelect.addEventListener('change', () => { nbvSelectTarget(nbvSelect.value); if (nbvSelect.value) nbvButton.focus(); });
glCanvas.addEventListener('mousedown', e => { nbvDown = [e.clientX, e.clientY]; });
glCanvas.addEventListener('click', e => {
  if (!nbvView || !nbvDown || e.shiftKey || Math.hypot(e.clientX - nbvDown[0], e.clientY - nbvDown[1]) > 5) return;
  const {eye, tgt, up} = nbvView;
  const r = glCanvas.getBoundingClientRect();
  const k = Math.tan(48 * Math.PI / 360) / r.height;
  const x = (2 * (e.clientX - r.left) - r.width) * k;
  const y = (r.height - 2 * (e.clientY - r.top)) * k;
  const fwd = norm3(tgt.map((v,i) => v - eye[i]));
  const right = norm3(cross3(fwd, up));
  const vertical = cross3(right, fwd);
  const ray = fwd.map((v,i) => v + x * right[i] + y * vertical[i]);
  let selected = '', best = Infinity;
  for (const o of nbvObjs()) {
    const hit = nbvRayHit(eye, ray, o.min_xyz_m, o.max_xyz_m);
    if (hit < best) { selected = o.id; best = hit; }
  }
  if (selected) nbvSelectTarget(selected);
});
nbvButton.addEventListener('click', nbvRequest);
window.addEventListener('keydown', e => {
  if (e.code !== 'KeyN' || e.repeat || e.ctrlKey || e.altKey || e.metaKey || nbvButton.disabled ||
      e.target.matches?.('input,textarea,select,[contenteditable]')) return;
  e.preventDefault();
  nbvRequest();
});
'''


class Scene3DServer:
    """Thread-safe loopback HTTP server for the live WebGL2 3D RViz viewer."""

    def __init__(
        self,
        worker: Scene3DWorker,
        host: str = "127.0.0.1",
        port: int = 8766,
        *,
        read_only: bool = False,
        offline_nbv: Optional[dict[str, Any]] = None,
        nbv_controller: Optional[Any] = None,
    ) -> None:
        self._worker = worker
        self._host = str(host or "127.0.0.1")
        self._port = int(port)
        self._read_only = bool(read_only)
        self._page_html = _HTML_PAGE.replace(
            "__S3D_READ_ONLY__", "true" if self._read_only else "false"
        ).replace(
            "__S3D_SHADE_OPTIONS__",
            _SHADE_FLAT_DIAG_OPTION if self._read_only else "",
        )
        self._offline_nbv_json: Optional[bytes] = None
        self._nbv = nbv_controller
        self._nbv_token = secrets.token_urlsafe(16)
        embed = nbv_controller is not None and bool(nbv_controller.payload().get('embed'))
        if nbv_controller is not None:
            if self._host != '127.0.0.1' or not (self._read_only or embed):
                raise ValueError('live NBV requires a loopback server (read-only unless embedded)')
            offline_nbv = nbv_controller.payload()
        if embed:
            self._offline_nbv_json = None
            self._page_html = self._page_html.replace(
                '  // 2D text overlay',
                '  drawOfflineNbv(W, H, ptBase, eye, tgt, up);\n  // 2D text overlay', 1,
            ).replace('</script>', _EMBED_NBV_JS.replace('__NBV_TOKEN__', self._nbv_token) + '\n</script>', 1)
        elif offline_nbv is not None:
            if not self._read_only or self._host != '127.0.0.1':
                raise ValueError('offline NBV requires a read-only loopback server')
            self._offline_nbv_json = json.dumps(offline_nbv, ensure_ascii=False, allow_nan=False).encode('utf-8')
            self._page_html = self._page_html.replace(
                '  // 2D text overlay',
                '  drawOfflineNbv(W, H, ptBase, eye, tgt, up);\n  // 2D text overlay', 1,
            ).replace('</script>', _OFFLINE_NBV_JS.replace('__NBV_TOKEN__', self._nbv_token) + '\n</script>', 1).replace(
                'gl.clearColor(0.03, 0.045, 0.065, 1.0);',
                'gl.clearColor(0.33, 0.39, 0.42, 1.0);', 1,
            )
        self._httpd: Optional[_ThreadingHttpServer] = None
        self._th: Optional[threading.Thread] = None

    @property
    def port(self) -> int:
        return self._port

    @property
    def url(self) -> str:
        return f"http://{self._host}:{self._port}"

    def _empty_state_dict(self) -> dict[str, Any]:
        return {
            "seq": 0,
            "fps": 0.0,
            "latency_ms": 0.0,
            "eff_min_h_mm": None,
            "workspace": {
                "x_m": list(self._worker.cfg.workspace_x_m),
                "y_m": list(self._worker.cfg.workspace_y_m),
                "z_m": list(self._worker.cfg.workspace_z_m),
                "voxel_size_m": self._worker.cfg.voxel_size_m,
                "esdf_slice_z_m": self._worker.cfg.esdf_slice_z_m,
            },
            "plane": {"plane_ok": False, "reason": "等待首帧深度数据"},
            "ref": {"state": "off", "progress": "0/5", "reason": ""},
            "self_mask": {"enabled": self._worker.cfg.self_mask_enabled, "calibrated": False, "calibrating": "", "mask_px": 0},
            "denoiser": {"raw_valid_count": 0, "denoised_valid_count": 0, "flying_removed": 0, "buffer_fill": 0},
            "mesh": {"enabled": self._worker.cfg.mesh_enabled, "stride": self._worker.cfg.mesh_stride,
                     "shade_mode": self._worker.cfg.mesh_shade_mode, "n_verts": 0, "n_tris": 0, "build_ms": 0.0},
            "sdk_depth_filters": {"enabled": bool(self._worker.cfg.sdk_depth_filters), "active": []},
            "counts": {"denoised_pts": 0, "raw_pts": 0, "occ_voxels": 0, "unk_voxels": 0, "objects": 0,
                       "mesh_verts": 0, "mesh_tris": 0},
            "objects": [],
            "robot": {"links": [], "fingers": [], "camera_box": None, "frustum": None},
            "options": self._worker.current_options(),
            "warnings": ["等待首帧深度数据…"],
        }

    def start(self) -> str:
        if self._httpd is not None:
            return self.url
        srv = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return

            def _send_bytes(self, code: int, ctype: str, data: bytes) -> None:
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _send_json(self, code: int, payload: Any) -> None:
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self._send_bytes(code, "application/json; charset=utf-8", body)

            def _read_json(self) -> Optional[dict[str, Any]]:
                try:
                    n = int(self.headers.get("Content-Length") or 0)
                except ValueError:
                    return None
                if n <= 0 or n > 65536:
                    return None
                try:
                    obj = json.loads(self.rfile.read(n).decode("utf-8"))
                except Exception:
                    return None
                return obj if isinstance(obj, dict) else None

            def do_GET(self) -> None:
                path = self.path.split("?", 1)[0]
                if path in ("/", "/index.html"):
                    self._send_bytes(200, "text/html; charset=utf-8", srv._page_html.encode("utf-8"))
                    return
                if path == "/api/state":
                    snap: Optional[Scene3DSnapshot] = srv._worker.get_latest()
                    self._send_json(200, snap.state_dict if snap is not None else srv._empty_state_dict())
                    return
                if path == "/api/scene.bin":
                    snap = srv._worker.get_latest()
                    if snap is not None:
                        pkt = snap.binary_packet
                    else:
                        c = srv._worker.cfg
                        pkt = pack_scene_binary(
                            seq=0,
                            denoised_xyzrgb=np.zeros((0, 6), dtype=np.float32),
                            raw_xyzrgb=np.zeros((0, 6), dtype=np.float32),
                            occ_xyzrgb=np.zeros((0, 6), dtype=np.float32),
                            unk_xyz=np.zeros((0, 3), dtype=np.float32),
                            esdf_slice=np.zeros((2, 2), dtype=np.float32),
                            esdf_z_m=c.esdf_slice_z_m,
                            cfg=c,
                        )
                    self._send_bytes(200, "application/octet-stream", pkt)
                    return
                if path == "/api/mesh.bin":
                    snap = srv._worker.get_latest()
                    pkt = snap.mesh_packet if (snap is not None and snap.mesh_packet) else empty_mesh_packet(
                        snap.seq if snap is not None else 0
                    )
                    self._send_bytes(200, "application/octet-stream", pkt)
                    return
                if path == '/api/textured-mesh.bin':
                    pkt = _pack_textured_mesh(srv._worker.get_latest())
                    self._send_bytes(200, 'application/octet-stream', pkt)
                    return
                if path == '/api/nbv/status' and srv._nbv is not None:
                    self._send_json(200, srv._nbv.status())
                    return
                if path == '/api/offline-nbv' and srv._nbv is not None:
                    body = json.dumps(srv._nbv.payload(), ensure_ascii=False, allow_nan=False).encode('utf-8')
                    self._send_bytes(200, 'application/json; charset=utf-8', body)
                    return
                if path == '/api/offline-nbv' and srv._offline_nbv_json is not None:
                    self._send_bytes(200, 'application/json; charset=utf-8', srv._offline_nbv_json)
                    return
                self.send_error(404)

            def _nbv_post_allowed(self) -> bool:
                host = f"127.0.0.1:{srv._port}"
                origin = self.headers.get("Origin")
                return (
                    self.headers.get("Host") == host
                    and (origin is None or origin == f"http://{host}")
                    and str(self.headers.get("Content-Type", "")).split(";")[0].strip() == "application/json"
                    and secrets.compare_digest(str(self.headers.get("X-NBV-Token", "")), srv._nbv_token)
                )

            def do_POST(self) -> None:
                path = self.path.split("?", 1)[0]
                if path == "/api/nbv/request" and srv._nbv is not None:
                    if not self._nbv_post_allowed():
                        self.send_error(403)
                        return
                    body = self._read_json()
                    target = body.get("target") if body else None
                    if not isinstance(target, str) or not target:
                        self._send_json(400, {"ok": False, "message": "invalid target"})
                        return
                    ok, msg = srv._nbv.request(target, body)
                    self._send_json(200 if ok else 409, {"ok": ok, "message": msg})
                    return
                if path != "/api/options":
                    self.send_error(404)
                    return
                if srv._read_only:
                    self.send_error(405)
                    return
                body = self._read_json()
                if body is None:
                    self._send_json(400, {"error": "invalid JSON body"})
                    return
                try:
                    body_copy = dict(body)
                    action = body_copy.pop("action", None)
                    sdk_req = body_copy.pop("sdk_depth_filters", None)
                    opts = None
                    if action is not None:
                        act = str(action).strip()
                        if act == "calib_self_mask":
                            srv._worker.request_self_mask_calib()
                        elif act == "clear_self_mask":
                            srv._worker.clear_self_mask()
                        elif act == "calib_empty_table":
                            srv._worker.request_empty_table_calib()
                        elif act == "clear_empty_table":
                            srv._worker.clear_empty_table()
                        elif act == "start_recording":
                            srv._worker.start_recording()
                        elif act == "stop_recording":
                            srv._worker.stop_recording()
                        elif act == "capture_keyframe":
                            srv._worker.capture_diagnostic_frame()
                        else:
                            raise ValueError(f"unknown action: {act!r}")
                    if sdk_req is not None:
                        if not isinstance(sdk_req, bool):
                            raise ValueError("sdk_depth_filters must be bool")
                        srv._worker.set_sdk_depth_filters(bool(sdk_req))
                    opts = srv._worker.update_options(body_copy)
                except ValueError as exc:
                    self._send_json(400, {"error": str(exc)})
                    return
                self._send_json(200, {"ok": True, "options": opts})

        httpd = _ThreadingHttpServer((self._host, self._port), _Handler)
        self._port = int(httpd.server_address[1])
        self._httpd = httpd
        self._th = threading.Thread(
            target=httpd.serve_forever, kwargs={"poll_interval": 0.15},
            name="scene-3d-ui", daemon=True,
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
