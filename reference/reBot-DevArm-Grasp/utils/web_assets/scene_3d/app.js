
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
  const oLiveEl = document.getElementById('oLiveMap');
  if (oLiveEl) oLiveEl.checked = !!opt.persistent_map_enabled;
  const lm = st.persistent_map || {};
  const lmEl = document.getElementById('liveMapState');
  if (lmEl) {
    lmEl.textContent = lm.enabled
      ? (lm.error ? `异常: ${lm.error}` : `${lm.mode || 'still'} | occ=${lm.occ ?? 0} free=${lm.free ?? 0} | ${lm.backend || 'py'} (${(lm.last_integrate_ms ?? 0).toFixed(1)}ms)`)
      : 'off';
  }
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
  const txt = `  camera_box_tcp:\n    size_m: [${bxSx.value}, ${bxSy.value}, ${bxSz.value}]\n    center_offset_from_cam_m: [${bxOx.value}, ${bxOy.value}, ${bxOz.value}]`;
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
