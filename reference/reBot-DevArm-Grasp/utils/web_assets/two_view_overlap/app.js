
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
