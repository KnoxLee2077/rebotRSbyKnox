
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
