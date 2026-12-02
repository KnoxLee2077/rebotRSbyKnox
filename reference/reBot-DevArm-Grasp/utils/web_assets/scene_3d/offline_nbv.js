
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
