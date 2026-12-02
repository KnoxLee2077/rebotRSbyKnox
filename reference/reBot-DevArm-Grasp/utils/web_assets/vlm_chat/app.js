
const feed = document.getElementById('feed');
const txt = document.getElementById('txt');
const autoChk = document.getElementById('autoChk');
let isComposing = false;
let lastMsgCount = -1;
let userSyncedChk = false;

txt.addEventListener('compositionstart', () => { isComposing = true; });
txt.addEventListener('compositionend', () => { isComposing = false; });
txt.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !isComposing && !e.isComposing) {
    e.preventDefault();
    sendChat();
  }
});

function esc(s) {
  const d = document.createElement('div');
  d.textContent = s == null ? '' : String(s);
  return d.innerHTML;
}

function renderState(st) {
  const pill = document.getElementById('statePill');
  pill.textContent = st.busy ? ('忙碌: ' + (st.busy_reason || '执行中')) : (st.status_text || '空闲就绪');
  pill.className = 'pill' + (st.busy ? ' busy' : '');
  document.getElementById('vocabCnt').textContent = st.vocab_count ?? '-';
  document.getElementById('promptInfo').textContent = '当前指令: ' + (st.prompt || '未设定（默认选优）');
  document.getElementById('lockInfo').textContent = '锁定: ' + (st.locked_label || '无');
  document.getElementById('btnGrasp').disabled = !!st.busy;
  document.getElementById('btnOpen').disabled = !!st.busy;
  document.getElementById('btnSend').disabled = !!st.busy;
  document.getElementById('btnVlm').textContent = st.vlm_enabled ? '暂停 VLM' : '启用 VLM';
  if (!userSyncedChk) { autoChk.checked = !!st.auto_grasp; }
  const msgs = st.messages || [];
  if (msgs.length !== lastMsgCount) {
    lastMsgCount = msgs.length;
    feed.innerHTML = msgs.map(m =>
      `<div class="msg ${esc(m.role)}"><div>${esc(m.text)}</div><div class="ts">${esc(m.ts)}</div></div>`
    ).join('');
    feed.scrollTop = feed.scrollHeight;
  }
}

async function poll() {
  try {
    const r = await fetch('/api/state', {cache: 'no-store'});
    if (r.ok) { renderState(await r.json()); }
  } catch (_) {}
}

async function sendChat(overrideText) {
  const text = (overrideText !== undefined ? overrideText : txt.value).trim();
  if (!text) return;
  if (overrideText === undefined) txt.value = '';
  const r = await fetch('/api/chat', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({text, auto_grasp: !!autoChk.checked}),
  });
  await poll();
  if (!r.ok) {
    const j = await r.json().catch(() => ({}));
    if (j.error) alert(j.error);
  }
}

function quickSend(q) { sendChat(q); }

async function onAutoToggle() {
  userSyncedChk = true;
  await fetch('/api/action', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({action: 'set_auto_grasp', auto_grasp: !!autoChk.checked}),
  });
  userSyncedChk = false;
  await poll();
}

async function sendAction(action) {
  const r = await fetch('/api/action', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({action}),
  });
  await poll();
  if (!r.ok) {
    const j = await r.json().catch(() => ({}));
    if (j.error) alert(j.error);
  }
}

setInterval(poll, 450);
poll();
