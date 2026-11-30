"""L4 local Web real-time chat & video console for semantic grasp (20261128-02).

Zero external web dependencies — pure Python stdlib ``http.server`` +
OpenCV JPEG encoding, bound strictly to loopback (``127.0.0.1``).

Main loop pushes frames via ``update_frame()``, state via ``set_state()``,
chat responses via ``add_message()``, and polls operator commands cleanly
with ``poll_command()`` without ever blocking the camera/IK/RT threads.
"""

from __future__ import annotations

import http.server
import json
import queue
import socketserver
import threading
import time
from typing import Any, Optional

import cv2
import numpy as np


_HTML_PAGE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>rebotRS 语义抓取实时控制台</title>
<style>
  :root {
    --bg: #0f141b; --card: #18202b; --line: #283342; --fg: #e7eef7;
    --muted: #8ca0b8; --accent: #38bdf8; --ok: #22c55e; --warn: #f59e0b;
    --danger: #ef4444; --user: #1d4ed8; --bot: #1f2a38;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: "Noto Sans SC", system-ui, -apple-system, sans-serif;
         background: var(--bg); color: var(--fg); height: 100vh; display: flex;
         flex-direction: column; overflow: hidden; }
  header { padding: 10px 16px; border-bottom: 1px solid var(--line);
           display: flex; align-items: center; justify-content: space-between;
           background: #131a23; font-size: 14px; }
  .brand { font-weight: 700; display: flex; align-items: center; gap: 10px; }
  .pill { padding: 2px 8px; border-radius: 999px; font-size: 12px;
          background: #203044; color: var(--accent); }
  .pill.busy { background: #3b2a10; color: var(--warn); }
  main { flex: 1; display: grid; grid-template-columns: 1.25fr 1fr; gap: 12px;
         padding: 12px; min-height: 0; }
  @media (max-width: 960px) { main { grid-template-columns: 1fr; overflow-y: auto; } }
  .panel { background: var(--card); border: 1px solid var(--line); border-radius: 10px;
           display: flex; flex-direction: column; min-height: 0; overflow: hidden; }
  .video-wrap { flex: 1; background: #090c10; display: flex; align-items: center;
                justify-content: center; min-height: 0; position: relative; }
  .video-wrap img { max-width: 100%; max-height: 100%; object-fit: contain; }
  .toolbar { padding: 10px 12px; border-top: 1px solid var(--line);
             display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  button { border: 1px solid var(--line); background: #222d3c; color: var(--fg);
           padding: 7px 13px; border-radius: 7px; font-size: 13px; cursor: pointer;
           transition: 0.12s; }
  button:hover:not(:disabled) { border-color: var(--accent); background: #29384b; }
  button:disabled { opacity: 0.45; cursor: not-allowed; }
  button.primary { background: #0284c7; border-color: #0ea5e9; font-weight: 600; }
  button.primary:hover:not(:disabled) { background: #0369a1; }
  button.warn { background: #92400e; border-color: #d97706; }
  .status-line { padding: 8px 12px; border-top: 1px solid var(--line); font-size: 12px;
                 color: var(--muted); display: flex; justify-content: space-between; gap: 8px; }
  .chat-head { padding: 10px 14px; border-bottom: 1px solid var(--line);
               display: flex; justify-content: space-between; align-items: center; }
  .chat-feed { flex: 1; overflow-y: auto; padding: 12px; display: flex;
               flex-direction: column; gap: 10px; }
  .msg { max-width: 88%; padding: 9px 12px; border-radius: 10px; font-size: 13.5px;
         line-height: 1.45; word-break: break-word; }
  .msg.user { align-self: flex-end; background: var(--user); }
  .msg.assistant { align-self: flex-start; background: var(--bot); border: 1px solid var(--line); }
  .msg.system { align-self: center; background: #141b24; color: var(--muted);
                font-size: 12px; border: 1px dashed var(--line); max-width: 96%; }
  .msg .ts { font-size: 11px; opacity: 0.65; margin-top: 4px; }
  .chips { padding: 8px 12px 0; display: flex; flex-wrap: wrap; gap: 6px; }
  .chip { padding: 4px 9px; font-size: 12px; border-radius: 999px;
          background: #1d2735; border: 1px solid var(--line); color: #cde2f7; }
  .compose { padding: 10px 12px 12px; border-top: 1px solid var(--line);
             display: flex; flex-direction: column; gap: 8px; }
  .row { display: flex; gap: 8px; }
  input[type=text] { flex: 1; padding: 9px 11px; border-radius: 8px;
                     border: 1px solid var(--line); background: #0f151d;
                     color: var(--fg); font-size: 14px; outline: none; }
  input[type=text]:focus { border-color: var(--accent); }
  label.chk { display: flex; align-items: center; gap: 6px; font-size: 12.5px;
              color: #cbd5e1; cursor: pointer; user-select: none; }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span>rebotRS 语义抓取控制台</span>
    <span id="statePill" class="pill">空闲就绪</span>
  </div>
  <div style="color:var(--muted);font-size:12px;">
    词表:<span id="vocabCnt">-</span> | 急停始终有效(Ctrl+Space)
  </div>
</header>
<main>
  <section class="panel">
    <div class="video-wrap"><img id="cam" src="/stream.mjpg" alt="live stream" /></div>
    <div class="status-line">
      <span id="promptInfo">当前指令: 未设定</span>
      <span id="lockInfo">锁定: 无</span>
    </div>
    <div class="toolbar">
      <button id="btnGrasp" class="primary" onclick="sendAction('grasp')">执行抓取 (G)</button>
      <button id="btnOpen" onclick="sendAction('open_gripper')">松开夹爪 (U)</button>
      <button onclick="sendAction('clear')">清除锁定</button>
      <button id="btnVlm" class="warn" onclick="sendAction('toggle_vlm')">暂停 VLM</button>
    </div>
  </section>
  <section class="panel">
    <div class="chat-head">
      <strong style="font-size:14px;">语义对话</strong>
      <label class="chk">
        <input id="autoChk" type="checkbox" onchange="onAutoToggle()" />
        <span>说出后自动抓(高置信度)</span>
      </label>
    </div>
    <div id="feed" class="chat-feed"></div>
    <div class="chips">
      <button class="chip" onclick="quickSend('抓取黄色方块')">抓取黄色方块</button>
      <button class="chip" onclick="quickSend('抓取红色')">抓取红色</button>
      <button class="chip" onclick="quickSend('抓取蓝色')">抓取蓝色</button>
      <button class="chip" onclick="quickSend('抓取水瓶')">抓取水瓶</button>
    </div>
    <div class="compose">
      <div class="row">
        <input id="txt" type="text" placeholder="输入想抓的目标（如：抓取黄色方块 / 抓剪刀）…" autocomplete="off" />
        <button id="btnSend" class="primary" onclick="sendChat()">发送</button>
      </div>
    </div>
  </section>
</main>
<script>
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
</script>
</body>
</html>
"""


class _ThreadingHttpServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class VlmChatServer:
    """Thread-safe loopback HTTP server providing live video + semantic chat."""

    def __init__(self, host: str = "127.0.0.1", port: int = 8765,
                 *, max_messages: int = 80) -> None:
        self._host = str(host or "127.0.0.1")
        self._port = int(port)
        self._max_messages = max(10, int(max_messages))
        self._lock = threading.Lock()
        self._frame_cv = threading.Condition()
        self._stop_event = threading.Event()
        self._cmd_q: queue.Queue[dict[str, Any]] = queue.Queue()

        self._last_jpeg: Optional[bytes] = None
        self._frame_seq: int = 0
        self._last_encode_mono: float = 0.0
        self._msg_seq: int = 0
        self._messages: list[dict[str, Any]] = []
        self._state: dict[str, Any] = {
            "busy": False,
            "busy_reason": "",
            "prompt": None,
            "locked_label": "",
            "vlm_enabled": True,
            "auto_grasp": False,
            "status_text": "空闲就绪",
            "vocab_count": 0,
        }
        self._httpd: Optional[_ThreadingHttpServer] = None
        self._th: Optional[threading.Thread] = None

    @property
    def port(self) -> int:
        return self._port

    @property
    def url(self) -> str:
        return f"http://{self._host}:{self._port}"

    def start(self) -> str:
        """Bind loopback socket and start daemon HTTP thread."""
        if self._httpd is not None:
            return self.url
        srv = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return  # keep console clean for grasp logs

            def _send_json(self, code: int, payload: Any) -> None:
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _read_json(self) -> Optional[dict[str, Any]]:
                try:
                    n = int(self.headers.get("Content-Length") or 0)
                except ValueError:
                    return None
                if n <= 0 or n > 65536:
                    return None
                raw = self.rfile.read(n)
                try:
                    obj = json.loads(raw.decode("utf-8"))
                except Exception:
                    return None
                return obj if isinstance(obj, dict) else None

            def do_GET(self) -> None:
                path = self.path.split("?", 1)[0]
                if path in ("/", "/index.html"):
                    body = _HTML_PAGE.encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if path == "/api/state":
                    self._send_json(200, srv.snapshot_state())
                    return
                if path == "/snapshot.jpg":
                    jpeg = srv.latest_jpeg()
                    if jpeg is None:
                        self.send_error(404, "no frame yet")
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(jpeg)))
                    self.end_headers()
                    self.wfile.write(jpeg)
                    return
                if path == "/stream.mjpg":
                    self.send_response(200)
                    self.send_header("Cache-Control", "no-store")
                    self.send_header(
                        "Content-Type",
                        "multipart/x-mixed-replace; boundary=frame",
                    )
                    self.end_headers()
                    last_seq = -1
                    while not srv._stop_event.is_set():
                        jpeg, seq = srv._wait_next_jpeg(last_seq, timeout_s=0.25)
                        if jpeg is None:
                            continue
                        last_seq = seq
                        try:
                            hdr = (
                                b"--frame\r\nContent-Type: image/jpeg\r\n"
                                + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
                            )
                            self.wfile.write(hdr + jpeg + b"\r\n")
                            self.wfile.flush()
                        except (BrokenPipeError, ConnectionResetError, OSError):
                            break
                    return
                self.send_error(404)

            def do_POST(self) -> None:
                path = self.path.split("?", 1)[0]
                body = self._read_json()
                if body is None:
                    self._send_json(400, {"error": "invalid JSON body"})
                    return
                if path == "/api/chat":
                    text = str(body.get("text") or "").strip()
                    if not text:
                        self._send_json(400, {"error": "指令不能为空"})
                        return
                    with srv._lock:
                        if srv._state["busy"]:
                            self._send_json(409, {"error": "机械臂正在执行动作，请稍候"})
                            return
                        if isinstance(body.get("auto_grasp"), bool):
                            srv._state["auto_grasp"] = bool(body["auto_grasp"])
                        auto_g = bool(srv._state["auto_grasp"])
                    srv.add_message("user", text)
                    srv._cmd_q.put({
                        "type": "chat",
                        "text": text,
                        "auto_grasp": auto_g,
                    })
                    self._send_json(200, {"ok": True})
                    return
                if path == "/api/action":
                    act = str(body.get("action") or "").strip().lower()
                    if act not in ("grasp", "clear", "open_gripper",
                                   "toggle_vlm", "set_auto_grasp"):
                        self._send_json(400, {"error": f"未知动作: {act}"})
                        return
                    if act == "set_auto_grasp":
                        val = bool(body.get("auto_grasp", False))
                        srv.set_state(auto_grasp=val)
                        srv._cmd_q.put({"type": "set_auto_grasp", "auto_grasp": val})
                        self._send_json(200, {"ok": True, "auto_grasp": val})
                        return
                    with srv._lock:
                        if srv._state["busy"] and act in ("grasp", "open_gripper"):
                            self._send_json(409, {"error": "机械臂正在执行动作，请稍候"})
                            return
                    srv._cmd_q.put({"type": act})
                    self._send_json(200, {"ok": True})
                    return
                self.send_error(404)

        httpd = _ThreadingHttpServer((self._host, self._port), _Handler)
        self._port = int(httpd.server_address[1])
        self._httpd = httpd
        self._stop_event.clear()
        self._th = threading.Thread(
            target=httpd.serve_forever, kwargs={"poll_interval": 0.15},
            name="vlm-chat-ui", daemon=True,
        )
        self._th.start()
        return self.url

    def close(self) -> None:
        self._stop_event.set()
        with self._frame_cv:
            self._frame_cv.notify_all()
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

    def update_frame(self, bgr: Optional[np.ndarray], *,
                     min_interval_s: float = 0.06,
                     max_side_px: int = 960,
                     jpeg_quality: int = 80) -> None:
        if bgr is None or getattr(bgr, "size", 0) == 0:
            return
        now = time.monotonic()
        if (now - self._last_encode_mono) < float(min_interval_s):
            return
        h, w = int(bgr.shape[0]), int(bgr.shape[1])
        img = bgr
        scale = min(1.0, float(max_side_px) / float(max(h, w)))
        if scale < 1.0:
            img = cv2.resize(
                bgr, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        ok, buf = cv2.imencode(
            ".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
        if not ok:
            return
        with self._frame_cv:
            self._last_jpeg = bytes(buf)
            self._frame_seq += 1
            self._last_encode_mono = now
            self._frame_cv.notify_all()

    def latest_jpeg(self) -> Optional[bytes]:
        with self._frame_cv:
            return self._last_jpeg

    def _wait_next_jpeg(self, last_seq: int, timeout_s: float = 0.25
                        ) -> tuple[Optional[bytes], int]:
        with self._frame_cv:
            if self._frame_seq == last_seq and not self._stop_event.is_set():
                self._frame_cv.wait(timeout=float(timeout_s))
            if self._stop_event.is_set() or self._last_jpeg is None:
                return None, last_seq
            if self._frame_seq == last_seq:
                return None, last_seq
            return self._last_jpeg, self._frame_seq

    def add_message(self, role: str, text: str, *,
                    meta: Optional[dict[str, Any]] = None) -> None:
        msg_txt = str(text or "").strip()
        if not msg_txt:
            return
        ts = time.strftime("%H:%M:%S")
        with self._lock:
            self._msg_seq += 1
            self._messages.append({
                "id": self._msg_seq,
                "ts": ts,
                "role": str(role or "system"),
                "text": msg_txt,
                "meta": dict(meta) if meta else {},
            })
            if len(self._messages) > self._max_messages:
                self._messages = self._messages[-self._max_messages:]

    def set_state(
        self,
        *,
        busy: Optional[bool] = None,
        busy_reason: Optional[str] = None,
        prompt: Any = ...,
        locked_label: Optional[str] = None,
        vlm_enabled: Optional[bool] = None,
        auto_grasp: Optional[bool] = None,
        status_text: Optional[str] = None,
        vocab_count: Optional[int] = None,
    ) -> None:
        with self._lock:
            if busy is not None:
                self._state["busy"] = bool(busy)
                if not busy and busy_reason is None:
                    self._state["busy_reason"] = ""
            if busy_reason is not None:
                self._state["busy_reason"] = str(busy_reason)
            if prompt is not ...:
                self._state["prompt"] = prompt
            if locked_label is not None:
                self._state["locked_label"] = str(locked_label)
            if vlm_enabled is not None:
                self._state["vlm_enabled"] = bool(vlm_enabled)
            if auto_grasp is not None:
                self._state["auto_grasp"] = bool(auto_grasp)
            if status_text is not None:
                self._state["status_text"] = str(status_text)
            if vocab_count is not None:
                self._state["vocab_count"] = int(vocab_count)

    def snapshot_state(self) -> dict[str, Any]:
        with self._lock:
            out = dict(self._state)
            out["messages"] = list(self._messages)
            return out

    def poll_command(self) -> Optional[dict[str, Any]]:
        try:
            return self._cmd_q.get_nowait()
        except queue.Empty:
            return None
