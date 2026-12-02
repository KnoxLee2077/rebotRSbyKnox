"""L4 local Web real-time chat & video console for semantic grasp (20261128-02).

Zero external web dependencies — pure Python stdlib ``http.server`` +
OpenCV JPEG encoding, bound strictly to loopback (``127.0.0.1``).

Main loop pushes frames via ``update_frame()``, state via ``set_state()``,
chat responses via ``add_message()``, and polls operator commands cleanly
with ``poll_command()`` without ever blocking the camera/IK/RT threads.
"""

from __future__ import annotations

import http.server
import queue
import threading
import time
from typing import Any, Optional

import cv2
import numpy as np

try:
    from .http_ui_base import (
        LocalThreadingHTTPServer,
        load_inlined_html,
        read_json_body,
        send_bytes,
        send_json,
    )
except ImportError:  # pragma: no cover - flat import when utils/ is on sys.path
    from http_ui_base import (
        LocalThreadingHTTPServer,
        load_inlined_html,
        read_json_body,
        send_bytes,
        send_json,
    )


_HTML_PAGE = load_inlined_html(
    "vlm_chat",
    css_placeholder="/* __INLINE_STYLE__ */",
    js_placeholders={"// __INLINE_SCRIPT__": "app.js"},
)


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
        self._httpd: Optional[LocalThreadingHTTPServer] = None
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
                send_json(self, payload, status=code)

            def _read_json(self) -> Optional[dict[str, Any]]:
                return read_json_body(self)

            def do_GET(self) -> None:
                path = self.path.split("?", 1)[0]
                if path in ("/", "/index.html"):
                    send_bytes(self, _HTML_PAGE.encode("utf-8"), "text/html; charset=utf-8")
                    return
                if path == "/api/state":
                    self._send_json(200, srv.snapshot_state())
                    return
                if path == "/snapshot.jpg":
                    jpeg = srv.latest_jpeg()
                    if jpeg is None:
                        self.send_error(404, "no frame yet")
                        return
                    send_bytes(self, jpeg, "image/jpeg")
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

        httpd = LocalThreadingHTTPServer((self._host, self._port), _Handler)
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
