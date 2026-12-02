"""L4 shared loopback HTTP server & static web-asset helpers (20261130-03 T6)."""

from __future__ import annotations

import http.server
import json
from pathlib import Path
import socketserver
from typing import Any, Mapping, Optional


WEB_ASSETS_DIR = Path(__file__).resolve().parent / "web_assets"


class LocalThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    """Multi-threaded loopback HTTP server with daemon request threads."""

    daemon_threads = True
    allow_reuse_address = True


def send_bytes(
    handler: http.server.BaseHTTPRequestHandler,
    data: bytes,
    content_type: str,
    status: int = 200,
) -> None:
    """Send a binary or HTML response with no-store caching headers."""
    handler.send_response(int(status))
    handler.send_header("Content-Type", content_type)
    handler.send_header("Cache-Control", "no-store")
    handler.send_header("Content-Length", str(len(data)))
    handler.end_headers()
    handler.wfile.write(data)


def send_json(
    handler: http.server.BaseHTTPRequestHandler,
    payload: Any,
    status: int = 200,
    *,
    allow_nan: bool = True,
) -> None:
    """Serialize *payload* to UTF-8 JSON and send with 200/4xx/5xx status."""
    body = json.dumps(payload, ensure_ascii=False, allow_nan=allow_nan).encode("utf-8")
    send_bytes(handler, body, "application/json; charset=utf-8", status=status)


def read_json_body(
    handler: http.server.BaseHTTPRequestHandler,
    *,
    max_bytes: int = 65536,
) -> Optional[dict[str, Any]]:
    """Read and parse a JSON object request body within *max_bytes*."""
    try:
        length = int(handler.headers.get("Content-Length") or 0)
    except ValueError:
        return None
    if length <= 0 or length > int(max_bytes):
        return None
    try:
        obj = json.loads(handler.rfile.read(length).decode("utf-8"))
    except Exception:
        return None
    return obj if isinstance(obj, dict) else None


def is_local_origin(origin: Optional[str], port: int) -> bool:
    """Return True when *origin* is None (same-origin) or matches loopback *port*."""
    if origin is None:
        return True
    return origin in (f"http://127.0.0.1:{int(port)}", f"http://localhost:{int(port)}")


def load_web_asset(*parts: str) -> str:
    """Read a UTF-8 static web asset relative to ``utils/web_assets``."""
    return (WEB_ASSETS_DIR.joinpath(*parts)).read_text(encoding="utf-8")


def load_inlined_html(
    subdir: str,
    *,
    css_placeholder: Optional[str] = None,
    js_placeholders: Optional[Mapping[str, str]] = None,
) -> str:
    """Load ``index.html`` from *subdir* and inline CSS/JS placeholders cleanly."""
    html = load_web_asset(subdir, "index.html")
    if css_placeholder:
        html = html.replace(css_placeholder, load_web_asset(subdir, "style.css"), 1)
    if js_placeholders:
        for placeholder, filename in js_placeholders.items():
            html = html.replace(placeholder, load_web_asset(subdir, filename), 1)
    return html
