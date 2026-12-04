"""L4 loopback hand-servo digital-twin UI server (20261202-03)."""
from __future__ import annotations

import secrets
import threading
from typing import Any, Callable, Optional

try:
    from .http_ui_base import (
        LocalThreadingHTTPServer, is_local_origin, load_inlined_html, load_web_asset,
        read_json_body, send_bytes, send_json,
    )
    from .urdf_mesh_assets import UrdfMeshAssets
except ImportError:  # pragma: no cover
    from http_ui_base import (
        LocalThreadingHTTPServer, is_local_origin, load_inlined_html, load_web_asset,
        read_json_body, send_bytes, send_json,
    )
    from urdf_mesh_assets import UrdfMeshAssets

import http.server


def build_hand_servo_html(token: str) -> str:
    html = load_inlined_html(
        "hand_servo",
        css_placeholder="/* __INLINE_STYLE__ */",
        js_placeholders={"// __INLINE_SCRIPT__": "app.js"},
    )
    urdf_js = load_web_asset("scene_3d", "urdf_robot.js")
    html = html.replace("// __INLINE_URDF_ROBOT__", urdf_js, 1)
    return html.replace("__HAND_SERVO_TOKEN__", str(token))


class HandServoUIServer:
    """Small strict-loopback UI/API wrapper around a runner-supplied state callback."""

    def __init__(
        self,
        *,
        host: str,
        port: int,
        state_provider: Callable[[], dict[str, Any]],
        control_handler: Callable[[dict[str, Any]], tuple[int, dict[str, Any]]],
        camera_jpeg_provider: Callable[[], Optional[bytes]],
        urdf_assets: UrdfMeshAssets,
    ) -> None:
        if host not in ("127.0.0.1", "localhost"):
            raise ValueError("hand servo UI is loopback-only")
        self.host, self.port = host, int(port)
        self.state_provider = state_provider
        self.control_handler = control_handler
        self.camera_jpeg_provider = camera_jpeg_provider
        self.urdf_assets = urdf_assets
        self.token = secrets.token_hex(20)
        self._html = build_hand_servo_html(self.token).encode("utf-8")
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]
                try:
                    if path == "/":
                        send_bytes(self, outer._html, "text/html; charset=utf-8")
                    elif path == "/api/state":
                        send_json(self, outer.state_provider(), allow_nan=False)
                    elif path == "/api/urdf_manifest":
                        send_json(self, outer.urdf_assets.manifest, allow_nan=False)
                    elif path.startswith("/api/stl/"):
                        mid = path.rsplit("/", 1)[-1]
                        try:
                            data = outer.urdf_assets.mesh_bytes(mid)
                        except KeyError:
                            send_json(self, {"error": "unknown mesh"}, 404)
                        else:
                            self.send_response(200)
                            self.send_header("Content-Type", "application/octet-stream")
                            self.send_header("Cache-Control", "max-age=86400")
                            self.send_header("Content-Length", str(len(data)))
                            self.end_headers()
                            self.wfile.write(data)
                    elif path == "/api/cam.jpg":
                        data = outer.camera_jpeg_provider()
                        if data:
                            send_bytes(self, data, "image/jpeg")
                        else:
                            send_json(self, {"error": "no camera frame"}, 404)
                    else:
                        send_json(self, {"error": "not found"}, 404)
                except (BrokenPipeError, ConnectionResetError):
                    pass
                except Exception as exc:
                    try:
                        send_json(self, {"error": str(exc)}, 500)
                    except Exception:
                        pass

            def _drain_body(self) -> None:
                try:
                    n = int(self.headers.get("Content-Length") or 0)
                except ValueError:
                    n = 0
                if 0 < n <= 65536:
                    try:
                        self.rfile.read(n)
                    except Exception:
                        pass

            def do_POST(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]
                if path != "/api/control":
                    self._drain_body()
                    send_json(self, {"error": "not found"}, 404)
                    return
                if not is_local_origin(self.headers.get("Origin"), outer.port):
                    self._drain_body()
                    send_json(self, {"error": "bad origin"}, 403)
                    return
                if self.headers.get("X-Token") != outer.token:
                    self._drain_body()
                    send_json(self, {"error": "bad token"}, 403)
                    return
                body = read_json_body(self, max_bytes=16384)
                if body is None or not isinstance(body.get("action"), str):
                    send_json(self, {"error": "bad json"}, 400)
                    return
                try:
                    status, payload = outer.control_handler(body)
                    send_json(self, payload, int(status), allow_nan=False)
                except Exception as exc:
                    send_json(self, {"error": str(exc)}, 500)

        self._server = LocalThreadingHTTPServer((self.host, self.port), Handler)
        self.port = int(self._server.server_address[1])
        self._thread: Optional[threading.Thread] = None

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.15},
                                        name="hand-servo-ui", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None

    def __enter__(self) -> "HandServoUIServer":
        self.start(); return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
