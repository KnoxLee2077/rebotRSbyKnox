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
import struct
import threading
from typing import Any, Optional

import cv2
import numpy as np

try:
    from .http_ui_base import (
        LocalThreadingHTTPServer,
        is_local_origin,
        load_inlined_html,
        load_web_asset,
        read_json_body,
        send_bytes,
        send_json,
    )
    from .scene_3d import (
        BIN_MAGIC, Scene3DSnapshot, Scene3DWorker,
        empty_mesh_packet, pack_scene_binary,
    )
except ImportError:  # pragma: no cover - flat import when utils/ is on sys.path
    from http_ui_base import (
        LocalThreadingHTTPServer,
        is_local_origin,
        load_inlined_html,
        load_web_asset,
        read_json_body,
        send_bytes,
        send_json,
    )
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


_HTML_PAGE = load_inlined_html(
    'scene_3d',
    css_placeholder='/* __INLINE_STYLE__ */',
    js_placeholders={'// __INLINE_SCRIPT__': 'app.js'},
)

_SHADE_FLAT_DIAG_OPTION = '          <option value="flat_diag">逐面法线诊断 (flat)</option>'

_OFFLINE_NBV_JS = load_web_asset('scene_3d', 'offline_nbv.js')

_EMBED_NBV_JS = load_web_asset('scene_3d', 'embed_nbv.js')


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
        self._httpd: Optional[LocalThreadingHTTPServer] = None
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
            "persistent_map": {"enabled": bool(self._worker.cfg.persistent_map_enabled)},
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
                send_bytes(self, data, ctype, status=code)

            def _send_json(self, code: int, payload: Any) -> None:
                send_json(self, payload, status=code)

            def _read_json(self) -> Optional[dict[str, Any]]:
                return read_json_body(self)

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
                    and is_local_origin(origin, srv._port)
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
                        elif act == "clear_persistent_map":
                            srv._worker.clear_persistent_map()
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

        httpd = LocalThreadingHTTPServer((self._host, self._port), _Handler)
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
