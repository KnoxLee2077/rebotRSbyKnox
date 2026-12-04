#!/usr/bin/env python3
"""Loopback MediaPipe Tasks hand-landmark microservice (20261202-03 T0).

Runs ONLY in the isolated ``rebot-hand`` conda environment.  The robot-control
``rebot`` environment talks to it over 127.0.0.1 HTTP and never imports
mediapipe/protobuf/sounddevice itself.
"""
from __future__ import annotations

import argparse
import http.server
import json
import socket
import statistics
import threading
import time
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
except Exception as exc:  # pragma: no cover - exercised in rebot-hand only
    raise SystemExit(
        "hand_landmark_server must run with /home/knox/miniforge3/envs/rebot-hand/bin/python; "
        f"mediapipe import failed: {exc}"
    )

DEFAULT_MODEL = "/mnt/rebot/vla_cache/mediapipe/hand_landmarker.task"


class HandLandmarkService:
    def __init__(self, model_path: str, num_hands: int = 2, min_conf: float = 0.45) -> None:
        path = Path(model_path).expanduser()
        if not path.is_file() or path.stat().st_size < 1024 * 1024:
            raise FileNotFoundError(f"hand landmarker model missing/too small: {path}")
        self.model_path = str(path)
        self.num_hands = int(num_hands)
        self._last_ts_ms: int = 0
        options = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(path)),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=self.num_hands,
            min_hand_detection_confidence=float(min_conf),
            min_hand_presence_confidence=float(min_conf),
            min_tracking_confidence=float(min_conf),
        )
        self._detector = mp_vision.HandLandmarker.create_from_options(options)
        self._lock = threading.Lock()
        self._times: list[float] = []
        self._ready = True

    def close(self) -> None:
        with self._lock:
            det = getattr(self, "_detector", None)
            if det is not None:
                try:
                    det.close()
                except Exception:
                    pass
                self._detector = None

    @staticmethod
    def decode_image(body: bytes, content_type: str, query: dict[str, list[str]]) -> Optional[np.ndarray]:
        ctype = content_type.split(";", 1)[0].strip().lower()
        if ctype == "multipart/form-data" or content_type.lower().startswith("multipart/form-data"):
            boundary = None
            for part in content_type.split(";")[1:]:
                k, _, v = part.strip().partition("=")
                if k.lower() == "boundary":
                    boundary = v.strip().strip('"')
            if boundary:
                chunks = body.split(("--" + boundary).encode("utf-8"))
                for ch in chunks:
                    if b"\r\n\r\n" in ch:
                        payload = ch.split(b"\r\n\r\n", 1)[1].rsplit(b"\r\n", 1)[0]
                        if payload:
                            body = payload
                            break
        elif ctype in ("application/x-bgr", "image/x-bgr", "application/octet-stream") and "width" in query and "height" in query:
            w, h = int(query["width"][0]), int(query["height"][0])
            arr = np.frombuffer(body, dtype=np.uint8)
            if arr.size == w * h * 3:
                return arr.reshape(h, w, 3).copy()
            return None
        arr = np.frombuffer(body, dtype=np.uint8)
        if arr.size == 0:
            return None
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return img

    def detect_bgr(self, bgr: np.ndarray) -> dict[str, Any]:
        if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3:
            raise ValueError("expected HxWx3 BGR image")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        t0 = time.perf_counter()
        with self._lock:
            ts_ms = max(self._last_ts_ms + 1, int(time.monotonic() * 1000))
            self._last_ts_ms = ts_ms
            result = self._detector.detect_for_video(mp_image, ts_ms)
        infer_ms = (time.perf_counter() - t0) * 1000.0
        self._times.append(float(infer_ms))
        if len(self._times) > 240:
            del self._times[:-240]
        hands = getattr(result, "hand_landmarks", None) or []
        handed = getattr(result, "handedness", None) or []
        hands_out: list[dict[str, Any]] = []
        for idx, lm in enumerate(hands):
            pts = [[float(p.x), float(p.y), float(p.z)] for p in lm]
            if len(pts) != 21:
                continue
            label, score = "", 0.0
            if idx < len(handed) and handed[idx]:
                cat = handed[idx][0]
                label = str(getattr(cat, "category_name", "") or "")
                score = float(getattr(cat, "score", 0.0) or 0.0)
            hands_out.append({
                "detected": True,
                "landmarks_norm": pts,
                "handedness": label,
                "score": score,
            })
        if not hands_out:
            return {
                "detected": False,
                "landmarks_norm": [],
                "handedness": "",
                "score": 0.0,
                "hands": [],
                "num_hands_detected": 0,
                "infer_ms": infer_ms,
            }
        first = hands_out[0]
        return {
            "detected": True,
            "landmarks_norm": first["landmarks_norm"],
            "handedness": first["handedness"],
            "score": first["score"],
            "hands": hands_out,
            "num_hands_detected": len(hands_out),
            "infer_ms": infer_ms,
        }

    def health(self) -> dict[str, Any]:
        times = self._times[-60:]
        return {
            "ok": bool(self._ready),
            "model_path": self.model_path,
            "mean_infer_ms": float(statistics.fmean(times)) if times else None,
            "samples": len(self._times),
            "api": "mediapipe.tasks.vision.HandLandmarker",
            "running_mode": "VIDEO",
            "num_hands": self.num_hands,
            "multi_hand_api": True,
        }


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    service: HandLandmarkService

    def setup(self) -> None:
        try:
            self.request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
        super().setup()

    def log_message(self, fmt: str, *args: Any) -> None:
        return

    def _send_json(self, obj: Any, status: int = 200) -> None:
        body = json.dumps(obj, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path.split("?", 1)[0] == "/health":
            self._send_json(self.service.health())
        else:
            self.send_error(404)

    def do_POST(self) -> None:
        from urllib.parse import parse_qs, urlparse
        u = urlparse(self.path)
        if u.path != "/detect":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length") or "0")
        except ValueError:
            length = 0
        if length <= 0 or length > 24 * 1024 * 1024:
            self._send_json({"error": "bad content length"}, 400)
            return
        body = self.rfile.read(length)
        try:
            img = self.service.decode_image(body, str(self.headers.get("Content-Type", "")), parse_qs(u.query))
            if img is None:
                self._send_json({"error": "could not decode image"}, 400)
                return
            self._send_json(self.service.detect_bgr(img))
        except Exception as exc:
            self._send_json({"error": f"detect failed: {exc}"}, 500)


class Server(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8769)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--num-hands", type=int, default=2)
    ap.add_argument("--min-conf", type=float, default=0.45)
    args = ap.parse_args(argv)
    if args.host not in ("127.0.0.1", "localhost"):
        raise SystemExit("hand landmark server is loopback-only; use --host 127.0.0.1")
    service = HandLandmarkService(args.model, args.num_hands, args.min_conf)
    Handler.service = service
    httpd = Server((args.host, int(args.port)), Handler)
    print(
        f"[hand-landmark] listening on http://{args.host}:{args.port} "
        f"mode=VIDEO num_hands={args.num_hands} model={service.model_path}",
        flush=True,
    )
    try:
        httpd.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        service.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
