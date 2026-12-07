#!/usr/bin/env python3
"""Loopback SmolVLA inference microservice (20261204-01 Rev.1 T1).

Runs only in the isolated ``rebot-vla`` interpreter.  The robot-control
process talks to this service over 127.0.0.1 HTTP and never imports torch or
lerobot itself.
"""
from __future__ import annotations

import argparse
import base64
import copy
import http.server
import json
import math
import os
from pathlib import Path
import socket
import threading
import time
from types import SimpleNamespace
from typing import Any, Optional

import cv2
import numpy as np

ACTION_SEMANTICS = "next_grid_q_cmd_at_t_plus_1_over_fps"
DEFAULT_PORT = 8778
MAX_BODY_BYTES = 40 * 1024 * 1024


def _jsonable_features(features: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, ft in dict(features or {}).items():
        if isinstance(ft, dict):
            typ = ft.get("type")
            shape = ft.get("shape")
            typ_s = str(getattr(typ, "value", typ))
        else:
            typ_s = str(getattr(getattr(ft, "type", None), "value", getattr(ft, "type", "")))
            shape = getattr(ft, "shape", None)
        out[str(key)] = {"type": typ_s, "shape": [int(v) for v in list(shape or [])]}
    return out


def _feature_shape(features: Any, key: str) -> Optional[list[int]]:
    got = _jsonable_features(features).get(key)
    return None if got is None else list(got.get("shape") or [])


def _find_train_contract(start: Path) -> Optional[Path]:
    for cand in (start, *start.parents):
        p = cand / "train_contract.json"
        if p.is_file():
            return p
    return None


def resolve_checkpoint_dir(raw: str | Path) -> dict[str, Any]:
    """Resolve the three supported --checkpoint forms fail-closed.

    Returns ``{"path", "kind", "contract_path"}``.  ``path`` is either a local
    pretrained_model directory or an HF repo id (kind="hf").
    """
    text = str(raw or "").strip()
    if not text:
        raise ValueError("--checkpoint must be non-empty")
    p = Path(text).expanduser()
    if not p.exists():
        if "/" in text and not text.startswith(("/", ".")):
            return {"path": text, "kind": "hf", "contract_path": None}
        raise FileNotFoundError(f"checkpoint path does not exist: {text}")
    p = p.resolve()
    if p.is_file():
        raise ValueError(f"checkpoint must be a directory or HF repo id, got file: {p}")

    def is_pretrained(d: Path) -> bool:
        return (d / "config.json").is_file() and ((d / "model.safetensors").is_file() or (d / "model.safetensors").is_symlink())

    candidates: list[Path] = []
    if is_pretrained(p):
        candidates.append(p)
    if is_pretrained(p / "pretrained_model"):
        candidates.append(p / "pretrained_model")
    if is_pretrained(p / "checkpoints" / "last" / "pretrained_model"):
        candidates.append(p / "checkpoints" / "last" / "pretrained_model")
    ckpt_root = p / "checkpoints" if (p / "checkpoints").is_dir() else (p if p.name == "checkpoints" else None)
    if ckpt_root is not None:
        numeric: list[tuple[int, Path]] = []
        for child in ckpt_root.iterdir():
            if child.is_dir() and child.name.isdigit() and is_pretrained(child / "pretrained_model"):
                numeric.append((int(child.name), child / "pretrained_model"))
        if numeric:
            candidates.append(sorted(numeric)[-1][1])
    # If p itself is checkpoints/<step>, its pretrained_model child was already
    # tested above; if p is checkpoints, numeric children were scanned above.
    if not candidates:
        raise FileNotFoundError(
            f"no pretrained_model checkpoint under {p}; expected .../checkpoints/<step>/pretrained_model"
        )
    chosen = candidates[0]
    return {"path": chosen, "kind": "local", "contract_path": _find_train_contract(chosen)}


def _hf_cache_hub(hf_cache: Optional[str]) -> Optional[str]:
    if hf_cache is None:
        return None
    p = Path(str(hf_cache)).expanduser()
    return str(p / "hub") if (p / "hub").is_dir() else str(p)


def _read_config_json(path_or_id: str | Path, *, hf_cache: Optional[str] = None) -> dict[str, Any]:
    p = Path(str(path_or_id)).expanduser()
    if p.is_dir():
        return json.loads((p / "config.json").read_text(encoding="utf-8"))
    from huggingface_hub import hf_hub_download
    fn = hf_hub_download(repo_id=str(path_or_id), filename="config.json", cache_dir=_hf_cache_hub(hf_cache), local_files_only=True)
    return json.loads(Path(fn).read_text(encoding="utf-8"))


class MockSmolVlaPolicy:
    """Deterministic 7-D mock used by --selftest and offline protocol tests."""

    def __init__(
        self,
        chunk_size: int = 8,
        action_dim: int = 7,
        state_dim: int = 7,
        policy_type: str = "smolvla",
        mock_mode: str = "drift",
    ) -> None:
        if policy_type not in ("smolvla", "act"):
            raise ValueError(f"unsupported mock policy_type: {policy_type!r}")
        if mock_mode not in ("drift", "hold"):
            raise ValueError(f"unsupported mock_mode: {mock_mode!r}; expected drift|hold")
        self.chunk_size = int(chunk_size)
        self.action_dim = int(action_dim)
        self.state_dim = int(state_dim)
        self.policy_type = str(policy_type)
        self.mock_mode = str(mock_mode)
        cfg_kwargs: dict[str, Any] = {
            "type": self.policy_type,
            "input_features": {
                "observation.state": {"type": "STATE", "shape": [self.state_dim]},
                "observation.images.wrist": {"type": "VISUAL", "shape": [3, 240, 320]},
                "observation.images.global": {"type": "VISUAL", "shape": [3, 240, 320]},
            },
            "output_features": {"action": {"type": "ACTION", "shape": [self.action_dim]}},
            "image_features": {},
            "empty_cameras": 0,
        }
        if self.policy_type == "smolvla":
            cfg_kwargs["num_steps"] = 5
        self.config = SimpleNamespace(**cfg_kwargs)
        self.config.image_features = {
            "observation.images.wrist": self.config.input_features["observation.images.wrist"],
            "observation.images.global": self.config.input_features["observation.images.global"],
        }
        self.reset_count = 0

    def reset(self) -> None:
        self.reset_count += 1

    def predict_action_chunk(self, batch: dict[str, Any], **_kw: Any) -> Any:
        import torch
        state = batch["observation.state"]
        if state.ndim == 3:
            state = state[:, -1, :]
        base = state[0, : self.action_dim].detach().cpu().numpy().astype(np.float64)
        rows = []
        for k in range(self.chunk_size):
            row = base.copy()
            if self.mock_mode == "drift":
                row[:6] += 0.0015 * float(k + 1)
                row[6] = max(0.0, row[6] - 0.01 * float(k + 1))
            rows.append(row)
        return torch.asarray(np.asarray(rows, dtype=np.float32)[None, :, :], dtype=torch.float32)


class SmolVlaService:
    def __init__(
        self,
        checkpoint: str,
        *,
        device: Optional[str] = None,
        num_steps: Optional[int] = None,
        mock_policy: bool = False,
        allow_base_smoke: bool = False,
        allow_online: bool = False,
        hf_cache: Optional[str] = None,
        policy_type: str = "smolvla",
        mock_chunk_size: int = 8,
        mock_mode: str = "drift",
    ) -> None:
        ptype = str(policy_type or "smolvla").strip().lower()
        if ptype not in ("smolvla", "act"):
            raise ValueError(f"unsupported --policy-type: {policy_type!r}; expected smolvla|act")
        if int(mock_chunk_size) <= 0:
            raise ValueError(f"--mock-chunk-size must be positive, got {mock_chunk_size!r}")
        if mock_mode not in ("drift", "hold"):
            raise ValueError(f"unsupported --mock-mode: {mock_mode!r}; expected drift|hold")
        if ptype == "act" and num_steps is not None:
            raise ValueError("--num-steps is not supported for --policy-type act")
        if ptype == "act" and bool(allow_base_smoke):
            raise ValueError("--allow-base-smoke is only valid for --policy-type smolvla")
        self.policy_type = ptype
        self.mock_mode = str(mock_mode)
        self.allow_base_smoke = bool(allow_base_smoke)
        self.allow_online = bool(allow_online)
        self.mock_policy = bool(mock_policy)
        self.hf_cache = hf_cache
        if not self.mock_policy:
            if hf_cache:
                os.environ.setdefault("HF_HOME", str(hf_cache))
            if not self.allow_online:
                os.environ.setdefault("HF_HUB_OFFLINE", "1")
                os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        self._infer_lock = threading.Lock()
        self._infer_times: list[float] = []
        self.contract: dict[str, Any] = {}
        if self.mock_policy:
            self.resolved = {"path": f"mock://{self.policy_type}", "kind": "mock", "contract_path": None}
            self.policy = MockSmolVlaPolicy(
                chunk_size=int(mock_chunk_size),
                policy_type=self.policy_type,
                mock_mode=self.mock_mode,
            )
            self.config_raw = {
                "type": self.policy_type,
                "input_features": _jsonable_features(self.policy.config.input_features),
                "output_features": _jsonable_features(self.policy.config.output_features),
                "chunk_size": self.policy.chunk_size,
                "num_steps": (5 if self.policy_type == "smolvla" else 0),
                "empty_cameras": 0,
            }
            self.device = "cpu"
            self.preprocessor = lambda x: x
            self.postprocessor = lambda x: x
        else:
            self.resolved = resolve_checkpoint_dir(checkpoint)
            if self.resolved["kind"] == "hf" and not self.allow_base_smoke:
                raise ValueError("HF repo checkpoints require explicit --allow-base-smoke")
            self.config_raw = _read_config_json(self.resolved["path"], hf_cache=hf_cache)
            cfg_type = str(self.config_raw.get("type") or "").strip().lower()
            if cfg_type and cfg_type != self.policy_type:
                raise ValueError(
                    f"checkpoint config type {cfg_type!r} does not match --policy-type {self.policy_type!r}"
                )
            cpath = self.resolved.get("contract_path")
            if cpath is not None:
                try:
                    self.contract = json.loads(Path(cpath).read_text(encoding="utf-8"))
                except Exception:
                    self.contract = {}
            state_shape = _feature_shape(self.config_raw.get("input_features"), "observation.state")
            action_shape = _feature_shape(self.config_raw.get("output_features"), "action")
            if not self.allow_base_smoke and (state_shape != [7] or action_shape != [7]):
                raise ValueError(
                    f"{self.policy_type} contract must be 7D state/action, got state={state_shape} action={action_shape}"
                )
            import torch
            from lerobot.policies.factory import make_pre_post_processors

            dev = str(device or self.config_raw.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
            if dev.startswith("cuda") and not torch.cuda.is_available():
                dev = "cpu"
            self.device = dev
            if self.policy_type == "act":
                from lerobot.policies.act.modeling_act import ACTPolicy
                self.policy = ACTPolicy.from_pretrained(
                    str(self.resolved["path"]),
                    cache_dir=_hf_cache_hub(hf_cache),
                    local_files_only=(not self.allow_online and self.resolved["kind"] == "hf"),
                )
            else:
                from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
                self.policy = SmolVLAPolicy.from_pretrained(
                    str(self.resolved["path"]),
                    cache_dir=_hf_cache_hub(hf_cache),
                    local_files_only=(not self.allow_online and self.resolved["kind"] == "hf"),
                )
                if num_steps is not None:
                    self.policy.config.num_steps = int(num_steps)
                    self.config_raw["num_steps"] = int(num_steps)
            self.preprocessor, self.postprocessor = make_pre_post_processors(
                self.policy.config,
                pretrained_path=(str(self.resolved["path"]) if self.resolved["kind"] == "local" else None),
                preprocessor_overrides={
                    "device_processor": {"device": self.device},
                    "rename_observations_processor": {"rename_map": {}},
                },
                postprocessor_overrides={"device_processor": {"device": "cpu"}},
            )
        if num_steps is not None and self.mock_policy and self.policy_type == "smolvla":
            self.config_raw["num_steps"] = int(num_steps)
        self.state_dim = int((_feature_shape(self.config_raw.get("input_features"), "observation.state") or [0])[0])
        self.action_dim = int((_feature_shape(self.config_raw.get("output_features"), "action") or [0])[0])
        if not self.allow_base_smoke and (self.state_dim != 7 or self.action_dim != 7):
            raise ValueError(f"7D contract required, got state_dim={self.state_dim}, action_dim={self.action_dim}")

    @staticmethod
    def _decode_jpeg_b64(text: str, *, name: str) -> np.ndarray:
        try:
            raw = base64.b64decode(text.encode("ascii"), validate=True)
            arr = np.frombuffer(raw, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        except Exception as exc:
            raise ValueError(f"{name}: invalid base64/jpeg: {exc}") from exc
        if img is None or img.ndim != 3 or img.shape[2] != 3:
            raise ValueError(f"{name}: could not decode JPEG image")
        # Client encodes standard BGR JPEG bytes; convert decoded BGR back to RGB
        # before normalizing into SmolVLA float32 [0, 1] tensors.
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def _visual_key_map(self) -> dict[str, str]:
        feats = _jsonable_features(self.config_raw.get("input_features"))
        visual = [k for k, ft in feats.items() if str(ft.get("type", "")).upper() == "VISUAL"]
        out: dict[str, str] = {}
        if "observation.images.wrist" in visual:
            out["wrist"] = "observation.images.wrist"
        elif "observation.images.camera1" in visual:
            out["wrist"] = "observation.images.camera1"
        elif "observation.images.image" in visual:
            out["wrist"] = "observation.images.image"
        elif visual:
            out["wrist"] = sorted(visual)[0]
        if "observation.images.global" in visual:
            out["global"] = "observation.images.global"
        elif "observation.images.camera2" in visual:
            out["global"] = "observation.images.camera2"
        elif "observation.images.image2" in visual:
            out["global"] = "observation.images.image2"
        return out

    def _build_batch(self, wrist_rgb: np.ndarray, global_rgb: Optional[np.ndarray], state: np.ndarray, task: str) -> dict[str, Any]:
        import torch
        batch: dict[str, Any] = {
            "observation.state": torch.asarray(state[None, :], dtype=torch.float32),
            "task": str(task),
        }
        keymap = self._visual_key_map()
        if "wrist" not in keymap:
            raise ValueError("model config exposes no visual input slot for wrist image")

        def img_tensor(img: np.ndarray) -> Any:
            arr = np.asarray(img, dtype=np.uint8)
            if arr.ndim != 3 or arr.shape[2] != 3:
                raise ValueError(f"image must be HxWx3, got {arr.shape}")
            return torch.asarray(arr.transpose(2, 0, 1)[None, :, :, :], dtype=torch.float32) / 255.0

        batch[keymap["wrist"]] = img_tensor(wrist_rgb)
        if global_rgb is not None and "global" in keymap:
            batch[keymap["global"]] = img_tensor(global_rgb)
        return batch

    def predict_chunk(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise ValueError("request body must be a JSON object")
        state = np.asarray(payload.get("state"), dtype=np.float64).reshape(-1)
        if state.shape != (self.state_dim,) or not np.all(np.isfinite(state)):
            raise ValueError(f"state must be finite length-{self.state_dim}")
        wrist = self._decode_jpeg_b64(str(payload.get("wrist_jpeg_b64") or ""), name="wrist_jpeg_b64")
        gtxt = payload.get("global_jpeg_b64")
        global_img = self._decode_jpeg_b64(str(gtxt), name="global_jpeg_b64") if gtxt else None
        task = str(payload.get("task") or "grasp object")
        t0 = time.perf_counter()
        with self._infer_lock:
            if bool(payload.get("reset_queue", False)) and hasattr(self.policy, "reset"):
                self.policy.reset()
            if self.mock_policy:
                batch = self._build_batch(wrist, global_img, state.astype(np.float32), task)
                # The mock preprocessor is identity; keep numpy-independent tensors on CPU.
                import torch
                batch = {k: (v if k == "task" else v) for k, v in batch.items()}
                actions_t = self.policy.predict_action_chunk(batch)
                actions = actions_t.detach().cpu().numpy()[0]
            else:
                import torch
                batch = self._build_batch(wrist, global_img, state.astype(np.float32), task)
                batch = self.preprocessor(batch)
                if self.policy_type == "smolvla" and self.device.startswith("cuda"):
                    ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16)
                else:
                    import contextlib
                    ctx = contextlib.nullcontext()
                with torch.inference_mode(), ctx:
                    chunk_t = self.policy.predict_action_chunk(batch)
                # Postprocess each action individually because the unnormalizer
                # contract is (B, action_dim), then restack the chunk.
                rows = []
                for i in range(int(chunk_t.shape[1])):
                    rows.append(self.postprocessor(chunk_t[:, i, :]))
                actions = torch.stack(rows, dim=1).squeeze(0).detach().cpu().numpy()
            latency_ms = (time.perf_counter() - t0) * 1000.0
        actions = np.asarray(actions, dtype=np.float64)
        if actions.ndim != 2 or actions.shape[1] != self.action_dim or not np.all(np.isfinite(actions)):
            raise RuntimeError(f"policy returned invalid actions shape={actions.shape}")
        self._infer_times.append(float(latency_ms))
        if len(self._infer_times) > 120:
            del self._infer_times[:-120]
        return {
            "ok": True,
            "actions": [[float(v) for v in row] for row in actions],
            "action_dim": self.action_dim,
            "latency_ms": float(latency_ms),
            "server_ts_mono": time.monotonic(),
        }

    def health(self) -> dict[str, Any]:
        vram_alloc = vram_reserved = 0.0
        try:
            import torch
            if self.device.startswith("cuda") and torch.cuda.is_available():
                vram_alloc = float(torch.cuda.memory_allocated()) / (1024.0 ** 2)
                vram_reserved = float(torch.cuda.memory_reserved()) / (1024.0 ** 2)
        except Exception:
            pass
        times = self._infer_times[-30:]
        return {
            "ok": True,
            "policy_type": self.policy_type,
            "model_id": ("mock" if self.mock_policy else str(self.resolved["path"])),
            "resolved_checkpoint": str(self.resolved["path"]),
            "checkpoint_kind": str(self.resolved["kind"]),
            "device": self.device,
            "vram_allocated_mib": vram_alloc,
            "vram_reserved_mib": vram_reserved,
            "input_features": _jsonable_features(self.config_raw.get("input_features")),
            "output_features": _jsonable_features(self.config_raw.get("output_features")),
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "chunk_size": int(self.config_raw.get("chunk_size", getattr(self.policy.config, "chunk_size", getattr(self.policy, "chunk_size", 0))) or 0),
            "num_steps": int(getattr(self.policy.config, "num_steps", self.config_raw.get("num_steps", 0)) or 0),
            "action_semantics": ACTION_SEMANTICS,
            "contract": dict(self.contract),
            "allow_base_smoke": bool(self.allow_base_smoke),
            "infer_ms_p50": (float(np.percentile(times, 50)) if times else None),
            "inference_count": len(self._infer_times),
        }


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    service: SmolVlaService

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
            try:
                self._send_json(self.service.health())
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, 500)
        else:
            self.send_error(404)

    def do_POST(self) -> None:
        if self.path.split("?", 1)[0] != "/predict_chunk":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length") or "0")
        except ValueError:
            length = 0
        if length <= 0 or length > MAX_BODY_BYTES:
            self._send_json({"ok": False, "error": "bad content length"}, 400)
            return
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            self._send_json(self.service.predict_chunk(payload))
        except Exception as exc:
            self._send_json({"ok": False, "error": f"predict_chunk failed: {exc}"}, 400)


class Server(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def make_server(service: SmolVlaService, host: str, port: int) -> Server:
    if host not in ("127.0.0.1", "localhost"):
        raise ValueError("smolvla server is loopback-only; use --host 127.0.0.1")
    Handler.service = service
    return Server((host, int(port)), Handler)


def _selftest_mock() -> None:
    import tempfile
    import urllib.request

    with tempfile.TemporaryDirectory(prefix="smolvla_srv_ckpt_") as td:
        root = Path(td)
        pm = root / "outputs" / "checkpoints" / "000010" / "pretrained_model"
        pm.mkdir(parents=True)
        (pm / "config.json").write_text("{}", encoding="utf-8")
        (pm / "model.safetensors").write_bytes(b"mock")
        got = resolve_checkpoint_dir(root / "outputs")
        assert Path(got["path"]) == pm.resolve()
        got2 = resolve_checkpoint_dir(root / "outputs" / "checkpoints" / "000010")
        assert Path(got2["path"]) == pm.resolve()

    service = SmolVlaService("mock", mock_policy=True, num_steps=5)
    httpd = make_server(service, "127.0.0.1", 0)
    thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    try:
        host, port = httpd.server_address[:2]
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"http://{host}:{port}/health", timeout=2.0) as resp:
            health = json.loads(resp.read().decode("utf-8"))
        assert health["ok"] and health["state_dim"] == 7 and health["action_dim"] == 7
        assert health["action_semantics"] == ACTION_SEMANTICS
        img = np.zeros((240, 320, 3), dtype=np.uint8)
        ok, enc = cv2.imencode(".jpg", img)
        assert ok
        req = urllib.request.Request(
            f"http://{host}:{port}/predict_chunk",
            data=json.dumps({
                "wrist_jpeg_b64": base64.b64encode(enc.tobytes()).decode("ascii"),
                "state": [0.0] * 7,
                "task": "grasp red block",
                "reset_queue": True,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req, timeout=2.0) as resp:
            pred = json.loads(resp.read().decode("utf-8"))
        assert pred["ok"] and len(pred["actions"]) == 8 and len(pred["actions"][0]) == 7
        assert all(math.isfinite(v) for row in pred["actions"] for v in row)
        bad = json.loads(json.dumps({"wrist_jpeg_b64": "!!!", "state": [0.0] * 7, "task": "x"}))
        req_bad = urllib.request.Request(
            f"http://{host}:{port}/predict_chunk", data=json.dumps(bad).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        try:
            opener.open(req_bad, timeout=2.0)
            raise AssertionError("bad jpeg must be rejected")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=2.0)

    # Verify ACT policy_type mock & fail-closed guards.
    try:
        SmolVlaService("mock", mock_policy=True, policy_type="act", num_steps=5)
        raise AssertionError("ACT with num_steps must raise ValueError")
    except ValueError:
        pass
    act_service = SmolVlaService("mock", mock_policy=True, policy_type="act", mock_chunk_size=16)
    httpd_act = make_server(act_service, "127.0.0.1", 0)
    t_act = threading.Thread(target=httpd_act.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    t_act.start()
    try:
        h_act, p_act = httpd_act.server_address[:2]
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"http://{h_act}:{p_act}/health", timeout=2.0) as resp:
            ha = json.loads(resp.read().decode("utf-8"))
        assert ha["ok"] and ha["policy_type"] == "act" and ha["num_steps"] == 0
        assert ha["state_dim"] == 7 and ha["action_dim"] == 7 and ha["chunk_size"] == 16
        img = np.zeros((240, 320, 3), dtype=np.uint8)
        ok, enc = cv2.imencode(".jpg", img)
        assert ok
        req = urllib.request.Request(
            f"http://{h_act}:{p_act}/predict_chunk",
            data=json.dumps({
                "wrist_jpeg_b64": base64.b64encode(enc.tobytes()).decode("ascii"),
                "state": [0.0] * 7,
                "task": "insert peg",
                "reset_queue": True,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req, timeout=2.0) as resp:
            pa = json.loads(resp.read().decode("utf-8"))
        assert pa["ok"] and len(pa["actions"]) == 16 and len(pa["actions"][0]) == 7
    finally:
        httpd_act.shutdown()
        httpd_act.server_close()
        t_act.join(timeout=2.0)

    # Verify hold mock-mode for Stage 4A real-robot timing verification.
    hold_svc = SmolVlaService("mock", mock_policy=True, mock_mode="hold", mock_chunk_size=16)
    hold_img = np.zeros((240, 320, 3), dtype=np.uint8)
    ok_h, enc_h = cv2.imencode(".jpg", hold_img)
    assert ok_h
    hold_state = [0.1, -0.2, 0.3, 0.0, 0.5, -0.1, 4.2]
    hold_out = hold_svc.predict_chunk({
        "wrist_jpeg_b64": base64.b64encode(enc_h.tobytes()).decode("ascii"),
        "state": hold_state,
        "task": "hold timing check",
        "reset_queue": True,
    })
    assert len(hold_out["actions"]) == 16
    assert all(np.allclose(row, hold_state, atol=1e-6) for row in hold_out["actions"])
    print("SMOLVLA_SERVER_SELFTEST_OK")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--checkpoint", default="mock")
    ap.add_argument("--policy-type", choices=("smolvla", "act"), default="smolvla")
    ap.add_argument("--device", default=None)
    ap.add_argument("--num-steps", type=int, default=None)
    ap.add_argument("--allow-base-smoke", action="store_true")
    ap.add_argument("--allow-online", action="store_true")
    ap.add_argument("--hf-home", default="/mnt/rebot/vla_cache/hf")
    ap.add_argument("--mock-policy", action="store_true")
    ap.add_argument("--mock-mode", choices=("drift", "hold"), default="drift")
    ap.add_argument("--mock-chunk-size", type=int, default=8)
    ap.add_argument("--selftest", action="store_true")
    return ap


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.selftest:
        _selftest_mock()
        return 0
    try:
        service = SmolVlaService(
            args.checkpoint,
            device=args.device,
            num_steps=args.num_steps,
            mock_policy=bool(args.mock_policy),
            allow_base_smoke=bool(args.allow_base_smoke),
            allow_online=bool(args.allow_online),
            hf_cache=str(Path(args.hf_home).expanduser()),
            policy_type=args.policy_type,
            mock_chunk_size=int(args.mock_chunk_size),
            mock_mode=str(args.mock_mode),
        )
        httpd = make_server(service, args.host, int(args.port))
    except Exception as exc:
        print(f"FATAL: smolvla server startup failed: {exc}", file=sys.stderr if (sys := __import__("sys")) else None)
        return 2
    print(
        f"[smolvla] listening on http://{args.host}:{args.port} checkpoint={service.resolved['path']} "
        f"device={service.device} state_dim={service.state_dim} action_dim={service.action_dim}",
        flush=True,
    )
    try:
        httpd.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
