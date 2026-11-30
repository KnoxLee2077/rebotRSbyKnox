"""Offline tests for the rebot-estop-guard binary prototype (T3).

Synthetic evdev injection through a FIFO + inherited socketpair heartbeat +
loopback UDP capture on an ephemeral port. No /dev/input, no CAN, no motors.
REBOT_RUST_REQUIRED=1 turns a missing binary into a failure, not a skip.
"""
from __future__ import annotations

import os
import socket
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

DEVARM = Path(__file__).resolve().parent.parent / "reference" / "reBot-DevArm-Grasp"
GUARD = DEVARM / "rust_core" / "bin" / "rebot-estop-guard"
if not GUARD.exists():
    GUARD = DEVARM / "rust_core" / "target" / "release" / "rebot-estop-guard"

REQUIRED = os.environ.get("REBOT_RUST_REQUIRED") == "1"
EV_KEY = 0x01
KEY_LEFTCTRL, KEY_RIGHTCTRL, KEY_SPACE = 29, 97, 57
EV_SIZE = 24
UDP_MSG = b"REBOT_ESTOP:Ctrl+Space(rust-evdev)"


def _ev(code: int, value: int) -> bytes:
    return struct.pack("<qqHHi", 0, 0, EV_KEY, code, value)


def _guard_or_skip() -> Path:
    if GUARD.exists():
        return GUARD
    if REQUIRED:
        raise AssertionError("rebot-estop-guard binary missing (REBOT_RUST_REQUIRED=1)")
    raise unittest.SkipTest("rebot-estop-guard binary not built")


class _UdpCapture:
    def __init__(self) -> None:
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.settimeout(0.2)
        self.port = self.sock.getsockname()[1]
        self.msgs: list[bytes] = []
        self._drained = 0

    def drain(self, timeout: float = 0.6) -> list[bytes]:
        end = time.monotonic() + timeout
        self.sock.settimeout(0.1)
        while time.monotonic() < end:
            try:
                data, _ = self.sock.recvfrom(256)
                self.msgs.append(data)
            except socket.timeout:
                continue
        new = self.msgs[self._drained:]
        self._drained = len(self.msgs)
        return list(new)

    def close(self) -> None:
        self.sock.close()


class GuardSession:
    """Spawn the guard with a private socketpair heartbeat + FIFO inject."""

    def __init__(self, udp_port: int, scan_ms: int = 200, hb_ms: int = 50) -> None:
        self.udp = _UdpCapture()
        self.parent, child = socket.socketpair()
        self.child = child
        self.parent.settimeout(5.0)
        self.tmp = tempfile.TemporaryDirectory()
        self.fifo = os.path.join(self.tmp.name, "inject.fifo")
        os.mkfifo(self.fifo)
        self.proc = subprocess.Popen(
            [
                str(_guard_or_skip()),
                "--udp-host", "127.0.0.1",
                "--udp-port", str(self.udp.port if udp_port is None else udp_port),
                "--hb-fd", str(child.fileno()),
                "--inject", self.fifo,
                "--scan-interval-ms", str(scan_ms),
                "--heartbeat-ms", str(hb_ms),
            ],
            pass_fds=(child.fileno(),),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        child.close()
        self.lines: list[str] = []
        self._reader = self.parent.makefile("rb")

    def close_parent(self) -> None:
        """Close every parent-side handle on the heartbeat socket."""
        try:
            self._reader.close()
        except Exception:
            pass
        try:
            self.parent.close()
        except OSError:
            pass

    def read_line(self, timeout: float = 5.0) -> str:
        # makefile has no timeout; use select on the socket instead.
        import select  # noqa: PLC0415

        fd = self.parent.fileno()
        r, _, _ = select.select([fd], [], [], timeout)
        if not r:
            raise TimeoutError("guard heartbeat line timeout")
        line = self._reader.readline()
        if not line:
            raise EOFError("guard heartbeat closed")
        text = line.decode("ascii", "replace").strip()
        self.lines.append(text)
        return text

    def wait_ready(self, timeout: float = 5.0) -> str:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            line = self.read_line(timeout=max(0.1, end - time.monotonic()))
            if line.startswith("GUARD_READY"):
                return line
        raise TimeoutError("no GUARD_READY")

    def inject(self, events: bytes) -> None:
        # FIFO opened O_RDWR by the guard; writer open must not block because
        # the guard holds a reader. Use a short timeout via O_NONBLOCK.
        fd = os.open(self.fifo, os.O_WRONLY | os.O_NONBLOCK)
        try:
            os.write(fd, events)
        finally:
            os.close(fd)

    def close(self) -> None:
        self.close_parent()
        try:
            self.proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=3.0)
        self.udp.close()
        self.tmp.cleanup()


class EstopGuardOfflineTests(unittest.TestCase):
    def test_handshake_heartbeat_and_single_chord(self) -> None:
        s = GuardSession(udp_port=None)
        try:
            ready = s.wait_ready()
            self.assertTrue(ready.startswith("GUARD_READY v"), ready)
            # heartbeat lines keep arriving
            hb = s.read_line(timeout=3.0)
            self.assertTrue(hb.startswith("HB "), hb)

            # one physical press: ctrl down, space down, autorepeat, space up, ctrl up
            s.inject(_ev(KEY_LEFTCTRL, 1) + _ev(KEY_SPACE, 1)
                     + _ev(KEY_SPACE, 2) + _ev(KEY_SPACE, 2)
                     + _ev(KEY_SPACE, 0) + _ev(KEY_LEFTCTRL, 0))
            msgs = s.udp.drain(timeout=1.0)
            self.assertEqual(msgs.count(UDP_MSG), 1,
                             f"expected exactly one chord forward, got {msgs}")

            # second press fires again (per-press, not latched)
            s.inject(_ev(KEY_RIGHTCTRL, 1) + _ev(KEY_SPACE, 1)
                     + _ev(KEY_SPACE, 0) + _ev(KEY_RIGHTCTRL, 0))
            msgs = s.udp.drain(timeout=1.0)
            self.assertEqual(msgs.count(UDP_MSG), 1, msgs)

            # space without ctrl -> nothing
            s.inject(_ev(KEY_SPACE, 1) + _ev(KEY_SPACE, 0))
            time.sleep(0.3)
            self.assertEqual(s.udp.drain(timeout=0.4).count(UDP_MSG), 0)
        finally:
            s.close()
        self.assertIsNotNone(s.proc.poll(), "guard should exit after parent close")

    def test_parent_close_stops_child(self) -> None:
        s = GuardSession(udp_port=None)
        s.wait_ready()
        s.close_parent()  # all parent handles gone -> child exits on next HB write
        rc = s.proc.wait(timeout=5.0)
        self.assertEqual(rc, 0)
        s.udp.close()
        s.tmp.cleanup()

    def test_missing_inject_path_is_diagnostic_not_fatal(self) -> None:
        parent, child = socket.socketpair()
        udp = _UdpCapture()
        tmp = tempfile.TemporaryDirectory()
        proc = subprocess.Popen(
            [str(_guard_or_skip()), "--udp-port", str(udp.port),
             "--hb-fd", str(child.fileno()), "--inject", os.path.join(tmp.name, "nope"),
             "--heartbeat-ms", "50"],
            pass_fds=(child.fileno(),), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        child.close()
        parent.settimeout(5.0)
        try:
            import select  # noqa: PLC0415
            fd = parent.fileno()
            buf = b""
            end = time.monotonic() + 5.0
            while time.monotonic() < end and b"inject_open_failed" not in buf:
                r, _, _ = select.select([fd], [], [], 0.5)
                if r:
                    chunk = os.read(fd, 4096)
                    if not chunk:
                        break
                    buf += chunk
            self.assertIn(b"GUARD_READY v", buf)
            self.assertIn(b"inject_open_failed", buf)
        finally:
            parent.close()
            proc.wait(timeout=5.0)
            udp.close()
            tmp.cleanup()

    def test_bad_args_exit_nonzero(self) -> None:
        proc = subprocess.run(
            [str(_guard_or_skip()), "--bogus"],
            capture_output=True, timeout=10,
        )
        self.assertEqual(proc.returncode, 2)


class TestLiveUiRustFlagValidation(unittest.TestCase):
    """live_ui.prepare_live_startup validates Rust backend flags & fail-closed boundaries."""

    def _run_prepare(self, cfg: dict, argv: list[str] | None = None):
        import types  # noqa: PLC0415
        import importlib  # noqa: PLC0415

        sys.path.insert(0, str(DEVARM))
        from utils import live_ui  # noqa: PLC0415
        main_mod = importlib.import_module("scripts.main")

        fake_ops = types.SimpleNamespace(
            project_root=DEVARM,
            parse_teach_joints=lambda s: [True] * 6,
            load_config=lambda _p, _c=cfg: {k: (dict(v) if isinstance(v, dict) else v) for k, v in _c.items()},
            set_cpp_vision_enabled=lambda _v: None,
            vision_cpp=lambda: None,
            parse_j1lead_config=lambda _g: None,
            set_j1lead_config=lambda _c: None,
            parse_side_reobserve_cfg=lambda *a, **k: {"side_mode": "reobserve"},
            ensure_rebot_sdk_in_syspath=lambda _r=None: None,
            check_workspace_startup=lambda _c: None,
            make_camera=lambda _c: "FAKE_CAM",
        )
        return live_ui.prepare_live_startup(
            main_mod.parse_args(argv or []),
            ops=fake_ops,
            validate_side_gates_fn=lambda *a, **k: 0,
        )

    def test_rejects_nonbool_and_estop_rust_guard_before_init(self) -> None:
        base_yaml = {
            "robot": {},
            "camera": {"type": "realsense"},
            "scene_3d": {"enabled": False, "rust_backend": False},
            "pick_and_place": {"closed_loop": {"rust_backend": False}},
            "estop": {"rust_guard": {"enabled": False}},
        }
        for bad_patch in (
            {"scene_3d": {"enabled": False, "rust_backend": "false"}},
            {"scene_3d": {"enabled": False, "rust_backend": 1}},
            {"pick_and_place": {"closed_loop": {"rust_backend": "true"}}},
            {"estop": {"rust_guard": {"enabled": 0}}},
            {"estop": {"rust_guard": {"enabled": None}}},
            {"estop": {"rust_guard": {"enabled": True}}},
            # Fail-closed when rust_backend=True + --no-estop / estop.enabled=False
            {"scene_3d": {"enabled": True, "rust_backend": True}, "estop": {"enabled": False}},
            {"pick_and_place": {"closed_loop": {"rust_backend": True}}, "estop": {"enabled": False}},
        ):
            cfg = {**base_yaml, **bad_patch}
            self.assertIsNone(self._run_prepare(cfg), f"expected rejection for {bad_patch}")

        # --no-estop CLI + YAML rust_backend=True must also reject
        cfg_rust = {
            **base_yaml,
            "scene_3d": {"enabled": True, "rust_backend": True},
        }
        self.assertIsNone(self._run_prepare(cfg_rust, ["--no-estop"]))

    def test_rejects_rust_backend_when_wheel_missing_and_accepts_when_present(self) -> None:
        from unittest import mock  # noqa: PLC0415

        cfg_s3d = {
            "robot": {},
            "camera": {"type": "realsense"},
            "scene_3d": {"enabled": True, "rust_backend": True},
            "pick_and_place": {"closed_loop": {"rust_backend": False}},
            "estop": {"enabled": True, "rust_guard": {"enabled": False}},
        }
        with mock.patch("rust_core.require_rust_core", side_effect=RuntimeError("missing wheel")):
            self.assertIsNone(self._run_prepare(cfg_s3d))
        with mock.patch("rust_core.require_rust_core", return_value=mock.MagicMock(__version__="0.1.0", __abi__=1)):
            res = self._run_prepare(cfg_s3d)
            self.assertIsNotNone(res)
            self.assertTrue(res["scene_3d_cfg"].rust_backend)


if __name__ == "__main__":
    unittest.main()
