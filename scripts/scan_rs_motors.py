#!/usr/bin/env python3
"""Read-only presence check for the reBot B601-RS arm.

Windows uses the PCAN driver and a bitrate suffix. Linux uses SocketCAN
after the interface is up at 1 Mbps. This script only pings motor IDs.
It does not enable motors or send motion commands.

Windows:
    python scripts/scan_rs_motors.py

Linux, after scripts/can_up_linux.sh:
    python3 scripts/scan_rs_motors.py
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_LIB = ROOT / "build" / "rust" / "release" / "libmotor_abi.so"
_SRC = ROOT / "third_party" / "motorbridge" / "bindings" / "python" / "src"
if not os.environ.get("MOTORBRIDGE_LIB") and _LIB.is_file():
    os.environ["MOTORBRIDGE_LIB"] = str(_LIB)
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

BITRATE = 1_000_000
FEEDBACK_ID = 0xFD
JOINTS = (
    (0x01, "rs-06", "joint1"),
    (0x02, "rs-06", "joint2"),
    (0x03, "rs-06", "joint3"),
    (0x04, "rs-00", "joint4"),
    (0x05, "rs-00", "joint5"),
    (0x06, "rs-00", "joint6"),
    (0x07, "rs-00", "gripper"),
)


class BusDownError(RuntimeError):
    """SocketCAN accepted the socket, but the interface is stopped."""


def default_channel() -> str:
    if sys.platform == "win32":
        return f"can0@{BITRATE}"
    return "can0"


def raise_if_bus_down(exc: BaseException) -> None:
    text = str(exc)
    if "Network is down" in text or "can interface is down" in text:
        raise BusDownError(
            "CAN interface is down. Bring it up with: bash scripts/can_up_linux.sh"
        ) from exc


def scan(channel: str, feedback_id: int, timeout_ms: int) -> int:
    from motorbridge import Controller

    found = 0
    opened = False
    controller = Controller(channel)
    try:
        for motor_id, model, name in JOINTS:
            motor = controller.add_robstride_motor(motor_id, feedback_id, model)
            opened = True
            try:
                device_id, responder_id = motor.robstride_ping_host_id(
                    feedback_id, timeout_ms
                )
            except Exception as exc:
                raise_if_bus_down(exc)
                print(f"[miss] {name} id={motor_id} model={model} {exc}", flush=True)
            else:
                found += 1
                print(
                    f"[hit] {name} id={motor_id} model={model} "
                    f"device_id={device_id} responder_id={responder_id}",
                    flush=True,
                )
            finally:
                motor.close()
    finally:
        if opened:
            try:
                controller.close_bus()
            except Exception as exc:
                print(f"[warn] close_bus: {exc}", flush=True)
        controller.close()
    print(f"scan done: {found}/{len(JOINTS)}", flush=True)
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description="Ping B601-RS motors 1-7 without moving them.")
    parser.add_argument("--channel", default=default_channel())
    parser.add_argument("--feedback-id", type=lambda text: int(text, 0), default=FEEDBACK_ID)
    parser.add_argument("--timeout-ms", type=int, default=300)
    args = parser.parse_args()
    print(
        f"channel={args.channel} feedback_id=0x{args.feedback_id:X} "
        f"timeout_ms={args.timeout_ms}"
    )
    try:
        found = scan(args.channel, args.feedback_id, args.timeout_ms)
    except BusDownError as exc:
        print(f"scan failed: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"scan failed: {exc}", file=sys.stderr)
        if sys.platform != "win32":
            print("On Linux, bring the bus up first: bash scripts/can_up_linux.sh", file=sys.stderr)
        return 1
    return 0 if found == len(JOINTS) else 2


if __name__ == "__main__":
    raise SystemExit(main())
