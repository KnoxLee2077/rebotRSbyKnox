#!/usr/bin/env bash
# Bring up the PCAN-USB SocketCAN interface for the B601-RS arm.
# Linux only. Windows uses can0@1000000 inside scripts/scan_rs_motors.py.
set -euo pipefail

iface="${1:-can0}"
bitrate="${2:-1000000}"

if [[ "$(uname -s)" != "Linux" ]]; then
  echo "This script is for Linux SocketCAN. On Windows run: python scripts/scan_rs_motors.py" >&2
  exit 1
fi

sudo modprobe peak_usb
sudo ip link set "$iface" down 2>/dev/null || true
sudo ip link set "$iface" type can bitrate "$bitrate" restart-ms 100
sudo ip link set "$iface" txqueuelen 1000
sudo ip link set "$iface" up
ip -details link show "$iface"
