#!/usr/bin/env python3
"""Live 1080p preview for an Insta360 Ace Pro 2 in webcam mode.

The Insta360 currently appears as /dev/video14 on this machine.  This viewer
uses OpenCV's V4L2 backend directly, avoiding the GStreamer negotiation issue
seen with this camera.  Press q or Esc in the preview window to quit.

    source /home/knox/miniforge3/etc/profile.d/conda.sh
    conda activate rebot
    python3 scripts/insta360_view.py
"""

from __future__ import annotations

import argparse
import os
import sys

# The OpenCV wheel has an X11 Qt backend.  GNOME Wayland supplies XWayland, so
# this keeps the preview window reliable on the current desktop session.
os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

import cv2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Open an Insta360 Ace Pro 2 live preview.")
    parser.add_argument("--device", default="/dev/video14", help="V4L2 device path (default: /dev/video14)")
    parser.add_argument("--width", type=int, default=1920, help="requested capture width (default: 1920)")
    parser.add_argument("--height", type=int, default=1080, help="requested capture height (default: 1080)")
    parser.add_argument("--warmup", type=int, default=15, help="frames to discard after opening (default: 15)")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cap = cv2.VideoCapture(args.device, cv2.CAP_V4L2)
    if not cap.isOpened():
        print(f"Cannot open {args.device}. Check that the Ace Pro 2 is in Webcam mode.", file=sys.stderr)
        return 1

    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    try:
        for _ in range(max(args.warmup, 0)):
            cap.read()

        actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = cap.get(cv2.CAP_PROP_FPS)
        print(f"Insta360 preview: {actual_width}x{actual_height} @ {actual_fps:g} fps ({args.device})", flush=True)

        title = "Insta360 Ace Pro 2  |  q / Esc to quit"
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(title, min(actual_width, 1280), min(actual_height, 720))

        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("Camera stream stopped.", file=sys.stderr)
                return 1
            cv2.imshow(title, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                return 0
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
