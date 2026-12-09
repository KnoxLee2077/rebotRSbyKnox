"""E-STOP hotkey helper — no arm, no camera.

  python scripts/calib/estop_hotkey.py --status      which backends would work here
  python scripts/calib/estop_hotkey.py --test        press Ctrl+Space; prints each detection (Ctrl-C to quit)
  python scripts/calib/estop_hotkey.py --send        trigger the e-stop of a running main.py (UDP 127.0.0.1)
  python scripts/calib/estop_hotkey.py --uninstall   remove a stale temporary GNOME shortcut after a crash
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils import estop as E  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--status", action="store_true")
    g.add_argument("--test", action="store_true")
    g.add_argument("--send", action="store_true")
    g.add_argument("--uninstall", action="store_true")
    ap.add_argument("--port", type=int, default=E.DEFAULTS["udp_port"])
    ap.add_argument("--gnome", action="store_true", help="--test: also try the temporary GNOME shortcut")
    a = ap.parse_args()

    if a.send:
        tok = E.read_udp_token(a.port)
        E.send_udp_trigger(a.port, "estop_hotkey.py --send", token=tok)
        print(f"sent e-stop trigger to 127.0.0.1:{a.port}")
        return 0
    if a.uninstall:
        print("removed" if E.gnome_shortcut_uninstall() else "no reBot e-stop GNOME shortcut installed")
        return 0
    nodes = E._keyboard_event_nodes()
    readable = [p for p in nodes if os.access(p, os.R_OK)]
    print(f"session: {os.environ.get('XDG_SESSION_TYPE')} desktop: {os.environ.get('XDG_CURRENT_DESKTOP')}")
    print(f"keyboards: {nodes or 'none'}")
    print(f"readable : {readable or 'NONE'}")
    if not readable:
        print("evdev    : UNAVAILABLE -> fix once:  sudo usermod -aG input $USER  then log out and back in")
    if a.status:
        return 0
    es = E.EStop({"debounce_s": 0.2})
    es.trigger = lambda src: print(f"[{time.strftime('%H:%M:%S')}] Ctrl+Space detected via {src}") or "test"  # type: ignore
    hk = E.HotkeyService(es)
    if not a.gnome:
        es.cfg["gnome_shortcut"] = "never"
    hk.start()
    print(hk.banner())
    print("press Ctrl+Space (Ctrl-C to quit)")
    try:
        while True:
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        hk.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
