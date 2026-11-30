#!/usr/bin/env python3
"""Offline next-view preview. No acquisition, robot motion, or map writeback."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT, ROOT.parent / "reBotArm_control_py"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from utils.camera_utils import load_config  # noqa: E402
from utils.scene_3d import Scene3DWorker, parse_scene_3d_config  # noqa: E402
from utils.scene_3d_nbv_core import (  # noqa: E402, F401
    CapturedView,
    _DEMO_BOX,
    _DELTA_AZIMUTH_DEG,
    _DISTANCE_M,
    _TILT_DEG,
    _alignment,
    _first_grid,
    _hint_rays,
    _indices,
    _inside,
    _is_rigid_4x4,
    _new_points,
    _orbit_pose,
    _plane_z_at,
    _project_depth,
    _static_plane,
    _suggest,
    _target_bounds,
    build_demo_pair,
    build_preview_payload,
    covisible_target_stats,
    evaluate_target_alignment,
    load_saved_view,
)
from utils.scene_3d_nbv_flow import _wait_next_snapshot  # noqa: E402
from utils.scene_3d_ui import Scene3DServer  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--demo", action="store_true", help="Use two ray-cast test views, not hardware")
    mode.add_argument("--view1", type=Path, help="Saved two_view_overlap view1.npz with raw pose")
    parser.add_argument("--view2", type=Path, help="Optional saved second view of the same stationary scene")
    parser.add_argument("--config", type=Path, default=ROOT / "config/default.yaml")
    parser.add_argument("--port", type=int, default=8773, help="Loopback viewer port (default 8773)")
    parser.add_argument("--check-only", action="store_true", help="Print counts without starting HTTP")
    args = parser.parse_args(argv)
    if args.demo and args.view2:
        parser.error("--view2 requires --view1")
    if any(p and p.suffix != ".npz" for p in (args.view1, args.view2)):
        parser.error("--view1 and --view2 require raw .npz recordings")
    if not 0 <= args.port <= 65535:
        parser.error("--port must be 0..65535")
    try:
        config = load_config(args.config)
        cfg = replace(parse_scene_3d_config(config), enabled=True, log_enabled=False,
                      temporal_window=1, plane_correction_enabled=False, track_enabled=False)
        if args.demo:
            a, b = build_demo_pair(config)
        else:
            a = load_saved_view(args.view1, config)
            b = load_saved_view(args.view2, config) if args.view2 else None
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))
    worker = Scene3DWorker(cfg)
    try:
        worker.submit(a.color_bgr, a.depth_mm, a.K, a.T_cam2base_raw, None, force=True)
        snapshot = _wait_next_snapshot(worker, -1, timeout=10)
        if snapshot is None:
            print("No offline snapshot", file=sys.stderr)
            return 1
        payload = build_preview_payload(a, b, snapshot.objects, cfg, "synthetic" if args.demo else "recorded")
        print(json.dumps({
            "source": payload["source"], "alignment": payload["alignment"],
            "targets": {key: {k: v for k, v in item.items() if k != "points_xyzrgb"}
                        for key, item in payload["targets"].items()},
        }, ensure_ascii=False, indent=2), flush=True)
        if args.check_only:
            return 0
        server = Scene3DServer(worker, port=args.port, read_only=True, offline_nbv=payload)
        try:
            url = server.start()
            print(f"[Offline NBV] {url} (read only, no hardware)", flush=True)
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            return 0
        finally:
            server.close()
    finally:
        worker.close()


if __name__ == "__main__":
    raise SystemExit(main())
