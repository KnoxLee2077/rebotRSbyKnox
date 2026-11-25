"""Offline check for `main.py --IK` — replays Log/stop/* snapshots through
the candidate generator. Never opens the camera or the arm.

    python scripts/checks/ik_offline_check.py            # verify the 3 taught logs
    python scripts/checks/ik_offline_check.py --derive   # print template params measured from the logs
    python scripts/checks/ik_offline_check.py --derive --center-source ordinary --replay-derived
    python scripts/checks/ik_offline_check.py --log Log/stop/<dir> [...]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from drivers.robot.grasp_driver import ensure_rebot_sdk_in_syspath  # noqa: E402
from utils.camera_utils import load_config  # noqa: E402

TAUGHT = {
    "top_down": "Log/stop/20261110-191943_orange_rectangular_block",
    "side_long": "Log/stop/20261110-191655_orange_rectangular_block",
    "side_short": "Log/stop/20261110-191802_orange_rectangular_block",
}


def _arr(info: dict, key: str):
    v = info.get(key)
    return None if v is None else np.asarray(v)


def load_log(d: Path):
    """Load a Log/stop or Log/ik session. Optional keys (IK logs have no
    tcp_rotation_cam) become None instead of raising; callers that need a
    full perception replay should check perception_gaps()."""
    info = json.loads((d / "info.json").read_text())
    depth_p, mask_p = d / "depth_mm.png", d / "mask.png"
    depth = cv2.imread(str(depth_p), cv2.IMREAD_UNCHANGED) if depth_p.is_file() else None
    mask = cv2.imread(str(mask_p), cv2.IMREAD_GRAYSCALE) if mask_p.is_file() else None
    g = SimpleNamespace(
        class_name=info.get("class_name"), conf=info.get("conf"),
        rotation=_arr(info, "rotation_cam"), position=_arr(info, "position_cam_m"),
        tcp_rotation=_arr(info, "tcp_rotation_cam"), mask=mask,
        jaw_width_m=info.get("jaw_width_m", 0.0), object_length_m=0.0,
        center_px=info.get("center_px"),
    )
    return info, g, depth


def perception_gaps(d: Path, info: dict, grasp, depth) -> list[str]:
    """What a perception replay still needs. Empty = can recompute both centres."""
    missing: list[str] = []
    if not (d / "snapshot.png").is_file():
        missing.append("snapshot.png")
    if depth is None:
        missing.append("depth_mm.png")
    if getattr(grasp, "mask", None) is None:
        missing.append("mask.png")
    if info.get("K") is None:
        missing.append("K")
    if info.get("T_cam2base") is None:
        missing.append("T_cam2base")
    return missing


class _Cpu:
    def __init__(self, a):
        self.a = np.asarray(a)

    def cpu(self):
        return self

    def numpy(self):
        return self.a

    def detach(self):
        return self


def result_from_mask(mask, class_name: str = "object", conf: float = 1.0):
    """Ultralytics Result stand-in: instance mask, no OBB. Same path
    estimate_grasps takes for a seg-model detection (masks, no obb)."""
    m = (np.asarray(mask) > 0).astype(np.uint8)
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        x1, y1, x2, y2 = 0, 0, int(m.shape[1]), int(m.shape[0])
    else:
        x1, x2 = int(xs.min()), int(xs.max())
        y1, y2 = int(ys.min()), int(ys.max())
    box = type("B", (), {
        "xyxy": [_Cpu([x1, y1, x2, y2])],
        "cls": [0],
        "conf": [float(conf)],
    })()

    class _Result:
        names = {0: class_name}
        obb = None
        orig_shape = m.shape
        boxes = [box]
        masks = type("M", (), {"data": [_Cpu(m.astype(np.float32))]})()

    return _Result()


def ordinary_best(depth, mask, K, depth_quantile: float, class_name: str = "object",
                  conf: float = 1.0):
    """Re-run estimate_grasps the way main.py does, from a saved mask."""
    from utils.ordinary_grasp import estimate_grasps, select_best_grasp
    if depth is None or mask is None or K is None:
        return None
    grasps = estimate_grasps(
        [result_from_mask(mask, class_name=class_name or "object", conf=float(conf or 1.0))],
        depth, np.asarray(K), depth_quantile=float(depth_quantile))
    return select_best_grasp(grasps)


def derive_taught_offsets(frame: dict, T_taught, table_z: float) -> dict:
    """Template xy offsets + tcp_height from a taught TCP vs a block frame
    (the numbers ik_offline_check --derive prints)."""
    es = np.asarray(frame["e_short"], dtype=np.float64)
    el = np.asarray(frame["e_long"], dtype=np.float64)
    T_t = np.asarray(T_taught, dtype=np.float64)
    off = T_t[:2, 3] - np.asarray(frame["center_xy"], dtype=np.float64)
    x = T_t[:3, 0]
    below = math.degrees(math.asin(max(-1.0, min(1.0, -float(x[2])))))
    return {
        "offset_short_m": float(off @ es[:2]),
        "offset_long_m": float(off @ el[:2]),
        "tcp_height_m": float(T_t[2, 3] - table_z),
        "tilt_below_horizontal_deg": below,
        "tcp_z_m": float(T_t[2, 3]),
    }


def _center_source_arg(planner, args) -> str:
    if getattr(args, "center_source", None):
        return str(args.center_source)
    return str(getattr(planner, "center_source", "top_surface"))


def _print_offset_table(templates, derived_by_name: dict) -> None:
    print("\n=== offsets (yaml vs --derive on this run's centre) ===")
    print(f"  {'name':<12} {'old short':>10} {'new short':>10} {'old long':>10} {'new long':>10} "
          f"{'old h':>8} {'new h':>8} mm")
    for t in templates:
        d = derived_by_name.get(t.name) or {}
        def mm(v):
            return float("nan") if v is None else float(v) * 1000.0
        print(f"  {t.name:<12} {t.offset_short_m*1000:10.1f} {mm(d.get('offset_short_m')):10.1f} "
              f"{t.offset_long_m*1000:10.1f} {mm(d.get('offset_long_m')):10.1f} "
              f"{t.tcp_height_m*1000:8.1f} {mm(d.get('tcp_height_m')):8.1f}")


def _templates_with_offsets(templates, derived_by_name: dict):
    from dataclasses import asdict
    out = []
    for t in templates:
        d = derived_by_name.get(t.name)
        raw = asdict(t)
        if d is not None:
            raw["offset_short_m"] = d["offset_short_m"]
            raw["offset_long_m"] = d["offset_long_m"]
            raw["tcp_height_m"] = d["tcp_height_m"]
        out.append(type(t).from_dict(raw))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--derive", action="store_true")
    ap.add_argument("--center-source", default=None, choices=["top_surface", "ordinary"],
                    help="override ik_candidates.center_source (default: config, else top_surface)")
    ap.add_argument("--replay-derived", action="store_true",
                    help="with --derive: apply measured offsets in-memory (do not write yaml) and replay")
    ap.add_argument("--log", nargs="*", default=None)
    ap.add_argument("--home-from", default="q_cmd_rad",
                    help="info.json key for the start joints; default plans from the READY pose IK")
    args = ap.parse_args()

    cfg = load_config(PROJECT_ROOT / args.config)
    ensure_rebot_sdk_in_syspath(cfg.get("robot", {}).get("repo_root"))
    from utils import ik_candidates as ikc
    from utils.ik_session import build_planner, ready_q_offline

    gcfg = cfg.get("grasp_pipeline", {}).get("grasp", {})
    ik_cfg = gcfg.get("ik_candidates") or {}
    templates = ikc.load_templates(ik_cfg)
    table_z = float(gcfg.get("table_z_m", 0.0))
    ready_cfg = cfg.get("robot", {}).get("ready_pose", {})
    source_to_name = {str(Path(t.source).name): t.name for t in templates if t.source}

    logs = [PROJECT_ROOT / p for p in (args.log or TAUGHT.values())]
    worst = {"step": 0.0, "vel": 0.0, "acc": 0.0}
    all_ok = True
    derived_by_name: dict = {}
    for d in logs:
        info, g, depth = load_log(d)
        T_c2b = np.asarray(info["T_cam2base"])
        K = np.asarray(info["K"])
        T_he = np.asarray(info["T_hand_eye"])
        planner, pp, lim = build_planner(T_he, gcfg, ik_cfg, lambda x, y: table_z)
        src = _center_source_arg(planner, args)
        frame = ikc.measure_block_frame(g, depth, K, T_c2b,
                                        erode_px=int(gcfg.get("mask_erode_px", 3)),
                                        band_m=float(gcfg.get("top_band_m", 0.008)),
                                        min_points=int(gcfg.get("min_cloud_points", 30)),
                                        center_source=src)
        print(f"\n=== {d.name}")
        print(f"  block: centre=({frame['center_xy'][0]*1000:.1f},{frame['center_xy'][1]*1000:.1f}) mm "
              f"z_top={frame['z_top']*1000:.1f} mm  short_az={frame['short_az_deg']:.1f} long_az={frame['long_az_deg']:.1f} "
              f"axis={frame['axis_source']} rect={np.round(np.array(frame.get('top_rect_m', [0, 0]))*1000, 1).tolist()} mm "
              f"det_short_az={frame.get('detector_short_az_deg', float('nan')):.1f} amb={frame['ambiguous']} "
              f"center_source={frame.get('center_source', src)}")
        T_t = np.asarray(info["teach"]["T_taught"])
        q_t = np.asarray(info["teach"]["q_taught_rad"])
        if args.derive:
            es, el = np.asarray(frame["e_short"]), np.asarray(frame["e_long"])
            x, y, z = T_t[:3, 0], T_t[:3, 1], T_t[:3, 2]
            hx = np.array([x[0], x[1], 0.0])
            derived = derive_taught_offsets(frame, T_t, table_z)
            name = source_to_name.get(d.name)
            if name:
                derived_by_name[name] = derived
            print(f"  taught: below_horiz={derived['tilt_below_horizontal_deg']:.1f}deg  "
                  f"tcp_z={derived['tcp_z_m']*1000:.1f} mm (above table {derived['tcp_height_m']*1000:.1f})")
            if np.linalg.norm(hx) > 0.2:
                hx /= np.linalg.norm(hx)
                for nm, e in (("short", es), ("long", el)):
                    ang = math.degrees(math.atan2(np.cross(e, hx)[2], float(e @ hx)))
                    print(f"    heading vs +e_{nm}: {ang:+.1f}deg")
            for nm, e in (("short", es), ("long", el)):
                key = "offset_short_m" if nm == "short" else "offset_long_m"
                print(f"    tool_y . e_{nm} = {float(y @ e):+.3f}   offset along e_{nm} = {derived[key]*1000:+.1f} mm")
            print(f"    tool_z = {np.round(z, 3).tolist()}  tool_z . radial = {float(z @ np.asarray(frame['radial'])):+.2f}")
            print(f"    q_taught_deg = {np.round(np.degrees(q_t), 1).tolist()}")
            continue

        q_home = ready_q_offline(planner, ready_cfg, np.asarray(info["q_cmd_rad"]))
        print(f"  q_home(ready)_deg={np.round(np.degrees(q_home), 1).tolist()}")
        raw = ikc.plan_all(planner, templates, frame, q_home, pp)
        # What the session shows: one record per template, lowest score.
        cands = ikc.collapse_templates(
            raw, planner, ikc.ScorePolicy.from_dict(ik_cfg.get("scoring") or {}))
        print(f"  variants {sum(c.get('n_variants', 1) for c in cands)} "
              f"-> {sum(1 for c in cands if c['feasible'])}/{len(cands)} templates feasible")
        for c in cands:
            tag = "OK " if c["feasible"] else "NO "
            line = f"  [{c['index']}] {tag}{c['name']:<11s}"
            own_log = TAUGHT.get(c["name"], "").endswith(d.name)
            if "T_grasp" in c and own_log:
                e_mm, e_deg = ikc.pose_error(np.asarray(c["T_grasp"]), T_t)
                line += f" REPRODUCES taught: {e_mm:5.1f} mm {e_deg:4.1f} deg"
            if "q_grasp_deg" in c and own_log:
                line += f" | max|q-q_taught| {np.max(np.abs(np.asarray(c['q_grasp_deg']) - np.degrees(q_t))):5.1f} deg"
            print(line + ("" if c["feasible"] else f"  reason: {c.get('reason')}"))
            if c["feasible"]:
                for nm, st in c["segments"].items():
                    if not isinstance(st, dict) or "max_step_deg" not in st:
                        continue
                    worst["step"] = max(worst["step"], st["max_step_deg"])
                    worst["vel"] = max(worst["vel"], st["max_vel"])
                    worst["acc"] = max(worst["acc"], st["max_acc"])
                    mc = st["min_clearance_m"]
                    print(f"        {nm:<10s} {st['duration_s']:5.2f}s step<={st['max_step_deg']:.3f}deg "
                          f"v<={st['max_vel']:.2f} a<={st['max_acc']:.2f}  margin>={st['min_margin_deg']:.0f}deg "
                          f"finger>={mc['finger']*1000:.0f}mm body>={mc['body']*1000:.0f}mm cam>={mc.get('camera', float('nan'))*1000:.0f}mm"
                          + (f" [{st.get('method')}]" if st.get("method") else "")
                          + (f" dz={st['dz_m']*100:.0f}cm" if "dz_m" in st else ""))
        names = [t.name for t in templates]
        if not all(any(c["feasible"] and c["name"] == n for c in cands) for n in names):
            all_ok = False
    if args.derive:
        _print_offset_table(templates, derived_by_name)
        if args.replay_derived:
            return _replay_derived(cfg, gcfg, ik_cfg, templates, derived_by_name,
                                   table_z, ready_cfg, args)
        return 0
    print(f"\nworst over all feasible segments: step {worst['step']:.3f} deg/sample, vel {worst['vel']:.3f} rad/s, acc {worst['acc']:.3f} rad/s^2")
    print("ALL FEASIBLE" if all_ok else "SOME CANDIDATES INFEASIBLE")
    return 0


def _replay_derived(cfg, gcfg, ik_cfg, templates, derived_by_name, table_z, ready_cfg, args) -> int:
    """In-memory replay with measured offsets. Does not write yaml."""
    from utils import ik_candidates as ikc
    from utils.ik_session import build_planner, ready_q_offline

    if len(derived_by_name) != len(templates):
        print(f"REPLAY SKIPPED: derived {sorted(derived_by_name)} vs templates {[t.name for t in templates]}")
        return 1
    new_tpls = _templates_with_offsets(templates, derived_by_name)
    src = str(args.center_source or "ordinary")
    print(f"\n=== replay taught logs with new offsets + center_source={src} ===")
    taught_ok = True
    for t in new_tpls:
        d = PROJECT_ROOT / t.source
        info, g, depth = load_log(d)
        planner, pp, _ = build_planner(np.asarray(info["T_hand_eye"]), gcfg, ik_cfg,
                                       lambda x, y: table_z)
        frame = ikc.measure_block_frame(
            g, depth, np.asarray(info["K"]), np.asarray(info["T_cam2base"]),
            erode_px=int(gcfg.get("mask_erode_px", 3)),
            band_m=float(gcfg.get("top_band_m", 0.008)),
            min_points=int(gcfg.get("min_cloud_points", 30)),
            center_source=src)
        T_t = np.asarray(info["teach"]["T_taught"])
        q_t = np.asarray(info["teach"]["q_taught_rad"])
        q_home = ready_q_offline(planner, ready_cfg, np.asarray(info["q_cmd_rad"]))
        raw = ikc.plan_all(planner, new_tpls, frame, q_home, pp)
        cands = ikc.collapse_templates(
            raw, planner, ikc.ScorePolicy.from_dict(ik_cfg.get("scoring") or {}))
        own = next(c for c in cands if c["name"] == t.name)
        e_mm, e_deg = ikc.pose_error(np.asarray(own["T_grasp"]), T_t)
        dq = float(np.max(np.abs(np.asarray(own["q_grasp_deg"]) - np.degrees(q_t))))
        ok = e_mm <= 1.0 + 1e-6
        taught_ok = taught_ok and ok
        print(f"  {t.name:<12} REPRODUCES taught: {e_mm:5.2f} mm {e_deg:4.2f} deg "
              f"| max|q-q_taught| {dq:5.2f} deg  {'OK' if ok else 'FAIL (>1 mm)'}")

    print(f"\n=== replay Log/ik with new offsets + {src} vs current yaml ===")
    ik_root = PROJECT_ROOT / "Log" / "ik"
    cur_counts = {t.name: 0 for t in templates}
    new_counts = {t.name: 0 for t in templates}
    cur_total = new_total = n_logs = 0
    drops: list[str] = []
    for info_p in sorted(ik_root.glob("*/info.json")):
        d = info_p.parent
        info, g, depth = load_log(d)
        gaps = perception_gaps(d, info, g, depth)
        if gaps or info.get("block_frame") is None or info.get("q_home_rad") is None:
            continue
        n_logs += 1
        planner, pp, _ = build_planner(np.asarray(info["T_hand_eye"]), gcfg, ik_cfg,
                                       lambda x, y: table_z)
        frame_cur = ikc.measure_block_frame(
            g, depth, np.asarray(info["K"]), np.asarray(info["T_cam2base"]),
            erode_px=int(gcfg.get("mask_erode_px", 3)),
            band_m=float(gcfg.get("top_band_m", 0.008)),
            min_points=int(gcfg.get("min_cloud_points", 30)),
            center_source="top_surface")
        frame_new = ikc.measure_block_frame(
            g, depth, np.asarray(info["K"]), np.asarray(info["T_cam2base"]),
            erode_px=int(gcfg.get("mask_erode_px", 3)),
            band_m=float(gcfg.get("top_band_m", 0.008)),
            min_points=int(gcfg.get("min_cloud_points", 30)),
            center_source=src)
        q_home = np.asarray(info["q_home_rad"])
        recs_cur = ikc.collapse_templates(
            ikc.plan_all(planner, templates, frame_cur, q_home, pp),
            planner, ikc.ScorePolicy.from_dict(ik_cfg.get("scoring") or {}))
        recs_new = ikc.collapse_templates(
            ikc.plan_all(planner, new_tpls, frame_new, q_home, pp),
            planner, ikc.ScorePolicy.from_dict(ik_cfg.get("scoring") or {}))
        n_cur = sum(1 for c in recs_cur if c.get("feasible"))
        n_new = sum(1 for c in recs_new if c.get("feasible"))
        cur_total += n_cur
        new_total += n_new
        for c in recs_cur:
            if c.get("feasible"):
                cur_counts[c["name"]] = cur_counts.get(c["name"], 0) + 1
        for c in recs_new:
            if c.get("feasible"):
                new_counts[c["name"]] = new_counts.get(c["name"], 0) + 1
        if n_new < n_cur:
            reasons = [f"{c['name']}:{c.get('reason')}" for c in recs_new if not c.get("feasible")]
            drops.append(f"{d.name} {n_cur}->{n_new}  " + "; ".join(reasons))
        print(f"  {d.name}: current {n_cur}/3  new {n_new}/3")
    print(f"\nlogs {n_logs}  feasible-template counts (current yaml / new offsets+{src}):")
    for name in [t.name for t in templates]:
        print(f"  {name:<12} {cur_counts.get(name, 0):4d} / {new_counts.get(name, 0):4d}")
    print(f"  {'TOTAL':<12} {cur_total:4d} / {new_total:4d}")
    if new_total < cur_total:
        print("feasible count dropped; sessions:")
        for line in drops:
            print("  " + line)
    else:
        print("feasible count did not drop.")
    print("TAUGHT REPLAY", "OK" if taught_ok else "FAIL")
    return 0 if taught_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
