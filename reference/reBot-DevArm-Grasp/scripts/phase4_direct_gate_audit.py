#!/usr/bin/env python3
"""phase4_direct_gate_audit.py — Phase-3B T4 offline gate audit (read-only).

Two standardised reports over Log/stop session dirs:

Report A — S6 tool_x bias & double-frame consistency.
    Prefers the Phase-3B per-frame fields (``xyz_base_m`` + ``T_cam2base``
    + ``iter_<k>_depth.png``) written by utils/visual_servo.py T2. Legacy
    logs carry only the base-frame ``raw_offset_m`` — a mixed [dx,dy]
    difference that couples the observe/pregrasp FK and hand-eye statics,
    so those frames are counted and flagged as a compatibility reference
    only, never audited. For sessions with an iter_0 + iter_1 pair the
    two independent ``dx_tool_x`` reads must share a sign and stay within
    3 mm — the data behind a future +/-8 mm double-frame gate.

Report B — ``reobserve.mode: direct`` admission data gate.
    For every session carrying ``ready_observation`` (Phase-3B T3) plus
    ``ready_depth_mm.png``/``ready_mask.png``, re-measures the block top
    face on the single READY frame (same ``measure_block_frame`` chain the
    pipeline uses) and compares it with the post-reobserve baseline in the
    executed ``final_grasp6d`` tool frame:
      * lateral initial bias |dy_tool_y|   P50/P90/P95/max
      * infeed  initial bias |dx_tool_x|   P50/P90/P95/max
      * worst real front clearance under the unified ``front_gap_m``
        definition (horizontal clearance between the fingertip leading
        edge and the block's infeed front face) against c_front=25 mm
      * open_axis (closing-axis) consistency vs the recorded pick
    Verdict: ``DIRECT_GATE: PASS`` only when n >= 10 AND |dy_tool_y| P95
    < 10.0 mm (90 mm full-open jaw vs a 66 mm block leaves 12.0 mm of
    single-side margin), otherwise ``DIRECT_GATE: HOLD — keep reobserve``.

Usage:
    python scripts/phase4_direct_gate_audit.py [--log-root Log/stop]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import types
from pathlib import Path
from typing import Any, Optional

import numpy as np

GRASP_ROOT = Path(__file__).resolve().parents[1]
if str(GRASP_ROOT) not in sys.path:
    sys.path.insert(0, str(GRASP_ROOT))

from utils.transforms import pose6d_to_mat4  # noqa: E402

MIN_N = 10
DY_P95_GATE_MM = 10.0          # 12.0 mm single-side margin, 2 mm reserve
DX_DOUBLE_FRAME_GATE_M = 0.003  # |dx_0 - dx_1| same-sign consistency gate
C_FRONT_BUFFER_M = 0.025        # front-face buffer for the worst-clearance


def _norm2(v: np.ndarray) -> Optional[np.ndarray]:
    v = np.asarray(v, dtype=np.float64).reshape(-1)[:2]
    n = float(np.linalg.norm(v))
    if n < 1e-9:
        return None
    return v / n


def _tool_axes_xy(final_grasp6d: Any) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """(tool_x_xy_hat, tool_y_xy_hat) of the executed grasp — the audit's
    infeed / closing axes, matching visual_servo's u_lat convention."""
    try:
        T = pose6d_to_mat4(*[float(v) for v in final_grasp6d])
    except Exception:
        return None, None
    return _norm2(T[:3, 0]), _norm2(T[:3, 1])


def _percentile_stats_mm(vals_m: list[float]) -> dict[str, float]:
    """P50/P90/P95/max in millimetres over |values| already in metres."""
    a = np.asarray([abs(float(v)) for v in vals_m], dtype=np.float64) * 1000.0
    if a.size == 0:
        return {"n": 0, "p50": float("nan"), "p90": float("nan"),
                "p95": float("nan"), "max": float("nan")}
    return {
        "n": int(a.size),
        "p50": float(np.percentile(a, 50)),
        "p90": float(np.percentile(a, 90)),
        "p95": float(np.percentile(a, 95)),
        "max": float(np.max(a)),
    }


def direct_gate_verdict(
    dy_abs_mm: list[float],
    *,
    min_n: int = MIN_N,
    p95_gate_mm: float = DY_P95_GATE_MM,
) -> dict[str, Any]:
    """The reobserve.mode:direct admission rule — PASS iff enough sessions
    AND the lateral |dy_tool_y| P95 stays under the gate."""
    n = len(dy_abs_mm)
    p95 = float(np.percentile(np.asarray(dy_abs_mm, dtype=np.float64), 95)) if n else float("nan")
    ok = bool(n >= int(min_n) and p95 < float(p95_gate_mm))
    return {
        "pass": ok,
        "n": n,
        "p95_mm": p95,
        "verdict": "DIRECT_GATE: PASS" if ok else "DIRECT_GATE: HOLD — keep reobserve",
    }


def _session_dirs(log_root: Path) -> list[Path]:
    if not log_root.is_dir():
        return []
    return [p for p in sorted(log_root.iterdir())
            if p.is_dir() and (p / "info.json").is_file()]


def _load_json(p: Path) -> Optional[dict[str, Any]]:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def _object_top_ref(info: dict[str, Any]) -> Optional[np.ndarray]:
    """Post-reobserve top-surface baseline (S3) from info.json."""
    top = info.get("object_top_xyz_m")
    if top is None:
        top = (info.get("base_frame_grasp") or {}).get("object_top_xyz_m")
    if top is None:
        return None
    try:
        a = np.asarray(top, dtype=np.float64).reshape(-1)
    except Exception:
        return None
    return a if a.size >= 3 and np.all(np.isfinite(a[:3])) else None


def _grasp6d(info: dict[str, Any]) -> Optional[list[float]]:
    for k in ("final_grasp6d", "raw_grasp6d"):
        g = info.get(k)
        if g is not None and len(g) >= 6:
            return [float(v) for v in g[:6]]
    return None


def _pregrasp6d(info: dict[str, Any]) -> Optional[list[float]]:
    for k in ("final_pregrasp6d", "raw_pregrasp6d"):
        g = info.get(k)
        if g is not None and len(g) >= 3:
            return [float(v) for v in g[:6]] if len(g) >= 6 else None
    return None


def _top_band_rect(depth_mm: np.ndarray, mask: np.ndarray, K: Any,
                   T_cam2base: Any, *, band_m: float = 0.008,
                   top_quantile: float = 0.90):
    """minAreaRect of the top-band cloud in base XY.

    Returns (center_xy(2,), wh(2,) sorted [short,long], e_short(2,), e_long(2,))
    or None when the cloud is too thin."""
    import cv2  # lazy — audit must also run on hosts without a display

    from utils.base_frame_grasp import mask_cloud_base
    pts = mask_cloud_base(depth_mm, mask, np.asarray(K, dtype=np.float64),
                          np.asarray(T_cam2base, dtype=np.float64),
                          erode_px=0, min_points=30)
    if pts is None or len(pts) < 8:
        return None
    z_top = float(np.quantile(pts[:, 2], top_quantile))
    top = pts[np.abs(pts[:, 2] - z_top) <= float(band_m) / 2.0]
    if len(top) < 8:
        return None
    rect = cv2.minAreaRect(top[:, :2].astype(np.float32).reshape(-1, 1, 2))
    (cx, cy), _, _ = rect
    box = cv2.boxPoints(rect).astype(np.float64)
    e1, e2 = box[1] - box[0], box[2] - box[1]
    l1, l2 = float(np.linalg.norm(e1)), float(np.linalg.norm(e2))
    short_v, long_v = (e1, e2) if l1 <= l2 else (e2, e1)
    s_len, l_len = min(l1, l2), max(l1, l2)
    es = _norm2(short_v)
    el = _norm2(long_v)
    if es is None or el is None:
        return None
    return (np.array([cx, cy], dtype=np.float64), (s_len, l_len), es, el)


def _ready_top_measure(session: Path, ro: dict[str, Any], K: Any):
    """Re-run the top-face measure on the READY frame. Returns the
    measure_block_frame dict or None."""
    from utils.ik_geometry import measure_block_frame
    import cv2

    dep_p = session / "ready_depth_mm.png"
    msk_p = session / "ready_mask.png"
    T = ro.get("T_cam2base")
    if T is None or not dep_p.is_file() or not msk_p.is_file():
        return None
    depth = cv2.imread(str(dep_p), cv2.IMREAD_UNCHANGED)
    mask = cv2.imread(str(msk_p), cv2.IMREAD_UNCHANGED)
    if depth is None or mask is None:
        return None
    pos = ro.get("position_cam_m")
    grasp = types.SimpleNamespace(
        mask=(np.asarray(mask) > 0).astype(np.uint8),
        position=(None if pos is None else np.asarray(pos, dtype=np.float64)),
        rotation=None,
    )
    try:
        return measure_block_frame(
            grasp, depth, np.asarray(K, dtype=np.float64),
            np.asarray(T, dtype=np.float64), center_source="top_surface")
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Report A
# ---------------------------------------------------------------------------

def report_a(log_root: Path, sessions: list[Path]) -> dict[str, Any]:
    """S6 tool_x bias + double-frame consistency over servo_log.json."""
    from utils.base_frame_grasp import measure_protrusion_top_base
    import cv2

    out: dict[str, Any] = {
        "sessions_with_servo_log": 0,
        "frames_new_format": 0,
        "frames_legacy_mixed": 0,
        "dx_tool_x_m": [],
        "edge_minus_rect_center_m": [],
        "s3_bias_m": [],
        "double_frame": {"pairs": 0, "consistent": 0},
        "per_session": [],
    }
    for sess in sessions:
        info = _load_json(sess / "info.json") or {}
        # The primary S6 log lives under Log/servo/<stamp>_<class>/servo/
        # (artifacts.servo_dir, project-relative); session-local
        # servo/ and attempt_*/servo/ cover retries and legacy layouts.
        candidates: list[Path] = []
        sd = ((info.get("artifacts") or {}).get("servo_dir"))
        if sd:
            candidates.append(GRASP_ROOT / str(sd) / "servo_log.json")
        candidates.append(sess / "servo" / "servo_log.json")
        candidates.extend(sorted(sess.glob("attempt_*/servo/servo_log.json")))
        slog_p = next((p for p in candidates if p.is_file()), None)
        if slog_p is None:
            continue
        out["sessions_with_servo_log"] += 1
        slog = _load_json(slog_p) or {}
        servo_dir = slog_p.parent
        g6d = _grasp6d(info)
        txn, _tyn = _tool_axes_xy(g6d) if g6d else (None, None)
        top_ref = _object_top_ref(info)
        K = info.get("K")
        dx_by_iter: dict[int, float] = {}
        sess_row = {"session": sess.name, "dx_tool_x_m": {}}
        for ent in slog.get("iterations") or []:
            if not isinstance(ent, dict):
                continue
            it = int(ent.get("iter", -1))
            xyz = ent.get("xyz_base_m")
            T_ent = ent.get("T_cam2base")
            if xyz is None or txn is None:
                out["frames_legacy_mixed"] += 1
                continue
            out["frames_new_format"] += 1
            xyz = np.asarray(xyz, dtype=np.float64).reshape(-1)
            diag = ent.get("plane2d_diag") or {}
            dx = diag.get("dx_tool_x_m")
            if dx is None and top_ref is not None and xyz.size >= 2:
                dx = float(np.dot(xyz[:2] - top_ref[:2], txn))
            if dx is None:
                continue
            dx = float(dx)
            out["dx_tool_x_m"].append(dx)
            dx_by_iter[it] = dx
            sess_row["dx_tool_x_m"][it] = dx
            if top_ref is not None and xyz.size >= 2:
                out["s3_bias_m"].append(float(np.dot(xyz[:2] - top_ref[:2], txn)))
            # Depth re-measure: protrusion top-band front edge vs the
            # minAreaRect centre along tool_x (point-cloud drop-point bias).
            dep_p = servo_dir / f"iter_{it}_depth.png"
            if T_ent is not None and K is not None and dep_p.is_file():
                depth = cv2.imread(str(dep_p), cv2.IMREAD_UNCHANGED)
                meas = None
                if depth is not None and top_ref is not None:
                    try:
                        meas = measure_protrusion_top_base(
                            depth, np.asarray(K, dtype=np.float64),
                            np.asarray(T_ent, dtype=np.float64),
                            target_top_xyz=top_ref)
                    except Exception:
                        meas = None
                if meas and meas.get("mask") is not None:
                    try:
                        from utils.base_frame_grasp import mask_cloud_base
                        pts = mask_cloud_base(
                            depth, meas["mask"],
                            np.asarray(K, dtype=np.float64),
                            np.asarray(T_ent, dtype=np.float64),
                            erode_px=0, min_points=30)
                    except Exception:
                        pts = None
                    if pts is not None and len(pts) >= 8:
                        z_top = float(meas.get("z_top") or np.quantile(pts[:, 2], 0.90))
                        band = pts[np.abs(pts[:, 2] - z_top) <= 0.004]
                        if len(band) >= 8:
                            import cv2 as _cv2
                            rect = _cv2.minAreaRect(
                                band[:, :2].astype(np.float32).reshape(-1, 1, 2))
                            rc = np.asarray(rect[0], dtype=np.float64)
                            projs = band[:, :2] @ txn
                            out["edge_minus_rect_center_m"].append(
                                float(np.max(projs) - float(rc @ txn)))
        if 0 in dx_by_iter and 1 in dx_by_iter:
            d0, d1 = dx_by_iter[0], dx_by_iter[1]
            out["double_frame"]["pairs"] += 1
            if d0 * d1 > 0.0 and abs(d0 - d1) < DX_DOUBLE_FRAME_GATE_M:
                out["double_frame"]["consistent"] += 1
        if sess_row["dx_tool_x_m"]:
            out["per_session"].append(sess_row)
    return out


# ---------------------------------------------------------------------------
# Report B
# ---------------------------------------------------------------------------

def report_b(log_root: Path, sessions: list[Path]) -> dict[str, Any]:
    """reobserve.mode:direct admission data gate over ready_observation."""
    out: dict[str, Any] = {
        "sessions_scanned": 0,
        "sessions_with_ready": 0,
        "skipped": {"no_ready_observation": 0, "missing_files": 0,
                    "measure_failed": 0, "no_baseline": 0, "no_tool_frame": 0},
        "dy_tool_y_m": [],
        "dx_tool_x_m": [],
        "front_gap_m": [],
        "open_axis": {"checked": 0, "consistent": 0},
        "per_session": [],
    }
    for sess in sessions:
        out["sessions_scanned"] += 1
        info = _load_json(sess / "info.json") or {}
        ro = info.get("ready_observation")
        if not isinstance(ro, dict):
            out["skipped"]["no_ready_observation"] += 1
            continue
        out["sessions_with_ready"] += 1
        if not ((sess / "ready_depth_mm.png").is_file()
                and (sess / "ready_mask.png").is_file()
                and info.get("K") is not None and ro.get("T_cam2base")):
            out["skipped"]["missing_files"] += 1
            continue
        frame = _ready_top_measure(sess, ro, info["K"])
        if frame is None:
            out["skipped"]["measure_failed"] += 1
            continue
        top_ref = _object_top_ref(info)
        g6d = _grasp6d(info)
        pre6d = _pregrasp6d(info)
        if top_ref is None or g6d is None:
            out["skipped"]["no_baseline"] += 1
            continue
        txn, tyn = _tool_axes_xy(g6d)
        if txn is None or tyn is None:
            out["skipped"]["no_tool_frame"] += 1
            continue
        cx = np.asarray(frame["center_xy"], dtype=np.float64).reshape(-1)[:2]
        z_top = float(frame.get("z_top") or top_ref[2])
        delta_xy = cx - top_ref[:2]
        dy = float(np.dot(delta_xy, tyn))
        dx = float(np.dot(delta_xy, txn))
        out["dy_tool_y_m"].append(dy)
        out["dx_tool_x_m"].append(dx)

        # front_gap_m — unified definition: horizontal clearance between
        # the fingertip leading edge and the block's infeed front face.
        front_gap = None
        rect = frame.get("top_rect_m") or (0.0, 0.0)
        es = _norm2(frame.get("e_short"))
        el = _norm2(frame.get("e_long"))
        if (pre6d is not None and es is not None and el is not None
                and float(rect[0]) > 0.0 and float(rect[1]) > 0.0):
            half_ext = 0.5 * (float(rect[0]) * abs(float(np.dot(es, txn)))
                              + float(rect[1]) * abs(float(np.dot(el, txn))))
            front_face_xy = cx - txn * half_ext
            beyond = float(info.get("fingertip_beyond_tcp_m") or 0.0)
            fingertip_xy = np.asarray(pre6d[:2], dtype=np.float64) + txn * beyond
            front_gap = float(np.dot(front_face_xy - fingertip_xy, txn))
            out["front_gap_m"].append(front_gap)

        oa_checked = None
        if es is not None and el is not None:
            pred = ("short" if abs(float(np.dot(tyn, es)))
                    >= abs(float(np.dot(tyn, el))) else "long")
            got = str(((info.get("attitude_select") or {}).get("open_axis")) or "")
            if got in ("short", "long"):
                oa_checked = bool(pred == got)
                out["open_axis"]["checked"] += 1
                out["open_axis"]["consistent"] += int(oa_checked)
        out["per_session"].append({
            "session": sess.name,
            "dy_tool_y_m": dy, "dx_tool_x_m": dx, "front_gap_m": front_gap,
            "z_top_m": z_top, "open_axis_consistent": oa_checked,
        })
    dy_stats = _percentile_stats_mm(out["dy_tool_y_m"])
    dx_stats = _percentile_stats_mm(out["dx_tool_x_m"])
    verdict = direct_gate_verdict(
        [abs(v) * 1000.0 for v in out["dy_tool_y_m"]])
    out["dy_tool_y_stats_mm"] = dy_stats
    out["dx_tool_x_stats_mm"] = dx_stats
    out["front_gap_worst_m"] = (min(out["front_gap_m"])
                              if out["front_gap_m"] else None)
    out["front_gap_buffer_m"] = C_FRONT_BUFFER_M
    out["front_gap_margin_worst_m"] = (
        None if not out["front_gap_m"]
        else min(out["front_gap_m"]) - C_FRONT_BUFFER_M)
    out["verdict"] = verdict
    return out


def _print_report_a(rep: dict[str, Any]) -> None:
    print("=" * 72)
    print("Report A — S6 tool_x bias & double-frame consistency")
    print("=" * 72)
    print(f"  sessions with servo_log.json : {rep['sessions_with_servo_log']}")
    print(f"  frames new-format (xyz_base) : {rep['frames_new_format']}")
    print(f"  frames legacy mixed (raw_offset base-frame, compat only): "
          f"{rep['frames_legacy_mixed']}")
    st = _percentile_stats_mm(rep["dx_tool_x_m"])
    print(f"  dx_tool_x            n={st['n']:3d}  P50={st['p50']:6.2f} "
          f"P90={st['p90']:6.2f} P95={st['p95']:6.2f} max={st['max']:6.2f} mm")
    st = _percentile_stats_mm(rep["edge_minus_rect_center_m"])
    print(f"  front-edge vs rect   n={st['n']:3d}  P50={st['p50']:6.2f} "
          f"P90={st['p90']:6.2f} P95={st['p95']:6.2f} max={st['max']:6.2f} mm")
    st = _percentile_stats_mm(rep["s3_bias_m"])
    print(f"  S3-baseline bias     n={st['n']:3d}  P50={st['p50']:6.2f} "
          f"P90={st['p90']:6.2f} P95={st['p95']:6.2f} max={st['max']:6.2f} mm")
    df = rep["double_frame"]
    rate = (100.0 * df["consistent"] / df["pairs"]) if df["pairs"] else float("nan")
    print(f"  double-frame dx      pairs={df['pairs']:3d}  "
          f"consistent={df['consistent']:3d}  hit_rate={rate:.1f}%  "
          f"(same-sign & |dx0-dx1|<{DX_DOUBLE_FRAME_GATE_M * 1000:.0f} mm)")


def _print_report_b(rep: dict[str, Any]) -> None:
    print("=" * 72)
    print("Report B — reobserve.mode:direct admission data gate")
    print("=" * 72)
    print(f"  sessions scanned             : {rep['sessions_scanned']}")
    print(f"  sessions with ready_obs      : {rep['sessions_with_ready']}")
    sk = rep["skipped"]
    print(f"  skipped: no_ready={sk['no_ready_observation']} "
          f"missing_files={sk['missing_files']} "
          f"measure_failed={sk['measure_failed']} "
          f"no_baseline={sk['no_baseline']} no_tool={sk['no_tool_frame']}")
    st = rep["dy_tool_y_stats_mm"]
    print(f"  |dy_tool_y|  n={st['n']:3d}  P50={st['p50']:6.2f} "
          f"P90={st['p90']:6.2f} P95={st['p95']:6.2f} max={st['max']:6.2f} mm"
          f"   (gate P95 < {DY_P95_GATE_MM:.1f} mm)")
    st = rep["dx_tool_x_stats_mm"]
    print(f"  |dx_tool_x|  n={st['n']:3d}  P50={st['p50']:6.2f} "
          f"P90={st['p90']:6.2f} P95={st['p95']:6.2f} max={st['max']:6.2f} mm")
    fg_w = rep["front_gap_worst_m"]
    fg_m = rep["front_gap_margin_worst_m"]
    fg_s = "n/a" if fg_w is None else f"{fg_w * 1000:+.2f} mm"
    fm_s = "n/a" if fg_m is None else f"{fg_m * 1000:+.2f} mm"
    print(f"  front_gap_m  worst={fg_s}  worst-minus-c_front"
          f"({C_FRONT_BUFFER_M * 1000:.0f} mm)={fm_s}"
          f"   (unified: fingertip leading edge -> infeed front face)")
    oa = rep["open_axis"]
    oa_r = (100.0 * oa["consistent"] / oa["checked"]) if oa["checked"] else float("nan")
    print(f"  open_axis consistency        : {oa['consistent']}/{oa['checked']}"
          f" ({oa_r:.1f}%)")
    v = rep["verdict"]
    print(f"  {v['verdict']}   (n={v['n']}, P95={v['p95_mm']:.2f} mm,"
          f" need n>={MIN_N} and P95<{DY_P95_GATE_MM:.1f} mm)")


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--log-root", default=str(GRASP_ROOT / "Log" / "stop"),
                    help="session root holding <stamp>_<class>/info.json dirs")
    args = ap.parse_args(argv)
    log_root = Path(args.log_root)
    if not log_root.is_absolute():
        log_root = (GRASP_ROOT / log_root).resolve()
    sessions = _session_dirs(log_root)
    print(f"[audit] log_root={log_root}  sessions={len(sessions)}")
    rep_a = report_a(log_root, sessions)
    _print_report_a(rep_a)
    rep_b = report_b(log_root, sessions)
    _print_report_b(rep_b)
    return 0


if __name__ == "__main__":
    sys.exit(main())
