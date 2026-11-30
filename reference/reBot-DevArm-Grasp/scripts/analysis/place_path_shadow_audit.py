#!/usr/bin/env python3
"""Offline shadow auditor for place-transfer corridors (task 20261130-01).

Zero hardware, zero CAN, zero motion. The tool never signs a real right_tray
path pass: even a PASS report is explicitly a shadow-audit result tied to the
provided snapshot/trajectory provenance.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT.parent / "reBotArm_control_py"))

from utils.arm_planner import (  # noqa: E402
    PROVISIONAL_CAM_BRACKET_BOX_LINK6,
    ArmPlanner,
    MotionLimits,
)
from utils.ik_geometry import FingerGeom  # noqa: E402
from utils.place_plan import (  # noqa: E402
    TRISTATE_OCC,
    audit_trajectory_corridor,
    build_planning_tristate_grid,
)

NO_REAL_PASS_SIGNATURE = "SHADOW_AUDIT_ONLY__NOT_A_REAL_RIGHT_TRAY_PASS"


def _make_planner() -> ArmPlanner:
    return ArmPlanner(
        np.eye(4),
        MotionLimits(),
        FingerGeom(half_span_m=0.04, beyond_tcp_m=0.0, finger_len_m=0.042, half_thickness_m=0.008),
        lambda x, y: 0.0,
        collision_cfg={
            "enabled": True,
            "sample_step_deg": 1.0,
            "camera_bracket": PROVISIONAL_CAM_BRACKET_BOX_LINK6,
        },
    )


def _q_low() -> np.ndarray:
    return np.deg2rad(np.array([40.9, 132.5, 109.5, -66.8, -2.4, -49.9], dtype=np.float64))


def _q_high() -> np.ndarray:
    return np.deg2rad(np.array([40.0, 80.0, 80.0, 0.0, 40.0, 0.0], dtype=np.float64))


def _q_side_short() -> np.ndarray:
    return np.deg2rad(np.array([66.2, 116.2, 38.2, 39.0, 59.2, 33.0], dtype=np.float64))


def _external_grid(voxel_size_m: float = 0.02, depth_value_mm: int = 950):
    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = [0.35, -0.05, 0.80]
    T[:3, :3] = np.diag([1.0, -1.0, -1.0])
    K = np.array([[200.0, 0.0, 320.0], [0.0, 200.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    depth = np.full((480, 640), int(depth_value_mm), dtype=np.uint16)
    grid = build_planning_tristate_grid(
        depth, K, T, workspace_z_m=(-0.02, 0.60),
        voxel_size_m=voxel_size_m, min_depth_m=0.14, max_depth_m=1.0,
    )
    return grid, depth, K, T


def _mark_occ_at_world(grid, xyz: np.ndarray) -> tuple[int, int, int]:
    idx = np.floor((np.asarray(xyz, dtype=np.float64) - grid.origin_m) / grid.voxel_size_m).astype(np.int64)
    if np.any(idx < 0) or np.any(idx >= np.asarray(grid.grid.shape)):
        raise ValueError(f"OCC injection outside grid: xyz={xyz}, idx={idx}")
    key = tuple(int(v) for v in idx)
    grid.grid[key] = TRISTATE_OCC
    return key


def _audit_part_centers(planner: ArmPlanner, q: np.ndarray, held_box_m=None, T_obj=None) -> dict[str, np.ndarray]:
    from utils.place_plan import _build_audit_collision_model, _swept_part_templates, _world_part_boxes

    cm, _robot, err = _build_audit_collision_model(planner, None, held_box_m, T_obj)
    if cm is None:
        raise RuntimeError(err or "collision model unavailable")
    parts = _swept_part_templates(cm, held_box_m is not None)
    boxes = _world_part_boxes(cm, parts, q)
    return {name: np.asarray(val[1], dtype=np.float64).copy() for name, val in boxes.items()}


def _run_selftest() -> int:
    failures: list[str] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}{('  ' + detail) if detail else ''}")
        if not ok:
            failures.append(name)

    planner = _make_planner()
    q0 = _q_low()
    q1 = _q_high()

    grid_free, _d, _K, _T = _external_grid()
    rep_free = audit_trajectory_corridor(np.stack([q0, q0]), planner, grid_free)
    check(
        "independent fixed full-coverage view is PASS",
        rep_free.rigid_verdict == "PASS" and rep_free.corridor_verdict == "PASS" and rep_free.overall_verdict == "PASS",
        f"rigid={rep_free.rigid_verdict} corridor={rep_free.corridor_verdict}",
    )

    qs0 = _q_side_short()
    qm = 0.5 * (qs0 + q1)
    centers_mid = _audit_part_centers(planner, qm)
    centers0 = _audit_part_centers(planner, qs0)
    centers1 = _audit_part_centers(planner, q1)
    endpoint_clearance = min(
        float(np.linalg.norm(centers_mid["camera_bracket"] - centers0["camera_bracket"])),
        float(np.linalg.norm(centers_mid["camera_bracket"] - centers1["camera_bracket"])),
    )
    check("sparse endpoints start away from midpoint obstacle", endpoint_clearance > 0.10,
          f"clearance={endpoint_clearance:.3f} m")

    grid_sparse, _d, _K, _T = _external_grid()
    _mark_occ_at_world(grid_sparse, centers_mid["camera_bracket"])
    rep_sparse = audit_trajectory_corridor(np.stack([qs0, q1]), planner, grid_sparse, step_deg=2.0)
    check(
        "sparse two-endpoint trajectory midpoint OCC is BLOCKED",
        rep_sparse.corridor_verdict == "BLOCKED" and rep_sparse.overall_verdict == "BLOCKED" and rep_sparse.occ_hits > 0,
        f"corridor={rep_sparse.corridor_verdict} occ={rep_sparse.occ_hits} dense={rep_sparse.densified_samples}",
    )

    from utils.rs_kinematics import Scene

    scene = Scene()
    T_obs = np.eye(4, dtype=np.float64)
    T_obs[:3, 3] = centers_mid["camera_bracket"]
    scene.add_box("block", [0.025, 0.025, 0.025], T_obs)
    ok_legacy, _info_legacy = planner.check_collision_traj(
        np.stack([qs0, q1]), scene, "all", step_deg=2.0, fail_on_unchecked=True, interpolate=False,
    )
    ok_dense, _info_dense = planner.check_collision_traj(
        np.stack([qs0, q1]), scene, "all", step_deg=2.0, fail_on_unchecked=True, interpolate=True,
    )
    check(
        "mesh collision interpolation closes the sparse-endpoint gap",
        ok_legacy and not ok_dense,
        f"legacy_ok={ok_legacy} dense_ok={ok_dense}",
    )

    T_held = np.eye(4, dtype=np.float64)
    T_held[:3, 3] = [0.05, 0.0, 0.0]
    held_size = (0.03, 0.03, 0.03)
    centers_held = _audit_part_centers(planner, q1, held_size, T_held)
    grid_held, _d, _K, _T = _external_grid()
    _mark_occ_at_world(grid_held, centers_held["held_object"])
    rep_held = audit_trajectory_corridor(
        np.stack([q1, q1]), planner, grid_held,
        held_box_m=held_size, T_obj_in_gripper=T_held,
    )
    check(
        "OCC obstacle intersecting the held object is BLOCKED",
        rep_held.corridor_verdict == "BLOCKED" and rep_held.occ_hits > 0,
        f"corridor={rep_held.corridor_verdict} rigid={rep_held.rigid_verdict} occ={rep_held.occ_hits}",
    )

    centers = _audit_part_centers(planner, q0)
    T_wrist = np.eye(4, dtype=np.float64)
    T_wrist[:3, 3] = centers["camera_bracket"]
    T_wrist[:3, :3] = np.diag([1.0, -1.0, -1.0])
    K_wrist = np.array([[200.0, 0.0, 320.0], [0.0, 200.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    depth_wrist = np.full((480, 640), 700, dtype=np.uint16)
    self_mask = np.zeros_like(depth_wrist, dtype=bool)
    self_mask[180:300, 240:400] = True
    grid_blind = build_planning_tristate_grid(
        depth_wrist, K_wrist, T_wrist, voxel_size_m=0.02,
        min_depth_m=0.05, max_depth_m=1.0, self_mask=self_mask,
    )
    rep_blind = audit_trajectory_corridor(np.stack([q0, q0]), planner, grid_blind)
    check(
        "single wrist camera starting-blind zone stays UNKNOWN",
        rep_blind.rigid_verdict == "PASS" and rep_blind.corridor_verdict == "UNKNOWN" and rep_blind.origin_blind_hits > 0,
        f"rigid={rep_blind.rigid_verdict} corridor={rep_blind.corridor_verdict} blind={rep_blind.origin_blind_hits}",
    )

    grid_zero = build_planning_tristate_grid(
        np.zeros((480, 640), dtype=np.uint16), _K, _T,
        voxel_size_m=0.02, min_depth_m=0.14, max_depth_m=1.0,
    )
    rep_zero = audit_trajectory_corridor(np.stack([q0, q0]), planner, grid_zero)
    check(
        "all-zero depth is UNKNOWN_UNSEEN and never a pass",
        bool(grid_zero.stats.get("depth_all_zero")) and rep_zero.corridor_verdict == "UNKNOWN",
        f"unknown={rep_zero.unk_unseen_hits} verdict={rep_zero.corridor_verdict}",
    )

    grid_shadow, _d500, _K2, _T2 = _external_grid(depth_value_mm=500)
    rep_shadow = audit_trajectory_corridor(np.stack([q0, q0]), planner, grid_shadow)
    check(
        "back-side shadow behind an observed surface stays UNKNOWN",
        rep_shadow.corridor_verdict == "UNKNOWN" and rep_shadow.unk_shadow_hits > 0,
        f"shadow={rep_shadow.unk_shadow_hits} verdict={rep_shadow.corridor_verdict}",
    )

    print(f"PLACE_PATH_SHADOW_AUDIT SELFTEST {'PASS' if not failures else 'FAIL'} ({len(failures)} failures)")
    return 0 if not failures else 1


def _read_json(path: Path) -> dict[str, Any]:
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"cannot read {path}: {exc}") from exc
    if not isinstance(obj, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return obj


def _resolve_snapshot_dir(path: Path) -> Path:
    if (path / "depth_mm.png").is_file() and (path / "info.json").is_file():
        return path
    kf_root = path / "keyframes"
    if kf_root.is_dir():
        kfs = sorted(p for p in kf_root.iterdir() if p.is_dir() and (p / "depth_mm.png").is_file() and (p / "info.json").is_file())
        if kfs:
            return kfs[-1]
    raise ValueError(f"{path} is neither a keyframe nor a scene3d session containing keyframes")


def _matrix_from_info(info: dict[str, Any], *names: str) -> Optional[np.ndarray]:
    for name in names:
        if name in info:
            arr = np.asarray(info[name], dtype=np.float64)
            if arr.shape == (4, 4) and np.all(np.isfinite(arr)):
                return arr
    return None


def _snapshot_pose(info: dict[str, Any], pose_mode: str) -> tuple[np.ndarray, str, bool]:
    raw = _matrix_from_info(info, "T_cam2base_raw", "T_cam2base_raw_m", "T_raw_cam2base")
    leveled = _matrix_from_info(info, "T_cam2base", "T_corr", "T_cam2base_corr")
    declared = str(info.get("pose_source") or info.get("T_cam2base_source") or "").strip().lower()
    if raw is not None and ("level" in declared or "corr" in declared):
        raise ValueError("conflicting pose provenance: T_cam2base_raw present but pose_source says leveled/corrected")
    raw_declared = declared in {"raw", "unleveled", "unlevelled", "t_cam2base_raw"} or declared.startswith("raw")
    if pose_mode == "leveled-diag":
        if leveled is None:
            raise ValueError("--pose-mode leveled-diag requires leveled T_cam2base/T_corr in info.json")
        if declared and ("level" not in declared and "corr" not in declared):
            raise ValueError(f"snapshot pose_source={declared!r} conflicts with --pose-mode leveled-diag")
        return leveled, "leveled_T_corr_DIAGNOSTIC_ONLY", True
    if raw is not None and (not declared or raw_declared):
        return raw, "raw_T_cam2base_raw", False
    if not declared:
        raise ValueError("snapshot pose_source missing and no certified T_cam2base_raw; raw-mode audit is fail-closed")
    if not raw_declared:
        raise ValueError(f"snapshot pose_source={declared!r} is not raw/unleveled")
    if leveled is not None:
        return leveled, "raw_declared_by_pose_source", False
    raise ValueError(
        "snapshot has no unleveled T_cam2base_raw; refuse to sign. "
        "Use --pose-mode leveled-diag for map-only diagnostics."
    )


def _scalar_text(v: Any) -> str:
    arr = np.asarray(v)
    if arr.ndim == 0:
        return str(arr.item())
    if arr.size == 1:
        return str(arr.reshape(-1)[0])
    return str(v)


def _load_trajectory(path: Path) -> tuple[np.ndarray, str, bool]:
    if not path.is_file():
        raise ValueError(f"trajectory file not found: {path}")
    source = ""
    arr: Optional[np.ndarray] = None
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as data:
            keys = set(data.files)
            for key in ("q_traj", "trajectory", "q", "place_transfer_pre"):
                if key in keys:
                    arr = np.asarray(data[key], dtype=np.float64)
                    break
            if arr is None and "q_deg" in keys:
                arr = np.deg2rad(np.asarray(data["q_deg"], dtype=np.float64))
            if "traj_source" in keys:
                source = _scalar_text(data["traj_source"])
    else:
        obj = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(obj, dict):
            source = str(obj.get("traj_source") or "")
            for key in ("q_traj", "trajectory", "q", "place_transfer_pre"):
                if key in obj:
                    arr = np.asarray(obj[key], dtype=np.float64)
                    break
            if arr is None and "q_deg" in obj:
                arr = np.deg2rad(np.asarray(obj["q_deg"], dtype=np.float64))
        else:
            arr = np.asarray(obj, dtype=np.float64)
    if arr is None:
        raise ValueError("trajectory must contain q_traj/trajectory/q/place_transfer_pre or q_deg")
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2 or arr.shape[1] != 6 or len(arr) == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("trajectory must be a finite (N, 6) radians array")
    source = source.strip()
    if not source:
        raise ValueError("trajectory provenance missing: nonempty traj_source is mandatory")
    low = source.lower()
    recorded = (
        "place_transfer_pre" in low
        and any(tok in low for tok in ("record", "logged", "real", "measured"))
        and not any(tok in low for tok in ("offline", "synthetic", "generated", "planned"))
    )
    return arr, source, recorded


def _load_depth_png(path: Path) -> np.ndarray:
    arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if arr is None or arr.ndim != 2 or arr.size == 0:
        raise ValueError(f"cannot load single-channel depth PNG: {path}")
    return arr


def _parse_inflations(text: str) -> list[float]:
    vals = []
    for piece in str(text).split(","):
        piece = piece.strip()
        if not piece:
            continue
        val = float(piece)
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"invalid inflation mm value {piece!r}")
        vals.append(val)
    if not vals:
        raise ValueError("at least one inflation value is required")
    return vals


def _run_snapshot(args: argparse.Namespace) -> int:
    try:
        snap_input = Path(args.snapshot)
        if not snap_input.is_absolute():
            snap_input = PROJECT_ROOT / snap_input
        snap_dir = _resolve_snapshot_dir(snap_input)
        info = _read_json(snap_dir / "info.json")
        pose, pose_source, diagnostic_only = _snapshot_pose(info, str(args.pose_mode))
        K = np.asarray(info.get("K"), dtype=np.float64)
        if K.shape != (3, 3) or not np.all(np.isfinite(K)):
            raise ValueError("snapshot info.json lacks a finite 3x3 K")
        depth = _load_depth_png(snap_dir / "depth_mm.png")
        inflations = _parse_inflations(args.inflation_mm)
        traj = None
        traj_source = None
        traj_recorded = False
        if args.traj:
            traj_path = Path(args.traj)
            if not traj_path.is_absolute():
                traj_path = PROJECT_ROOT / traj_path
            traj, traj_source, traj_recorded = _load_trajectory(traj_path)

        grids = []
        audits = []
        for inflation_mm in inflations:
            grid = build_planning_tristate_grid(
                depth, K, pose,
                voxel_size_m=float(args.voxel_mm) * 0.001,
                inflation_m=inflation_mm * 0.001,
            )
            grids.append({"inflation_mm": inflation_mm, **grid.as_dict()})
            if traj is not None and not diagnostic_only:
                held = None
                T_held = None
                if args.held_size_mm is not None:
                    held = tuple(float(v) * 0.001 for v in args.held_size_mm)
                rep = audit_trajectory_corridor(
                    traj, _make_planner(), grid,
                    held_box_m=held, T_obj_in_gripper=T_held,
                    step_deg=float(args.step_deg),
                )
                audits.append({"inflation_mm": inflation_mm, **rep.as_dict()})

        out = {
            "mode": "snapshot",
            "snapshot_dir": str(snap_dir),
            "pose_mode": str(args.pose_mode),
            "pose_source": pose_source,
            "diagnostic_only": bool(diagnostic_only),
            "signature": NO_REAL_PASS_SIGNATURE,
            "traj_source": traj_source,
            "trajectory_is_recorded_place_transfer_pre": bool(traj_recorded),
            "grids": grids,
            "audits": audits,
        }
        print(json.dumps(out, ensure_ascii=False, sort_keys=True))
        return 0
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        print(f"[Error] {exc}", file=sys.stderr)
        return 2


def _parse_roi(text: Optional[str], shape: tuple[int, int]) -> tuple[int, int, int, int]:
    h, w = int(shape[0]), int(shape[1])
    if text is None:
        return 0, 0, w, h
    vals = [int(float(v.strip())) for v in str(text).split(",")]
    if len(vals) != 4:
        raise ValueError("--roi must be x0,y0,x1,y1")
    x0, y0, x1, y1 = vals
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        raise ValueError(f"ROI {vals} outside image shape {(w, h)}")
    return x0, y0, x1, y1


def _line_edges(arr: np.ndarray, axis: int, *, min_jump_mm: float = 8.0, max_match_px: int = 10) -> list[list[dict[str, float]]]:
    from scipy.signal import find_peaks

    lines = arr if axis == 0 else arr.T
    out: list[list[dict[str, float]]] = []
    for line in lines:
        x = np.arange(len(line), dtype=np.float64)
        valid = np.isfinite(line) & (line > 0.0)
        if np.count_nonzero(valid) < 8:
            out.append([])
            continue
        filled = np.interp(x, x[valid], line[valid])
        grad = np.abs(np.diff(filled))
        if len(grad) == 0 or float(np.max(grad)) < min_jump_mm:
            out.append([])
            continue
        height = max(min_jump_mm, 0.35 * float(np.percentile(grad, 99.0)))
        peaks, props = find_peaks(grad, height=height, distance=3)
        out.append([
            {"pos": float(p) + 0.5, "jump_mm": float(props["peak_heights"][i]), "depth_mm": float(filled[int(p)])}
            for i, p in enumerate(peaks)
        ])
    return out


def _match_edge_displacements(raw: np.ndarray, filtered: np.ndarray, *, max_match_px: int = 10) -> list[dict[str, float]]:
    rows = []
    for axis in (0, 1):
        er = _line_edges(raw, axis)
        ef = _line_edges(filtered, axis)
        for line_idx, (peaks_r, peaks_f) in enumerate(zip(er, ef)):
            used: set[int] = set()
            for pr in peaks_r:
                best_i = None
                best_d = float(max_match_px) + 1.0
                for i, pf in enumerate(peaks_f):
                    if i in used:
                        continue
                    d = abs(float(pf["pos"]) - float(pr["pos"]))
                    if d < best_d:
                        best_i, best_d = i, d
                if best_i is None or best_d > float(max_match_px):
                    continue
                used.add(best_i)
                pf = peaks_f[best_i]
                rows.append({
                    "axis": float(axis),
                    "line": float(line_idx),
                    "raw_px": float(pr["pos"]),
                    "filtered_px": float(pf["pos"]),
                    "signed_px": float(pf["pos"]) - float(pr["pos"]),
                    "abs_px": abs(float(pf["pos"]) - float(pr["pos"])),
                    "depth_mm": float(pr["depth_mm"]),
                })
    return rows


def _stats(vals: list[float]) -> Optional[dict[str, float]]:
    if not vals:
        return None
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "p50": float(np.percentile(arr, 50.0)),
        "p95": float(np.percentile(arr, 95.0)),
        "max": float(np.max(arr)),
    }


def _run_sdk_edge_diff(args: argparse.Namespace) -> int:
    try:
        raw_path = Path(args.raw_depth)
        filt_path = Path(args.filtered_depth)
        raw = _load_depth_png(raw_path).astype(np.float64)
        filt = _load_depth_png(filt_path).astype(np.float64)
        if raw.shape != filt.shape:
            raise ValueError(f"depth shape mismatch: raw {raw.shape} vs filtered {filt.shape}")
        x0, y0, x1, y1 = _parse_roi(args.roi, raw.shape)
        raw_roi = raw[y0:y1, x0:x1]
        filt_roi = filt[y0:y1, x0:x1]
        rows = _match_edge_displacements(raw_roi, filt_roi)
        abs_px = [float(r["abs_px"]) for r in rows]
        signed = [float(r["signed_px"]) for r in rows]
        mm_vals = None
        if args.fx is not None and float(args.fx) > 0.0:
            mm_vals = [float(r["abs_px"]) * float(r["depth_mm"]) / float(args.fx) for r in rows]
        out = {
            "mode": "sdk_edge_diff",
            "raw_depth": str(raw_path),
            "filtered_depth": str(filt_path),
            "roi": [x0, y0, x1, y1],
            "n_matched_edges": len(rows),
            "px_abs": _stats(abs_px),
            "px_signed": _stats(signed),
            "mm_abs": _stats(mm_vals) if mm_vals is not None else None,
            "mm_note": "mm conversion requires --fx; null when unavailable",
            "axis_counts": {
                "horizontal_scan_x_edges": int(sum(1 for r in rows if int(r["axis"]) == 0)),
                "vertical_scan_y_edges": int(sum(1 for r in rows if int(r["axis"]) == 1)),
            },
        }
        print(json.dumps(out, ensure_ascii=False, sort_keys=True))
        if not rows:
            print("[Error] no matched depth discontinuity edges", file=sys.stderr)
            return 1
        return 0
    except (ValueError, OSError) as exc:
        print(f"[Error] {exc}", file=sys.stderr)
        return 2


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Offline place-path shadow audit and tri-state voxel diagnostics")
    parser.add_argument("--selftest", action="store_true", help="run synthetic adversarial offline self-test")
    parser.add_argument("--snapshot", default=None, help="scene3d keyframe directory or session directory")
    parser.add_argument("--pose-mode", choices=("raw", "leveled-diag"), default="raw")
    parser.add_argument("--traj", default=None, help="NPZ/JSON joint trajectory with mandatory traj_source metadata")
    parser.add_argument("--held-size-mm", nargs=3, type=float, metavar=("X", "Y", "Z"), default=None)
    parser.add_argument("--inflation-mm", default="0", help="comma-separated inflation radii, e.g. 0,5,10")
    parser.add_argument("--voxel-mm", type=float, default=8.0)
    parser.add_argument("--step-deg", type=float, default=2.0)
    parser.add_argument("--sdk-edge-diff", nargs=2, metavar=("RAW_DEPTH_PNG", "FILTERED_DEPTH_PNG"), default=None)
    parser.add_argument("--roi", default=None, help="optional x0,y0,x1,y1 for --sdk-edge-diff")
    parser.add_argument("--fx", type=float, default=None, help="optional focal px for physical mm conversion")
    args = parser.parse_args(argv)

    selected = int(bool(args.selftest)) + int(bool(args.snapshot)) + int(bool(args.sdk_edge_diff))
    if selected != 1:
        parser.error("choose exactly one of --selftest, --snapshot or --sdk-edge-diff")
    if args.sdk_edge_diff and (args.traj or args.held_size_mm is not None):
        parser.error("--sdk-edge-diff cannot be combined with trajectory audit arguments")
    if float(args.voxel_mm) <= 0.0 or float(args.step_deg) <= 0.0:
        parser.error("--voxel-mm and --step-deg must be positive")
    if args.fx is not None and float(args.fx) <= 0.0:
        parser.error("--fx must be positive when supplied")
    if args.selftest:
        return _run_selftest()
    if args.snapshot:
        return _run_snapshot(args)
    args.raw_depth, args.filtered_depth = args.sdk_edge_diff
    return _run_sdk_edge_diff(args)


if __name__ == "__main__":
    raise SystemExit(main())
