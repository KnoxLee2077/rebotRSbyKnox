#!/usr/bin/env python3
"""Paired offline replay calibration for the VLA 3D corridor shield
(task book 20261208-03b T3).

Each ``ep_*`` under ``--episodes-dir`` stores the same recording's own first
wrist depth frame (``demo_frames/wrist_0000_depth.png``, uint16 mm) and the
executed joint trajectory (``demo_trajectory.npz``: ``q_cmd``/``q_meas`` +
per-row ``T_cam2base``).  Replaying each trajectory against the field built
from *its own* first frame is a zero-mispairing measurement of the tri-state
corridor shield's false-reject behaviour for the three ``unknown_policy``
tiers (``block_all`` / ``allow_target_halo_shadow`` / ``occ_only``).

CAVEAT: these trajectories come from teleop/teach demonstrations — they are
geometrically smoother than live VLA-predicted chunks, so the reported
false-reject rates are *lower bounds* only.  ``corridor_max_unknown_voxels``
must be re-verified during Stage B hardware trials before it is raised.

``--selftest`` builds a fully synthetic tri-state field plus two crafted
trajectories (target-halo approach vs. stray-obstacle hit) and checks the
policy verdicts; no camera, motor or live-hardware path is ever touched.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = PROJECT_ROOT.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.corridor_audit import (  # noqa: E402
    PlanningTriStateGrid,
    TRISTATE_OCC,
    TRISTATE_UNKNOWN_SHADOW,
    audit_trajectory_corridor,
    build_planning_tristate_grid,
)
from utils.smolvla_hybrid_flow import derive_target_exempt_obb  # noqa: E402

DEFAULT_INTRINSICS = PROJECT_ROOT / "config" / "calibration" / "orbbec_gemini2" / "intrinsics.npz"
DEFAULT_EPISODES_DIR = Path("/mnt/rebot/datasets/grasp_episodes/20261209")
POLICIES = ("block_all", "allow_target_halo_shadow", "occ_only")


def _load_intrinsics(path: Path, depth_hw: tuple[int, int]) -> np.ndarray:
    z = np.load(str(path))
    K = np.asarray(z["camera_matrix"], dtype=np.float64).copy()
    res = np.asarray(z.get("resolution", np.array([depth_hw[1], depth_hw[0]])), dtype=np.float64).reshape(-1)
    if res.size == 2 and res[0] > 0 and res[1] > 0:
        sx, sy = depth_hw[1] / float(res[0]), depth_hw[0] / float(res[1])
        K[0, 0] *= sx
        K[0, 2] *= sx
        K[1, 1] *= sy
        K[1, 2] *= sy
    return K


def _ws_coverage(depth_mm: np.ndarray, K: np.ndarray, T_cam2base: np.ndarray,
                 bounds: tuple[tuple[float, float], ...], sub: int = 8) -> int:
    """Count back-projected depth points landing inside the workspace bounds
    (subsampled every ``sub`` px — fast scan only, not the built grid)."""
    d = depth_mm.astype(np.float64) / 1000.0
    u, v = np.meshgrid(np.arange(0, d.shape[1], sub), np.arange(0, d.shape[0], sub))
    dd = d[::sub, ::sub]
    m = (dd > 0.14) & (dd < 0.95)
    if not np.any(m):
        return 0
    X = (u - K[0, 2]) * dd / K[0, 0]
    Y = (v - K[1, 2]) * dd / K[1, 1]
    pts = np.stack([X[m], Y[m], dd[m], np.ones(int(m.sum()))])
    w = (T_cam2base @ pts)[:3]
    return int(np.count_nonzero(
        (w[0] > bounds[0][0]) & (w[0] < bounds[0][1])
        & (w[1] > bounds[1][0]) & (w[1] < bounds[1][1])
        & (w[2] > bounds[2][0]) & (w[2] < bounds[2][1])))


def _pick_frame_idx(z: np.lib.npyio.NpzFile, ep_dir: Path, K: np.ndarray,
                    bounds: tuple[tuple[float, float], ...], scan: int,
                    T_arr: np.ndarray) -> tuple[int, np.ndarray, int]:
    """Pick the depth frame among the first ``scan`` trajectory rows whose
    view covers the workspace best (same-recording pairing — T_cam2base comes
    from the matched row, so still zero mispairing)."""
    import cv2  # local — offline only

    files = z["depth_files"] if "depth_files" in z.files else None
    if files is None or len(files) == 0:
        depth = cv2.imread(str(ep_dir / "demo_frames" / "wrist_0000_depth.png"),
                           cv2.IMREAD_UNCHANGED)
        return 0, depth, 0
    best_i, best_cov, best_depth = 0, -1, None
    for i in range(min(int(scan), len(files))):
        path = ep_dir / "demo_frames" / Path(str(files[i])).name
        d = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if d is None or not np.any(d > 0):
            continue
        cov = _ws_coverage(d, K, np.asarray(T_arr[i], dtype=np.float64), bounds)
        if cov > best_cov:
            best_i, best_cov, best_depth = i, cov, d
    return best_i, best_depth, max(0, best_cov)


def load_episode(ep_dir: Path, intrinsics_path: Path, frame_scan: int,
                 bounds: tuple[tuple[float, float], ...]) -> Optional[dict[str, Any]]:
    import cv2  # local — offline only

    traj_path = ep_dir / "demo_trajectory.npz"
    if not traj_path.is_file() or not (ep_dir / "demo_frames").is_dir():
        return None
    z = np.load(str(traj_path), allow_pickle=True)
    q_src = z["q_meas"] if "q_meas" in z.files else z["q_cmd"]
    q_path = np.asarray(q_src, dtype=np.float64)
    if q_path.ndim != 2 or q_path.shape[1] != 6 or len(q_path) < 2 or not np.all(np.isfinite(q_path)):
        return None
    depth0 = cv2.imread(str(ep_dir / "demo_frames" / "wrist_0000_depth.png"),
                        cv2.IMREAD_UNCHANGED)
    hw = depth0.shape if depth0 is not None and depth0.ndim == 2 else (480, 848)
    K = _load_intrinsics(intrinsics_path, hw)
    T_arr = np.asarray(z["T_cam2base"], dtype=np.float64)
    fi, depth, cov = _pick_frame_idx(z, ep_dir, K, bounds, frame_scan, T_arr)
    if depth is None or not np.any(depth > 0):
        return None
    manifest = {}
    mpath = ep_dir / "manifest.json"
    if mpath.is_file():
        try:
            manifest = json.loads(mpath.read_text(encoding="utf-8"))
        except Exception:
            manifest = {}
    return {
        "dir": ep_dir, "depth_mm": depth, "K": K,
        "T_cam2base": T_arr[fi], "frame_idx": int(fi), "ws_coverage_px": cov,
        "q_path": q_path, "manifest": manifest,
    }


def _make_planner(table_z_m: float = 0.0) -> Any:
    from utils.arm_planner import (  # noqa: PLC0415
        PROVISIONAL_CAM_BRACKET_BOX_LINK6, ArmPlanner, MotionLimits,
    )
    from utils.ik_geometry import FingerGeom  # noqa: PLC0415

    return ArmPlanner(
        np.eye(4), MotionLimits(),
        FingerGeom(half_span_m=0.04, beyond_tcp_m=0.0, finger_len_m=0.042,
                   half_thickness_m=0.008),
        lambda x, y: float(table_z_m),
        collision_cfg={
            "enabled": True,
            "sample_step_deg": 1.0,
            "camera_bracket": PROVISIONAL_CAM_BRACKET_BOX_LINK6,
            "cpp_collision": True,
        },
    )


def _detect_target(depth_mm: np.ndarray, K: np.ndarray, T_cam2base: np.ndarray,
                   table_z_m: float) -> np.ndarray:
    from utils.base_frame_grasp import locate_tabletop_protrusion_base  # noqa: PLC0415

    det = locate_tabletop_protrusion_base(depth_mm, K, T_cam2base, table_z_m=float(table_z_m))
    if det is None:
        return np.array([0.40, 0.0, 0.05], dtype=np.float64)
    if isinstance(det, dict):
        return np.array([float(det["x"]), float(det["y"]), float(det["z_top"])], dtype=np.float64)
    return np.asarray(det, dtype=np.float64).reshape(3)


def replay_episode(ep: dict[str, Any], planner: Any, args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    grid = build_planning_tristate_grid(
        ep["depth_mm"], ep["K"], ep["T_cam2base"],
        workspace_x_m=tuple(args.workspace_x_m),
        workspace_y_m=tuple(args.workspace_y_m),
        workspace_z_m=tuple(args.workspace_z_m),
        voxel_size_m=float(args.voxel_size_m),
        min_depth_m=float(args.min_depth_m),
        max_depth_m=float(args.max_depth_m),
        cpp_backend=True,
    )
    build_ms = (time.perf_counter() - t0) * 1e3
    det_c = _detect_target(ep["depth_mm"], ep["K"], ep["T_cam2base"], args.table_z_m)
    exempt = derive_target_exempt_obb(
        grid, det_c, pad_m=float(args.target_exempt_pad_m),
        fallback_box_m=(0.09, 0.09, 0.12), match_radius_m=float(args.match_radius_m),
        table_z_m=float(args.table_z_m),
    )

    q_dec = ep["q_path"][:: max(1, int(args.sample_stride))]
    win = max(2, int(args.window))
    step = max(1, int(args.step))
    windows = [q_dec[i:i + win] for i in range(0, max(1, len(q_dec) - win + 1), step)]
    if not len(windows) and len(q_dec) >= 2:
        windows = [q_dec]

    out: dict[str, Any] = {
        "episode": ep["dir"].name,
        "task_mode": ep["manifest"].get("task_mode"),
        "episode_ok": bool(ep["manifest"].get("ok", False)),
        "frame_idx": int(ep.get("frame_idx", 0)),
        "ws_coverage_px": int(ep.get("ws_coverage_px", 0)),
        "n_windows": len(windows),
        "grid_stats": dict(grid.stats),
        "exempt_source": str(exempt.get("source")),
        "build_ms": build_ms,
        "policies": {},
    }
    audit_ms: list[float] = []
    for policy in POLICIES:
        counts = {"PASS": 0, "UNKNOWN": 0, "BLOCKED": 0}
        cor_counts = {"PASS": 0, "UNKNOWN": 0, "BLOCKED": 0}
        rigid_blocked = 0
        exempted_tot = 0
        first_rejects: list[dict[str, Any]] = []
        for wi, w in enumerate(windows):
            ta = time.perf_counter()
            rep = audit_trajectory_corridor(
                w, planner, grid,
                table_z_m=float(args.table_z_m),
                corridor_native_backend=True,
                cpp_backend=True,
                target_exempt_obb=exempt,
                unknown_policy=policy,
                max_occ_voxels=int(args.max_occ_voxels),
                max_unknown_voxels=int(args.max_unknown_voxels),
                target_halo_radius_m=float(args.target_halo_radius_m),
            )
            audit_ms.append((time.perf_counter() - ta) * 1e3)
            v = str(rep.overall_verdict)
            counts[v] = counts.get(v, 0) + 1
            cv = str(rep.corridor_verdict)
            cor_counts[cv] = cor_counts.get(cv, 0) + 1
            rigid_blocked += int(rep.rigid_verdict == "BLOCKED")
            exempted_tot += int(rep.occ_exempted_hits)
            if cv != "PASS" and len(first_rejects) < 3:
                first_rejects.append({"window": wi, "verdict": cv, "overall": v,
                                      "rigid": rep.rigid_verdict, "occ": rep.occ_hits,
                                      "counted_unknown": rep.counted_unknown_hits})
        n = max(1, len(windows))
        out["policies"][policy] = {
            "windows": len(windows),
            "corridor_pass": int(cor_counts.get("PASS", 0)),
            "corridor_unknown": int(cor_counts.get("UNKNOWN", 0)),
            "corridor_blocked": int(cor_counts.get("BLOCKED", 0)),
            "corridor_false_reject_rate": float(
                (cor_counts.get("UNKNOWN", 0) + cor_counts.get("BLOCKED", 0)) / n),
            "overall_pass": int(counts.get("PASS", 0)),
            "overall_unknown": int(counts.get("UNKNOWN", 0)),
            "overall_blocked": int(counts.get("BLOCKED", 0)),
            "overall_false_reject_rate": float(
                (counts.get("UNKNOWN", 0) + counts.get("BLOCKED", 0)) / n),
            "rigid_blocked_windows": int(rigid_blocked),
            "occ_exempted_hits": int(exempted_tot),
            "first_rejects": first_rejects,
        }
    out["audit_ms_p50"] = float(np.percentile(audit_ms, 50)) if audit_ms else None
    out["audit_ms_p99"] = float(np.percentile(audit_ms, 99)) if audit_ms else None
    return out


def run_replays(args: argparse.Namespace) -> int:
    eps_dir = Path(args.episodes_dir)
    if not eps_dir.is_dir():
        print(json.dumps({"ok": False, "reason": f"episodes dir missing: {eps_dir}"}, indent=2))
        return 2
    planner = _make_planner(args.table_z_m)
    bounds = (tuple(args.workspace_x_m), tuple(args.workspace_y_m), tuple(args.workspace_z_m))
    reports: list[dict[str, Any]] = []
    for ep_dir in sorted(eps_dir.glob("ep_*")):
        if not ep_dir.is_dir():
            continue
        ep = load_episode(ep_dir, Path(args.intrinsics), int(args.frame_scan), bounds)
        if ep is None:
            reports.append({"episode": ep_dir.name, "skipped": "missing_or_empty_inputs"})
            continue
        reports.append(replay_episode(ep, planner, args))
    valid = [r for r in reports if "policies" in r]
    agg: dict[str, Any] = {"episodes": len(reports), "replayed": len(valid), "policies": {}}
    for policy in POLICIES:
        pw = [r["policies"][policy] for r in valid]
        tot = sum(int(p["windows"]) for p in pw)
        cor_rej = sum(int(p["corridor_unknown"]) + int(p["corridor_blocked"]) for p in pw)
        ov_rej = sum(int(p["overall_unknown"]) + int(p["overall_blocked"]) for p in pw)
        agg["policies"][policy] = {
            "windows": tot,
            "corridor_pass": sum(int(p["corridor_pass"]) for p in pw),
            "corridor_unknown": sum(int(p["corridor_unknown"]) for p in pw),
            "corridor_blocked": sum(int(p["corridor_blocked"]) for p in pw),
            "corridor_false_reject_rate": cor_rej / max(1, tot),
            "overall_pass": sum(int(p["overall_pass"]) for p in pw),
            "overall_unknown": sum(int(p["overall_unknown"]) for p in pw),
            "overall_blocked": sum(int(p["overall_blocked"]) for p in pw),
            "overall_false_reject_rate": ov_rej / max(1, tot),
            "rigid_blocked_windows": sum(int(p["rigid_blocked_windows"]) for p in pw),
            "occ_exempted_hits": sum(int(p["occ_exempted_hits"]) for p in pw),
        }
    ms = [r.get("audit_ms_p50") for r in valid if r.get("audit_ms_p50") is not None]
    ms99 = [r.get("audit_ms_p99") for r in valid if r.get("audit_ms_p99") is not None]
    agg["audit_ms_p50_median"] = float(np.median(ms)) if ms else None
    agg["audit_ms_p99_max"] = float(np.max(ms99)) if ms99 else None
    agg["caveat"] = (
        "Replayed trajectories come from teleop/teach demos — geometrically smoother "
        "than live VLA chunks — so these false-reject rates are LOWER BOUNDS only; "
        "corridor_max_unknown_voxels must be re-verified at Stage B before raising. "
        "corridor_* counts isolate the voxel-corridor leg (the shield this task adds); "
        "overall_* also folds in the pre-existing rigid/tabletop leg, which teleop "
        "grasps touching the table dominate — it is reported for context only."
    )
    report = {"ok": True, "aggregate": agg, "episodes": reports}
    print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
    return 0


def _selftest_planner() -> Any:
    return _make_planner(0.0)


def _synthetic_grid(voxel_size_m: float = 0.015) -> Any:
    """All-FREE planning grid over a small workspace (synthetic, no camera)."""
    bounds = np.array([[-0.35, 0.90], [-0.60, 0.60], [-0.05, 0.90]], dtype=np.float64)
    vs = float(voxel_size_m)
    nxyz = np.ceil((bounds[:, 1] - bounds[:, 0]) / vs).astype(np.int64)
    grid = np.full(tuple(int(v) for v in nxyz), PlanningTriStateGrid.FREE, dtype=np.uint8)
    return PlanningTriStateGrid(
        grid=grid, occ_raw=np.zeros(tuple(int(v) for v in nxyz), dtype=bool),
        origin_m=bounds[:, 0].copy(), voxel_size_m=vs, bounds_m=bounds,
        K=np.eye(3), T_cam2base_raw=np.eye(4), min_depth_m=0.1, max_depth_m=1.0,
        inflation_m=0.0, stats={"synthetic": True}, cpp_backend=True,
    )


def _mark_voxels(grid: Any, xyz_lo: np.ndarray, xyz_hi: np.ndarray, state: int) -> int:
    lo = np.floor((np.asarray(xyz_lo, dtype=np.float64) - grid.origin_m) / grid.voxel_size_m).astype(np.int64)
    hi = np.ceil((np.asarray(xyz_hi, dtype=np.float64) - grid.origin_m) / grid.voxel_size_m).astype(np.int64)
    lo = np.clip(lo, 0, np.asarray(grid.grid.shape) - 1)
    hi = np.clip(hi, lo + 1, np.asarray(grid.grid.shape))
    grid.grid[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = np.uint8(state)
    return int(np.prod(hi - lo))


def _audit_part_centers(planner: Any, q: np.ndarray) -> dict[str, np.ndarray]:
    from utils.place_plan import (  # noqa: PLC0415
        _build_audit_collision_model, _swept_part_templates, _world_part_boxes,
    )
    cm, _robot, err = _build_audit_collision_model(planner, None, None, None)
    if cm is None:
        raise RuntimeError(err or "collision model unavailable")
    parts = _swept_part_templates(cm, False)
    boxes = _world_part_boxes(cm, parts, q)
    return {name: np.asarray(val[1], dtype=np.float64).copy() for name, val in boxes.items()}


def _q_deg(v: list[float]) -> np.ndarray:
    return np.deg2rad(np.asarray(v, dtype=np.float64))


def run_selftest(args: argparse.Namespace) -> int:
    failures: list[str] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}{('  ' + detail) if detail else ''}")
        if not ok:
            failures.append(name)

    planner = _selftest_planner()
    q0 = _q_deg([66.2, 116.2, 38.2, 39.0, 59.2, 33.0])
    q1 = _q_deg([40.0, 80.0, 80.0, 0.0, 40.0, 0.0])
    qm = 0.5 * (q0 + q1)
    traj = np.stack([q0, q1])

    centers_mid = _audit_part_centers(planner, qm)
    grip_mid = centers_mid["gripper_end"]

    # Target island: OCC blob sitting on the gripper mid-approach point.
    grid = _synthetic_grid()
    c_lo = grip_mid - np.array([0.012, 0.012, 0.012])
    c_hi = grip_mid + np.array([0.012, 0.012, 0.012])
    n_occ = _mark_voxels(grid, c_lo, c_hi, TRISTATE_OCC)
    grid.occ_raw[:] = (grid.grid == TRISTATE_OCC)
    # Back-shadow slab fully inside the exempt OBB (diverted with the OCC island;
    # exempt half-extent is 0.03+pad 0.01 = 0.04 per axis).
    _mark_voxels(grid, grip_mid + np.array([0.026, -0.008, -0.008]),
                 grip_mid + np.array([0.036, 0.008, 0.008]), TRISTATE_UNKNOWN_SHADOW)
    exempt = {
        "R": np.eye(3), "center": grip_mid.copy(),
        "size_m": np.array([0.06, 0.06, 0.06]), "pad_m": 0.01,
        "source": "synthetic",
    }

    rep_halo = audit_trajectory_corridor(
        traj, planner, grid, corridor_native_backend=True, cpp_backend=True,
        target_exempt_obb=exempt, unknown_policy="allow_target_halo_shadow",
    )
    check("target approach exempts OCC island + in-exempt shadow",
          rep_halo.overall_verdict == "PASS" and rep_halo.occ_exempted_hits > 0,
          f"verdict={rep_halo.overall_verdict} exempted={rep_halo.occ_exempted_hits}")

    rep_block_all = audit_trajectory_corridor(
        traj, planner, grid, corridor_native_backend=True, cpp_backend=True,
        target_exempt_obb=exempt, unknown_policy="block_all",
    )
    check("block_all also exempts in-OBB shadow (PASS on exempted-only field)",
          rep_block_all.overall_verdict == "PASS",
          f"verdict={rep_block_all.overall_verdict}")

    rep_occ_only = audit_trajectory_corridor(
        traj, planner, grid, corridor_native_backend=True, cpp_backend=True,
        target_exempt_obb=exempt, unknown_policy="occ_only",
    )
    check("occ_only passes exempted target approach",
          rep_occ_only.overall_verdict == "PASS",
          f"verdict={rep_occ_only.overall_verdict}")

    # Halo path: shadow slab OUTSIDE the exempt OBB but within the per-part
    # halo radius (0.5*max(size)+target_halo_radius_m = 0.09 here).  Parts
    # centred near the exempt centre get shadow exempted; distant parts still
    # count it fully (task-book semantics) — so `allow` must count strictly
    # fewer unknowns than `block_all`, and any residual may still flag UNKNOWN.
    grid_halo = _synthetic_grid()
    _mark_voxels(grid_halo, grip_mid - 0.012, grip_mid + 0.012, TRISTATE_OCC)
    _mark_voxels(grid_halo, grip_mid + np.array([0.045, -0.012, -0.012]),
                 grip_mid + np.array([0.070, 0.012, 0.012]), TRISTATE_UNKNOWN_SHADOW)
    grid_halo.occ_raw[:] = (grid_halo.grid == TRISTATE_OCC)
    rep_ha = audit_trajectory_corridor(
        traj, planner, grid_halo, corridor_native_backend=True, cpp_backend=True,
        target_exempt_obb=exempt, unknown_policy="allow_target_halo_shadow",
    )
    rep_ba = audit_trajectory_corridor(
        traj, planner, grid_halo, corridor_native_backend=True, cpp_backend=True,
        target_exempt_obb=exempt, unknown_policy="block_all",
    )
    check("halo exempts near-part shadow vs block_all",
          rep_ha.unk_shadow_hits > 0
          and rep_ha.counted_unknown_hits <= rep_ba.counted_unknown_hits
          and rep_ba.counted_unknown_hits > 0,
          f"allow={rep_ha.counted_unknown_hits} block_all={rep_ba.counted_unknown_hits} "
          f"raw_shadow={rep_ha.unk_shadow_hits}")
    check("block_all counts out-of-OBB shadow fully",
          rep_ba.corridor_verdict in ("UNKNOWN", "BLOCKED"),
          f"corridor={rep_ba.corridor_verdict}")

    # Stray obstacle far from the exempt island on the same path: hard BLOCKED.
    grid_obs = _synthetic_grid()
    br_mid = centers_mid["camera_bracket"]
    _mark_voxels(grid_obs, br_mid - np.array([0.010, 0.010, 0.010]),
                 br_mid + np.array([0.010, 0.010, 0.010]), TRISTATE_OCC)
    grid_obs.occ_raw[:] = (grid_obs.grid == TRISTATE_OCC)
    rep_obs = audit_trajectory_corridor(
        traj, planner, grid_obs, corridor_native_backend=True, cpp_backend=True,
        target_exempt_obb=exempt, unknown_policy="allow_target_halo_shadow",
    )
    check("non-exempt obstacle on swept path is 100% intercepted",
          rep_obs.overall_verdict == "BLOCKED" and rep_obs.occ_hits > 0,
          f"verdict={rep_obs.overall_verdict} occ={rep_obs.occ_hits}")

    # Empty field -> PASS under all three policies (no false rejects).
    grid_free = _synthetic_grid()
    all_pass = True
    for policy in POLICIES:
        rep_f = audit_trajectory_corridor(
            traj, planner, grid_free, corridor_native_backend=True, cpp_backend=True,
            target_exempt_obb=exempt, unknown_policy=policy,
        )
        all_pass = all_pass and rep_f.overall_verdict == "PASS"
    check("free field passes under all policies", all_pass)

    if failures:
        print(f"SELFTEST FAIL vla_3d_shield_offline_replay: {failures}")
        return 1
    print("SELFTEST PASS vla_3d_shield_offline_replay")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--episodes-dir", default=str(DEFAULT_EPISODES_DIR))
    ap.add_argument("--intrinsics", default=str(DEFAULT_INTRINSICS))
    ap.add_argument("--voxel-size-m", type=float, default=0.015)
    ap.add_argument("--workspace-x-m", type=float, nargs=2, default=[0.18, 0.74],
                    help="scene_3d production workspace bounds (default.yaml)")
    ap.add_argument("--workspace-y-m", type=float, nargs=2, default=[-0.46, 0.28])
    ap.add_argument("--workspace-z-m", type=float, nargs=2, default=[-0.01, 0.35])
    ap.add_argument("--min-depth-m", type=float, default=0.14)
    ap.add_argument("--max-depth-m", type=float, default=0.95)
    ap.add_argument("--table-z-m", type=float, default=0.0)
    ap.add_argument("--target-exempt-pad-m", type=float, default=0.015)
    ap.add_argument("--match-radius-m", type=float, default=0.10)
    ap.add_argument("--target-halo-radius-m", type=float, default=0.06)
    ap.add_argument("--max-occ-voxels", type=int, default=0)
    ap.add_argument("--max-unknown-voxels", type=int, default=0)
    ap.add_argument("--frame-scan", type=int, default=60,
                    help="scan the first N recorded depth frames and pick the one "
                         "with the best workspace coverage (same-recording pairing)")
    ap.add_argument("--sample-stride", type=int, default=16,
                    help="decimate q_meas to ~30Hz-equivalent before chunking")
    ap.add_argument("--window", type=int, default=8, help="configs per replayed VLA chunk")
    ap.add_argument("--step", type=int, default=4, help="chunk stride in decimated samples")
    return ap


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.selftest:
        return run_selftest(args)
    return run_replays(args)


if __name__ == "__main__":
    raise SystemExit(main())
