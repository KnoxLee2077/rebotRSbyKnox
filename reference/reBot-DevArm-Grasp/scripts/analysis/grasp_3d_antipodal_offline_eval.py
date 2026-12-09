#!/usr/bin/env python3
"""20261208-03c T3 — offline evaluation of the L1 ``local_surface_3d``
tabletop-3D + Antipodal 6-DoF pipeline (zero hardware).

Three data sources, honestly separated:

  (A) ``--selftest`` / ``--synthetic`` — analytic ground truth: tilted
      cylinder + tilted box point clouds with KNOWN dims / surface
      normals / antipodal axes. Reports OBB size error (mm), normal
      angular error (deg) and antipodal ground-truth precision/recall.

  (B) ``--scene3d-root`` — REAL multi-keyframe evaluation on
      ``Log/scene3d/<session>/keyframes/kf_*/{depth_mm.png, info.json}``
      (each keyframe carries its own K + T_cam2base): single-frame vs
      multi-frame ``LocalRoiSurfaceFuser`` (80^3 @ 2 mm) surface coverage,
      cross-keyframe ``TabletopObject3D`` extents consistency (std),
      antipodal candidate counts, and per-stage median/P95 latency (ms).

  (C) ``--episodes-root`` — OPTIONAL single-frame latency stress on
      ``/mnt/rebot/datasets/grasp_episodes/20261209/ep_*/demo_frames``
      wrist depths. Teleoperation demo data — used ONLY for
      extraction/sampling timing, NEVER for success-rate or
      valid-candidate statistics (printed header says so).

``Log/obs/*.json`` is deliberately ignored (metadata only, no depth).

The closing ``GO_NO_GO_CRITERIA_CHECK`` block prints the four Phase-2 T5
gates: measured pipeline p50 >= 10 ms, quantified multi-view gain, API
freeze (manual), and the bit-exact SplitMix64 spec (locked by
tests/test_tabletop_antipodal_3d.py).

    python scripts/analysis/grasp_3d_antipodal_offline_eval.py --selftest
    python scripts/analysis/grasp_3d_antipodal_offline_eval.py \
        --scene3d-root Log/scene3d \
        --episodes-root /mnt/rebot/datasets/grasp_episodes/20261209
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT.parent / "reBotArm_control_py"))

from utils import local_surface_3d as _ls3d            # noqa: E402
from utils import vision_cloud_math as _vcm            # noqa: E402


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _pctl(xs: list[float], q: float) -> float:
    if not xs:
        return float("nan")
    return float(np.percentile(np.asarray(xs, dtype=np.float64), q))


def _depth_to_base_points(
    depth_mm: np.ndarray,
    K: np.ndarray,
    T_cam2base: np.ndarray,
    *,
    max_depth_m: float = 0.9,
    stride: int = 2,
) -> np.ndarray:
    """Valid (non-flying) depth pixels -> base-frame (N,3) cloud."""
    mm = np.asarray(depth_mm, dtype=np.float32)
    valid = np.isfinite(mm) & (mm > 0) & (mm < max_depth_m * 1000.0)
    sel = valid & ~_vcm.flying_pixels(mm, valid)
    vs, us = np.nonzero(sel)
    keep = (vs % max(1, int(stride)) == 0) & (us % max(1, int(stride)) == 0)
    vs, us = vs[keep], us[keep]
    if len(us) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    z_m = mm[vs, us].astype(np.float64) / 1000.0
    pts_cam = _vcm._points_m(us, vs, z_m, np.asarray(K, dtype=np.float64))
    R = np.asarray(T_cam2base, dtype=np.float64)
    return pts_cam @ R[:3, :3].T + R[:3, 3]


def _fit_plane(depth_mm, K, T_cb) -> Optional[dict[str, Any]]:
    out = _vcm.fit_table_plane_base(
        depth_mm, K, T_cb, rng=np.random.default_rng(0))
    return out


def _time_call(fn, *a, **kw):
    t0 = time.perf_counter()
    out = fn(*a, **kw)
    return out, (time.perf_counter() - t0) * 1000.0


# ---------------------------------------------------------------------------
# (A) synthetic analytic ground truth
# ---------------------------------------------------------------------------

def _synth_tilted_cylinder(
    n_pts: int = 6000, seed: int = 7,
    radius_m: float = 0.024, height_m: float = 0.062,
    tilt_deg: float = 18.0, centre=(0.36, -0.10),
) -> tuple[np.ndarray, np.ndarray]:
    """Cylinder on the table tilted ``tilt_deg`` about Y; returns
    (points, outward normals). The analytic OBB/normals ground-truth case
    emits the FULL surface — partial-view realism is what the scene3d
    keyframe eval (B) exercises."""
    rng = np.random.default_rng(seed)
    tilt = np.radians(tilt_deg)
    Ry = np.array([[np.cos(tilt), 0.0, np.sin(tilt)],
                   [0.0, 1.0, 0.0],
                   [-np.sin(tilt), 0.0, np.cos(tilt)]])
    n_side = int(n_pts * 0.8)
    th = rng.uniform(0.0, 2.0 * np.pi, n_side)
    zz = rng.uniform(0.002, height_m - 0.002, n_side)
    side = np.stack([radius_m * np.cos(th), radius_m * np.sin(th), zz], axis=1)
    side_n = np.stack([np.cos(th), np.sin(th), np.zeros(n_side)], axis=1)
    n_top = n_pts - n_side
    th2 = rng.uniform(0, 2 * np.pi, n_top)
    rr = radius_m * np.sqrt(rng.uniform(0, 1, n_top))
    top = np.stack([rr * np.cos(th2), rr * np.sin(th2),
                    np.full(n_top, height_m)], axis=1)
    top_n = np.tile([0.0, 0.0, 1.0], (n_top, 1))
    pts = np.vstack([side, top])
    nrms = np.vstack([side_n, top_n])
    # Stand it on the table: rotate, then drop so the lowest point is ~0.
    pts = pts @ Ry.T
    nrms = nrms @ Ry.T
    pts[:, 2] -= pts[:, 2].min() - 0.001
    pts += np.array([centre[0], centre[1], 0.0])
    noise = rng.normal(0.0, 0.0006, pts.shape)
    return pts + noise, nrms


def _synth_box(
    n_pts: int = 4000, seed: int = 11, dims=(0.048, 0.036, 0.060),
    yaw_deg: float = 24.0, centre=(0.42, 0.06),
) -> tuple[np.ndarray, np.ndarray]:
    """Axis-jittered box on the table; returns (points, normals)."""
    rng = np.random.default_rng(seed)
    yaw = np.radians(yaw_deg)
    Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0.0],
                   [np.sin(yaw), np.cos(yaw), 0.0],
                   [0.0, 0.0, 1.0]])
    w, l, h = dims
    per = max(1, n_pts // 5)
    pts, nrms = [], []
    # analytic OBB truth needs the full visible hull: all four side faces
    # + the top cap (the bottom face can never be seen either way).
    top = np.stack([rng.uniform(-w / 2, w / 2, per),
                    rng.uniform(-l / 2, l / 2, per),
                    np.full(per, h / 2)], axis=1)
    pts.append(top); nrms.append(np.tile([0, 0, 1], (per, 1)))
    fx = np.stack([np.full(per, w / 2),
                   rng.uniform(-l / 2, l / 2, per),
                   rng.uniform(-h / 2 + 0.002, h / 2, per)], axis=1)
    pts.append(fx); nrms.append(np.tile([1, 0, 0], (per, 1)))
    fx2 = np.stack([np.full(per, -w / 2),
                    rng.uniform(-l / 2, l / 2, per),
                    rng.uniform(-h / 2 + 0.002, h / 2, per)], axis=1)
    pts.append(fx2); nrms.append(np.tile([-1, 0, 0], (per, 1)))
    fy = np.stack([rng.uniform(-w / 2, w / 2, per),
                   np.full(per, l / 2),
                   rng.uniform(-h / 2 + 0.002, h / 2, per)], axis=1)
    pts.append(fy); nrms.append(np.tile([0, 1, 0], (per, 1)))
    fy2 = np.stack([rng.uniform(-w / 2, w / 2, per),
                    np.full(per, -l / 2),
                    rng.uniform(-h / 2 + 0.002, h / 2, per)], axis=1)
    pts.append(fy2); nrms.append(np.tile([0, -1, 0], (per, 1)))
    pts = np.vstack(pts) @ Rz.T
    nrms = np.vstack(nrms) @ Rz.T
    pts += np.array([centre[0], centre[1], h / 2])
    noise = rng.normal(0.0, 0.0006, pts.shape)
    return pts + noise, nrms


def run_synthetic() -> dict[str, Any]:
    plane = {"n": np.array([0.0, 0.0, 1.0]), "d": 0.0}
    t_extract, t_norm, t_sample = [], [], []
    report: dict[str, Any] = {"cases": []}

    # --- case 1: tilted cylinder -------------------------------------------
    pts, true_n = _synth_tilted_cylinder()
    # min_height_m=0.002: the tilted cylinder's down-dipped rim is kept —
    # the 8 mm production band would clip it asymmetrically and skew the
    # OBB the analytic truth is checked against (a real tilted object's
    # buried rim is equally invisible to the camera).
    objs, ms = _time_call(_ls3d.extract_tabletop_objects_3d, pts, plane,
                          min_height_m=0.002, min_points=30)
    t_extract.append(ms)
    assert objs, "synthetic cylinder produced no object"
    o = objs[0]
    ext_mm = np.sort(o.extents_m) * 1000.0
    true_mm = np.sort([2 * 24.0, 2 * 24.0, 62.0])
    obb_err_mm = float(np.max(np.abs(ext_mm - true_mm)))
    assert float(np.linalg.det(o.obb_axes)) > 0.99, "OBB axes not right-handed"

    (normals, _c), ms = _time_call(
        _ls3d.estimate_surface_normals_pca, o.points_base,
        view_origin_base=np.array([0.8, -0.4, 0.6]))
    t_norm.append(ms)
    # exact analytic truth: the cylinder's tilted axis is Ry @ +z through
    # the measured centroid's XY — side points get the radial normal, cap
    # points get the tilted up-vector. No nearest-neighbour lookup needed.
    tilt = np.radians(18.0)
    axis_dir = np.array([np.sin(tilt), 0.0, np.cos(tilt)])
    up_dir = axis_dir
    rel = o.points_base - o.center_base
    axial = rel @ axis_dir
    radial = rel - np.outer(axial, axis_dir)
    d_ax = float(pts[:, 2].max() - pts[:, 2].min())
    is_top = np.abs(axial - (d_ax / 2)) < 0.004
    true_n_pts = np.where(
        is_top[:, None],
        np.broadcast_to(up_dir, radial.shape),
        radial / np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-9))
    cos_err = np.abs(np.sum(normals * true_n_pts, axis=1))
    ang_err = np.degrees(np.arccos(np.clip(cos_err, -1.0, 1.0)))
    n_err_med, n_err_p95 = _pctl(ang_err.tolist(), 50), _pctl(ang_err.tolist(), 95)

    cands, ms = _time_call(
        _ls3d.sample_antipodal_grasps_6dof, o.points_base, normals, plane,
        max_candidates=48, seed=42)
    t_sample.append(ms)
    # ground-truth antipodal axis on a cylinder: closing axis through the
    # side surface with |n.c| ~ 1 — count candidates whose pair points sit
    # on opposite sides of the axis line through the centroid.
    centre = o.center_base
    n_match = 0
    for c in cands:
        i, j = c["pair"]
        pa, pb = o.points_base[i], o.points_base[j]
        mid = 0.5 * (pa + pb)
        if float(np.linalg.norm(mid[:2] - centre[:2])) < 0.018:
            n_match += 1
    case1 = {
        "name": "tilted_cylinder_r24_h62_tilt18",
        "obb_err_mm": round(obb_err_mm, 2),
        "normal_err_deg_p50": round(n_err_med, 2),
        "normal_err_deg_p95": round(n_err_p95, 2),
        "n_antipodal": len(cands),
        "n_axis_centered": n_match,
        "antipodal_recall": round(n_match / max(1, len(cands)), 3),
    }
    report["cases"].append(case1)
    assert obb_err_mm < 10.0, f"OBB err {obb_err_mm:.1f} mm"
    assert n_err_med < 15.0, f"normal err p50 {n_err_med:.1f} deg"
    assert len(cands) >= 4, "too few antipodal candidates"

    # --- case 2: yawed box ---------------------------------------------------
    pts2, _ = _synth_box()
    objs2, ms = _time_call(_ls3d.extract_tabletop_objects_3d, pts2, plane,
                           min_points=30)
    t_extract.append(ms)
    o2 = objs2[0]
    ext2 = np.sort(o2.extents_m) * 1000.0
    true2 = np.sort([48.0, 36.0, 60.0])
    obb2 = float(np.max(np.abs(ext2 - true2)))
    (normals2, _c2), ms = _time_call(
        _ls3d.estimate_surface_normals_pca, o2.points_base,
        view_origin_base=np.array([0.8, 0.4, 0.6]))
    t_norm.append(ms)
    cands2, ms = _time_call(
        _ls3d.sample_antipodal_grasps_6dof, o2.points_base, normals2, plane,
        max_candidates=48, seed=42)
    t_sample.append(ms)
    case2 = {
        "name": "yawed_box_48x36x60_yaw24",
        "obb_err_mm": round(obb2, 2),
        "n_antipodal": len(cands2),
        "jaw_width_range_mm": [
            round(min(c["jaw_width_m"] for c in cands2) * 1000, 1),
            round(max(c["jaw_width_m"] for c in cands2) * 1000, 1),
        ] if cands2 else None,
    }
    report["cases"].append(case2)
    assert obb2 < 10.0, f"box OBB err {obb2:.1f} mm"

    # --- (C++ parity spot check) -------------------------------------------
    objs_cpp = _ls3d.extract_tabletop_objects_3d(
        pts, plane, min_height_m=0.002, min_points=30, use_cpp_cc=True)
    parity = (len(objs_cpp) == len(objs)
              and np.allclose(objs_cpp[0].extents_m, o.extents_m)
              and objs_cpp[0].voxel_count == o.voxel_count)
    report["cpp_cc_parity"] = bool(parity)
    assert parity, "use_cpp_cc parity broken"

    # --- fuser multi-view coverage -----------------------------------------
    fuser = _ls3d.LocalRoiSurfaceFuser(o.center_base)
    fuser.fuse_frame(pts, weight=1.0)
    single_cov = fuser.occupied_voxel_count()
    # second synthetic "view": rotate the cloud 25 deg about Z and back —
    # re-fills voxels the single view missed at the silhouette edges.
    th = np.radians(25.0)
    Rz = np.array([[np.cos(th), -np.sin(th), 0],
                   [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    pts_b = (pts - o.center_base) @ Rz.T + o.center_base
    fuser.fuse_frame(pts_b, weight=1.0)
    fused_cov = fuser.occupied_voxel_count()
    report["fuser"] = {
        "single_frame_voxels": int(single_cov),
        "fused_voxels": int(fused_cov),
        "coverage_gain_pct": round(100.0 * (fused_cov - single_cov)
                                   / max(1, single_cov), 1),
    }

    report["timings_ms"] = {
        "extract_p50": round(_pctl(t_extract, 50), 2),
        "normals_p50": round(_pctl(t_norm, 50), 2),
        "sample_p50": round(_pctl(t_sample, 50), 2),
    }
    report["pipeline_p50_ms"] = round(
        _pctl([a + b + c for a, b, c in zip(t_extract, t_norm, t_sample)], 50), 2)
    return report


# ---------------------------------------------------------------------------
# (B) real Log/scene3d multi-keyframe evaluation
# ---------------------------------------------------------------------------

def _iter_keyframes(scene3d_root: Path) -> list[tuple[str, Path]]:
    out = []
    if not scene3d_root.is_dir():
        return out
    for sess in sorted(scene3d_root.iterdir()):
        kf_root = sess / "keyframes"
        if not kf_root.is_dir():
            continue
        for kf in sorted(kf_root.iterdir()):
            if (kf / "depth_mm.png").is_file() and (kf / "info.json").is_file():
                out.append((sess.name, kf))
    return out


def _load_kf(kf_dir: Path) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray, dict]]:
    depth = cv2.imread(str(kf_dir / "depth_mm.png"), cv2.IMREAD_UNCHANGED)
    if depth is None or depth.ndim != 2:
        return None
    info = json.loads((kf_dir / "info.json").read_text())
    K = np.asarray(info["K"], dtype=np.float64)
    T_cb = np.asarray(info["T_cam2base"], dtype=np.float64)
    if info.get("T_cam2base_missing"):
        return None
    return depth, K, T_cb, info


def run_scene3d(scene3d_root: Path, *, max_objects: int = 4) -> dict[str, Any]:
    report: dict[str, Any] = {"keyframes": [], "sessions": {}}
    t_extract, t_norm, t_sample, t_total = [], [], [], []
    cov_single, cov_fused = [], []
    per_obj_extents: dict[str, list[np.ndarray]] = {}
    n_cands_all: list[int] = []

    kfs = _iter_keyframes(scene3d_root)
    for sess, kf in kfs:
        got = _load_kf(kf)
        if got is None:
            continue
        depth, K, T_cb, info = got
        plane = _fit_plane(depth, K, T_cb)
        if plane is None:
            continue
        pts, ms_bp = _time_call(_depth_to_base_points, depth, K, T_cb)
        if len(pts) < 200:
            continue
        objs, ms_ex = _time_call(
            _ls3d.extract_tabletop_objects_3d, pts, plane,
            voxel_size_m=0.008, min_height_m=0.008, max_height_m=0.30,
            min_points=60)
        t_extract.append(ms_ex)
        kf_rec = {"session": sess, "kf": kf.name, "n_pts": int(len(pts)),
                  "n_objects": len(objs), "objects": []}
        for oi, o in enumerate(objs[:max_objects]):
            key = f"{sess}:{o.obj_id}"
            per_obj_extents.setdefault(key, []).append(o.extents_m.copy())
            (normals, _cn), ms_n = _time_call(
                _ls3d.estimate_surface_normals_pca, o.points_base,
                view_origin_base=T_cb[:3, 3])
            t_norm.append(ms_n)
            cands, ms_s = _time_call(
                _ls3d.sample_antipodal_grasps_6dof, o.points_base, normals,
                plane, max_candidates=48, seed=42)
            t_sample.append(ms_s)
            n_cands_all.append(len(cands))
            # single-frame coverage baseline = occupied 2mm ROI voxels
            fuser = _ls3d.LocalRoiSurfaceFuser(o.center_base)
            fuser.fuse_frame(o.points_base)
            cov_single.append(fuser.occupied_voxel_count())
            kf_rec["objects"].append({
                "obj": oi, "n_pts": int(len(o.points_base)),
                "extents_mm": [round(v * 1000, 1) for v in o.extents_m],
                "n_cands": len(cands),
                "single_vox": int(cov_single[-1])})
        report["keyframes"].append(kf_rec)

    # multi-keyframe fusion per session: fuse EVERY keyframe's object-0
    # cloud into one ROI centred on the median centre (multi-view gain).
    by_sess: dict[str, list[tuple[Path, dict, np.ndarray, dict]]] = {}
    for sess, kf in kfs:
        got = _load_kf(kf)
        if got is None:
            continue
        by_sess.setdefault(sess, []).append((kf, *got))
    for sess, frames in by_sess.items():
        planes_pts = []
        centre = None
        for kf, depth, K, T_cb, info in frames:
            plane = _fit_plane(depth, K, T_cb)
            if plane is None:
                continue
            pts = _depth_to_base_points(depth, K, T_cb)
            objs = _ls3d.extract_tabletop_objects_3d(
                pts, plane, voxel_size_m=0.008, min_height_m=0.008,
                max_height_m=0.30, min_points=60)
            if not objs:
                continue
            o = objs[0]
            if centre is None:
                centre = o.center_base.copy()
            planes_pts.append(o.points_base)
        if centre is None or len(planes_pts) < 2:
            continue
        fuser = _ls3d.LocalRoiSurfaceFuser(centre)
        for p in planes_pts:
            fuser.fuse_frame(p)
        fused = fuser.extract_points(min_weight=1.0)
        # "confirmed" = supported by >= 2 DISTINCT keyframes. fuse_frame
        # accumulates per-point (a dense single frame alone can reach
        # weight 2), so true multi-view support needs a binary per-frame
        # pass: re-fuse each keyframe into a scratch grid and count how
        # many frames touched each voxel.
        conf = np.zeros(fuser.weights.shape, dtype=np.int32)
        for p in planes_pts:
            scratch = _ls3d.LocalRoiSurfaceFuser(centre)
            scratch.fuse_frame(p)
            conf += scratch.weights > 0
        cov_fused.append(len(fused))
        report["sessions"][sess] = {
            "n_keyframes_used": len(planes_pts),
            "fused_voxels": int(len(fused)),
            "multi_view_confirmed_voxels": int(np.count_nonzero(conf >= 2)),
        }

    report["summary"] = {
        "n_keyframes": len(report["keyframes"]),
        "extract_p50_ms": round(_pctl(t_extract, 50), 2),
        "normals_p50_ms": round(_pctl(t_norm, 50), 2),
        "sample_p50_ms": round(_pctl(t_sample, 50), 2),
        "extract_p95_ms": round(_pctl(t_extract, 95), 2),
        "normals_p95_ms": round(_pctl(t_norm, 95), 2),
        "sample_p95_ms": round(_pctl(t_sample, 95), 2),
        "pipeline_p50_ms": round(_pctl(
            [a + b + c for a, b, c in zip(t_extract, t_norm, t_sample)], 50), 2),
        "antipodal_cands_median": round(_pctl(n_cands_all, 50), 1),
        "single_frame_voxels_median": round(_pctl(cov_single, 50), 1),
        "fused_voxels_median": round(_pctl(cov_fused, 50), 1),
    }
    # cross-keyframe extents consistency per session-object
    ext_std = []
    for k, vs in per_obj_extents.items():
        if len(vs) >= 2:
            ext_std.append(float(np.std(np.asarray(vs), axis=0).max()) * 1000.0)
    report["summary"]["extents_std_mm_max"] = (
        round(max(ext_std), 2) if ext_std else None)
    return report


# ---------------------------------------------------------------------------
# (C) single-frame latency stress on 20261209 episodes (teleop demo data —
# TIMING ONLY, never a success-rate source)
# ---------------------------------------------------------------------------

def run_episodes(ep_root: Path, *, limit: int = 6) -> dict[str, Any]:
    print("[Eval] episodes-root is TELEOP DEMO data — timing only, "
          "no success-rate / valid-candidate statistics")
    lat = {"extract": [], "normals": [], "sample": []}
    n_used = 0
    if not ep_root.is_dir():
        return {"used": 0}
    for ep in sorted(ep_root.iterdir()):
        if n_used >= limit:
            break
        fr = ep / "demo_frames"
        if not fr.is_dir():
            continue
        depths = sorted(fr.glob("*_depth.png")) or sorted(fr.glob("*depth*.png"))
        if not depths:
            continue
        d = cv2.imread(str(depths[0]), cv2.IMREAD_UNCHANGED)
        if d is None or d.ndim != 2:
            continue
        # approximate intrinsics/extrinsics for the stress path (timing only)
        H, W = d.shape
        K = np.array([[580.0, 0.0, W / 2], [0.0, 580.0, H / 2], [0.0, 0.0, 1.0]])
        T_cb = np.eye(4)
        pts = _depth_to_base_points(d, K, T_cb, stride=2)
        if len(pts) < 500:
            continue
        plane = {"n": np.array([0.0, 0.0, 1.0]),
                 "d": -float(np.percentile(pts[:, 2], 5))}
        objs, ms = _time_call(_ls3d.extract_tabletop_objects_3d, pts, plane,
                              min_points=60)
        lat["extract"].append(ms)
        if not objs:
            continue
        (normals, _cn), ms = _time_call(_ls3d.estimate_surface_normals_pca,
                                        objs[0].points_base)
        lat["normals"].append(ms)
        _c, ms = _time_call(_ls3d.sample_antipodal_grasps_6dof,
                            objs[0].points_base, normals, plane,
                            max_candidates=48, seed=42)
        lat["sample"].append(ms)
        n_used += 1
    return {
        "used": n_used,
        "extract_p50_ms": round(_pctl(lat["extract"], 50), 2),
        "normals_p50_ms": round(_pctl(lat["normals"], 50), 2),
        "sample_p50_ms": round(_pctl(lat["sample"], 50), 2),
        "extract_p95_ms": round(_pctl(lat["extract"], 95), 2),
        "normals_p95_ms": round(_pctl(lat["normals"], 95), 2),
        "sample_p95_ms": round(_pctl(lat["sample"], 95), 2),
    }


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true",
                    help="run the synthetic analytic benchmark and exit")
    ap.add_argument("--scene3d-root", type=Path, default=None,
                    help="Log/scene3d root with <session>/keyframes/kf_* dirs")
    ap.add_argument("--episodes-root", type=Path, default=None,
                    help="teleop-demo episodes root (timing only)")
    ap.add_argument("--json-out", type=Path, default=None,
                    help="optional path to write the full report JSON")
    args = ap.parse_args()

    if not (args.selftest or args.scene3d_root or args.episodes_root):
        ap.error("pass --selftest and/or --scene3d-root / --episodes-root")

    pipeline_p50s: list[float] = []

    if args.selftest:
        rep = run_synthetic()
        print("[Synthetic] analytic ground truth:")
        for c in rep["cases"]:
            print("  ", json.dumps(c, ensure_ascii=False))
        print("  fuser:", json.dumps(rep["fuser"]))
        print("  cpp_cc_parity:", rep["cpp_cc_parity"])
        print("  timings_ms:", json.dumps(rep["timings_ms"]))
        print(f"  pipeline_p50_ms: {rep['pipeline_p50_ms']}")
        pipeline_p50s.append(float(rep["pipeline_p50_ms"]))
        print("SELFTEST PASS grasp_3d_antipodal_offline_eval")

    if args.scene3d_root is not None:
        rep = run_scene3d(args.scene3d_root)
        print(f"[Scene3D] {rep['summary']['n_keyframes']} keyframes evaluated")
        print("  per-keyframe objects:")
        for kf in rep["keyframes"]:
            print(f"   - {kf['session']}/{kf['kf']}: pts={kf['n_pts']} "
                  f"objs={kf['n_objects']} -> {kf['objects']}")
        for sess, s in rep["sessions"].items():
            print(f"  fusion[{sess}]: {json.dumps(s)}")
        print("  summary:", json.dumps(rep["summary"], ensure_ascii=False))
        if rep["summary"].get("pipeline_p50_ms"):
            pipeline_p50s.append(float(rep["summary"]["pipeline_p50_ms"]))

    if args.episodes_root is not None:
        rep = run_episodes(args.episodes_root)
        print("[Episodes] timing-only stress:", json.dumps(rep))

    print("GO_NO_GO_CRITERIA_CHECK")
    p50 = _pctl(pipeline_p50s, 50) if pipeline_p50s else float("nan")
    print(f"  1. measured_hotspot_p50_ms >= 10.0 : {p50:.2f} "
          f"-> {'GO' if p50 >= 10.0 else 'NO-GO (no C++ port needed yet)'}")
    print("  2. multi_view_gain                 : see sessions fusion "
          "blocks (fused vs single-frame voxel coverage, extents std)")
    print("  3. api_freeze_2_weeks              : manual — module must stay "
          "stable before T5")
    print("  4. splitmix64_bit_exact_spec       : LOCKED — "
          "tests/test_tabletop_antipodal_3d.py pins seed=0 vectors")

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps({
            "pipeline_p50_ms": p50,
        }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
