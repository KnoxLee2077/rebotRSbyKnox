#!/usr/bin/env python3
"""L5 offline 3D scene modeling replay viewer & --selftest (20261128-05 Rev.1).

Replays recorded ``Log/stop/*`` snapshots (``info.json``, ``depth_mm.png``,
``snapshot.png``) through the exact L3 ``Scene3DWorker`` and serves the live
WebGL2 RViz browser console at ``http://127.0.0.1:<port>``.

Zero motors, zero camera hardware, zero control impact.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
from pathlib import Path
import struct
import sys
import time
import urllib.request
from typing import Any, Optional

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
_CONTROL_PY = ROOT.parent / "reBotArm_control_py"
if _CONTROL_PY.is_dir() and str(_CONTROL_PY) not in sys.path:
    sys.path.insert(0, str(_CONTROL_PY))

from utils.camera_utils import load_config  # noqa: E402
from utils.scene_3d import (  # noqa: E402
    BIN_MAGIC,
    MESH_MAGIC,
    Scene3DConfig,
    Scene3DWorker,
    parse_scene_3d_config,
)
from utils.scene_3d_nbv_flow import _wait_next_snapshot  # noqa: E402, F401
from utils.scene_3d_ui import Scene3DServer  # noqa: E402


def build_synthetic_selftest_frame(
    tilt_deg: float = 4.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Ray-cast a crisp 848x480 tilted table + touching cubes + tall cylinder + gripper."""
    h, w = 480, 848
    K = np.array([
        [408.0, 0.0, 424.0],
        [0.0, 408.0, 240.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)

    # Nominal base camera pose looking down obliquely toward tabletop +X.
    cam_pos = np.array([0.24, -0.04, 0.44], dtype=np.float64)
    z_c = np.array([0.52, 0.0, -0.854], dtype=np.float64)
    z_c /= np.linalg.norm(z_c)
    x_c = np.cross(z_c, np.array([0.0, 0.0, 1.0]))
    x_c /= np.linalg.norm(x_c)
    y_c = np.cross(z_c, x_c)
    T_true = np.eye(4, dtype=np.float64)
    T_true[:3, 0] = x_c
    T_true[:3, 1] = y_c
    T_true[:3, 2] = z_c
    T_true[:3, 3] = cam_pos

    # Camera pose reported to pipeline has realistic 4.5 deg mounting/joint tilt error.
    th = math.radians(tilt_deg)
    ax = np.array([0.42, 0.90, 0.0], dtype=np.float64)
    ax /= np.linalg.norm(ax)
    Kx = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]], dtype=np.float64)
    R_err = np.eye(3) + math.sin(th) * Kx + (1.0 - math.cos(th)) * (Kx @ Kx)
    T_cb_raw = T_true.copy()
    T_cb_raw[:3, :3] = R_err.T @ T_true[:3, :3]
    T_cb_raw[:3, 3] = R_err.T @ T_true[:3, 3]

    # Ray directions in true world frame for every pixel.
    vs, us = np.mgrid[0:h, 0:w]
    d_cam = np.stack([(us - K[0, 2]) / K[0, 0], (vs - K[1, 2]) / K[1, 1], np.ones_like(us, dtype=np.float64)], axis=-1)
    rays = d_cam @ T_true[:3, :3].T  # (h, w, 3)

    # Intersect z = 0 tabletop.
    t_tbl = np.where(rays[..., 2] < -1e-4, -cam_pos[2] / rays[..., 2], 1e6)
    z_buf = np.where((t_tbl > 0.15) & (t_tbl < 2.0), t_tbl, np.inf)
    color = np.full((h, w, 3), (125, 130, 135), dtype=np.uint8)

    def _paint_box(mn: tuple[float, float, float], mx: tuple[float, float, float], bgr: tuple[int, int, int]) -> None:
        nonlocal z_buf, color
        inv_r = 1.0 / np.where(np.abs(rays) > 1e-8, rays, 1e-8)
        t0 = (np.asarray(mn) - cam_pos) * inv_r
        t1 = (np.asarray(mx) - cam_pos) * inv_r
        tmin = np.max(np.minimum(t0, t1), axis=-1)
        tmax = np.min(np.maximum(t0, t1), axis=-1)
        hit = (tmax >= np.maximum(0.05, tmin)) & (tmin < z_buf)
        z_buf = np.where(hit, tmin, z_buf)
        color[hit] = bgr

    # Two touching cubes separated by an 8 mm XY gap (triggers watershed split).
    _paint_box((0.40, -0.075, 0.0), (0.445, -0.030, 0.048), (40, 60, 210))
    _paint_box((0.40, -0.022, 0.0), (0.445, +0.023, 0.068), (210, 90, 40))

    # Tall cylinder at (0.50, 0.09), r=0.032, h=0.145m.
    cx, cy, rad, h_cyl = 0.50, 0.09, 0.032, 0.145
    ox, oy = cam_pos[0] - cx, cam_pos[1] - cy
    dx, dy, dz = rays[..., 0], rays[..., 1], rays[..., 2]
    a = dx * dx + dy * dy
    b = 2.0 * (ox * dx + oy * dy)
    c = ox * ox + oy * oy - rad * rad
    disc = b * b - 4.0 * a * c
    t_cyl = np.where((disc >= 0) & (a > 1e-9), (-b - np.sqrt(np.maximum(disc, 0.0))) / np.maximum(2.0 * a, 1e-9), np.inf)
    hit_side = (t_cyl > 0.05) & (t_cyl < z_buf)
    pz_side = cam_pos[2] + t_cyl * dz
    hit_side &= (pz_side >= 0.0) & (pz_side <= h_cyl)
    z_buf = np.where(hit_side, t_cyl, z_buf)
    color[hit_side] = (200, 175, 45)
    t_top = np.where(dz < -1e-4, (h_cyl - cam_pos[2]) / dz, np.inf)
    px_t = cam_pos[0] + t_top * dx
    py_t = cam_pos[1] + t_top * dy
    hit_top = (t_top > 0.05) & (t_top < z_buf) & ((px_t - cx) ** 2 + (py_t - cy) ** 2 <= rad * rad)
    z_buf = np.where(hit_top, t_top, z_buf)
    color[hit_top] = (220, 195, 65)

    depth_mm = np.where(np.isfinite(z_buf), z_buf * 1000.0, 0.0)
    # Near bottom-edge dual gripper silhouettes (~130 mm), leaving inter-finger tabletop visible.
    depth_mm[432:480, 355:392] = 130.0
    depth_mm[432:480, 456:493] = 130.0
    color[432:480, 355:392] = (25, 25, 25)
    color[432:480, 456:493] = (25, 25, 25)
    # Sparse flying-pixel spikes.
    depth_mm[220:222, 420:422] += 260.0

    q6 = np.array([0.0, 0.55, 1.05, 0.0, 0.85, 0.0], dtype=np.float64)
    return color, np.rint(depth_mm).astype(np.uint16), K, T_cb_raw, q6


def _extract_q6_from_info(info: dict[str, Any]) -> Optional[np.ndarray]:
    ro = info.get("ready_observation")
    if isinstance(ro, dict) and ro.get("q_deg") is not None:
        arr = np.deg2rad(np.asarray(ro["q_deg"], dtype=np.float64).reshape(-1))
        if arr.shape[0] >= 6 and np.all(np.isfinite(arr[:6])):
            return arr[:6]
    for k in ("q6", "q_deg"):
        v = info.get(k)
        if v is not None:
            arr = np.asarray(v, dtype=np.float64).reshape(-1)
            if k == "q_deg":
                arr = np.deg2rad(arr)
            if arr.shape[0] >= 6 and np.all(np.isfinite(arr[:6])):
                return arr[:6]
    # Optional fallback: solve 6-DoF IK from T_cam2base @ inv(T_hand_eye) when available.
    if info.get("T_cam2base") is not None and info.get("T_hand_eye") is not None:
        try:
            import pinocchio as pin
            from reBotArm_control_py.kinematics.inverse_kinematics import IKParams, solve_ik
            from reBotArm_control_py.kinematics.robot_model import get_end_effector_frame_id, load_robot_model

            T_cb = np.asarray(info["T_cam2base"], dtype=np.float64)
            T_he = np.asarray(info["T_hand_eye"], dtype=np.float64)
            T_tcp = T_cb @ np.linalg.inv(T_he)
            model = load_robot_model()
            data = model.createData()
            fid = get_end_effector_frame_id(model)
            j1_rad = float(info.get("current_j1_rad", 0.0) or 0.0)
            q_seed = np.zeros(model.nq, dtype=np.float64)
            q_seed[:6] = [j1_rad, 0.55, 1.05, 0.0, 0.75, 0.0]
            res = solve_ik(model, data, fid, pin.SE3(T_tcp[:3, :3], T_tcp[:3, 3]), q_seed, IKParams(max_iter=200), controlled_joints=6)
            if res.success:
                return np.asarray(res.q[:6], dtype=np.float64)
        except Exception:
            pass
    return None


def _run_selftest() -> int:
    cfg = Scene3DConfig(enabled=True, port=0, voxel_size_m=0.008, temporal_window=1, plane_min_inliers=1200)
    color, depth_mm, K, T_cb, q6 = build_synthetic_selftest_frame(tilt_deg=4.5)
    worker = Scene3DWorker(cfg)
    server = Scene3DServer(worker, host="127.0.0.1", port=0)
    try:
        url = server.start()
        worker.submit(color, depth_mm, K, T_cb, q6, force=True)
        deadline = time.monotonic() + 4.0
        snap = None
        while time.monotonic() < deadline:
            snap = worker.get_latest()
            if snap is not None:
                break
            time.sleep(0.02)
        if snap is None:
            print("[FAIL] worker produced no snapshot")
            return 1
        ps = snap.plane_stats
        if not ps.get("plane_ok"):
            print(f"[FAIL] plane not ok: {ps}")
            return 1
        if float(ps["raw_tilt_deg"]) < 3.5 or float(ps["corrected_tilt_deg"]) > 0.5:
            print(f"[FAIL] unexpected tilt: {ps}")
            return 1
        if float(ps["resid_sigma_mm"]) > 2.5:
            print(f"[FAIL] high residual sigma: {ps}")
            return 1
        sm = snap.state_dict["self_mask"]
        if sm["mask_px"] <= 0:
            print("[FAIL] bottom-edge self mask was empty")
            return 1
        if len(snap.objects) < 2:
            print(f"[FAIL] expected >=2 objects, got {len(snap.objects)}: {snap.objects}")
            return 1

        # HTTP endpoints check (GET /, /api/state, /api/scene.bin, POST /api/options)
        with urllib.request.urlopen(f"{url}/", timeout=2.0) as r:
            assert r.status == 200 and b"rebotRS" in r.read()
        with urllib.request.urlopen(f"{url}/api/state", timeout=2.0) as r:
            st = json.loads(r.read().decode("utf-8"))
            assert st["seq"] == snap.seq
        with urllib.request.urlopen(f"{url}/api/scene.bin", timeout=2.0) as r:
            b = r.read()
            assert b[:4] == BIN_MAGIC and len(b) >= 56
        # 20261129-02: /api/mesh.bin must serve a valid M3D1 surface mesh.
        with urllib.request.urlopen(f"{url}/api/mesh.bin", timeout=2.0) as r:
            mb = r.read()
        assert mb[:4] == MESH_MAGIC, f"mesh.bin magic {mb[:4]!r} != M3D1"
        import struct as _st
        _seq, n_v, n_i = _st.unpack_from("<III", mb, 4)
        eff_h, h_top = _st.unpack_from("<ff", mb, 16)
        assert n_v > 500, f"mesh verts too few: {n_v}"
        assert n_i >= 1500, f"mesh indices too few: {n_i}"
        assert len(mb) == 24 + n_v * 20 + n_i * 4, (
            f"mesh.bin length {len(mb)} != 24+{n_v}*20+{n_i}*4"
        )
        assert eff_h >= 0.0 and h_top > eff_h
        req = urllib.request.Request(
            f"{url}/api/options",
            data=json.dumps({"track_enabled": False}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=2.0) as r:
            resp = json.loads(r.read().decode("utf-8"))
            assert resp["ok"] and resp["options"]["track_enabled"] is False

        print(
            f"[PASS] scene_3d selftest OK | tilt={ps['raw_tilt_deg']:.2f}->{ps['corrected_tilt_deg']:.3f}deg "
            f"sigma={ps['resid_sigma_mm']:.2f}mm objs={len(snap.objects)} ({[o['id'] for o in snap.objects]}) "
            f"mesh={snap.state_dict['counts'].get('mesh_verts', 0)}v/"
            f"{snap.state_dict['counts'].get('mesh_tris', 0)}t "
            f"lat={snap.latency_ms:.1f}ms"
        )
        return 0
    finally:
        server.close()
        worker.close()


def _pct(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round(q * (len(sorted_vals) - 1)))))
    return float(sorted_vals[idx])


def _run_analyze(session_dir: Path) -> int:
    """Offline hotspot report for a ``Log/scene3d/<stamp>/`` session."""
    frames_path = session_dir / "frames.jsonl"
    if not frames_path.is_file():
        print(f"[Error] {session_dir} 缺少 frames.jsonl", file=sys.stderr)
        return 2
    rows: list[dict[str, Any]] = []
    for line in frames_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    if not rows:
        print(f"[FAIL] {frames_path} 为空或全部无法解析", file=sys.stderr)
        return 1

    n = len(rows)
    lat = sorted(float(r.get("latency_ms") or 0.0) for r in rows)
    has_mesh = any(isinstance(r.get("mesh"), dict) and r["mesh"] for r in rows)
    mesh_tris = sorted(int((r.get("mesh") or {}).get("n_tris") or 0) for r in rows) if has_mesh else []
    mesh_v = sorted(int((r.get("mesh") or {}).get("n_verts") or 0) for r in rows) if has_mesh else []
    mesh_ms = sorted(float((r.get("mesh") or {}).get("build_ms") or 0.0) for r in rows) if has_mesh else []

    # Tolerate both the current payload schema and the first-cut schema
    # (plane_ok/raw_valid_count/... without the mesh block).
    def _plane_ok(p: dict) -> bool:
        return bool(p.get("ok", p.get("plane_ok")))

    def _plane_tilt(p: dict):
        return p.get("tilt_deg", p.get("corrected_tilt_deg"))

    def _den_num(d: dict, new_key: str, old_key: str) -> int:
        v = d.get(new_key, d.get(old_key))
        return int(v or 0)

    plane_rows = [r for r in rows if isinstance(r.get("plane"), dict)]
    plane_ok = [r for r in plane_rows if _plane_ok(r["plane"])]
    tilts = sorted(float(t) for r in plane_rows
                   for t in [_plane_tilt(r["plane"])] if t is not None)
    sigmas = sorted(float(r["plane"]["resid_sigma_mm"]) for r in plane_rows
                    if r["plane"].get("resid_sigma_mm") is not None)

    fly_removed = sum(_den_num(r.get("denoiser") or {}, "flying_removed", "flying_removed") for r in rows)
    raw_valid = sum(_den_num(r.get("denoiser") or {}, "raw_valid", "raw_valid_count") for r in rows)
    edge_modes: dict[str, int] = {}
    for r in rows:
        m = str((r.get("denoiser") or {}).get("edge_filter_mode") or "?")
        edge_modes[m] = edge_modes.get(m, 0) + 1

    obj_counts = [int((r.get("counts") or {}).get("objects") or 0) for r in rows]
    avg_objs = sum(obj_counts) / max(1, n)
    seen_ids: dict[str, int] = {}
    size_series: dict[str, list[list[float]]] = {}
    for r in rows:
        for o in (r.get("objects") or []):
            oid = str(o.get("id") or "")
            if not oid:
                continue
            seen_ids[oid] = seen_ids.get(oid, 0) + 1
            sz = o.get("size_wlh_m")
            if isinstance(sz, (list, tuple)) and len(sz) == 3:
                size_series.setdefault(oid, []).append([float(v) for v in sz])
    created_ids = len(seen_ids)
    id_jitter = created_ids / max(1e-6, avg_objs)

    # Size stability for objects seen in >=10% of frames (min 3).
    min_seen = max(3, int(math.ceil(0.10 * n)))
    size_std_rows = []
    for oid, series in size_series.items():
        if len(series) < min_seen or len(series) < 3:
            continue
        arr = np.asarray(series, dtype=np.float64)
        std = arr.std(axis=0) * 1000.0  # mm
        size_std_rows.append((oid, len(series), std))
    size_std_rows.sort(key=lambda t: -float(np.max(t[2])))

    warn_counter: dict[str, int] = {}
    for r in rows:
        for wmsg in (r.get("warnings") or []):
            warn_counter[str(wmsg)] = warn_counter.get(str(wmsg), 0) + 1
    top_warns = sorted(warn_counter.items(), key=lambda kv: -kv[1])[:5]

    worst_lat = sorted(rows, key=lambda r: -float(r.get("latency_ms") or 0.0))[:3]
    plane_fail = [int(r.get("seq") or 0) for r in plane_rows if not _plane_ok(r["plane"])]
    mesh_zero = [int(r.get("seq") or 0) for r in rows
                 if has_mesh
                 and int((r.get("mesh") or {}).get("n_tris") or 0) == 0
                 and _den_num(r.get("denoiser") or {}, "denoised_valid", "denoised_valid_count") > 2000]

    kf_dir = session_dir / "keyframes"
    kfs = sorted(p for p in kf_dir.iterdir() if p.is_dir()) if kf_dir.is_dir() else []

    summary_path = session_dir / "summary.json"
    summary = {}
    if summary_path.is_file():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            summary = {}

    print(f"=== scene3d 诊断体检单: {session_dir.name} ===")
    print(f"会话目录: {session_dir}")
    if summary:
        n_frames = summary.get("frames", summary.get("frames_logged"))
        n_kfs = summary.get("keyframes", summary.get("keyframes_saved"))
        dur = summary.get("duration_s")
        if dur is None and summary.get("started_wall") and summary.get("ended_wall"):
            try:
                dur = round(float(summary["ended_wall"]) - float(summary["started_wall"]), 2)
            except (TypeError, ValueError):
                dur = None
        print(f"录制: frames={n_frames} keyframes={n_kfs} duration={dur}s")
    print(f"帧数: {n}")
    print(f"单帧耗时 ms: P50={_pct(lat, 0.50):.1f} P95={_pct(lat, 0.95):.1f} max={lat[-1] if lat else 0:.1f}")
    print(f"桌面拟合: 成功率={len(plane_ok)}/{len(plane_rows)} "
          f"倾角P95={_pct(tilts, 0.95):.2f}° MADσmean={sum(sigmas)/max(1,len(sigmas)):.2f}mm "
          f"σP95={_pct(sigmas, 0.95):.2f}mm")
    print(f"边缘滤波: mode={edge_modes} 滤除率={fly_removed / max(1, raw_valid) * 100:.2f}% "
          f"({fly_removed}/{raw_valid})")
    if has_mesh:
        print(f"表面网格: verts P50={_pct(mesh_v, 0.50)} tris P50={_pct(mesh_tris, 0.50)} "
              f"build_ms P50={_pct(mesh_ms, 0.50):.1f} P95={_pct(mesh_ms, 0.95):.1f}")
    else:
        print("表面网格: N/A (旧版录包无 mesh 字段)")
    print(f"物体 ID: created={created_ids} avg_objs={avg_objs:.2f} "
          f"抖动比={id_jitter:.2f} (越接近1越稳)")
    if size_std_rows:
        print("常驻物体尺寸波动 (std mm, 见>=10%帧):")
        for oid, cnt, std in size_std_rows[:8]:
            print(f"  {oid}: n={cnt} std(W/L/H)=({std[0]:.1f},{std[1]:.1f},{std[2]:.1f})")
    if top_warns:
        print("Top 警告:")
        for wmsg, cnt in top_warns:
            print(f"  x{cnt}: {wmsg}")
    if worst_lat:
        print("耗时 Top3:", ", ".join(
            f"seq{r.get('seq')}={float(r.get('latency_ms') or 0):.0f}ms" for r in worst_lat))
    if plane_fail:
        print(f"桌面拟合失败帧 seq: {plane_fail[:20]}{'...' if len(plane_fail) > 20 else ''}")
    if mesh_zero:
        print(f"网格空帧(有效点>2000) seq: {mesh_zero[:20]}{'...' if len(mesh_zero) > 20 else ''}")
    print(f"关键帧: {len(kfs)} 个")
    for kf in kfs[:10]:
        reason = ""
        ip = kf / "info.json"
        if ip.is_file():
            try:
                reason = str(json.loads(ip.read_text(encoding="utf-8")).get("reason") or "")
            except Exception:
                pass
        rel = kf.relative_to(ROOT) if kf.is_relative_to(ROOT) else kf
        print(f"  {rel} ({reason})  回放: --snapshot {rel}")
    if len(kfs) > 10:
        print(f"  ... 其余 {len(kfs) - 10} 个略")
    return 0


def _run_snapshot_viewer(
    snapshot_dir: Path,
    port: int,
    config_path: Path,
) -> int:
    info = json.loads((snapshot_dir / "info.json").read_text(encoding="utf-8"))
    depth_mm = cv2.imread(str(snapshot_dir / "depth_mm.png"), cv2.IMREAD_UNCHANGED)
    color_bgr = cv2.imread(str(snapshot_dir / "snapshot.png"), cv2.IMREAD_COLOR)
    if depth_mm is None or color_bgr is None:
        print(f"[Error] 无法读取快照 {snapshot_dir} 中的 depth_mm.png 或 snapshot.png", file=sys.stderr)
        return 2
    K = np.asarray(info["K"], dtype=np.float64)
    T_cb = np.asarray(info["T_cam2base"], dtype=np.float64)
    T_he = np.asarray(info["T_hand_eye"], dtype=np.float64) if info.get("T_hand_eye") is not None else None
    q6 = _extract_q6_from_info(info)

    raw_cfg = load_config(config_path) if config_path.is_file() else {}
    cfg = dataclasses.replace(parse_scene_3d_config(raw_cfg), enabled=True, port=int(port))

    worker = Scene3DWorker(cfg)
    server = Scene3DServer(worker, host=cfg.host, port=cfg.port)
    try:
        url = server.start()
        worker.submit(color_bgr, depth_mm, K, T_cb, q6, T_hand_eye=T_he, force=True)
        print(f"[Scene3D-Offline] 快照回放已就绪: {url} (snapshot={snapshot_dir.name})")
        print("[Scene3D-Offline] 按 Ctrl+C 退出。")
        while True:
            worker.submit(color_bgr, depth_mm, K, T_cb, q6, T_hand_eye=T_he, force=True)
            time.sleep(0.25)
    except KeyboardInterrupt:
        print("\n[Scene3D-Offline] 已停止。")
        return 0
    finally:
        server.close()
        worker.close()


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Offline 3D scene modeling replay viewer")
    parser.add_argument("--snapshot", default=None, help="Log/stop/<stamp> or Log/scene3d/<stamp>/keyframes/kf_XXXX directory")
    parser.add_argument("--analyze", default=None, metavar="DIR",
                        help="offline hotspot report for a Log/scene3d/<stamp> session (mutually exclusive)")
    parser.add_argument("--config", default="config/default.yaml", help="YAML config path relative to DevArm-Grasp")
    parser.add_argument("--port", type=int, default=8766, help="Loopback WebGL2 HTTP port (default 8766)")
    parser.add_argument("--selftest", action="store_true", help="Run zero-hardware self-test and exit")
    args = parser.parse_args(argv)

    if args.selftest:
        return _run_selftest()
    if args.analyze:
        adir = Path(args.analyze)
        if not adir.is_absolute():
            adir = ROOT / adir
        return _run_analyze(adir)
    if not args.snapshot:
        parser.error("require --snapshot <dir>, --analyze <dir> or --selftest")
    snap_path = Path(args.snapshot)
    if not snap_path.is_absolute():
        snap_path = ROOT / snap_path
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = ROOT / cfg_path
    return _run_snapshot_viewer(snap_path, args.port, cfg_path)


if __name__ == "__main__":
    raise SystemExit(main())
