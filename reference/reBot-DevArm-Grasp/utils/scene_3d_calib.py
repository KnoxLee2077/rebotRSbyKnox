"""L3 3D table foundation calibration, temporal denoiser, 3D object extractor & logger (20261130-03 T8)."""

from __future__ import annotations

from collections import deque
import json
import math
from pathlib import Path
import time
from typing import Any, Optional, Sequence

import cv2
import numpy as np

try:
    from .base_frame_grasp import (
        apply_plane_correction,
        fit_table_plane_base,
        flying_pixels,
        mad_sigma,
        plane_height_at,
        trim_outliers,
    )
    from .scene_3d_ref import Scene3DConfig, backproject_pixels, neighbor_support_filter
except ImportError:  # pragma: no cover
    from base_frame_grasp import (
        apply_plane_correction,
        fit_table_plane_base,
        flying_pixels,
        mad_sigma,
        plane_height_at,
        trim_outliers,
    )
    from scene_3d_ref import Scene3DConfig, backproject_pixels, neighbor_support_filter


class DepthTemporalDenoiser:
    """5-frame valid-depth temporal median denoiser + motion reset + edge filter."""

    def __init__(
        self,
        *,
        window: int = 5,
        reset_dq_deg: float = 0.30,
        min_depth_m: float = 0.14,
        max_depth_m: float = 0.95,
        rust_backend: bool = False,
    ) -> None:
        self.window = max(1, int(window))
        self.reset_dq_deg = float(reset_dq_deg)
        self.min_depth_m = float(min_depth_m)
        self.max_depth_m = float(max_depth_m)
        self.rust_backend = bool(rust_backend)
        self._buf: deque[np.ndarray] = deque(maxlen=self.window)
        self._shape: Optional[tuple[int, int]] = None
        self._last_q: Optional[np.ndarray] = None
        self._rust_tm = None
        if self.rust_backend:
            from rust_core import require_rust_core  # noqa: PLC0415

            self._rust_tm = require_rust_core().TemporalMedian(
                self.window, self.min_depth_m, self.max_depth_m
            )

    def reset(self) -> None:
        self._buf.clear()
        if self._rust_tm is not None:
            self._rust_tm.reset()

    def push(
        self,
        mm_raw: np.ndarray,
        q6: Optional[Sequence[float]] = None,
        *,
        self_mask: Optional[np.ndarray] = None,
        enable_temporal: bool = True,
        enable_flying: bool = True,
        flying_ks: int = 5,
        flying_abs_mm: float = 15.0,
        flying_rel: float = 0.04,
        edge_filter: str = "range",
        neighbor_tol_mm: float = 12.0,
        neighbor_rel_tol: float = 0.025,
        neighbor_min_count: int = 3,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        mm = np.asarray(mm_raw, dtype=np.float32)
        motion_reset = False
        if q6 is not None:
            q_arr = np.asarray(q6, dtype=np.float64).reshape(-1)
            if q_arr.shape[0] >= 6 and np.all(np.isfinite(q_arr[:6])):
                q_c = q_arr[:6]
                if self._last_q is not None:
                    dq_deg = float(np.degrees(np.max(np.abs(q_c - self._last_q))))
                    if dq_deg > self.reset_dq_deg:
                        self.reset()
                        motion_reset = True
                self._last_q = q_c.copy()

        if self._shape is not None and self._shape != mm.shape:
            self.reset()
        self._shape = mm.shape

        lo_mm = self.min_depth_m * 1000.0
        hi_mm = self.max_depth_m * 1000.0
        raw_valid = np.isfinite(mm) & (mm > lo_mm) & (mm < hi_mm)
        raw_noself_valid = raw_valid & (~self_mask if self_mask is not None else True)
        raw_mm_out = np.where(raw_noself_valid, mm, 0.0).astype(np.float32)

        if enable_temporal and self.window > 1 and self._rust_tm is not None:
            med_flat, val_flat = self._rust_tm.push(np.ascontiguousarray(mm, dtype=np.float32))
            med_mm = np.asarray(med_flat, dtype=np.float32).reshape(mm.shape)
            valid_med = np.asarray(val_flat, dtype=bool).reshape(mm.shape)
            buf_fill = int(self._rust_tm.count)
        elif enable_temporal and self.window > 1:
            self._buf.append(np.where(raw_valid, mm, np.nan).astype(np.float32))
            buf_len = len(self._buf)
            buf_fill = buf_len
            if buf_len >= 2:
                arr = np.stack(list(self._buf), axis=0)  # (T, H, W)
                cnt = np.sum(np.isfinite(arr), axis=0)
                need = max(1, int(math.ceil(buf_len / 2.0)))
                arr_sorted = np.sort(np.where(np.isfinite(arr), arr, np.inf), axis=0)
                safe_cnt = np.maximum(cnt, 1)
                lo_idx = np.clip((safe_cnt - 1) // 2, 0, buf_len - 1)
                hi_idx = np.clip(safe_cnt // 2, 0, buf_len - 1)
                med_vals = 0.5 * (
                    np.take_along_axis(arr_sorted, lo_idx[None, ...], axis=0)[0]
                    + np.take_along_axis(arr_sorted, hi_idx[None, ...], axis=0)[0]
                )
                valid_med = cnt >= need
                med_mm = np.where(valid_med, med_vals, 0.0).astype(np.float32)
            else:
                valid_med = raw_valid.copy()
                med_mm = np.where(valid_med, mm, 0.0).astype(np.float32)
        else:
            if not enable_temporal:
                self.reset()
            buf_fill = len(self._buf)
            valid_med = raw_valid.copy()
            med_mm = np.where(valid_med, mm, 0.0).astype(np.float32)

        valid_clean = valid_med.copy()
        if self_mask is not None:
            valid_clean &= ~self_mask

        flying_removed = 0
        edge_mode = str(edge_filter or "range")
        if enable_flying and valid_clean.any() and edge_mode != "off":
            if edge_mode == "neighbor_support":
                fp = neighbor_support_filter(
                    med_mm,
                    valid_clean,
                    tol_mm=float(neighbor_tol_mm),
                    rel_tol=float(neighbor_rel_tol),
                    min_count=int(neighbor_min_count),
                    use_rust=self.rust_backend,
                )
            else:
                fp = flying_pixels(
                    med_mm, valid_clean, ks=max(3, int(flying_ks)),
                    abs_mm=float(flying_abs_mm), rel=float(flying_rel),
                )
            if fp is not None:
                flying_removed = int(np.count_nonzero(fp))
                valid_clean &= ~fp
                med_mm = np.where(valid_clean, med_mm, 0.0).astype(np.float32)

        stats = {
            "raw_valid_count": int(np.count_nonzero(raw_noself_valid)),
            "denoised_valid_count": int(np.count_nonzero(valid_clean)),
            "flying_removed": flying_removed,
            "edge_filter_mode": edge_mode if enable_flying else "off",
            "self_mask_px": int(np.count_nonzero(self_mask)) if self_mask is not None else 0,
            "buffer_fill": buf_fill,
            "buffer_cap": self.window if enable_temporal else 1,
            "motion_reset": motion_reset,
        }
        return raw_mm_out, raw_noself_valid, med_mm, valid_clean, stats


class DesktopFoundationCalibrator:
    """Two-pass object-excluded table RANSAC leveling + MAD residual QC.

    Reuses ``base_frame_grasp.fit_table_plane_base``, ``apply_plane_correction``,
    and ``mad_sigma``; object-excluded second pass mirrors
    ``backup/pre-purge-20261107:scripts/vision/table_segmentation.py:280-302``.
    """

    def __init__(self) -> None:
        self._frame_idx = 0
        self._last_plane: Optional[dict[str, Any]] = None
        self._last_stats: dict[str, Any] = {}
        self._last_T_cb: Optional[np.ndarray] = None
        self._last_sig: Optional[tuple[Any, ...]] = None

    @staticmethod
    def _plane_angle_deg(n1: Sequence[float], n2: Sequence[float]) -> float:
        a = np.asarray(n1, dtype=np.float64)
        b = np.asarray(n2, dtype=np.float64)
        den = float(np.linalg.norm(a) * np.linalg.norm(b))
        if den < 1e-9:
            return 180.0
        dot = abs(float(np.clip(float(a @ b) / den, -1.0, 1.0)))
        return float(np.degrees(np.arccos(dot)))

    def calibrate(
        self,
        med_mm: np.ndarray,
        valid_clean: np.ndarray,
        K: np.ndarray,
        T_cam2base: np.ndarray,
        cfg: Scene3DConfig,
        *,
        moved: bool = False,
    ) -> tuple[np.ndarray, Optional[dict[str, Any]], dict[str, Any]]:
        T_in = np.asarray(T_cam2base, dtype=np.float64)
        vs, us = np.nonzero(valid_clean)
        sig = (
            cfg.plane_correction_enabled,
            cfg.plane_refit_exclude_objects,
            round(cfg.plane_max_tilt_deg, 3),
            round(cfg.plane_inlier_tol_m, 4),
            int(cfg.plane_min_inliers),
            round(cfg.plane_max_sigma_mm, 2),
        )
        T_moved = (
            moved
            or self._last_T_cb is None
            or float(np.max(np.abs(T_in - self._last_T_cb))) > 2e-3
            or self._last_sig != sig
        )
        need_fit = T_moved or self._last_plane is None or (self._frame_idx % max(1, cfg.plane_refit_every_n) == 0)
        self._frame_idx += 1
        self._last_T_cb = T_in.copy()
        self._last_sig = sig

        if len(us) < cfg.plane_min_inliers:
            stats = {
                "plane_ok": False,
                "raw_tilt_deg": None,
                "corrected_tilt_deg": None,
                "rmse_mm": None,
                "resid_sigma_mm": None,
                "p95_mm": None,
                "n_inliers": int(len(us)),
                "refit_two_pass": False,
                "applied_correction": False,
                "reason": f"有效点不足 {len(us)}<{cfg.plane_min_inliers}",
            }
            return T_in.copy(), None, stats

        z_m = med_mm[vs, us].astype(np.float64) / 1000.0
        pts_base = backproject_pixels(vs, us, z_m, K, T_in)

        p_fit: Optional[dict[str, Any]]
        two_pass = False
        if need_fit:
            p1 = fit_table_plane_base(
                med_mm,
                K,
                T_in,
                exclude_mask=~valid_clean,
                max_depth_m=cfg.max_depth_m,
                tol_m=cfg.plane_inlier_tol_m,
                min_inliers=cfg.plane_min_inliers,
            )
            p_fit = p1
            if p1 is not None and cfg.plane_refit_exclude_objects:
                n1 = np.asarray(p1["n"], dtype=np.float64)
                d1 = float(p1["d"])
                h1 = pts_base @ n1 + d1
                above = h1 >= (2.0 * cfg.plane_inlier_tol_m)
                if np.any(above):
                    excl2 = (~valid_clean).copy()
                    excl2[vs[above], us[above]] = True
                    if int(np.count_nonzero(~excl2)) >= cfg.plane_min_inliers:
                        p2 = fit_table_plane_base(
                            med_mm,
                            K,
                            T_in,
                            exclude_mask=excl2,
                            max_depth_m=cfg.max_depth_m,
                            tol_m=cfg.plane_inlier_tol_m,
                            min_inliers=cfg.plane_min_inliers,
                        )
                        if p2 is not None:
                            p_fit = p2
                            two_pass = True
            self._last_plane = dict(p_fit) if p_fit is not None else None
            if self._last_plane is not None:
                self._last_plane["two_pass"] = two_pass
        else:
            p_fit = self._last_plane
            two_pass = bool(p_fit.get("two_pass", False)) if p_fit is not None else False

        if p_fit is None:
            stats = {
                "plane_ok": False,
                "raw_tilt_deg": None,
                "corrected_tilt_deg": None,
                "rmse_mm": None,
                "resid_sigma_mm": None,
                "p95_mm": None,
                "n_inliers": 0,
                "refit_two_pass": False,
                "applied_correction": False,
                "reason": "RANSAC 桌面拟合失败",
            }
            return T_in.copy(), None, stats

        n_f = np.asarray(p_fit["n"], dtype=np.float64)
        d_f = float(p_fit["d"])
        resid = np.abs(pts_base @ n_f + d_f)
        inl = resid < cfg.plane_inlier_tol_m
        inl_res = resid[inl] if inl.any() else resid
        _, sig_m = mad_sigma(inl_res)
        sig_mm = sig_m * 1000.0
        rmse_mm = float(np.sqrt(np.mean(inl_res ** 2))) * 1000.0
        p95_mm = float(np.percentile(inl_res, 95)) * 1000.0
        raw_tilt = float(p_fit["tilt_deg"])
        n_inl = int(np.count_nonzero(inl))

        plane_out = dict(p_fit)
        plane_out["resid_sigma_mm"] = sig_mm
        plane_out["n_inliers"] = n_inl
        plane_out["ok"] = (sig_mm <= cfg.plane_max_sigma_mm) and (raw_tilt <= cfg.plane_max_tilt_deg) and (n_inl >= cfg.plane_min_inliers)

        if not plane_out["ok"]:
            why = (
                f"MAD σ={sig_mm:.1f}>{cfg.plane_max_sigma_mm:.1f}mm"
                if sig_mm > cfg.plane_max_sigma_mm
                else (
                    f"倾角={raw_tilt:.1f}°>{cfg.plane_max_tilt_deg:.1f}°"
                    if raw_tilt > cfg.plane_max_tilt_deg
                    else f"内点={n_inl}<{cfg.plane_min_inliers}"
                )
            )
            stats = {
                "plane_ok": False,
                "raw_tilt_deg": raw_tilt,
                "corrected_tilt_deg": raw_tilt,
                "rmse_mm": rmse_mm,
                "resid_sigma_mm": sig_mm,
                "p95_mm": p95_mm,
                "n_inliers": n_inl,
                "refit_two_pass": two_pass,
                "applied_correction": False,
                "reason": why,
            }
            return T_in.copy(), plane_out, stats

        if cfg.plane_correction_enabled:
            T_corr, cinfo = apply_plane_correction(
                T_in, p_fit, table_z_m=0.0, max_tilt_deg=cfg.plane_max_tilt_deg
            )
            if cinfo.get("applied"):
                # Measure residual normal tilt after rotation in corrected frame.
                pts_corr = backproject_pixels(vs[inl], us[inl], z_m[inl], K, T_corr)
                if len(pts_corr) >= 3:
                    ctr = pts_corr.mean(axis=0)
                    _, _, vt = np.linalg.svd(pts_corr - ctr, full_matrices=False)
                    n_corr = vt[-1]
                    if n_corr[2] < 0:
                        n_corr = -n_corr
                    corr_tilt = self._plane_angle_deg(n_corr, (0.0, 0.0, 1.0))
                else:
                    corr_tilt = 0.0
            else:
                corr_tilt = raw_tilt
            stats = {
                "plane_ok": True,
                "raw_tilt_deg": raw_tilt,
                "corrected_tilt_deg": corr_tilt,
                "rmse_mm": rmse_mm,
                "resid_sigma_mm": sig_mm,
                "p95_mm": p95_mm,
                "n_inliers": n_inl,
                "refit_two_pass": two_pass,
                "applied_correction": bool(cinfo.get("applied")),
                "reason": "",
            }
            return T_corr, plane_out, stats

        stats = {
            "plane_ok": True,
            "raw_tilt_deg": raw_tilt,
            "corrected_tilt_deg": raw_tilt,
            "rmse_mm": rmse_mm,
            "resid_sigma_mm": sig_mm,
            "p95_mm": p95_mm,
            "n_inliers": n_inl,
            "refit_two_pass": two_pass,
            "applied_correction": False,
            "reason": "",
        }
        return T_in.copy(), plane_out, stats


# 3D Object segmentation (connected components + trim_outliers), tracking, guardrails
# ---------------------------------------------------------------------------


class Object3DTracker:
    """Cross-frame XY footprint IoU + centroid distance tracker (O01, O02, ...).

    Ported from ``backup/pre-purge-20261107:scripts/vision/tracking.py`` and
    hardened with a TENTATIVE pool (20261129-02): first-seen blobs live under
    negative temp ids and only consume ``next_id`` after ``confirm_n`` hits
    inside the ``confirm_m`` window, so 1-2 frame flicker noise can no longer
    burn object IDs (the live ``O457`` explosion). Unconfirmed tracks report
    ``confirmed=False`` and ``T##`` labels; the worker hides them on steady
    streams when ``hide_unconfirmed_tracks`` is on.
    """

    def __init__(
        self,
        prefix: str = "O",
        *,
        iou_thr: float = 0.25,
        max_centroid_dist_m: float = 0.060,
        max_missed: int = 8,
        confirm_m: int = 6,
        confirm_n: int = 4,
    ) -> None:
        self.prefix = prefix
        self.iou_thr = float(iou_thr)
        self.max_centroid_dist_m = float(max_centroid_dist_m)
        self.max_missed = int(max_missed)
        self.confirm_m = int(confirm_m)
        self.confirm_n = int(confirm_n)
        self.next_id = 1
        self.tracks: dict[int, dict[str, Any]] = {}
        self._frames: list[int] = []
        self._next_tentative = -1
        self.tentative_dropped_total = 0
        self.promoted_total = 0

    def reset(self) -> None:
        self.next_id = 1
        self.tracks.clear()
        self._frames.clear()
        self._next_tentative = -1
        self.tentative_dropped_total = 0
        self.promoted_total = 0

    def update(
        self,
        masks_xy: list[np.ndarray],
        centroids_xy_m: list[tuple[float, float]],
        seq: Optional[int] = None,
    ) -> list[tuple[int, str, int, bool]]:
        """Match current 2D masks to tracks; return ``[(cand_idx, label, tid, confirmed)]``."""
        new_frame = seq is not None and seq not in self._frames
        if new_frame:
            self._frames.append(int(seq))
            self._frames = self._frames[-self.confirm_m:]

        pairs: list[tuple[float, int, int]] = []
        for tid, tr in self.tracks.items():
            tr_m = tr["mask"]
            if masks_xy and tr_m.shape != masks_xy[0].shape:
                continue
            tr_c = tr["centroid_m"]
            for ci, m in enumerate(masks_xy):
                dist = float(math.hypot(tr_c[0] - centroids_xy_m[ci][0], tr_c[1] - centroids_xy_m[ci][1]))
                inter = int(np.logical_and(tr_m, m).sum())
                union = int(np.logical_or(tr_m, m).sum()) if inter > 0 else 0
                iou = (inter / union) if union > 0 else 0.0
                if iou >= self.iou_thr or dist <= self.max_centroid_dist_m:
                    score = float(iou) + max(0.0, 1.0 - dist / max(1e-6, self.max_centroid_dist_m)) * 0.25
                    pairs.append((score, tid, ci))

        pairs.sort(reverse=True)
        used_t: set[int] = set()
        used_c: set[int] = set()
        assign: dict[int, int] = {}
        for _score, tid, ci in pairs:
            if tid in used_t or ci in used_c:
                continue
            used_t.add(tid)
            used_c.add(ci)
            assign[ci] = tid

        results: list[tuple[int, str, int, bool]] = []
        seen_tids: set[int] = set()
        for ci, m in enumerate(masks_xy):
            tid = assign.get(ci)
            tr = self.tracks.get(tid) if tid is not None else None
            if tr is None:
                tid = self._next_tentative
                self._next_tentative -= 1
                tr = {
                    "mask": None,
                    "centroid_m": None,
                    "missed": 0,
                    "hits": [],
                    "confirmed": False,
                }
                self.tracks[tid] = tr
            tr["mask"] = m.copy()
            tr["centroid_m"] = centroids_xy_m[ci]
            tr["missed"] = 0
            if new_frame and seq is not None:
                tr["hits"].append(int(seq))
                tr["hits"] = [s for s in tr["hits"] if s in self._frames]
            n_hits = sum(1 for s in tr["hits"] if s in self._frames)
            if not tr["confirmed"] and n_hits >= self.confirm_n:
                # Promote: burn a real O## id only now.
                real_tid = self.next_id
                self.next_id += 1
                del self.tracks[tid]
                tr["confirmed"] = True
                self.tracks[real_tid] = tr
                tid = real_tid
                self.promoted_total += 1
            label = f"{self.prefix}{abs(tid):02d}" if tr["confirmed"] else f"T{abs(tid):02d}"
            seen_tids.add(tid)
            results.append((ci, label, tid, bool(tr["confirmed"])))

        if new_frame:
            for tid in list(self.tracks):
                tr = self.tracks[tid]
                tr["hits"] = [s for s in tr["hits"] if s in self._frames]
                if tid not in seen_tids:
                    tr["missed"] += 1
                    if tr["missed"] > self.max_missed:
                        del self.tracks[tid]
                        if not tr["confirmed"]:
                            self.tentative_dropped_total += 1
        return results


def _ray_table_ground_point(
    u: float,
    v: float,
    K_full: np.ndarray,
    T_corr: np.ndarray,
    table_z_m: float = 0.0,
) -> Optional[np.ndarray]:
    """Intersect camera ray at pixel ``(u, v)`` with plane ``z = table_z_m``."""
    fx, fy = float(K_full[0, 0]), float(K_full[1, 1])
    cx, cy = float(K_full[0, 2]), float(K_full[1, 2])
    ray_cam = np.array([(u - cx) / fx, (v - cy) / fy, 1.0], dtype=np.float64)
    ray_base = T_corr[:3, :3] @ ray_cam
    cam_o = T_corr[:3, 3]
    if abs(ray_base[2]) < 1e-6:
        return None
    t_hit = (float(table_z_m) - cam_o[2]) / ray_base[2]
    if t_hit <= 0.05 or t_hit > 3.0:
        return None
    return cam_o + t_hit * ray_base


def extract_3d_objects(
    vox: dict[str, Any],
    pts_fg_world: np.ndarray,
    pts_fg_heights: np.ndarray,
    pts_fg_uv_full: np.ndarray,
    cfg: Scene3DConfig,
    *,
    K_full: Optional[np.ndarray] = None,
    T_corr: Optional[np.ndarray] = None,
    grasps: Optional[Sequence[Any]] = None,
    tracker: Optional[Object3DTracker] = None,
    seq: Optional[int] = None,
) -> list[dict[str, Any]]:
    """Extract outlier-trimmed, tracked 3D objects + guardrails."""
    occ: np.ndarray = vox["occ"]
    nx, ny, nz = occ.shape
    vs = float(cfg.voxel_size_m)
    x0, y0, z0 = float(cfg.workspace_x_m[0]), float(cfg.workspace_y_m[0]), float(cfg.workspace_z_m[0])

    # Build 2D height map (metres above table) from kept foreground points or occupied voxels.
    fg_keep = vox["fg_keep"]
    pts_w = pts_fg_world[fg_keep] if pts_fg_world.size > 0 and fg_keep.any() else np.zeros((0, 3), dtype=np.float64)
    pts_h = pts_fg_heights[fg_keep] if pts_fg_heights.size > 0 and fg_keep.any() else np.zeros((0,), dtype=np.float64)
    pts_uv = pts_fg_uv_full[fg_keep] if pts_fg_uv_full.size > 0 and fg_keep.any() else np.zeros((0, 2), dtype=np.float32)

    if len(pts_w) > 0:
        pt_ix = np.clip(vox["ix"][fg_keep], 0, nx - 1)
        pt_iy = np.clip(vox["iy"][fg_keep], 0, ny - 1)
    else:
        pt_ix = pt_iy = np.zeros((0,), dtype=np.int32)

    h_xy = np.zeros((nx, ny), dtype=np.float32)
    fg_xy = np.any(occ, axis=2)
    if fg_xy.any():
        # Highest occupied Z center per (ix, iy) guarantees consistency with occ.
        z_idx = np.arange(nz, dtype=np.int32)[None, None, :]
        top_iz = np.max(np.where(occ, z_idx, -1), axis=2)
        h_xy = np.where(top_iz >= 0, np.maximum(0.0, z0 + (top_iz + 1.0) * vs), 0.0).astype(np.float32)
        if len(pts_h) > 0:
            tmp_h = np.zeros((nx, ny), dtype=np.float32)
            np.maximum.at(tmp_h, (pt_ix, pt_iy), np.maximum(0.0, pts_h).astype(np.float32))
            h_xy = np.where(tmp_h > 0.0, tmp_h, h_xy)

    h_xy_mm = h_xy * 1000.0
    rust_on = bool(getattr(cfg, "rust_backend", False))
    raw_blobs_info: list[tuple[np.ndarray, int, bool]] = []
    if rust_on:
        from rust_core import require_rust_live_map  # noqa: PLC0415

        rc_cc = require_rust_live_map().occ_connected_components_stats_core(
            np.ascontiguousarray(occ, dtype=bool),
            int(cfg.object_min_voxels),
        )
        lab_cc = np.asarray(rc_cc["labels"], dtype=np.int32)
        n_vox_arr = np.asarray(rc_cc["n_voxels"], dtype=np.int64)
        for cid_0 in range(len(n_vox_arr)):
            comp = lab_cc == (cid_0 + 1)
            raw_blobs_info.append((comp, int(n_vox_arr[cid_0]), False))
    else:
        n_cc, lab_cc, _, _ = cv2.connectedComponentsWithStats(fg_xy.astype(np.uint8), connectivity=8)
        for cid in range(1, n_cc):
            comp = lab_cc == cid
            nv = int(occ[comp].sum())
            if nv < int(cfg.object_min_voxels):
                continue
            raw_blobs_info.append((comp, nv, False))

    # Build metric summaries for each blob.
    items: list[dict[str, Any]] = []
    masks_xy: list[np.ndarray] = []
    cents_xy: list[tuple[float, float]] = []

    pt_flat_xy = pt_ix * ny + pt_iy if len(pt_ix) > 0 else np.zeros((0,), dtype=np.int32)
    for mask_xy, n_vox, multi_suspect in raw_blobs_info:
        if n_vox < int(cfg.object_min_voxels):
            continue
        blob_flat = np.nonzero(mask_xy.ravel())[0]
        if len(pt_flat_xy) > 0:
            sel_pt = np.isin(pt_flat_xy, blob_flat)
            c_pts = pts_w[sel_pt]
            c_h = pts_h[sel_pt]
            c_uv = pts_uv[sel_pt]
        else:
            c_pts = np.zeros((0, 3), dtype=np.float64)
            c_h = np.zeros((0,), dtype=np.float64)
            c_uv = np.zeros((0, 2), dtype=np.float32)

        if len(c_pts) >= 5:
            top_band = c_h[c_h >= float(np.percentile(c_h, 75))]
            if len(top_band) >= 4:
                keep_top, _ = trim_outliers(top_band, mult=2.5, min_width=max(0.010, vs))
                upper_cap = float(top_band[keep_top].max()) if keep_top.any() else float(c_h.max())
            else:
                upper_cap = float(c_h.max())
            valid_top = c_h <= (upper_cap + 1e-6)
            c_pts_clean = c_pts[valid_top] if int(np.count_nonzero(valid_top)) >= 3 else c_pts
            c_h_clean = c_h[valid_top] if int(np.count_nonzero(valid_top)) >= 3 else c_h
            # Also trim minor XY fringe outliers lightly.
            keep_x, _ = trim_outliers(c_pts_clean[:, 0], mult=3.0, min_width=max(0.020, 2 * vs))
            keep_y, _ = trim_outliers(c_pts_clean[:, 1], mult=3.0, min_width=max(0.020, 2 * vs))
            if int(np.count_nonzero(keep_x & keep_y)) >= 3:
                c_pts_clean = c_pts_clean[keep_x & keep_y]
                c_h_clean = c_h_clean[keep_x & keep_y]
            min_x, min_y = float(c_pts_clean[:, 0].min()), float(c_pts_clean[:, 1].min())
            max_x, max_y = float(c_pts_clean[:, 0].max()), float(c_pts_clean[:, 1].max())
            min_z = float(max(0.0, float(np.percentile(c_h_clean, 2)) - cfg.object_min_height_m))
            max_z = float(max(c_h_clean.max(), min_z + vs))
        elif len(c_pts) > 0:
            min_x, min_y = float(c_pts[:, 0].min()), float(c_pts[:, 1].min())
            max_x, max_y = float(c_pts[:, 0].max()), float(c_pts[:, 1].max())
            min_z = float(max(0.0, c_h.min() - cfg.object_min_height_m))
            max_z = float(max(c_h.max(), min_z + vs))
            c_pts_clean = c_pts
        else:
            ox_b, oy_b, oz_b = np.nonzero(occ & mask_xy[:, :, None])
            min_x, max_x = x0 + float(ox_b.min()) * vs, x0 + float(ox_b.max() + 1) * vs
            min_y, max_y = y0 + float(oy_b.min()) * vs, y0 + float(oy_b.max() + 1) * vs
            min_z, max_z = float(max(0.0, z0 + float(oz_b.min()) * vs)), float(z0 + float(oz_b.max() + 1) * vs)
            c_pts_clean = np.column_stack([
                x0 + (ox_b + 0.5) * vs, y0 + (oy_b + 0.5) * vs, z0 + (oz_b + 0.5) * vs
            ])

        cx = 0.5 * (min_x + max_x)
        cy = 0.5 * (min_y + max_y)
        cz = 0.5 * (min_z + max_z)
        w_m = max(vs, max_x - min_x)
        l_m = max(vs, max_y - min_y)
        h_m = max(vs, max_z)

        top_clipped = bool(len(c_uv) > 0 and float(c_uv[:, 1].min()) <= float(cfg.top_clip_margin_px))
        masks_xy.append(mask_xy)
        cents_xy.append((cx, cy))
        items.append({
            "id": "",
            "confirmed": True,
            "track_id": 0,
            "semantic_label": "",
            "center_xyz_m": [cx, cy, cz],
            "min_xyz_m": [min_x, min_y, min_z],
            "max_xyz_m": [max_x, max_y, max_z],
            "size_wlh_m": [w_m, l_m, h_m],
            "n_voxels": n_vox,
            "multi_suspect": bool(multi_suspect),
            "top_clipped": top_clipped,
            "transparent_suspect": False,
            "ground_cylinder": None,
            "_pts_clean": c_pts_clean,
        })

    # Assign stable tracking IDs (or deterministic single-frame IDs).
    if cfg.track_enabled and tracker is not None:
        tracked = tracker.update(masks_xy, cents_xy, seq=seq)
        for ci, label, tid, confirmed in tracked:
            items[ci]["id"] = label
            items[ci]["track_id"] = tid
            items[ci]["confirmed"] = confirmed
    else:
        order = sorted(range(len(items)), key=lambda i: (-items[i]["n_voxels"], items[i]["center_xyz_m"][0]))
        for idx, oi in enumerate(order, start=1):
            items[oi]["id"] = f"O{idx:02d}"
            items[oi]["track_id"] = idx
            items[oi]["confirmed"] = True

    # Attach optional YOLO semantic label + transparent-object RGB grounding guardrail.
    if grasps and K_full is not None and T_corr is not None:
        cam_xy = T_corr[:2, 3]
        used_grasps: set[int] = set()
        for gi, g in enumerate(grasps):
            cls_name = str(getattr(g, "class_name", "") or "").strip()
            g_pos = getattr(g, "position", None)
            g_bbox = getattr(g, "bbox_xyxy", None)
            g_mask = getattr(g, "mask", None)

            # Determine RGB bottom pixel contact onto tabletop (z = 0).
            p_ground: Optional[np.ndarray] = None
            w_rgb_m = 0.06
            if g_mask is not None and np.asarray(g_mask).any():
                ys_m, xs_m = np.nonzero(np.asarray(g_mask) > 0)
                v_bot = float(np.percentile(ys_m, 98))
                bot_sel = ys_m >= (v_bot - 3.0)
                u_mid = float(np.mean(xs_m[bot_sel]))
                p_ground = _ray_table_ground_point(u_mid, v_bot, K_full, T_corr, 0.0)
                if p_ground is not None:
                    u_l, u_r = float(xs_m[bot_sel].min()), float(xs_m[bot_sel].max())
                    p_l = _ray_table_ground_point(u_l, v_bot, K_full, T_corr, 0.0)
                    p_r = _ray_table_ground_point(u_r, v_bot, K_full, T_corr, 0.0)
                    if p_l is not None and p_r is not None:
                        w_rgb_m = max(0.03, float(np.linalg.norm(p_r[:2] - p_l[:2])))
            elif g_bbox is not None and len(g_bbox) == 4:
                x1, y1, x2, y2 = [float(b) for b in g_bbox]
                u_mid = 0.5 * (x1 + x2)
                p_ground = _ray_table_ground_point(u_mid, y2, K_full, T_corr, 0.0)
                if p_ground is not None:
                    p_l = _ray_table_ground_point(x1, y2, K_full, T_corr, 0.0)
                    p_r = _ray_table_ground_point(x2, y2, K_full, T_corr, 0.0)
                    if p_l is not None and p_r is not None:
                        w_rgb_m = max(0.03, float(np.linalg.norm(p_r[:2] - p_l[:2])))

            g_xy = None
            if g_pos is not None:
                p_b = T_corr[:3, :3] @ np.asarray(g_pos, dtype=np.float64) + T_corr[:3, 3]
                g_xy = p_b[:2]
            elif p_ground is not None:
                g_xy = p_ground[:2]

            if g_xy is None:
                continue

            best_i = -1
            best_d = 0.12
            for ii, it in enumerate(items):
                c_xy = np.asarray(it["center_xyz_m"][:2], dtype=np.float64)
                d_c = float(np.linalg.norm(c_xy - g_xy))
                if d_c < best_d:
                    best_d = d_c
                    best_i = ii

            if best_i >= 0:
                used_grasps.add(gi)
                it = items[best_i]
                if cls_name and not it["semantic_label"]:
                    it["semantic_label"] = cls_name
                if g_bbox is not None and len(g_bbox) == 4 and float(g_bbox[1]) <= float(cfg.top_clip_margin_px):
                    it["top_clipped"] = True
                if p_ground is not None:
                    v_ray = p_ground[:2] - cam_xy
                    norm_ray = float(np.linalg.norm(v_ray))
                    if norm_ray > 1e-4:
                        u_ray = v_ray / norm_ray
                        dist_ground = norm_ray
                        c_pts_clean = it["_pts_clean"]
                        proj_d = (c_pts_clean[:, :2] - cam_xy) @ u_ray
                        dist_depth = float(np.percentile(proj_d, 10))
                        if dist_depth - dist_ground > cfg.transparent_depth_gap_m:
                            it["transparent_suspect"] = True
                            it["ground_cylinder"] = {
                                "cx": float(p_ground[0]),
                                "cy": float(p_ground[1]),
                                "radius_m": float(max(0.025, 0.5 * w_rgb_m)),
                                "height_m": float(max(it["size_wlh_m"][2], 0.18)),
                            }

            elif p_ground is not None:
                # Zero-depth fallback for clear bottle whose depth completely dropped out.
                x0_ws, x1_ws = cfg.workspace_x_m
                y0_ws, y1_ws = cfg.workspace_y_m
                if x0_ws <= p_ground[0] <= x1_ws and y0_ws <= p_ground[1] <= y1_ws:
                    used_grasps.add(gi)
                    rad = float(max(0.028, 0.5 * w_rgb_m))
                    est_h = 0.20 if (g_bbox is not None and g_bbox[1] <= cfg.top_clip_margin_px) else 0.16
                    items.append({
                        "id": f"G{len(used_grasps):02d}",
                        "confirmed": False,
                        "track_id": 0,
                        "semantic_label": cls_name or "transparent",
                        "center_xyz_m": [float(p_ground[0]), float(p_ground[1]), 0.5 * est_h],
                        "min_xyz_m": [float(p_ground[0] - rad), float(p_ground[1] - rad), 0.0],
                        "max_xyz_m": [float(p_ground[0] + rad), float(p_ground[1] + rad), est_h],
                        "size_wlh_m": [2.0 * rad, 2.0 * rad, est_h],
                        "n_voxels": 0,
                        "multi_suspect": False,
                        "top_clipped": bool(g_bbox is not None and g_bbox[1] <= cfg.top_clip_margin_px),
                        "transparent_suspect": True,
                        "ground_cylinder": {
                            "cx": float(p_ground[0]),
                            "cy": float(p_ground[1]),
                            "radius_m": rad,
                            "height_m": est_h,
                        },
                        "_pts_clean": np.zeros((0, 3)),
                    })

    for it in items:
        it.pop("_pts_clean", None)
    items.sort(key=lambda it: it["id"])
    return items


# ---------------------------------------------------------------------------
# Robot kinematic links + Gemini 305 collision box + camera frustum
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# 20261129-02: Scene3DLogger — structured diagnostic recorder (Log/scene3d/)
# ---------------------------------------------------------------------------

class Scene3DLogger:
    """Per-session diagnostic recorder for the 3D scene pipeline.

    Layout under ``<log_dir>/<YYYYMMDD-HHMMSS>/``:
      ``frames.jsonl``     one JSON object per processed frame
      ``keyframes/kf_XXXX/`` ``snapshot.png`` + ``depth_mm.png`` + ``info.json``
      ``summary.json``     session totals written on ``close()``

    All disk I/O happens on the capacity-1 worker thread (never the 500 Hz
    control loop); ``OSError`` is captured into ``warnings`` and the hard
    ``max_keyframes`` cap prevents runaway disk usage.
    """

    def __init__(
        self,
        log_dir: Any,
        *,
        keyframe_interval_s: float = 2.0,
        max_keyframes: int = 60,
    ) -> None:
        self._root = Path(log_dir)
        if not self._root.is_absolute():
            # scene_3d.py lives in utils/ -> parent is the DevArm-Grasp root.
            self._root = Path(__file__).resolve().parents[1] / self._root
        self._interval_s = max(0.2, float(keyframe_interval_s))
        self._max_kf = max(1, int(max_keyframes))
        self._session_dir: Optional[Path] = None
        self._frames_fh: Any = None
        self._frame_count = 0
        self._kf_count = 0
        self._last_kf_mono = 0.0
        self._t0_mono = 0.0
        self._closed = False
        self.warnings: list[str] = []
        self.keyframe_reasons: list[str] = []

    @property
    def active(self) -> bool:
        return self._session_dir is not None and not self._closed

    @property
    def session_dir(self) -> Optional[Path]:
        return self._session_dir

    @property
    def frames_count(self) -> int:
        return self._frame_count

    @property
    def keyframes_count(self) -> int:
        return self._kf_count

    def status_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.active,
            "dir": str(self._session_dir) if self._session_dir is not None else "",
            "frames": int(self._frame_count),
            "keyframes": int(self._kf_count),
            "max_keyframes": int(self._max_kf),
            "warnings": list(self.warnings[-5:]),
        }

    def start(self) -> Optional[Path]:
        """Create ``<log_dir>/<stamp>/`` eagerly so the path is known upfront."""
        if self._session_dir is not None:
            return self._session_dir
        stamp = time.strftime("%Y%m%d-%H%M%S")
        base = self._root / stamp
        n = 1
        while base.exists():
            n += 1
            base = self._root / f"{stamp}_{n:02d}"
        try:
            (base / "keyframes").mkdir(parents=True, exist_ok=True)
            self._frames_fh = open(base / "frames.jsonl", "a", encoding="utf-8")
        except OSError as exc:
            self.warnings.append(f"录包目录创建失败: {exc}")
            return None
        self._session_dir = base
        self._t0_mono = time.monotonic()
        return base

    def record_frame(self, payload: dict[str, Any]) -> bool:
        """Append one JSONL frame record (cheap; called on worker thread)."""
        if self._frames_fh is None:
            return False
        try:
            self._frames_fh.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")
            self._frame_count += 1
            return True
        except (OSError, ValueError) as exc:
            self.warnings.append(f"frames.jsonl 写入失败: {exc}")
            return False

    def flush(self) -> None:
        try:
            if self._frames_fh is not None:
                self._frames_fh.flush()
        except OSError:
            pass

    def maybe_keyframe(
        self,
        color_bgr: Optional[np.ndarray],
        depth_mm: Optional[np.ndarray],
        info: dict[str, Any],
        *,
        force: bool = False,
    ) -> bool:
        """Write ``kf_XXXX/`` on periodic interval, anomaly, or manual force."""
        if self._session_dir is None or self._closed:
            return False
        if self._kf_count >= self._max_kf:
            return False
        now = time.monotonic()
        anomaly = bool(info.get("anomaly"))
        periodic = (now - self._last_kf_mono) >= self._interval_s
        if not (force or anomaly or periodic):
            return False
        reason = str(info.get("reason") or ("anomaly" if anomaly else ("periodic" if periodic else "manual")))
        kf_dir = self._session_dir / "keyframes" / f"kf_{self._kf_count + 1:04d}"
        try:
            kf_dir.mkdir(parents=True, exist_ok=True)
            if color_bgr is not None:
                cv2.imwrite(str(kf_dir / "snapshot.png"), color_bgr)
            if depth_mm is not None:
                cv2.imwrite(str(kf_dir / "depth_mm.png"), depth_mm)
            kf_info = dict(info)
            kf_info["reason"] = reason
            kf_info["seq"] = int(info.get("seq", self._frame_count))
            (kf_dir / "info.json").write_text(
                json.dumps(kf_info, ensure_ascii=False, indent=2, default=str),
                encoding="utf-8",
            )
        except OSError as exc:
            self.warnings.append(f"关键帧写盘失败: {exc}")
            return False
        self._kf_count += 1
        self._last_kf_mono = now
        self.keyframe_reasons.append(reason)
        return True

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._frames_fh is not None:
                self._frames_fh.flush()
                self._frames_fh.close()
        except OSError:
            pass
        self._frames_fh = None
        if self._session_dir is not None:
            summary = {
                "session_dir": str(self._session_dir),
                "frames": int(self._frame_count),
                "keyframes": int(self._kf_count),
                "keyframe_reasons": list(self.keyframe_reasons),
                "duration_s": round(time.monotonic() - self._t0_mono, 2) if self._t0_mono else 0.0,
                "warnings": list(self.warnings),
            }
            try:
                (self._session_dir / "summary.json").write_text(
                    json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
                )
            except OSError as exc:
                self.warnings.append(f"summary.json 写盘失败: {exc}")


# ---------------------------------------------------------------------------
