"""Table plane fitting and above-table candidate extraction (stage 1, RGB-D).

The plane is only ever fitted inside the user-controllable table ROI — the
largest plane in view is NOT assumed to be the table (walls and object faces
can be bigger). When the fit is untrustworthy, ok=False and the caller shows
"桌面未确定" and must not emit heights.
"""
from __future__ import annotations

import cv2
import numpy as np

from .config import CandidateCfg, TableCfg
from .depth_metrics import mad_sigma, points_mm, rays, signed_height_mm, valid_mask
from .scene import Candidate, PlaneState


def plane_angle_deg(a: PlaneState, b: PlaneState) -> float:
    """Angle between two unit normals, in degrees."""
    na, nb = np.asarray(a.n, np.float64), np.asarray(b.n, np.float64)
    denom = float(np.linalg.norm(na) * np.linalg.norm(nb))
    if denom < 1e-9:
        return 180.0
    c = float(np.clip(float(na @ nb) / denom, -1.0, 1.0))
    return float(np.degrees(np.arccos(c)))


def plane_change_notes(prev: PlaneState | None, new: PlaneState, cfg: TableCfg) -> list[str]:
    """Describe a wrist move that invalidates the previous table. The caller
    must keep using `new` — this never returns the old plane."""
    if prev is None or not prev.ok:
        return []
    if not new.ok:
        return [f"上一桌面平面作废: {new.reason}"]
    ang = plane_angle_deg(prev, new)
    off = abs(float(new.d) - float(prev.d))
    if ang >= float(cfg.motion_normal_deg) or off >= float(cfg.motion_offset_mm):
        return [f"视角变化，桌面已重新拟合（法向差 {ang:.1f}°，平面偏移 {off:.0f} mm），旧平面作废"]
    return []


def rect_mask(shape, rect) -> np.ndarray:
    m = np.zeros(shape, bool)
    if rect is None:
        return m
    x, y, w, h = rect
    x, y = max(0, int(x)), max(0, int(y))
    m[y:y + int(h), x:x + int(w)] = True
    return m


def _ransac(pts: np.ndarray, tol: float, trials: int, rng):
    """Largest consensus plane. Returns (inlier_mask, n, d) or None."""
    best, best_n, best_d, best_count = None, None, 0.0, 0
    n_pts = len(pts)
    for _ in range(trials):
        a, b, c = pts[rng.choice(n_pts, 3, replace=False)]
        n = np.cross(b - a, c - a)
        norm = np.linalg.norm(n)
        if norm < 1e-6:
            continue
        n = n / norm
        d = -float(n @ a)
        inl = np.abs(pts @ n + d) < tol
        count = int(inl.sum())
        if count > best_count:
            best, best_n, best_d, best_count = inl, n, d, count
    if best is None:
        return None
    # SVD refine on inliers; orient so the camera side reads positive height.
    inl = pts[best]
    centre = inl.mean(axis=0)
    n = np.linalg.svd(inl - centre, full_matrices=False)[2][-1]
    d = -float(n @ centre)
    if d < 0:
        n, d = -n, -d
    return best, n, d


def _sample_idx(count: int, cap: int, rng) -> np.ndarray:
    return rng.choice(count, size=min(cap, count), replace=False)


def fit_table(mm, valid, k, roi_mask, clean_mask, cfg: TableCfg, rng) -> PlaneState:
    """Fit the table inside roi_mask. clean_mask (optional) restricts the fit
    to pixels the user marked as bare table. Returns ok=False with a reason
    whenever the plane is untrustworthy."""
    if k is None:
        return PlaneState(False, "缺少相机内参")
    sel = valid & roi_mask & (mm < cfg.max_depth_mm)
    fit_sel = sel & clean_mask if clean_mask is not None and clean_mask.any() else sel
    vs, us = np.nonzero(fit_sel)
    if us.size < cfg.min_points:
        return PlaneState(False, f"桌面区域有效点不足 {us.size}<{cfg.min_points}")
    pick = _sample_idx(us.size, cfg.ransac_samples, rng)
    rx, ry, _ = rays(mm.shape, k)
    z = mm[vs[pick], us[pick]].astype(np.float64)
    pts = np.stack((rx[vs[pick], us[pick]] * z, ry[vs[pick], us[pick]] * z, z), axis=1)

    out = _ransac(pts, cfg.inlier_tol_mm, cfg.ransac_trials, rng)
    if out is None:
        return PlaneState(False, "RANSAC 未找到平面")
    _, n, d = out

    if cfg.refit_exclude_objects and clean_mask is None:
        # Second pass: drop pixels that sit clearly above the first plane
        # (objects) so the table is fitted to the surface, not its contents.
        h1 = pts @ n + d
        keep = h1 < cfg.inlier_tol_mm * 2
        if int(keep.sum()) >= cfg.min_points // 2:
            out2 = _ransac(pts[keep], cfg.inlier_tol_mm, cfg.ransac_trials, rng)
            if out2 is not None:
                _, n, d = out2

    resid = np.abs(pts @ n + d)
    inl = resid < cfg.inlier_tol_mm
    _, sigma = mad_sigma(resid[inl] if inl.any() else resid)
    ratio = float(inl.mean())
    n_in = int(inl.sum())
    if ratio < cfg.min_inlier_ratio:
        return PlaneState(False, f"内点占比过低 {ratio:.2f}<{cfg.min_inlier_ratio}",
                          n=n, d=d, resid_sigma_mm=sigma, inlier_ratio=ratio, n_inliers=n_in)
    if sigma > cfg.max_sigma_mm:
        return PlaneState(False, f"残差噪声过大 σ={sigma:.1f}mm",
                          n=n, d=d, resid_sigma_mm=sigma, inlier_ratio=ratio, n_inliers=n_in)
    return PlaneState(True, "", n=n, d=d, resid_sigma_mm=sigma,
                      inlier_ratio=ratio, n_inliers=n_in)


def _peaks(height: np.ndarray, mask: np.ndarray, min_dist: int, min_h: float) -> np.ndarray:
    """Local maxima of the height map inside mask. The height map is blurred
    first so stereo noise does not fragment a flat top into many "peaks".
    Returns marker labels image (int32, 0 background, 1..N peaks)."""
    h = np.where(mask, height, np.nan).astype(np.float32)
    h_filled = np.where(np.isnan(h), -1e9, h)
    h_blur = cv2.GaussianBlur(h_filled, (9, 9), 0)
    fp = max(3, int(min_dist) | 1)
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (fp, fp))
    dil = cv2.dilate(h_blur, kern)
    is_peak = mask & (h_blur == dil) & (h_blur > min_h)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(
        is_peak.astype(np.uint8), connectivity=8)
    out = np.zeros(mask.shape, np.int32)
    idx = 1
    for i in range(1, n):
        comp = lab == i
        if stats[i, cv2.CC_STAT_AREA] >= 4:
            out[comp] = idx
            idx += 1
    return out


def _height_modes(h_vals: np.ndarray, min_gap_mm: float) -> int:
    """Count distinct height bands inside a component. Two flat-topped
    objects pressed together give a bimodal height histogram even when
    spatial peak-finding sees only the taller top."""
    h = h_vals[np.isfinite(h_vals)]
    if h.size < 20 or h.max() - h.min() < 3:
        return 1
    n_bins = min(40, max(6, int((h.max() - h.min()) // 5)))
    hist, _ = np.histogram(h, bins=n_bins)
    sig = hist > 0.08 * h.size
    gap_bins = max(1, int(min_gap_mm // 5))
    modes, in_run, gap = 0, False, 0
    for s in sig:
        if s:
            if not in_run:
                modes += 1
                in_run = True
            gap = 0
        elif in_run:
            gap += 1
            if gap > gap_bins:
                in_run = False
    return modes


def _watershed_split(rgb, height, comp, markers, min_area):
    """Split one component by watershed on the height map. Returns list of
    sub-masks, or [] if the split is not trustworthy."""
    ys, xs = np.nonzero(comp)
    if not len(ys):
        return []
    x0, x1 = xs.min(), xs.max() + 1
    y0, y1 = ys.min(), ys.max() + 1
    sub_h = np.where(comp[y0:y1, x0:x1], height[y0:y1, x0:x1], np.nan)
    lo = np.nanmin(sub_h) if np.isfinite(sub_h).any() else 0.0
    img8 = np.clip((np.nan_to_num(sub_h, nan=lo) - lo), 0, 255).astype(np.uint8)
    img3 = cv2.cvtColor(img8, cv2.COLOR_GRAY2BGR)
    mk = np.zeros(img8.shape, np.int32)
    mksub = markers[y0:y1, x0:x1]
    mk[mksub > 0] = mksub[mksub > 0]
    n_mark = int(mk.max())
    if n_mark < 2:
        return []
    cv2.watershed(img3, mk)
    parts = []
    for i in range(1, n_mark + 1):
        part = np.zeros(comp.shape, bool)
        part[y0:y1, x0:x1] = mk == i
        if int(part.sum()) < min_area:
            return []          # a degenerate lobe -> do not pretend we split
        parts.append(part)
    return parts if len(parts) >= 2 else []


def _contour(mask: np.ndarray) -> np.ndarray:
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return np.zeros((0, 1, 2), np.int32)
    return max(cnts, key=cv2.contourArea).astype(np.int32)


def _to_candidate(mask, cfg: CandidateCfg, height) -> Candidate:
    x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
    interior = mask
    if cfg.erode_iter > 0 and cfg.erode_px > 0:
        kern = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * cfg.erode_px + 1, 2 * cfg.erode_px + 1))
        interior = cv2.erode(mask.astype(np.uint8), kern,
                             iterations=cfg.erode_iter).astype(bool)
    vals = height[mask]
    peak = float(np.nanpercentile(vals, 95)) if np.isfinite(vals).any() else float("nan")
    return Candidate(mask=mask, contour=_contour(mask), bbox=(x, y, w, h),
                     interior=interior, peak_h_mm=peak)


def extract_candidates(mm, valid, k, plane: PlaneState, roi_mask,
                       cfg: CandidateCfg, rgb=None, rejects=None,
                       keep_mask=None):
    """Candidate objects = valid points inside the ROI standing more than the
    adaptive threshold above the fitted plane. Returns (candidates, height_map,
    obj_union, thr_mm). Empty list when the plane is untrustworthy.

    rejects: optional dict filled with WHERE candidates were dropped, so the
    operator can tune the actual bottleneck instead of guessing:
      'above_height_mask'   pixels that looked like object before morphology
      'lost_by_open'        components erased by the opening kernel (thin!)
      'below_min_area'      components surviving morphology but too small
      'below_min_area_far'  small components too far for the area rule
      'below_thin_area'     erased components under their applicable
                            (far-relaxed) thin-salvage floor
      'thin_recovered'      thin/far components salvaged as uncertain
    """
    if not plane.ok or k is None:
        return [], None, np.zeros(mm.shape, bool), float("nan")
    if rejects is not None:
        for key in ('above_height_mask', 'lost_by_open', 'below_min_area',
                    'below_min_area_far', 'below_thin_area', 'thin_recovered'):
            rejects.setdefault(key, 0)
    height = signed_height_mm(mm, k, plane)
    thr = max(cfg.height_min_mm, cfg.resid_mult * plane.resid_sigma_mm)
    obj_raw = valid & roi_mask & np.isfinite(height) & (height > thr) \
        & (height < cfg.max_height_mm)
    if keep_mask is not None:
        # P2: pixels matching the empty-table reference stay background —
        # power strips/cables/base were 'there all along', not objects
        same = obj_raw & ~keep_mask
        obj_raw = obj_raw & keep_mask
        if rejects is not None:
            rejects['ref_unchanged'] = rejects.get('ref_unchanged', 0) \
                + int(same.sum())
    if rejects is not None:
        rejects['above_height_mask'] = int(obj_raw.sum())
    obj = obj_raw
    pre_open = obj.copy()
    if cfg.open_px > 0:
        kx = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg.open_px,) * 2)
        obj = cv2.morphologyEx(obj.astype(np.uint8), cv2.MORPH_OPEN, kx).astype(bool)
    if cfg.close_px > 0:
        kx = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg.close_px,) * 2)
        obj = cv2.morphologyEx(obj.astype(np.uint8), cv2.MORPH_CLOSE, kx).astype(bool) \
            & roi_mask & valid

    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        obj.astype(np.uint8), connectivity=8)
    # pre-open component labels let far relax judge the ORIGINAL size —
    # the open kernel shrinks far/thin objects before the area check
    n_pre, labels_pre, stats_pre, _ = cv2.connectedComponentsWithStats(
        pre_open.astype(np.uint8), connectivity=8)
    cands = []
    far_d = float(getattr(cfg, 'far_depth_mm', 1e9))
    far_f = float(getattr(cfg, 'far_area_factor', 1.0))
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < cfg.min_area_px:
            # far objects legitimately subtend few pixels — relax by depth.
            # Use the PRE-OPEN component's area: opening already ate pixels.
            comp = labels == i
            med_z = float(np.median(mm[comp][valid[comp]])) \
                if (valid[comp]).any() else 0.0
            orig_area = area
            if n_pre > 1:
                ids, counts = np.unique(labels_pre[comp],
                                        return_counts=True)
                pid = int(ids[np.argmax(counts)])
                if pid != 0:
                    orig_area = max(orig_area,
                                    int((labels_pre == pid).sum()))
            if med_z > far_d and orig_area >= cfg.min_area_px * far_f:
                cand = _to_candidate(comp, cfg, height)
                cand.uncertain = True
                cands.append(cand)
            elif rejects is not None:
                rejects['below_min_area_far' if med_z > far_d
                        else 'below_min_area'] += 1
            continue
        comp = labels == i
        markers = _peaks(height, comp, cfg.split_min_peak_dist_px,
                         cfg.split_min_peak_h_mm)
        parts = []
        if markers.max() >= 2 and cfg.watershed_enable:
            parts = _watershed_split(rgb, height, comp, markers, cfg.min_area_px)
        if len(parts) >= 2:
            for part in parts:
                cands.append(_to_candidate(part, cfg, height))
        else:
            cand = _to_candidate(comp, cfg, height)
            modes = _height_modes(height[comp], cfg.split_min_peak_h_mm)
            cand.suspected_multi = markers.max() >= 2 or modes >= 2
            cands.append(cand)

    # thin/far salvage: the opening kernel deletes thin objects entirely —
    # recover components it erased if they still look like objects
    thin_min = int(getattr(cfg, 'thin_area_px', 0))
    if thin_min > 0 and cfg.open_px > 0:
        erased = pre_open & ~obj
        n2, lab2, st2, _ = cv2.connectedComponentsWithStats(
            erased.astype(np.uint8), connectivity=8)
        kept = 0
        for i in range(1, n2):
            area = st2[i, cv2.CC_STAT_AREA]
            comp = lab2 == i
            # far relax also applies to erased pieces — a far object the
            # open kernel deleted is the very thing this channel is for.
            # Judge it against its APPLICABLE floor: relaxed by far_f past
            # far_depth_mm, the same rule the main-area path uses —
            # checking thin_min first made the relax dead code
            med_z = float(np.median(mm[comp][valid[comp]])) \
                if (valid[comp]).any() else 0.0
            eff_min = thin_min * (far_f if med_z > far_d else 1.0)
            if area < eff_min:
                # under its own floor — before this counter these vanished
                # silently, leaving nothing to tune thin_area_px by
                if rejects is not None:
                    rejects['below_thin_area'] += 1
                continue
            if rejects is not None:
                rejects['lost_by_open'] += 1
            vals = height[comp]
            if not np.isfinite(vals).any() or \
                    float(np.nanpercentile(vals, 90)) < thr:
                continue
            # Fragments that only barely clear the height gate are stereo
            # speckle the open kernel broke up, not a thin part.
            margin = float(getattr(cfg, 'speckle_margin_mm', 0.0))
            if margin > 0 and float(np.nanpercentile(vals, 90)) < thr + margin:
                continue
            if kept >= int(getattr(cfg, 'thin_max_add', 8)):
                continue
            cand = _to_candidate(comp & valid & roi_mask, cfg, height)
            if not cand.mask.any():
                continue
            # dedup: an erased piece is usually the FRINGE of a surviving
            # candidate — inside a dilated neighbour it is not a new object
            dup = False
            for c in cands:
                dil = cv2.dilate(c.mask.astype(np.uint8),
                                 np.ones((cfg.open_px * 2 + 1,) * 2,
                                         np.uint8)).astype(bool)
                if int(np.logical_and(cand.mask, dil).sum()) \
                        > 0.5 * cand.mask.sum():
                    dup = True
                    break
            if dup:
                continue
            cand.uncertain = True
            cand.source = 'depth-thin'
            cands.append(cand)
            kept += 1
            if rejects is not None:
                rejects['lost_by_open'] -= 1
                rejects['thin_recovered'] += 1

    union = np.zeros(mm.shape, bool)
    for c in cands:
        union |= c.mask
    return cands, height, union, thr


def table_extent(inlier, close_px=7):
    """Connected 'is-table' region: close small gaps, fill holes (objects sit
    on the table as holes), then keep the LARGEST component. Not a convex
    hull — the table is concave when the base or gripper occludes it."""
    if inlier is None or not inlier.any():
        return None
    m = inlier.astype(np.uint8)
    if close_px > 1:
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                         (close_px, close_px))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kern)
    # fill holes: pad so the corner seed is ALWAYS background, flood it —
    # pixels still 0 afterwards were enclosed by the table (object prints)
    h, w = m.shape
    ff = np.zeros((h + 2, w + 2), np.uint8)
    ff[1:-1, 1:-1] = m
    flood = np.zeros((h + 4, w + 4), np.uint8)
    cv2.floodFill(ff, flood, (0, 0), 2)     # exterior bg → 2
    m = (ff[1:-1, 1:-1] != 2).astype(np.uint8)   # table or enclosed hole
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n < 2:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return lab == i


def flying_pixels(mm, valid, ks=5, abs_mm=15.0, rel=0.04):
    """Mixed-foreground/background 'flying pixels': 5x5 depth range larger
    than max(abs_mm, rel*z). Excluded from candidate extraction only — the
    raw metric depth used for measurements is untouched."""
    if mm is None:
        return None
    big = np.where(valid & np.isfinite(mm), mm, -1e9).astype(np.float32)
    small = np.where(valid & np.isfinite(mm), mm, 1e9).astype(np.float32)
    kern = cv2.getStructuringElement(cv2.MORPH_RECT, (ks, ks))
    span = cv2.dilate(big, kern) - cv2.erode(small, kern)
    thr = np.maximum(abs_mm, rel * np.where(np.isfinite(mm), mm, 0))
    return valid & (span > thr)


def support_ratio(mask, inlier, valid, ring_px=8):
    """Fraction of the ring around a candidate that is table inlier —
    things floating off the table (chair seats, floor) fail this."""
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                     (ring_px * 2 + 1, ring_px * 2 + 1))
    ring = cv2.dilate(mask.astype(np.uint8), kern).astype(bool) & ~mask
    denom = int((ring & valid).sum())
    if denom < 10:
        return 0.0
    return float((ring & inlier & valid).sum()) / denom


def self_mask_flood(rgb, cfg, rows=4, color_tol=14.0, max_frac=0.30,
                    min_seed_frac=0.04):
    """Gripper/bracket mask by colour floods from the frame edges.

    The wrist camera is rigid-mounted to the gripper, but WHICH edge the
    gripper enters from depends on the wrist pose — it can touch the
    bottom, left or right edge. Seed all three edge bands, cluster their
    Lab colours, and flood EACH significant cluster independently; a
    cluster whose flood escapes `max_frac` of the frame is the scene
    background (table/curtain), not the arm, and is skipped.

    A held object stops a flood at its colour boundary — near depth is
    never consulted. Returns a bool mask (True = robot itself), or None
    when nothing usable was found."""
    if rgb is None:
        return None
    h, w = rgb.shape[:2]
    r = max(1, min(rows, h // 4))
    c = max(1, min(rows, w // 4))
    lab = cv2.cvtColor(rgb, cv2.COLOR_BGR2LAB).astype(np.float32)
    band_mask = np.zeros((h, w), bool)
    band_mask[-r:, :] = True            # bottom
    band_mask[:, :c] = True             # left
    band_mask[:, -c:] = True            # right
    band = lab[band_mask]
    q = (band // np.array([24.0, 16.0, 16.0])).astype(np.int32)
    keys, counts = np.unique(q, axis=0, return_counts=True)
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    out = np.zeros((h, w), bool)
    for key, cnt in zip(keys, counts):
        if cnt < min_seed_frac * band.shape[0]:
            continue
        members = np.all(q == key, axis=1)
        centre = np.median(band[members], axis=0)
        similar = (np.linalg.norm(lab - centre[None, None, :], axis=2)
                   < color_tol).astype(np.uint8)
        seed = np.zeros((h, w), np.uint8)
        seed[band_mask] = members.astype(np.uint8)
        seed &= similar
        if not seed.any():
            continue
        prev = np.zeros_like(seed)
        for _ in range(40):
            grown = cv2.dilate(seed, kern) & similar
            if np.array_equal(grown, prev):
                seed = grown
                break
            prev, seed = seed, grown
        m = seed.astype(bool)
        if m.sum() > max_frac * h * w:
            continue                      # this 'colour' IS the scene
        out |= m
    return out if out.any() else None
