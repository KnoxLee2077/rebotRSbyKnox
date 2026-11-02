"""Independent 2-D candidates on the Insta360 global view (stage 1, no model).

The global camera has NO real depth, so results here are boxes/contours only
— never distances. Ids (G01…) live in a separate tracker: nothing here ever
claims a global object is the same thing as a wrist object.
"""
from __future__ import annotations

import cv2
import numpy as np

from .config import GlobalCfg
from .scene import GlobalObject
from .table_segmentation import _contour, rect_mask
from .tracking import Tracker


def estimate_table_lab(frame, roi_mask, lab=None):
    """Dominant Lab colour inside the ROI = the table surface estimate.

    `lab` is an optional precomputed float32 Lab image (callers that
    already converted the frame pass it in instead of converting twice).
    The dominant bin is found by a flat histogram: 8-bit Lab quantised to
    L//16, a//8, b//8 -> key = q0*1024 + q1*32 + q2 (np.argmax picks the
    lowest key on ties, matching np.unique's lexicographic order exactly).
    """
    if lab is None:
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
    sel = lab[roi_mask]
    if len(sel) < 500:
        return None
    q = (sel // np.array([16.0, 8.0, 8.0])).astype(np.int32)
    key = q[:, 0] * 1024 + q[:, 1] * 32 + q[:, 2]
    counts = np.bincount(key, minlength=16384)
    top = int(np.argmax(counts))
    m = key == top
    return np.median(sel[m], axis=0)


def rim_fraction(mask, roi_mask, band_px) -> float:
    """Share of `mask` that sits in the ROI's border band.

    A search region smaller than the band is not treated as all-rim, or a
    tight ROI would reject every object."""
    area = int(np.asarray(mask).sum())
    if area == 0 or roi_mask is None or not np.any(roi_mask):
        return 0.0
    band = max(1, int(band_px))
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (band * 2 + 1,) * 2)
    inner = cv2.erode(roi_mask.astype(np.uint8), kern).astype(bool)
    if int(inner.sum()) < 0.5 * int(np.asarray(roi_mask).sum()):
        return 0.0
    rim = np.asarray(roi_mask).astype(bool) & ~inner
    return float((np.asarray(mask).astype(bool) & rim).sum()) / area


def lab_object_components(frame, roi_mask, table_lab, color_diff_min,
                          open_px, min_area, max_area_frac,
                          height=None, valid=None, height_min=8.0,
                          edge_band_px=8, edge_touch_frac=0.35, lab=None):
    """RGB channel candidate components (mask list). No depth needed —
    thin/depth-holed objects appear here even when depth misses them.
    The table itself and tiny noise are rejected; callers merge/track.

    When a height map is available, pixels that are measured and still on
    the table (shadows, stains, gripper shade) are removed before the
    connected-component step. Components that live mostly on the ROI rim
    (curtain edge, frame border) are dropped unless they are actually
    raised off the table."""
    if table_lab is None or not roi_mask.any():
        return []
    if lab is None:
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
    diff = np.linalg.norm(lab - table_lab[None, None, :], axis=2)
    cand = roi_mask & (diff > color_diff_min)
    if height is not None and valid is not None:
        on_table = (np.asarray(valid).astype(bool)
                    & np.isfinite(height)
                    & (height < float(height_min)))
        cand &= ~on_table
    kx = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(1, int(open_px)),) * 2)
    cand = cv2.morphologyEx(cand.astype(np.uint8),
                            cv2.MORPH_OPEN, kx).astype(bool)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        cand.astype(np.uint8), connectivity=8)
    roi_area = max(1, int(roi_mask.sum()))
    out = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area or area > max_area_frac * roi_area:
            continue
        comp = labels == i
        if rim_fraction(comp, roi_mask, edge_band_px) >= float(edge_touch_frac):
            raised = 0
            if height is not None and valid is not None:
                raised = int((comp & np.asarray(valid).astype(bool)
                              & np.isfinite(height)
                              & (height >= float(height_min))).sum())
            if raised < 0.25 * area:
                continue
        out.append(comp)
    return out


class GlobalScanner:
    def __init__(self, cfg: GlobalCfg):
        self.cfg = cfg
        self.roi = None              # x, y, w, h  (set by user drag or default)
        self.roi_poly_mask = None    # polygon search mask overrides rect
        self.tracker = Tracker("G", cfg.iou_thr, 0.15, cfg.max_missed_frames)
        self.last_scan = 0.0
        self.table_lab = None
        self.table_lab_taught = None  # ctrl+click overrides the estimate
        self.suppressed: list = []   # bboxes the operator removed (until rescan)

    def _table_colour(self, frame, roi_mask, lab=None):
        """Dominant Lab colour inside the ROI = the table surface. The ROI
        border band is NOT assumed to be table — in a cluttered scene it can
        be curtain or arm. Draw the ROI tight on the desk, or ctrl+click the
        bare table to teach the colour explicitly."""
        if self.table_lab_taught is not None:
            return self.table_lab_taught
        return estimate_table_lab(frame, roi_mask, lab=lab)

    def teach_colour(self, frame, u, v):
        """Operator teaches the table colour by ctrl+clicking bare table."""
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
        patch = lab[max(0, v - 5):v + 6, max(0, u - 5):u + 6]
        if patch.size == 0:
            return None
        self.table_lab_taught = np.median(patch.reshape(-1, 3), axis=0)
        return self.table_lab_taught

    def scan(self, frame, now) -> list[GlobalObject]:
        """Low-frequency rescan: pixels whose Lab differs from the table
        colour inside the ROI -> CC -> filtered candidates."""
        self.last_scan = now
        if self.roi is None and self.roi_poly_mask is None:
            return []
        roi_mask = self.roi_poly_mask if self.roi_poly_mask is not None \
            else rect_mask(frame.shape[:2], self.roi)
        if not roi_mask.any():
            return []
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
        table_lab = self._table_colour(frame, roi_mask, lab=lab)
        if table_lab is None:
            return []
        self.table_lab = table_lab
        diff = np.linalg.norm(lab - table_lab[None, None, :], axis=2)
        cand = roi_mask & (diff > self.cfg.color_diff_min)
        kx = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                       (self.cfg.open_px,) * 2)
        cand = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_OPEN, kx).astype(bool)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(
            cand.astype(np.uint8), connectivity=8)
        roi_area = max(1, int(roi_mask.sum()))
        min_area = max(200, int(self.cfg.min_area_frac * roi_area))
        boxes, masks = [], []
        for i in range(1, n):
            area = int(stats[i, cv2.CC_STAT_AREA])
            x, y, w, h = (int(stats[i, j]) for j in
                          (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP,
                           cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT))
            if area < min_area:
                continue
            if area > 0.6 * roi_area:
                continue  # the table itself, not an object on it
            comp = labels == i
            # Curtain fringe and ROI-border texture: most of the blob is the
            # search rim. Interior objects that merely touch the rim stay.
            if rim_fraction(comp, roi_mask, self.cfg.border_band_px) >= float(
                    getattr(self.cfg, 'edge_touch_frac', 0.45)):
                continue
            if self._nested(comp, (x, y, w, h), boxes):
                continue  # near-duplicate nested mask
            if self._suppressed((x, y, w, h)):
                continue
            boxes.append((x, y, w, h))
            masks.append(comp)
        # colour table-extent: candidates must sit ON the table-coloured
        # region (chairs/floor/base at the edges are colour-different too,
        # but they are not INSIDE it)
        from vision.table_segmentation import table_extent as _extent
        tab_inlier = roi_mask & (diff <= self.cfg.color_diff_min)
        ext = _extent(tab_inlier, 7)
        if ext is not None and masks:
            kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
            kept_b, kept_m = [], []
            for (x, y, w, h), m in zip(boxes, masks):
                inside = float((m & ext).sum()) / max(int(m.sum()), 1)
                ring = cv2.dilate(m.astype(np.uint8), kern).astype(bool) & ~m
                ring_ratio = float((ring & tab_inlier).sum()) / \
                    max(int(ring.sum()), 1)
                if inside < 0.3 or ring_ratio < 0.5:
                    continue
                kept_b.append((x, y, w, h))
                kept_m.append(m)
            boxes, masks = kept_b, kept_m
        # temporal confirmation: same M/N rule as the wrist — tentative
        # masks stay ghosts until a track earns its label over distinct
        # scan seqs (noise can't burn G numbers either)
        self._seq = getattr(self, '_seq', 0) + 1
        conf, tent = self.tracker.update(
            masks, frame.shape[:2], seq=self._seq,
            confirm_m=getattr(self.cfg, 'confirm_m', 6),
            confirm_n=getattr(self.cfg, 'confirm_n', 4))
        out = []
        for ci, label, tid in conf:
            out.append((ci, label, tid, boxes[ci], masks[ci]))
        return self._wrap(out, diff)

    def _nested(self, mask, box, kept_boxes):
        x, y, w, h = box
        for kx0, ky0, kw, kh in kept_boxes:
            if x >= kx0 and y >= ky0 and x + w <= kx0 + kw and y + h <= ky0 + kh:
                return True
        return False

    def _suppressed(self, box):
        x, y, w, h = box
        for sx, sy, sw, sh in self.suppressed:
            ix0, iy0 = max(x, sx), max(y, sy)
            ix1, iy1 = min(x + w, sx + sw), min(y + h, sy + sh)
            if ix1 > ix0 and iy1 > iy0:
                inter = (ix1 - ix0) * (iy1 - iy0)
                if inter > 0.5 * min(w * h, sw * sh):
                    return True
        return False

    def _wrap(self, rows, diff):
        out = []
        for ci, label, tid, box, mask in rows:
            x, y, w, h = box
            if self.roi_poly_mask is not None:
                # polygon ROI: touching the polygon edge = incomplete contour
                edge = self.roi_poly_mask ^ cv2.erode(
                    self.roi_poly_mask.astype(np.uint8),
                    np.ones((5, 5), np.uint8)).astype(bool)
                edge_touch = bool((mask & edge).any())
            else:
                edge_touch = (x <= self.roi[0] + 2 or y <= self.roi[1] + 2
                              or x + w >= self.roi[0] + self.roi[2] - 2
                              or y + h >= self.roi[1] + self.roi[3] - 2)
            weak = float(np.median(diff[mask])) < self.cfg.color_diff_min * 1.3
            out.append(GlobalObject(label=label, track_id=tid, mask=mask,
                                    contour=_contour(mask), bbox=box,
                                    uncertain=edge_touch or weak))
        return out

    def add_at(self, frame, u, v):
        """Click correction: grow a region from the clicked pixel by Lab
        distance to the table colour; uncertain if there is nothing to grab.
        Obeys the search ROI and suppressed boxes like auto-detection —
        a manual add never bypasses exclusion zones."""
        if self.roi_poly_mask is not None:
            if not self.roi_poly_mask[v, u]:
                return None              # outside search / inside exclusion
        elif self.roi is not None:
            x, y, w, h = self.roi
            if not (x <= u < x + w and y <= v < y + h):
                return None
        if self._suppressed((u, v, 1, 1)):
            return None                  # inside a suppressed region
        if self.table_lab is None:
            self.scan(frame, self.last_scan or 0)
        if self.table_lab is None:
            return None
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
        seed = lab[v, u]
        diff_seed = np.linalg.norm(lab - seed[None, None, :], axis=2)
        region = diff_seed < self.cfg.color_diff_min
        kx = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        region = cv2.morphologyEx(region.astype(np.uint8), cv2.MORPH_CLOSE, kx)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(region, 8)
        lab_id = labels[v, u]
        uncertain = False
        if lab_id == 0 or stats[lab_id, cv2.CC_STAT_AREA] < 100:
            # nothing distinctive here: keep an honest small uncertain box
            mask = np.zeros(frame.shape[:2], bool)
            mask[max(0, v - 20):v + 20, max(0, u - 20):u + 20] = True
            box = (max(0, u - 20), max(0, v - 20), 40, 40)
            uncertain = True
        else:
            mask = labels == lab_id
            x, y, w, h = (int(stats[lab_id, j]) for j in
                          (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP,
                           cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT))
            box = (x, y, w, h)
        if self.roi_poly_mask is not None:
            mask &= self.roi_poly_mask   # clip to search minus exclusions
        elif self.roi is not None:
            mask &= rect_mask(mask.shape, self.roi)
        if not mask.any():
            return None
        # manual add preconfirms — the user's click IS the evidence
        rows, _ = self.tracker.update([mask], frame.shape[:2],
                                      preconfirm={0})
        _, label, tid = rows[0]
        return GlobalObject(label=label, track_id=tid, mask=mask,
                            contour=_contour(mask), bbox=box, uncertain=uncertain)

    def remove_at(self, u, v) -> bool:
        """Suppress the object containing (u, v); its box stays suppressed
        across rescans until ROI or table colour is relearned."""
        for tid, tr in list(self.tracker.tracks.items()):
            if tr["mask"] is not None and tr["mask"][v, u]:
                x, y, w, h = cv2.boundingRect(tr["mask"].astype(np.uint8))
                self.suppressed.append((x, y, w, h))
                self.tracker.drop(tid)
                return True
        return False
