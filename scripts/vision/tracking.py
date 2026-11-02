"""Temporal association so instance numbers (W01, G01) stay stable across
frames. Greedy mask-IoU + centroid-distance matching; ids are never reused
within a run and tracks survive a few missed frames."""
from __future__ import annotations

import numpy as np


class Tracker:
    def __init__(self, prefix: str, iou_thr: float = 0.25,
                 max_centroid_frac: float = 0.12, max_missed: int = 8):
        self.prefix = prefix
        self.iou_thr = iou_thr
        self.max_centroid_frac = max_centroid_frac
        self.max_missed = max_missed
        self.next_id = 1
        self.tracks: dict = {}          # id -> {mask, centroid, missed, label}
        self._frames: list = []         # last confirm_m DISTINCT analysed seqs

    def _centroid(self, mask) -> tuple:
        ys, xs = np.nonzero(mask)
        if not len(xs):
            return (0.0, 0.0)
        return (float(xs.mean()), float(ys.mean()))

    def update(self, masks: list, shape, seq=None,
               confirm_m=6, confirm_n=4, preconfirm=()):
        """Match new masks to tracks.

        Returns (confirmed_rows, tentative_rows) — both lists of
        (index_into_masks, label_or_None, track_id). A track earns a label
        only after matching in confirm_n of the last confirm_m ANALYSED
        frames (self._frames — the distinct seqs update() has seen, NOT
        seq arithmetic: capture seqs can jump by several between analysed
        frames); until then it is tentative (grey ghost, unselectable).
        A call whose seq is already in the window is a REPEAT of an
        analysed frame: it neither adds hits nor ages unmatched tracks.
        seq=None (manual add_at / preconfirm) touches neither the window
        nor track ageing. A confirmed track that drops past max_missed is
        deleted — a reappearing object starts over as tentative, never
        inherits."""
        new_frame = seq is not None and seq not in self._frames
        if new_frame:
            self._frames.append(seq)
            self._frames = self._frames[-confirm_m:]
        h, w = shape
        max_dist = self.max_centroid_frac * float(np.hypot(w, h))
        cents = [self._centroid(m) for m in masks]
        pairs = []  # (iou, track_id, cand_idx)
        for tid, tr in self.tracks.items():
            for ci, m in enumerate(masks):
                inter = np.logical_and(tr["mask"], m).sum()
                if inter == 0:
                    continue
                iou = inter / np.logical_or(tr["mask"], m).sum()
                dist = float(np.hypot(tr["centroid"][0] - cents[ci][0],
                                      tr["centroid"][1] - cents[ci][1]))
                if iou >= self.iou_thr or dist <= max_dist:
                    pairs.append((float(iou) + (1.0 - dist / max_dist) * 0.01,
                                  tid, ci))
        pairs.sort(reverse=True)
        used_t, used_c, assign = set(), set(), {}
        for score, tid, ci in pairs:
            if tid in used_t or ci in used_c:
                continue
            used_t.add(tid)
            used_c.add(ci)
            assign[ci] = tid
        confirmed, tentative = [], []
        for ci, m in enumerate(masks):
            tid = assign.get(ci)
            tr = self.tracks.get(tid)
            if tr is None:
                tid = self.next_id
                self.next_id += 1
                tr = {"mask": None, "centroid": None, "missed": 0,
                      "hits": [], "confirmed": False}
                self.tracks[tid] = tr
            tr["mask"], tr["centroid"], tr["missed"] = m, cents[ci], 0
            # hits count analysed frames the track matched in: only a new
            # window frame adds one, and only seqs still in the window
            # count toward confirmation
            if new_frame:
                tr["hits"].append(seq)
                tr["hits"] = [s for s in tr["hits"] if s in self._frames]
            if ci in preconfirm:
                tr["confirmed"] = True       # explicit user pick
            if (not tr["confirmed"]
                    and sum(1 for s in tr["hits"] if s in self._frames)
                    >= confirm_n):
                tr["confirmed"] = True
            if tr["confirmed"]:
                tr["label"] = f"{self.prefix}{tid:02d}"
                confirmed.append((ci, tr["label"], tid))
            else:
                tentative.append((ci, None, tid))
        # only a NEW analysed frame ages tracks: a repeat seq or a manual
        # (seq=None) update must not make the others look like they missed
        if new_frame:
            seen = {t for _, _, t in confirmed + tentative}
            for tid in list(self.tracks):
                tr = self.tracks[tid]
                tr["hits"] = [s for s in tr["hits"] if s in self._frames]
                if tr["missed"] != 0 or tid not in seen:
                    tr["missed"] += 1
                    if tr["missed"] > self.max_missed:
                        del self.tracks[tid]
        return confirmed, tentative

    def drop(self, track_id: int):
        self.tracks.pop(track_id, None)
