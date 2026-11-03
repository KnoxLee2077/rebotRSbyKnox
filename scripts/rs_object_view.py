#!/usr/bin/env python3
"""reBot RS object view: multi-object segmentation on the three-camera layout.

Top row: wrist RGB + aligned depth with per-instance masks, contours, boxes
and stable labels (W01...). Bottom: Insta360 global view with independent
2-D objects (G01..., never distances). Vision only — this never touches the
arm. Layout and camera handling mirror rs_three_view.py.

Mouse: drag on a wrist panel = table ROI; Ctrl+drag = clean plane-fit region;
drag on global panel = global ROI; click = select object / probe point;
Shift+click wrist = force-add candidate at pixel; 'x' = remove selected.
Keys: o objects-only depth, m depth/height, e edges, b blend, a rescan global,
r reset ROIs, s save replay bundle, q/Esc quit.
Enter / Space / Ctrl+C latch the same camera-window stop event as
rs_three_view (health file only — this program does not drive motors).
`--replay DIR` reruns the saved bundle without opening a camera.
"""
import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
import threading
import time
from typing import NamedTuple
from types import SimpleNamespace

os.environ['QT_AUTO_SCREEN_SCALE_FACTOR'] = '0'
os.environ['QT_ENABLE_HIGHDPI_SCALING'] = '0'
os.environ['QT_SCALE_FACTOR'] = '1'
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rs_cam_view as depth_view                       # shared capture helpers
from rs_three_view import GlobalCamera, tile, find_insta  # reuse, no copy

from vision.config import load_config
from vision.scene import (FramePacket, Instance, InstanceMetrics, SceneResult,
                          result_validity, view_moved)
from vision.table_segmentation import (extract_candidates, fit_table,
                                       plane_change_notes, rect_mask,
                                       self_mask_flood, _contour)
from vision.depth_metrics import (measure_instance, rays, restore_mask,
                                  signed_height_mm)
from vision.table_segmentation import (table_extent, flying_pixels,
                                       support_ratio)
from vision.selfref import (self_calib_acc, finish_self_mask,
                            save_self_mask, load_self_mask,
                            save_ref, load_ref,
                            RefRecorder, ref_invalid, changed_by_ref)
from vision.association import AssocStore
from vision.roi import PolygonRoi, RoiSet, rect_to_polygon
from vision.selection import TargetLock
from vision.tracking import Tracker
from vision.global_objects import GlobalScanner
from vision.instance_segmenter import RefinerHandle, build_refiner
from vision.capture import WristCapture

PALETTE = [(60, 160, 255), (80, 220, 100), (255, 120, 60), (200, 100, 255),
           (60, 220, 220), (255, 170, 40), (140, 140, 255), (100, 255, 170)]
G_COLOUR = (60, 200, 255)
MASK_ALPHA = 0.3


class UiState:
    """Cross-thread UI/scene state: ROIs, suppressed and manually added masks."""
    def __init__(self, cfg, shape):
        self.lock = threading.RLock()   # re-entrant: nested handlers
        # (mouse→select→record) must not deadlock on a plain Lock
        self.cfg = cfg
        self.set_shape(shape)

    def set_shape(self, shape):
        with self.lock:
            self.h, self.w = shape
            self.table_roi = self._frac(self.cfg.table.roi_default)
            self.clean_roi = self._frac(self.cfg.table.clean_roi_default)
            self.global_roi = None
            self.suppressed = []          # list of full-frame bool masks
            self.pending_add = []         # (u, v) points to force-add
            self.selected = None          # instance label
            self.probe = None             # (u, v)
            # versioned polygon ROIs; rect drag paths stay the fast path
            self.wrist_rois = RoiSet('wrist', (self.w, self.h))
            self.wrist_rois.search = PolygonRoi(
                'search', rect_to_polygon(self.table_roi), 'search') \
                if self.table_roi else None
            self.wrist_rois.clean = PolygonRoi(
                'clean', rect_to_polygon(self.clean_roi), 'clean') \
                if self.clean_roi else None
            sc = self.cfg.selection
            stale = self.cfg.inference.stale_ms
            self.lock_w = TargetLock(sc.stable_frames, sc.lost_frames,
                                     sc.ambig_iou, sc.size_jump,
                                     max_age_ms=stale)
            self.lock_g = TargetLock(sc.stable_frames, sc.lost_frames,
                                     sc.ambig_iou, sc.size_jump,
                                     depth_capable=False, max_age_ms=stale)
            self.assoc = AssocStore()      # cross-camera link, provenance kept
            self.g_rois = None             # created at first global frame
            # P1/P2 runtime state — filled from disk at startup or by
            # 'K'/'B' recordings
            self.static_self = None        # P1 calibrated self-mask (full-res)
            self.ref = None                # P2 empty-table height reference
            self.show_hidden = False       # 't' reveals filtered candidates

    def g_rois_for(self, shape):
        """Lazy global RoiSet once the real resolution is known."""
        if self.g_rois is None or self.g_rois.resolution != shape[::-1]:
            gr = RoiSet('global', (shape[1], shape[0]))
            d = self.cfg.global_cam.roi_default
            x, y, w, h = d
            gr.search = PolygonRoi(
                'search', rect_to_polygon((int(x * shape[1]),
                                           int(y * shape[0]),
                                           int((w - x) * shape[1]),
                                           int((h - y) * shape[0]))),
                'search')
            self.g_rois = gr
        return self.g_rois

    def invalidate_selections(self, note):
        """ROI/view conditions changed -> selections & associations made under
        the old version are void, exactly as the spec requires."""
        self.wrist_rois.bump()
        self.lock_w.cancel()
        self.lock_g.cancel()
        self.assoc.clear(note)
        self.suppressed = []

    def _frac(self, rect):
        if not rect or len(rect) != 4:
            return None
        x0, y0, x1, y1 = rect
        return (int(x0 * self.w), int(y0 * self.h),
                int((x1 - x0) * self.w), int((y1 - y0) * self.h))

    def snapshot(self):
        with self.lock:
            # legacy path compatibility: until a polygon is edited (version>0)
            # the rect table_roi remains the effective search region — tests
            # and --roi flag set it directly and must keep working
            if self.wrist_rois.version == 0:
                self.wrist_rois.search = (
                    PolygonRoi('search', rect_to_polygon(self.table_roi),
                               'search') if self.table_roi else None)
                self.wrist_rois.clean = (
                    PolygonRoi('clean', rect_to_polygon(self.clean_roi),
                               'clean') if self.clean_roi else None)
            snap = SimpleNamespace(
                table_roi=self.table_roi, clean_roi=self.clean_roi,
                suppressed=list(self.suppressed),
                pending_add=list(self.pending_add),
                selected=self.selected,
                roi_mask=self.wrist_rois.search_mask((self.h, self.w)),
                clean_mask=self.wrist_rois.clean_mask((self.h, self.w)),
                rois=self.wrist_rois,
                roi_version=self.wrist_rois.version,
                static_self=self.static_self,
                ref=self.ref)
            self.pending_add.clear()
            return snap


class GlobalScanWorker(threading.Thread):
    """Global-camera scan fully off the UI thread.

    Guarantees the spec requires:
      - UI NEVER waits on the scanner: submit() only overwrites a mailbox
        (frame + immutable ROI snapshot versioned together); manual ops
        (add_at/teach/suppress) are queued messages, drained between scans
      - the scanner object itself is owned exclusively by this thread
      - only the newest work item lives; stale frames/ops are never queued
      - results publish atomically (list+scan_seq+roi_version together)
    """
    def __init__(self, cfg):
        super().__init__(daemon=True, name="global-scan")
        self.cfg = cfg
        self.stop_event = threading.Event()
        self._mail = None                      # (frame, roi_mask, roi_ver)
        self._mail_lock = threading.Lock()
        self._ops = []                         # deferred callables(scanner)
        self._wake = threading.Event()
        self._result_lock = threading.Lock()
        # ONE published snapshot: objects, seq, ROI version and the scanned
        # frame's capture time are written and read under the same lock —
        # a UI read can never pair old objects with a newer timestamp.
        self.latest = GlobalSnap([], 0, -1, 0.0)
        self.latest_t = 0.0                    # scan finish time (monotonic)
        self.hz = 0.0
        self.last_ms = 0.0
        self.scan_seq = 0
        self.scanner = None                    # created inside run(): owned
        self._cfg = cfg.global_cam

    def submit(self, frame, roi_mask=None, roi_version=0, t_capture=None):
        """Non-blocking: newest frame+ROI snapshot wins; old work dropped."""
        with self._mail_lock:
            self._mail = (frame, roi_mask, roi_version, t_capture)
        self._wake.set()

    def op(self, fn):
        """Queue a manual op callable(scanner); returns immediately. The op
        runs inside the worker between scans — the UI never blocks on it."""
        with self._mail_lock:
            self._ops.append(fn)
        self._wake.set()

    def result(self) -> 'GlobalSnap':
        """The latest published scan as one consistent snapshot — objects,
        seq, ROI version and capture time always come from the SAME
        publication, never mixed across two lock windows."""
        with self._result_lock:
            return self.latest

    def run(self):
        scanner = GlobalScanner(self._cfg)
        self.scanner = scanner
        count, tick = 0, time.monotonic()
        while not self.stop_event.is_set():
            self._wake.wait(0.2)
            self._wake.clear()
            with self._mail_lock:
                mail, self._mail = self._mail, None
                ops, self._ops = self._ops, []
            now = time.monotonic()
            # deferred UI ops run between scans — never while scanning
            for fn in ops:
                try:
                    fn(scanner)
                except Exception as exc:
                    print(f'[vision] global op failed: {exc}', flush=True)
            if mail is None:
                continue
            frame, roi_mask, roi_ver, t_cap = mail
            if now - scanner.last_scan < self._cfg.rescan_every_s:
                continue                     # low-frequency by design
            scanner.roi_poly_mask = roi_mask
            t0 = time.monotonic()
            objs = scanner.scan(frame, now)
            self.last_ms = (time.monotonic() - t0) * 1000
            with self._result_lock:
                self.scan_seq += 1
                self.latest = GlobalSnap(list(objs), self.scan_seq,
                                         roi_ver, t_cap or 0.0)
                self.latest_t = time.monotonic()
            count += 1
            if now - tick >= 1.0:
                self.hz = count / (now - tick)
                count, tick = 0, now


class GlobalSnap(NamedTuple):
    """One published global scan — the UI may only ever consume these
    fields TOGETHER. Splitting them across reads was the stale-frame bug:
    old boxes paired with a newer timestamp looked fresh."""
    objects: list            # GlobalObject list from ONE publication
    scan_seq: int            # published result seq (0 = never scanned)
    roi_version: int         # ROI set version the scan ran under (-1 none)
    t_capture: float         # capture time of the scanned frame (monotonic)


def global_validity(now, gts, gerr, camera_on, snap: GlobalSnap,
                    current_roi_version, detect_on, *,
                    stale_ms, stream_stale_ms) -> tuple[bool, str, float]:
    """The ONE global-side validity rule shared by display, clicks, lock
    updates and saved bundles — mirrors result_validity() on the wrist.

    A stream that keeps flowing while the scanner stops publishing does
    NOT keep old boxes alive: the check looks at the result's own
    capture time, not just the newest frame's. The click deadline is the
    EARLIER of the stream-stale deadline and the result-stale deadline.
    """
    stream_deadline = (gts + stream_stale_ms / 1000.0
                       if gts else 0.0)
    result_deadline = (snap.t_capture + stale_ms / 1000.0
                       if snap.scan_seq > 0 else 0.0)
    reason = ('capture_error' if camera_on and gerr is not None
              else 'no_capture' if not camera_on
              else 'stream_stale'
              if not gts
              or (now - gts) * 1000.0 > stream_stale_ms
              else 'no_result'
              if detect_on and snap.scan_seq == 0
              else 'result_stale'
              if snap.scan_seq > 0
              and (now - snap.t_capture) * 1000.0 > stale_ms
              else 'roi_version'
              if (current_roi_version is not None
                  and snap.roi_version != current_roi_version)
              else '')
    if reason:
        return False, reason, 0.0
    until = (min(stream_deadline, result_deadline)
             if snap.scan_seq > 0 else stream_deadline)
    return True, '', until


class _NullGlobal:
    """Detection OFF: same API, does nothing — the Insta360 video path is
    untouched, but no colour scan, tracker or association ever runs."""
    hz = last_ms = 0.0
    scan_seq = 0
    scanner = None
    def submit(self, *a, **k): pass
    def op(self, fn): pass
    def result(self) -> 'GlobalSnap': return GlobalSnap([], 0, -1, 0.0)
    def stop(self): pass


class InferWorker(threading.Thread):
    """Consumes the newest FramePacket only — the mailbox holds at most one
    pending frame so old work never queues up."""
    def __init__(self, cfg, state, refiner):
        super().__init__(daemon=True, name="vision-infer")
        self.cfg, self.state, self.refiner = cfg, state, refiner
        self.stop_event = threading.Event()
        self._mail = None
        self._mail_lock = threading.Lock()
        self._wake = threading.Event()
        self._result_lock = threading.Lock()
        self.latest: SceneResult | None = None
        self.hz = 0.0
        self._last_seq = 0
        self.rng = np.random.default_rng(0)
        self.tracker = Tracker("W", cfg.tracking.iou_thr,
                               cfg.tracking.max_centroid_frac,
                               cfg.tracking.max_missed_frames)
        self.prev_plane = None
        self.ref_rec = None              # RefRecorder while 'B' collects
        self.ref_path = None             # wrist_ref.npz when set by main
        self.calib_active = False        # 'K' starts the union accumulator
        self.calib = None
        self.calib_n = 0
        self.on_self_calib = None        # cb(mask) → save + state update

    def _active_refiner(self):
        ref = self.refiner
        return ref.current() if hasattr(ref, "current") else ref

    def submit(self, pkt: FramePacket):
        with self._mail_lock:
            self._mail = pkt            # replace: only the newest is kept
        self._wake.set()

    def result(self) -> SceneResult | None:
        with self._result_lock:
            return self.latest

    def run(self):
        count, tick = 0, time.monotonic()
        while not self.stop_event.is_set():
            self._wake.wait(0.5)
            self._wake.clear()
            with self._mail_lock:
                pkt, self._mail = self._mail, None
            if pkt is None or pkt.seq <= self._last_seq:
                continue
            if pkt.seq % max(1, self.cfg.inference.every_n_frames) != 0:
                continue
            self._last_seq = pkt.seq
            try:
                res = self.process(pkt)
            except Exception as exc:
                res = SceneResult(pkt.seq, pkt.t_capture, time.monotonic(),
                                  pkt.rgb, pkt.mm, pkt.mm_view, pkt.valid,
                                  pkt.k, plane=_bad_plane(str(exc)),
                                  height_map=None, obj_mask=None,
                                  warnings=[f"推理异常: {exc}"])
            with self._result_lock:
                self.latest = res
            count += 1
            now = time.monotonic()
            if now - tick >= 1.0:
                self.hz = count / (now - tick)
                count, tick = 0, now

    def process(self, pkt: FramePacket) -> SceneResult:
        st = self.state.snapshot()
        refiner = self._active_refiner()
        mm, valid, k = pkt.mm, pkt.valid, pkt.k
        full_shape = mm.shape
        rgb_w, mm_w, valid_w, (sx, sy) = _inference_view(
            pkt.rgb, mm, valid, self.cfg.inference.scale)
        # 'K' self-calibration: union of near edge-connected pixels across
        # frames — measures the RAW scene, gripper included (by design)
        if self.calib_active:
            self.calib = self_calib_acc(self.calib, mm_w, valid_w,
                                        self.cfg.candidates.self_max_z_mm)
            self.calib_n += 1
            if self.calib_n >= 30:
                m = finish_self_mask(self.calib,
                                     self.cfg.candidates.self_dilate_px)
                cb = self.on_self_calib
                if cb is not None and m is not None:
                    cb(restore_mask(m.astype(np.uint8), full_shape)
                       if m.shape != full_shape else m)
                self.calib_active = False
                self.calib, self.calib_n = None, 0
        # polygon search ROI (search + exclusions + self-zones carved out).
        # A mask that is ALL-False means everything was excluded on purpose —
        # return an empty candidate set, NEVER fall back to a default ROI.
        if st.roi_mask is None:
            roi_full = rect_mask(full_shape, st.table_roi)
            roi_w = rect_mask(mm_w.shape, _scale_rect(st.table_roi, sx, sy))
        else:
            roi_full = st.roi_mask
            roi_w = _resize_bool(st.roi_mask, mm_w.shape)
        # P1: calibrated static self-mask — pixel-exact union of the
        # gripper silhouettes recorded open + closed ('K' to recalibrate).
        static_self_w = None
        if st.static_self is not None:
            static_self_w = _resize_bool(st.static_self, mm_w.shape)
            roi_w = roi_w & ~static_self_w
        # colour flood: optional backup only — highlights make it fragment,
        # so the static mask above does the real work (self_flood=False)
        self_w = None
        if getattr(self.cfg.candidates, 'self_flood', False):
            self_w = self_mask_flood(rgb_w, self.cfg.candidates)
            if self_w is not None:
                roi_w = roi_w & ~self_w
        # No near-depth gate: pixels at ANY depth can form candidates —
        # close parts and objects held between the jaws included. Gripper
        # metal is excluded by IMAGE masks only (calibrated static_self +
        # hand-drawn self_zones), never by distance.
        if not roi_full.any():
            warnings = ['search ROI fully excluded — empty result by design']
            return SceneResult(
                frame_seq=pkt.seq, t_capture=pkt.t_capture,
                t_done=time.monotonic(), rgb=pkt.rgb, mm=mm, mm_view=pkt.mm_view,
                valid=valid, k=k, plane=_bad_plane('no usable ROI'),
                height_map=None, obj_mask=None, instances=[],
                table_roi=st.table_roi, clean_roi=st.clean_roi,
                search_poly=st.rois.search.points if st.rois.search else None,
                exclusion_polys=[e.points for e in st.rois.exclusions],
                self_polys=[s.points for s in st.rois.self_zones],
                roi_version=st.roi_version, warnings=warnings,
                hw_ts_ms=pkt.hw_ts_ms,
                model_versions={"refiner": refiner.name})
        clean = _resize_bool(st.clean_mask, mm_w.shape) \
            if st.clean_mask is not None else None
        plane = fit_table(mm_w, valid_w, k, roi_w, clean, self.cfg.table, self.rng)
        # Always the plane fitted on this frame. A moved wrist must not keep
        # the previous plane; the note only explains that the old one is void.
        warnings = plane_change_notes(self.prev_plane, plane, self.cfg.table)
        self.prev_plane = plane
        # P1: nothing excludes the gripper from the ROI — no calibrated
        # static mask AND no hand-drawn self_zones. Metal IS allowed as a
        # candidate today (held objects must not die by distance), so the
        # only defence is the operator knowing the mask is missing. Say it
        # every frame — a silent gripper candidate looks like a real object.
        if st.static_self is None and not st.rois.self_zones:
            warnings.append('自身掩膜未标定 — 夹爪/腕托可能进候选；'
                            '按 K 标定或画 self_zones')
        # '--sam' asked for instance refinement but the package/process
        # never came up — geometry only. Persistent per-frame warning, not
        # a one-shot startup print, so a saved bundle or a late joiner
        # still sees that refinement never ran.
        ref_state = getattr(self.refiner, 'state', None)
        if ref_state == 'failed':
            warnings.append(
                f"SAM 不可用 ({self.refiner.error}) — 只用几何通道")
        if not plane.ok:
            warnings.append(f"桌面未确定: {plane.reason}")
        # P2: reference frame validity is bound to the plane it was
        # recorded against — moved wrist/table makes the old ref a lie
        ref = st.ref
        if ref is not None and ref_invalid(ref, plane, self.cfg.reference):
            warnings.append('参考帧失效(平面变化) — 按 B 重录')
            ref = None
            with self.state.lock:
                self.state.ref = None
        keep = None
        if ref is not None and plane.ok:
            med, sig = ref['median'], ref['sigma']
            if med.shape != mm_w.shape:       # ref lives at inference scale
                def _rs(a):
                    fin = np.isfinite(a)
                    out = cv2.resize(np.nan_to_num(a), mm_w.shape[::-1],
                                     interpolation=cv2.INTER_LINEAR)
                    keep = cv2.resize(fin.astype(np.uint8),
                                      mm_w.shape[::-1],
                                      interpolation=cv2.INTER_NEAREST) \
                        .astype(bool)
                    out[~keep] = np.nan
                    return out
                ref = {**ref, 'median': _rs(med), 'sigma': _rs(sig)}
            keep = changed_by_ref(
                signed_height_mm(mm_w, k, plane), ref, self.cfg.reference)
        # P-noise: flying pixels never enter candidate extraction (raw mm
        # stays untouched for measurements)
        fly = flying_pixels(mm_w, valid_w,
                            abs_mm=self.cfg.candidates.fly_abs_mm,
                            rel=self.cfg.candidates.fly_rel)
        valid_ext = valid_w & ~fly if fly is not None else valid_w
        # P-extent: only pixels standing ON the fitted table count. Close,
        # fill holes, keep the largest component; a too-small extent means
        # the wrist is not really looking at a table
        extent_w = None
        extent_fail = False
        inlier = None
        if plane.ok:
            h_w = signed_height_mm(mm_w, k, plane)
            inlier = (valid_ext & roi_w & np.isfinite(h_w)
                      & (np.abs(h_w) < self.cfg.table.inlier_tol_mm))
            extent_w = table_extent(inlier,
                                    self.cfg.candidates.extent_close_px)
            frac = (extent_w.sum() / max(int(roi_w.sum()), 1)
                    if extent_w is not None else 0.0)
            if frac < self.cfg.candidates.extent_min_frac:
                warnings.append(
                    f"桌面范围不足 ({frac:.0%} < "
                    f"{self.cfg.candidates.extent_min_frac:.0%}) — "
                    f"不输出候选")
                extent_w = None
                extent_fail = True
        work_cfg = _work_candidate_cfg(self.cfg.candidates, sx, sy)
        rejects = {}
        if fly is not None:
            rejects['flying_px'] = int(fly.sum())
        roi_ext = (roi_w & extent_w) if extent_w is not None \
            else (np.zeros(mm_w.shape, bool) if extent_fail else roi_w)
        cands, height, union, _thr = extract_candidates(
            mm_w, valid_ext, k, plane, roi_ext, work_cfg, rgb_w,
            rejects=rejects, keep_mask=keep)
        # 'B' recording accumulates empty-table heights in the same scale
        if self.ref_rec is not None and plane.ok and height is not None:
            self.ref_rec.add(height, plane)
            if self.ref_rec.done:
                ref_out = self.ref_rec.finish()
                with self.state.lock:
                    self.state.ref = ref_out
                if ref_out is not None and self.ref_path is not None:
                    save_ref(self.ref_path, ref_out)
                    warnings.append(f"参考帧已录+保存 ({self.ref_rec.need} 帧)")
                else:
                    warnings.append(f"参考帧已录 ({self.ref_rec.need} 帧)")
                self.ref_rec = None
        sup_w = [_resize_bool(s, mm_w.shape) for s in st.suppressed]
        cands = [c for c in cands if not _is_suppressed(c, sup_w)]
        # ---- per-candidate gates (inference scale, before refine) -------
        rejected = []                       # (mask, reason) for 'd' overlay
        gated = []
        # z along each pixel's ray where it would hit the fitted table —
        # per-mask 'local table depth'. A candidate whose median z sits far
        # inside it (and clearly above the plane) is held/floating, so the
        # on-table gates must not judge it.
        plane_z_w = _plane_z(mm_w.shape, k, plane)
        for c in cands:
            m = c.mask
            if c.source == 'manual':        # explicit user pick bypasses
                gated.append(c)             # every auto gate
                continue
            held = _held_or_floating(m, mm_w, valid_w, plane_z_w, height,
                                     self.cfg.candidates.held_z_frac,
                                     self.cfg.candidates.held_min_h_mm)
            if extent_w is not None and not held:
                off = float((m & ~extent_w).sum()) / max(int(m.sum()), 1)
                if off > self.cfg.candidates.off_table_frac:
                    rejected.append((m, 'off_table'))
                    rejects['off_table'] = rejects.get('off_table', 0) + 1
                    continue
                sr = support_ratio(m, inlier, valid_ext,
                                   self.cfg.candidates.support_ring_px)
                if sr < self.cfg.candidates.support_min:
                    rejected.append((m, 'not_on_table'))
                    rejects['not_on_table'] = \
                        rejects.get('not_on_table', 0) + 1
                    continue
            if height is not None and _thr == _thr:
                dense = (m & np.isfinite(height) & (height > _thr)).sum()
                if dense < self.cfg.candidates.sparse_ratio * m.sum():
                    rejected.append((m, 'sparse'))
                    rejects['sparse'] = rejects.get('sparse', 0) + 1
                    continue
            zv = mm_w[m & valid_w]
            if zv.size and k is not None and isinstance(k, dict):
                z = float(np.median(zv))
                area_mm2 = int(m.sum()) * z * z / (k['fx'] * k['fy'])
                # close objects are small in mm by nature — the gate only
                # applies beyond the gripper-workspace depth
                if z > self.cfg.candidates.min_object_z_mm and \
                        area_mm2 < self.cfg.candidates.min_area_mm2:
                    rejected.append((m, 'too_small_mm'))
                    rejects['too_small_mm'] = \
                        rejects.get('too_small_mm', 0) + 1
                    continue
            if ref is None and plane.ok and not held:
                edge = (m[0].any() or m[-1].any()
                        or m[:, 0].any() or m[:, -1].any()
                        or st.rois.truncated_by_edge(
                            _resize_bool(m, full_shape)))
                if edge and height is not None:
                    hp = height[m]; hp = hp[np.isfinite(hp)]
                    if hp.size and np.percentile(hp, 90) > \
                            self.cfg.obj_filter.max_object_height_mm:
                        rejected.append((m, 'tall_at_edge'))
                        rejects['tall_at_edge'] = \
                            rejects.get('tall_at_edge', 0) + 1
                        continue
            gated.append(c)
        cands = gated
        # ---------- RGB supplemental channel (independent of depth) ----------
        rc = self.cfg.rgb_scan
        if rc.enable and rgb_w is not None:
            from vision.global_objects import (
                estimate_table_lab, lab_object_components)
            lab_w = cv2.cvtColor(rgb_w, cv2.COLOR_BGR2LAB).astype(np.float32)
            tab_mask = clean if clean is not None else roi_w
            table_lab = estimate_table_lab(rgb_w, tab_mask, lab=lab_w)
            rgb_cands = lab_object_components(
                rgb_w, roi_w, table_lab, rc.color_diff_min, rc.open_px,
                rc.min_area_px, rc.max_area_frac,
                height=height, valid=valid_w,
                height_min=self.cfg.candidates.height_min_mm,
                edge_band_px=rc.edge_band_px,
                edge_touch_frac=rc.edge_touch_frac, lab=lab_w)
            added = 0
            rgb_ghosts = []
            for m2 in rgb_cands:
                if added >= rc.max_count:
                    rejects['rgb_overflow'] = rejects.get('rgb_overflow', 0)+1
                    continue
                # P4 shadow gate: colour-difference mostly luminance means a
                # cast shadow, not an object — drop before it merges with
                # anything else
                px = lab_w[m2]
                d = px - table_lab[None, :]
                dl = np.abs(d[:, 0]).mean()
                dab = np.linalg.norm(d[:, 1:], axis=1).mean()
                if dab < self.cfg.obj_filter.shadow_dab and dl > dab * 1.5:
                    rejects['shadow'] = rejects.get('shadow', 0) + 1
                    continue
                # drop RGB candidates that substantially overlap a depth one
                dup = False
                for c in cands:
                    inter = int(np.logical_and(m2, c.mask).sum())
                    if inter > rc.merge_iou * m2.sum():
                        dup = True
                        break
                if dup:
                    rejects['rgb_merged'] = rejects.get('rgb_merged', 0)+1
                    continue
                # P4: RGB-only candidates are GHOSTS — drawn as 'nd?' dashed
                # grey, never numbered, never displacing depth candidates
                rgb_ghosts.append(m2)
                added += 1
            if added:
                rejects['rgb_added'] = rejects.get('rgb_added', 0) + added
        else:
            rgb_ghosts = []
        for (u0, v0) in st.pending_add:
            u = min(mm_w.shape[1] - 1, int(round(u0 * sx)))
            v = min(mm_w.shape[0] - 1, int(round(v0 * sy)))
            cand = _manual_candidate(mm_w, valid_w, height, plane, roi_w,
                                     (u, v), self.cfg)
            if cand is None:
                warnings.append(f"({u0},{v0}) 不在桌面 ROI 内，未补选")
            elif not _is_suppressed(cand, sup_w):
                cands.append(cand)
        ctx = {"height": height, "seq": pkt.seq, "warnings": warnings,
               "rejects": rejects,
               "table_mask": (valid_w & roi_w & np.isfinite(height)
                              & (np.abs(height) < self.cfg.table.inlier_tol_mm))
               if height is not None else None}
        if cands:
            cands = refiner.refine(rgb_w, cands, ctx)
        if mm_w is not mm:
            for c in cands:
                c.mask = restore_mask(c.mask.astype(np.uint8), full_shape)
            if union is not None and union.shape != full_shape:
                union = restore_mask(union.astype(np.uint8), full_shape)
        for c in cands:
            _refresh_candidate(c, self.cfg.candidates, roi_full)
            # an object cut by the search boundary keeps only a PARTIAL
            # contour — flag it instead of pretending the mask is complete
            c.edge_truncated = st.rois.truncated_by_edge(c.mask)
        cands = [c for c in cands
                 if c.mask.any() and not _is_suppressed(c, st.suppressed)]
        if height is not None and height.shape == full_shape:
            height_full = height
        elif plane.ok and k is not None:
            height_full = signed_height_mm(mm, k, plane)
        else:
            height_full = None
        # P3 physical-size filter in millimetres — pixel rules can't tell a
        # cable from a part; mm dims via median depth can. Hidden by default
        # ('t' toggles), counted in rejects, never silently deleted.
        of_ = self.cfg.obj_filter
        plane_z_f = _plane_z(mm.shape, k, plane)
        for c in cands:
            c.hidden = None
            if c.source == 'manual':
                continue
            zv = mm[c.mask & valid]
            if not zv.size:
                continue
            z = float(np.median(zv))
            x0, y0, bw, bh = c.bbox
            fx = k['fx'] if isinstance(k, dict) and k.get('fx') else None
            fy = k['fy'] if isinstance(k, dict) and k.get('fy') else None
            w_mm = bw * z / fx if fx else 0.
            h_mm = bh * z / fy if fy else 0.
            short, long_ = sorted((w_mm, h_mm))
            held = _held_or_floating(c.mask, mm, valid, plane_z_f,
                                     height_full,
                                     self.cfg.candidates.held_z_frac,
                                     self.cfg.candidates.held_min_h_mm)
            if short < of_.cable_min_w_mm and \
                    long_ / max(short, 1e-6) > of_.cable_aspect:
                c.hidden = 'cable'
            elif long_ > of_.max_edge_mm:
                c.hidden = 'too_large'
            elif height_full is not None and not held:
                hp = height_full[c.mask]
                hp = hp[np.isfinite(hp)]
                if hp.size and np.percentile(hp, 90) > \
                        of_.max_object_height_mm:
                    c.hidden = 'too_large'
            if c.hidden:
                rejects[c.hidden] = rejects.get(c.hidden, 0) + 1
        # Empty updates still age tracks, so a vanished object can expire.
        # tentative tracks (not yet confirmed across distinct frames) never
        # get labels — noise can't burn W numbers
        rows, tentative = self.tracker.update(
            [c.mask for c in cands], full_shape, seq=pkt.seq,
            confirm_m=self.cfg.tracking.confirm_m,
            confirm_n=self.cfg.tracking.confirm_n,
            preconfirm={i for i, c in enumerate(cands)
                       if c.source == 'manual'})
        instances = []
        for ci, label, tid in rows:
            cand = cands[ci]
            # Eroded interior too small to measure honestly (small object —
            # the whole point of the fallback): use the uneroded mask ONCE,
            # status 'degraded', so a small part reports its own depth
            # instead of silently showing N/A. skip_measure stays sacred —
            # a click with no object evidence must not inherit table depth.
            use_int = cand.interior
            degraded = False
            if (not cand.skip_measure
                    and int(cand.interior.sum())
                    < self.cfg.measure.min_interior_px
                    and int(cand.mask.sum())
                    >= self.cfg.measure.min_interior_px):
                use_int = cand.mask
                degraded = True
            metrics = measure_instance(mm, valid, use_int, k,
                                       plane if plane.ok else None,
                                       self.cfg.measure, degraded=degraded)
            instances.append(Instance(label=label, track_id=tid, cand=cand,
                                      metrics=metrics))
        return SceneResult(
            frame_seq=pkt.seq, t_capture=pkt.t_capture,
            t_done=time.monotonic(), rgb=pkt.rgb, mm=mm, mm_view=pkt.mm_view,
            valid=valid, k=k, plane=plane, height_map=height_full, obj_mask=union,
            instances=instances, table_roi=st.table_roi,
            clean_roi=st.clean_roi,
            search_poly=st.rois.search.points if st.rois.search else None,
            exclusion_polys=[e.points for e in st.rois.exclusions],
            self_polys=[s.points for s in st.rois.self_zones],
            roi_version=st.roi_version,
            warnings=warnings, rejects=rejects, hw_ts_ms=pkt.hw_ts_ms,
            auto_self=None if (static_self_w is None and self_w is None)
            else _resize_bool(
                (static_self_w if static_self_w is not None
                 else np.zeros(mm_w.shape, bool)) |
                (self_w if self_w is not None
                 else np.zeros(mm_w.shape, bool)), full_shape),
            rgb_ghosts=[restore_mask(g.astype(np.uint8), full_shape)
                        if g.shape != full_shape else g
                        for g in rgb_ghosts],
            tentative=[restore_mask(cands[ci].mask.astype(np.uint8),
                                    full_shape)
                       if cands[ci].mask.shape != full_shape
                       else cands[ci].mask for ci, _, _ in tentative],
            table_extent=None if extent_w is None
            else _resize_bool(extent_w, full_shape),
            flying=None if fly is None
            else _resize_bool(fly, full_shape),
            rejected=[(restore_mask(m.astype(np.uint8), full_shape)
                       if m.shape != full_shape else m, why)
                      for m, why in rejected],
            model_versions={"refiner": refiner.version, "refiner_name": refiner.name})


def _bad_plane(reason):
    from vision.scene import PlaneState
    return PlaneState(False, reason)


def _plane_z(shape, k, plane):
    """Per-pixel z along each ray where it would meet the fitted plane —
    the 'local table depth' under a mask. None when there is no usable
    plane or no intrinsics."""
    if not plane.ok or not isinstance(k, dict) or not k.get('fx'):
        return None
    n = np.asarray(plane.n, np.float64)
    rx, ry, _ = rays(shape, k)
    den = n[0] * rx + n[1] * ry + n[2]
    return np.where(np.abs(den) > 1e-9, -float(plane.d) / den, np.nan)


def _held_or_floating(m, mm_, valid_, plane_z, height_,
                      z_frac, min_h_mm):
    """A candidate held above the table / floating: median depth clearly
    closer than the table UNDER the mask (z < z_frac * local table z) and
    standing more than min_h_mm above the plane. Judged per mask against
    the LOCAL plane — never by a global distance. Such masks are not
    judged by the on-table gates (support, off-table, height>200mm)."""
    if plane_z is None or height_ is None:
        return False
    sel = m & valid_ & np.isfinite(plane_z)
    if int(sel.sum()) < 8:
        return False
    z_med = float(np.median(mm_[sel]))
    zt_med = float(np.median(plane_z[sel]))
    if not (zt_med > 0.0) or z_med >= z_frac * zt_med:
        return False
    hv = height_[m & np.isfinite(height_)]
    return hv.size > 0 and float(np.median(hv)) > min_h_mm


def _is_suppressed(cand, suppressed) -> bool:
    for sm in suppressed:
        inter = np.logical_and(cand.mask, sm).sum()
        if inter > 0.5 * max(cand.mask.sum(), 1):
            return True
    return False


def _inference_view(rgb, mm, valid, scale):
    """Downscale a frame for segmentation. Depth uses nearest neighbours.
    Returned arrays are the originals when scale is 1, so masks stay aligned."""
    scale = float(scale)
    if not (0 < scale < 0.999):
        return rgb, mm, valid, (1.0, 1.0)
    H, W = mm.shape
    nh = max(1, int(round(H * scale)))
    nw = max(1, int(round(W * scale)))
    rgb_s = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    valid_s = cv2.resize(valid.astype(np.uint8), (nw, nh),
                         interpolation=cv2.INTER_NEAREST).astype(bool)
    mm_s = cv2.resize(mm, (nw, nh), interpolation=cv2.INTER_NEAREST)
    mm_s = np.where(valid_s, mm_s, 0).astype(np.float32)
    return rgb_s, mm_s, valid_s, (nw / W, nh / H)


def _scale_rect(rect, sx, sy):
    if rect is None:
        return None
    x, y, w, h = rect
    return (int(round(x * sx)), int(round(y * sy)),
            max(1, int(round(w * sx))), max(1, int(round(h * sy))))


def _resize_bool(mask, shape):
    if mask.shape == shape:
        return mask
    return cv2.resize(mask.astype(np.uint8), (shape[1], shape[0]),
                      interpolation=cv2.INTER_NEAREST).astype(bool)


def _work_candidate_cfg(cfg, sx, sy):
    """Thresholds are defined at full resolution. Erosion is applied once
    after masks are restored, so the working pass does not erode."""
    if sx == 1.0 and sy == 1.0:
        return replace(cfg, erode_px=0, erode_iter=0)

    def px(value, factor):
        if value <= 0:
            return 0
        return max(1, int(round(value * factor)))

    return replace(
        cfg,
        min_area_px=max(1, int(round(cfg.min_area_px * sx * sy))),
        open_px=px(cfg.open_px, sx),
        close_px=px(cfg.close_px, sy),
        split_min_peak_dist_px=max(3, int(round(cfg.split_min_peak_dist_px * sx))),
        erode_px=0, erode_iter=0)


def _refresh_candidate(cand, cfg, roi_mask):
    """Clip to the full-resolution ROI and erode the measurement interior there."""
    cand.mask &= roi_mask
    if cand.skip_measure:
        cand.interior = np.zeros(roi_mask.shape, bool)
    elif cfg.erode_iter > 0 and cfg.erode_px > 0 and cand.mask.any():
        kern = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * cfg.erode_px + 1, 2 * cfg.erode_px + 1))
        cand.interior = cv2.erode(cand.mask.astype(np.uint8), kern,
                                  iterations=cfg.erode_iter).astype(bool)
        cand.interior &= roi_mask
    else:
        cand.interior = cand.mask.copy()
    if cand.mask.any():
        cand.contour = _contour(cand.mask)
        x, y, w, h = cv2.boundingRect(cand.mask.astype(np.uint8))
        cand.bbox = (x, y, w, h)
    else:
        cand.contour = np.zeros((0, 1, 2), np.int32)
        cand.bbox = (0, 0, 0, 0)


def _largest_cc(seed, min_area):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(seed.astype(np.uint8), 8)
    best, best_area = None, 0
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area > best_area:
            best, best_area = i, area
    if best is None or best_area < min_area:
        return None
    return labels == best


def _uncertain_click(shape, roi_mask, u, v, cfg):
    """A click with no usable object depth. The box is visible, but its
    interior stays empty so the surrounding table depth is not reported."""
    from vision.scene import Candidate
    r = max(8, int(cfg.candidates.manual_box_px))
    mask = np.zeros(shape, bool)
    mask[max(0, v - r):v + r, max(0, u - r):u + r] = True
    mask &= roi_mask
    if not mask.any():
        return None
    x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
    return Candidate(mask=mask, contour=_contour(mask), bbox=(x, y, w, h),
                     interior=np.zeros(shape, bool), source="manual",
                     uncertain=True, skip_measure=True)


def _manual_candidate(mm, valid, height, plane, roi_mask, uv, cfg):
    """Shift+click add. A real above-table component is measured. A thinner
    one is kept but marked uncertain. No usable height becomes an empty
    measurement, never the table depth inside the click box."""
    from vision.table_segmentation import _to_candidate
    u, v = int(uv[0]), int(uv[1])
    H, W = mm.shape
    if not (0 <= v < H and 0 <= u < W) or not roi_mask[v, u]:
        return None
    if not plane.ok or height is None:
        return _uncertain_click(mm.shape, roi_mask, u, v, cfg)
    rad = max(8, int(cfg.candidates.manual_box_px))
    win = np.zeros(mm.shape, bool)
    win[max(0, v - rad):v + rad, max(0, u - rad):u + rad] = True
    base = valid & roi_mask & win & np.isfinite(height)
    comp = _largest_cc(base & (height > cfg.candidates.height_min_mm), 30)
    if comp is not None:
        cand = _to_candidate(comp, cfg.candidates, height)
        cand.source = "manual"
        return cand
    comp = _largest_cc(base & (height > cfg.candidates.manual_min_height_mm), 20)
    if comp is not None:
        cand = _to_candidate(comp, cfg.candidates, height)
        cand.source = "manual"
        cand.uncertain = True
        return cand
    return _uncertain_click(mm.shape, roi_mask, u, v, cfg)


def _rgb_candidate(mask):
    """RGB supplemental channel candidate: 2-D only evidence. It still gets
    measured like any candidate — if valid depth happens to exist inside it
    the metrics fill in; if not, the UI must show 'nd' (no depth) rather
    than borrowing the surrounding table depth."""
    from vision.scene import Candidate
    from vision.table_segmentation import _contour
    m = mask.astype(bool)
    x, y, w, h = cv2.boundingRect(m.astype(np.uint8))
    return Candidate(mask=m, contour=_contour(m), bbox=(x, y, w, h),
                     interior=m, source='rgb')


# ---------------------------------------------------------------- drawing --

def _info_panel(state, res, sel_label, width, min_h=220):
    """Right-sidebar info block: selected target details + reject summary +
    reject-pipeline diagnosis — details live HERE, not on the object."""
    h = max(min_h, 60 + 8 * 20)
    panel = np.full((h, width, 3), 24, np.uint8)
    y = 0

    def line(txt, colour=(220, 220, 220)):
        nonlocal y
        y += 20
        cv2.putText(panel, txt, (8, y), cv2.FONT_HERSHEY_SIMPLEX,
                    .42, colour, 1)
    line('— selected target —', (140, 200, 255))
    inst = None
    if res is not None and sel_label:
        inst = next((i for i in res.instances if i.label == sel_label), None)
    if inst is not None:
        m = inst.metrics
        z = inst.z_text()
        line(f'{inst.label} src={inst.cand.source} '
             f'status={m.status if m else "?"}', (255, 255, 255))
        line(f'Z {z}  H {inst.h_text()}')
        vr = (f'{m.valid_depth_ratio * 100:.0f}%'
              if m else 'N/A')
        line(f'valid-depth {vr}  interior_px '
             f'{m.interior_px if m else 0}  {m.reason if m else ""}')
        pt = m.surface_point_camera_m if m else None
        line('surf_cam ' +
             (f'({pt[0]:+.3f},{pt[1]:+.3f},{pt[2]:+.3f})m' if pt
              else 'N/A (no depth — 2D only)'))
        flags = [f for f, on in (('uncertain', inst.cand.uncertain),
                                 ('truncated', inst.cand.edge_truncated),
                                 ('multi?', inst.cand.suspected_multi),
                                 ('edited', inst.cand.mask_version > 0)) if on]
        if flags:
            line('flags: ' + ' '.join(flags), (80, 160, 255))
    else:
        line('none — click an object', (120, 120, 120))
    lw = state.lock_w
    if lw.record is not None:
        out = lw.output(inst, now=time.monotonic())
        if lw.state == 'expired':
            line('EXPIRED 已过期 — 重新点击确认', (40, 60, 230))
        line(f'lock S{lw.record.selection_id} {lw.state} — {lw.reason[:38]}',
             (140, 220, 140))
        line(f'id={out["identity_valid"]} loc={out["localization_valid"]} '
             f'assoc={out["association_valid"]} exec=false')
    a = state.assoc.current
    if a is not None:
        line(f'assoc {a.status}({a.source})', (140, 220, 140))
    if res is not None and getattr(res, 'rejects', None):
        r = res.rejects
        keep = {k: v for k, v in r.items() if v}
        if keep:
            line('— candidate rejects —', (140, 200, 255))
            for k2, v2 in keep.items():
                line(f'{k2}: {v2}', (180, 180, 180))
    return panel


def _put(img, text, org, scale=0.5, colour=(255, 255, 255), thick=1, bg=True):
    if bg:
        cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thick)


def draw_wrist(rgb, result: SceneResult, selected, stale, banner="",
               disp_w=None, show_hidden=False, diag=False):
    img = rgb.copy()
    # stroke sized for the DISPLAYED panel: ~3px normal / ~5px selected on
    # screen whatever the image→panel scale happens to be
    th = 1
    if disp_w:
        th = max(1, round(3.0 * img.shape[1] / disp_w))
    th_sel = max(th + 1, round(th * 1.7))
    # polygon search ROI in amber; exclusions hatched red; clean ROI cyan
    if getattr(result, 'search_poly', None):
        cv2.polylines(img, [np.asarray(result.search_poly, np.int32)],
                      True, (0, 200, 200), th)
    elif result.table_roi:
        x, y, w, h = result.table_roi
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 200, 200), th)
    for pts in getattr(result, 'exclusion_polys', None) or []:
        p = np.asarray(pts, np.int32)
        cv2.polylines(img, [p], True, (0, 0, 255), th)
    for pts in getattr(result, 'self_polys', None) or []:
        p = np.asarray(pts, np.int32)
        cv2.polylines(img, [p], True, (200, 0, 200), th + 1)  # magenta=arm
    auto = getattr(result, 'auto_self', None)
    if auto is not None and auto.any():
        tint = img.copy()
        tint[auto] = (200, 0, 200)
        cv2.addWeighted(tint, 0.28, img, 0.72, 0, img)
    if result.clean_roi:
        x, y, w, h = result.clean_roi
        cv2.rectangle(img, (x, y), (x + w, y + h), (255, 200, 0), th)
    # P4 rgb-only ghosts + unconfirmed tracks: dashed grey, never numbered
    for g in getattr(result, 'rgb_ghosts', None) or []:
        cnt = _contour(g)
        if cnt.size:
            cv2.drawContours(img, [cnt], -1, (140, 140, 140),
                             max(1, th // 2), cv2.LINE_AA)
        gx, gy, gw, gh = cv2.boundingRect(g.astype(np.uint8))
        cv2.putText(img, 'nd?', (gx, max(12, gy - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, .45, (140, 140, 140), 1)
    for g in getattr(result, 'tentative', None) or []:
        cnt = _contour(g)
        if cnt.size:
            cv2.drawContours(img, [cnt], -1, (150, 150, 150),
                             max(1, th // 2), cv2.LINE_AA)
    if diag:
        ext = getattr(result, 'table_extent', None)
        if ext is not None:
            tint = img.copy()
            tint[ext] = (220, 220, 120)
            cv2.addWeighted(tint, 0.18, img, 0.82, 0, img)
        for m, why in getattr(result, 'rejected', None) or []:
            cnt = _contour(m)
            if cnt.size:
                cv2.drawContours(img, [cnt], -1, (90, 90, 90), th)
            rx, ry, rw, rh = cv2.boundingRect(m.astype(np.uint8))
            cv2.putText(img, why[:8], (rx, max(12, ry - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, .4, (160, 160, 160), 1)
        fly = getattr(result, 'flying', None)
        if fly is not None:
            img[fly] = ((img[fly] * 0.4
                         + np.array([200, 0, 200]) * 0.6)).astype(np.uint8)
    for inst in result.instances:
        if getattr(inst.cand, 'hidden', None) and not show_hidden:
            continue
        c = PALETTE[inst.track_id % len(PALETTE)]
        sel = inst.label == selected
        m = inst.cand.mask
        weak = inst.cand.uncertain or inst.cand.edge_truncated
        alpha = 0.55 if sel else (0.12 if weak else MASK_ALPHA)
        overlay = img.copy()
        overlay[m] = c
        cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
        cv2.drawContours(img, [inst.cand.contour], -1,
                         (255, 160, 0) if weak else c,
                         th_sel if sel else th, cv2.LINE_AA)
        if sel:
            cv2.drawContours(img, [inst.cand.contour], -1,
                             (255, 255, 255), max(1, th // 2))
        x, y, w, h = inst.cand.bbox
        cv2.rectangle(img, (x, y), (x + w, y + h),
                      (255, 160, 0) if weak else c,
                      th_sel if sel else th)
        # label = the short id only; measurement detail lives in the right
        # sidebar. 'nd' = no reliable depth — 2-D identity only.
        label = inst.label
        if not (inst.metrics and inst.metrics.z_mm is not None):
            label += ' nd'
        if weak:
            label += '?'
        if inst.cand.suspected_multi:
            label += '*'
        if inst.cand.source == 'depth-thin':
            # '~' = thin-salvage channel: the opening kernel erased it and
            # it came back as uncertain — visually distinct from a normal
            # connected-component candidate
            label += '~'
        _put(img, label, (x, max(14, y - 5)), 0.5,
             (255, 160, 0) if weak else c, max(1, th // 2))
    note = banner or ("STALE RESULT - not a valid target" if stale else "")
    if not result.plane.ok and not note:
        _put(img, "TABLE NOT FITTED - drag the table ROI on the wrist view",
             (12, 26), 0.6, (0, 80, 255), 2)
    if note:
        _put(img, note, (12, 26), 0.55, (0, 0, 255), 2)
    return img


def draw_depth(result: SceneResult, args_like, mode, objects_only, edges,
               blend_rgb, selected, stale, banner=""):
    plane_arg = None
    if result.plane.ok and result.plane.n is not None:
        # rs_cam_view._render unpacks (n, d). PlaneState is not that tuple.
        plane_arg = (result.plane.n, float(result.plane.d))
    base, _ = depth_view._render(result.mm_view, result.k, args_like, mode,
                                 plane_arg, edges)
    if objects_only:
        union = np.zeros(result.mm.shape, bool)
        for inst in result.instances:
            union |= inst.cand.mask
        dim = (base.astype(np.float32) * 0.15).astype(np.uint8)
        dim[union] = base[union]
        base = dim
    # raw measurement holes stay black: never fill to look like real depth
    base[~result.valid] = 0
    if blend_rgb is not None:
        base = cv2.addWeighted(blend_rgb, 0.4, base, 0.6, 0)
    for inst in result.instances:
        colour = np.array(PALETTE[inst.track_id % len(PALETTE)], np.float32)
        sel = inst.label == selected
        if not sel:
            continue               # non-selected: contour only, no fill
        paint = inst.cand.mask & result.valid
        if paint.any():
            pix = base[paint].astype(np.float32)
            base[paint] = np.clip(pix * 0.45 + colour * 0.55, 0, 255).astype(np.uint8)
    for inst in result.instances:
        c = PALETTE[inst.track_id % len(PALETTE)]
        sel = inst.label == selected
        cv2.drawContours(base, [inst.cand.contour], -1, c, 3 if sel else 1)
        x, y, w, h = inst.cand.bbox
        cv2.rectangle(base, (x, y), (x + w, y + h), c, 2 if sel else 1)
        _put(base, inst.label, (x, max(12, y - 4)), 0.45, c)
    note = banner or ("STALE RESULT - not a valid target" if stale else "")
    if not result.plane.ok and not note:
        _put(base, "TABLE NOT FITTED", (12, 26), 0.6, (0, 80, 255), 2)
    if note:
        _put(base, note, (12, 26), 0.55, (0, 0, 255), 2)
    return base


def draw_global(frame, objects, selected, roi, rois=None):
    img = frame.copy()
    if rois is not None and getattr(rois, 'search', None):
        cv2.polylines(img, [np.asarray(rois.search.points, np.int32)],
                      True, (0, 200, 200), 1)
        for e in rois.exclusions:
            cv2.polylines(img, [np.asarray(e.points, np.int32)],
                          True, (0, 0, 255), 1)
        for s in rois.self_zones:
            cv2.polylines(img, [np.asarray(s.points, np.int32)],
                          True, (200, 0, 200), 2)  # magenta = the arm itself
    elif roi:
        x, y, w, h = roi
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 200, 200), 1)
    for ob in objects:
        if ob.suppressed:
            continue
        c = PALETTE[ob.track_id % len(PALETTE)]
        sel = ob.label == selected
        if ob.mask is not None:
            overlay = img.copy()
            overlay[ob.mask] = c
            cv2.addWeighted(overlay, 0.25, img, 0.75, 0, img)
        cv2.drawContours(img, [ob.contour], -1, c, 2 if sel else 1)
        x, y, w, h = ob.bbox
        cv2.rectangle(img, (x, y), (x + w, y + h), c, 2 if sel else 1)
        tag = ob.label + (" ?" if ob.uncertain else "")
        _put(img, tag, (x, max(16, y - 6)), 0.6, c)
    return img


def save_bundle(root: Path, result: SceneResult, global_frame, g_objects,
                cfg, selected, previews=None, validity=None):
    d = root / time.strftime("objs-%Y%m%d-%H%M%S")
    d.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(d / "rgb.png"), result.rgb)
    np.save(str(d / "depth_mm.npy"), result.mm.astype(np.float32))
    cv2.imwrite(str(d / "valid.png"), result.valid.astype(np.uint8) * 255)
    if previews is not None:
        cv2.imwrite(str(d / "annotated_rgb.png"), previews[0])
        cv2.imwrite(str(d / "annotated_depth.png"), previews[1])
    if global_frame is not None:
        cv2.imwrite(str(d / "global.png"), global_frame)
    insts = []
    for inst in result.instances:
        fname = f"mask_{inst.label}.png"
        cv2.imwrite(str(d / fname), inst.cand.mask.astype(np.uint8) * 255)
        m = inst.metrics
        insts.append({
            "label": inst.label, "bbox": inst.cand.bbox,
            "mask_file": fname, "source": inst.cand.source,
            "suspected_multi": inst.cand.suspected_multi,
            "uncertain": inst.cand.uncertain,
            "sam_failed": inst.cand.sam_failed,
            "graspability": inst.graspability,
            "z_mm": m.z_mm if m else None,
            "height_mm_p90": m.height_mm if m else None,
            "height_stat": f"P{cfg.measure.height_percentile:.0f} of valid "
                           "points above fitted table plane",
            "valid_depth_ratio": m.valid_depth_ratio if m else None,
            "interior_px": m.interior_px if m else None,
            "surface_point_camera_m": m.surface_point_camera_m if m else None,
            "surface_point_meaning": "相机坐标系中的可见表面代表点，不是完整物体中心，也不是已验证抓取点",
            "measure_status": m.status if m else "n/a"})
    meta = {
        "frame_seq": result.frame_seq, "t_capture": result.t_capture,
        "hw_ts_ms": result.hw_ts_ms,
        "t_saved": time.time(), "unit": "mm", "depth_aligned_to": "color",
        "hardware_synchronized_across_cameras": False,
        "intrinsics": result.k,
        "plane": ({"n": result.plane.n.tolist(), "d": result.plane.d,
                   "resid_sigma_mm": result.plane.resid_sigma_mm,
                   "inlier_ratio": result.plane.inlier_ratio}
                  if result.plane.ok else {"ok": False,
                                           "reason": result.plane.reason}),
        "table_roi": result.table_roi, "clean_roi": result.clean_roi,
        "global_roi": None if not g_objects else True,
        "global_objects": [{"label": o.label, "bbox": o.bbox,
                            "uncertain": o.uncertain, "depth": None}
                           for o in g_objects],
        "instances": insts,
        "model_versions": result.model_versions,
        "config_path": cfg.path,
        "validity_at_save": validity,
        "warnings": result.warnings}
    (d / "result.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    return d


# Same key codes rs_three_view already publishes. Handling them here only
# latches the health-file event; it does not enable or move motors.
STOP_KEYS = {13: 'enter', 10: 'enter', 32: 'space', 3: 'ctrl-c'}


def camera_health(now, wrist_t, global_t, pairs, global_error, stop_key, stop_at):
    """Heartbeat rs_prepare.camera_status already reads.

    wrist_t and global_t are capture timestamps. The poll time is only `updated`.
    """
    return {
        'updated': now,
        'global_frame': global_t or 0.0,
        'rgb_depth_frame': wrist_t or 0.0,
        'pairs': pairs,
        'global_error': global_error,
        'stop_key': stop_key,
        'stop_at': stop_at,
    }


def _write_health(path, record):
    pending = Path(path).with_suffix('.pending')
    pending.write_text(json.dumps(record))
    pending.replace(path)


def _open_refiner(cfg):
    if cfg.sam.enabled:
        print('[vision] SAM loading in the background; geometry until it is ready',
              flush=True)
        return RefinerHandle(cfg.sam)
    refiner = build_refiner(cfg.sam)
    print(f'[vision] refiner: {refiner.name} ({refiner.version})', flush=True)
    return refiner


def _wait_refiner(refiner, timeout=90.0):
    """Headless paths can wait. The live window must not call this."""
    if not hasattr(refiner, 'state'):
        return
    t0 = time.monotonic()
    while refiner.state == 'loading' and time.monotonic() - t0 < timeout:
        time.sleep(0.2)
    if refiner.state == 'loading':
        print('[vision] SAM still loading; this pass uses geometry', flush=True)
    elif refiner.state == 'failed':
        print(f'[vision] SAM failed ({refiner.error}); geometry only', flush=True)


REPLAY_REQUIRED = ('rgb.png', 'depth_mm.npy')
REPLAY_OPTIONAL = ('valid.png', 'result.json')


def _check_replay_dir(d: Path):
    """Validate a replay bundle upfront — a clear message per missing file,
    never a bare traceback."""
    if not d.exists():
        raise SystemExit(f'replay dir does not exist: {d}')
    if not d.is_dir():
        raise SystemExit(f'replay path is not a directory: {d}')
    for f in REPLAY_REQUIRED:
        if not (d / f).exists():
            raise SystemExit(f'replay bundle incomplete: missing {f} in {d} '
                             f'(required: {", ".join(REPLAY_REQUIRED)}; '
                             f'optional: {", ".join(REPLAY_OPTIONAL)})')
    missing_opt = [f for f in REPLAY_OPTIONAL if not (d / f).exists()]
    if missing_opt:
        print(f'[replay] note: optional files absent: '
              f'{", ".join(missing_opt)} — defaults will be used', flush=True)


def _run_replay(path, cfg, refiner, args_like, snapshot_dir):
    """Rerun segmentation on a bundle this same view saved. No camera is opened."""
    d = Path(path)
    _check_replay_dir(d)
    print(f'[replay] OFFLINE replay of {d} — no cameras opened', flush=True)
    rgb = cv2.imread(str(d / 'rgb.png'), cv2.IMREAD_COLOR)
    if rgb is None:
        raise SystemExit(f'cannot decode {d / "rgb.png"} (corrupt file?)')
    mm = np.load(str(d / 'depth_mm.npy'))
    mm = np.asarray(mm, np.float32)
    if mm.shape != rgb.shape[:2]:
        raise SystemExit('replay rgb and depth shapes differ; depth was not resized')
    valid_path = d / 'valid.png'
    if valid_path.exists():
        valid = cv2.imread(str(valid_path), cv2.IMREAD_GRAYSCALE) > 0
        if valid.shape != mm.shape:
            raise SystemExit('replay valid-mask shape does not match depth')
    else:
        from vision.depth_metrics import valid_mask
        valid = valid_mask(mm)
    meta = {}
    meta_path = d / 'result.json'
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
    pkt = FramePacket(int(meta.get('frame_seq') or 1), time.monotonic(),
                      meta.get('hw_ts_ms'), rgb, mm, valid, mm.copy(),
                      meta.get('intrinsics'))
    _wait_refiner(refiner)
    state = UiState(cfg, rgb.shape[:2])
    roi = meta.get('table_roi')
    if isinstance(roi, (list, tuple)) and len(roi) == 4:
        state.table_roi = tuple(int(v) for v in roi)
    clean = meta.get('clean_roi')
    if isinstance(clean, (list, tuple)) and len(clean) == 4:
        state.clean_roi = tuple(int(v) for v in clean)
    res = InferWorker(cfg, state, refiner).process(pkt)
    show_rgb = draw_wrist(res.rgb, res, None, False,
                          banner='OFFLINE REPLAY')
    show_dep = draw_depth(res, args_like, 'depth', False, True, None,
                          None, False, banner='OFFLINE REPLAY')
    cv2.imwrite(str(d / 'replay_rgb.png'), show_rgb)
    cv2.imwrite(str(d / 'replay_depth.png'), show_dep)
    out = save_bundle(Path(snapshot_dir), res, None, [], cfg, None,
                      (show_rgb, show_dep))
    for inst in res.instances:
        print(f'[replay] {inst.label} {inst.cand.bbox} Z {inst.z_text()} '
              f'H {inst.h_text()} uncertain={inst.cand.uncertain} '
              f'suspect={inst.cand.suspected_multi}', flush=True)
    print(f'[replay] plane ok={res.plane.ok} {res.plane.reason} | saved {out}',
          flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--insta-device')
    ap.add_argument('--global-detect', action='store_true',
                    help='enable global-camera colour scanning/tracking '
                         '(default OFF: video preview only)')
    ap.add_argument('--config', help='vision_objects.yaml path')
    ap.add_argument('--sam', action='store_true', help='enable SAM refinement')
    ap.add_argument('--panel-width', type=int, default=640,
                    help='half of the main column width (main = 2x)')
    ap.add_argument('--near', type=float)
    ap.add_argument('--far', type=float)
    ap.add_argument('--raw', action='store_true', help='display raw depth too')
    ap.add_argument('--health-file', type=Path,
                    help='fresh-frame timestamps for the motor supervisor')
    ap.add_argument('--snapshot-dir',
                    default=str(Path.home() / 'Pictures' / 'rebot-cameras'))
    ap.add_argument('--once', metavar='PREFIX',
                    help='headless: one aligned frame + one inference, save '
                         'PREFIX_* and a replay bundle, then exit')
    ap.add_argument('--replay', type=Path,
                    help='rerun a saved bundle (rgb.png, depth_mm.npy, valid.png) '
                         'without opening a camera')
    ap.add_argument('--roi', help='table ROI x,y,w,h in wrist pixels')
    ap.add_argument('--clean-roi', help='clean plane-fit region x,y,w,h')
    ap.add_argument('--global-roi', help='global view ROI x,y,w,h')
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.sam:
        cfg.sam.enabled = True
    if args.near:
        cfg.camera.near_mm = args.near
    if args.far:
        cfg.camera.far_mm = args.far
    if args.raw:
        cfg.camera.display_filters = False
    if cfg.camera.far_mm <= cfg.camera.near_mm:
        ap.error('require far > near')
    args_like = SimpleNamespace(near=cfg.camera.near_mm, far=cfg.camera.far_mm)

    refiner = _open_refiner(cfg)
    if args.replay:
        try:
            _run_replay(args.replay, cfg, refiner, args_like, args.snapshot_dir)
        finally:
            refiner.close()
        return

    wrist = WristCapture(use_display_filters=cfg.camera.display_filters)
    wrist.start()
    try:
        camera = GlobalCamera(args.insta_device or find_insta())
        camera.thread.start()
    except Exception as exc:
        camera = None
        print(f"[vision] Insta360 unavailable: {exc}", flush=True)

    state = None
    worker = None
    # global detection is OFF by default: Insta360 stays a live video panel
    # (fps + stream status) unless --global-detect is passed explicitly
    if args.global_detect:
        gwork = GlobalScanWorker(cfg)
        gwork.start()
    else:
        gwork = _NullGlobal()
        print('[vision] global detection OFF (video only) — '
              'enable with --global-detect', flush=True)
    g_roi_cli = tuple(int(v) for v in args.global_roi.split(',')) \
        if args.global_roi else None
    if g_roi_cli:
        gwork.op(lambda s: setattr(s, 'roi', g_roi_cli))
    g_objects, g_selected = [], None
    g_manual = []                 # clicked additions kept between rescans
    g_scan_seq, g_res_roi_ver = 0, -1
    g_snap_t = 0.0                # capture time of the read snapshot
    g_valid_until = 0.0           # monotonic deadline for trusting g stream
    last_g_frame = None
    mode, edges, blend = 'depth', True, False
    objects_only = False

    if args.once:
        pkt = None
        t0 = time.monotonic()
        while time.monotonic() - t0 < 25:
            pkt = wrist.latest()
            if pkt is not None:
                break
            time.sleep(0.3)
        if pkt is None:
            raise SystemExit(f'no wrist frame: {wrist.error}')
        # let auto-exposure / temporal filter settle like rs_cam_view --once
        time.sleep(1.5)
        pkt = wrist.latest() or pkt
        state = UiState(cfg, pkt.rgb.shape[:2])
        if args.roi:
            state.table_roi = tuple(int(v) for v in args.roi.split(','))
        if args.clean_roi:
            state.clean_roi = tuple(int(v) for v in args.clean_roi.split(','))
        worker = InferWorker(cfg, state, refiner)
        _wait_refiner(refiner)
        res = worker.process(pkt)
        gframe, *_ = camera.latest() if camera else (None, 0, 0, None)
        # single-shot path uses a standalone scanner (no worker ownership)
        gsc = GlobalScanner(cfg.global_cam)
        if gframe is not None and gsc.roi is None:
            x, y, w, h = cfg.global_cam.roi_default
            H, W = gframe.shape[:2]
            gsc.roi = (int(x * W), int(y * H), int((w - x) * W),
                       int((h - y) * H))
        g_objs = gsc.scan(gframe, time.monotonic()) \
            if gframe is not None else []
        show_rgb = draw_wrist(res.rgb, res, None, False)
        show_dep = draw_depth(res, args_like, mode, objects_only, edges,
                              None, None, False)
        cv2.imwrite(f'{args.once}_rgb.png', show_rgb)
        cv2.imwrite(f'{args.once}_depth.png', show_dep)
        if gframe is not None:
            cv2.imwrite(f'{args.once}_global.png',
                        draw_global(gframe, g_objs, None, gsc.roi))
        out = save_bundle(Path(args.snapshot_dir), res, gframe, g_objs,
                          cfg, None, (show_rgb, show_dep))
        for inst in res.instances:
            print(f'[once] {inst.label} {inst.cand.bbox} Z {inst.z_text()} '
                  f'H {inst.h_text()} suspect={inst.cand.suspected_multi}',
                  flush=True)
        print(f'[once] plane ok={res.plane.ok} {res.plane.reason} '
              f'sigma={res.plane.resid_sigma_mm:.2f} '
              f'inl={res.plane.inlier_ratio:.2f} | saved {out}', flush=True)
        wrist.close()
        if camera is not None:
            camera.close()
        refiner.close()
        return

    win = 'reBot objects - Wrist RGB + Depth / Global'
    cv2.namedWindow(win, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    mouse = {'down': None, 'flags': 0}
    shown = {'bound': False, 'mm': None, 'k': None, 'res': None}
    stop = {'key': None, 'at': 0.}
    quitting = {'sig': False}
    # Terminal-closed/SIGTERM must END the viewer through the normal finally
    # (unclean exits leave the Orbbec USB session hung) — latch the stop key
    # for the controller AND quit the loop.
    import signal as _sig
    def _sigterm(_n, _f):
        quitting['sig'] = True
        if stop['key'] is None:
            stop['key'] = 'sigterm'
            stop['at'] = time.monotonic()
    _sig.signal(_sig.SIGHUP, _sigterm)
    _sig.signal(_sig.SIGTERM, _sigterm)
    poly_mode = {'wrist': False}
    poly_draft = []
    roi_dir = Path(__file__).resolve().parents[1] / 'config' / 'roi'
    # live-preview vs analysis mode + wrist motion detection: while the arm
    # (hence the wrist camera) moves, results are hidden and inference is
    # paused; stable frames resume both. Visual scheduling only — NOT a
    # motion-safety signal.
    motion = {'prev': None, 'last_seq': -1, 'stable_run': 0, 'move_run': 0,
              'moving': False, 'diff': 0.0, 'stable_since': 0.0,
              'still_since': 0.0}
    view_mode = {'forced': None}     # None=auto | 'live' | 'analysis'
    next_drag_self = {'wrist': False, 'global': False}
    diag = {'on': False}

    def check_motion(pkt):
        """Wrist-camera motion gate. Only NEW frame_seqs count — the same
        packet redisplayed must never accumulate 'stable frames'.

        Robust to jitter/auto-exposure: 'moving' requires ≥2 consecutive
        frames where >3% of pixels changed strongly OR mean diff is large —
        a single flicker frame does not hide the analysis."""
        if pkt.seq == motion['last_seq']:
            return motion['moving']
        motion['last_seq'] = pkt.seq
        small = cv2.cvtColor(cv2.resize(pkt.rgb, (160, 120)),
                             cv2.COLOR_BGR2GRAY)
        if motion['prev'] is None:
            motion['prev'] = small
            motion['still_since'] = time.monotonic()
            return False
        diff = cv2.absdiff(small, motion['prev'])
        motion['prev'] = small
        d = float(np.mean(diff))
        changed = float(np.mean(diff > 25))     # fraction of pixels changed a lot
        motion['diff'] = d
        is_move = changed > 0.03 or d > 8.0
        if is_move:
            motion['move_run'] += 1
        else:
            motion['move_run'] = 0
        if motion['move_run'] >= 2:      # two consecutive changed frames
            motion['stable_run'] = 0
            motion['moving'] = True
            motion['still_since'] = 0.0
        else:
            if motion['stable_run'] == 0:
                motion['still_since'] = time.monotonic()
            motion['stable_run'] += 1
            # stable = N consecutive DISTINCT still frames + minimum dwell
            if motion['stable_run'] >= 8 and \
                    time.monotonic() - motion['still_since'] > 0.3 and \
                    motion['moving']:
                motion['stable_since'] = time.monotonic()
                motion['moving'] = False
        return motion['moving']

    def on_mouse(event, x, y, flags, _p):
        if event == cv2.EVENT_LBUTTONDOWN:
            mouse['down'], mouse['flags'] = (x, y), flags
        elif event == cv2.EVENT_LBUTTONUP and mouse['down']:
            dx, dy = x - mouse['down'][0], y - mouse['down'][1]
            drag = (dx * dx + dy * dy) > 64
            apply_mouse(mouse['down'], (x, y), drag, mouse['flags'])
            mouse['down'] = None

    panel_rects = {'wrist': [], 'global': None}

    def hit(rect, x, y):
        ox, oy, rw, rh, iw, ih = rect
        if ox <= x < ox + rw and oy <= y < oy + rh:
            return (min(iw - 1, int((x - ox) * iw / rw)),
                    min(ih - 1, int((y - oy) * ih / rh)))
        return None

    def apply_mouse(down, up, drag, flags):
        nonlocal g_selected, g_manual, g_objects
        ctrl = bool(flags & cv2.EVENT_FLAG_CTRLKEY)
        shift = bool(flags & cv2.EVENT_FLAG_SHIFTKEY)
        alt = bool(flags & cv2.EVENT_FLAG_ALTKEY)
        for rect in panel_rects['wrist']:
            a, b = hit(rect, *down), hit(rect, *up)
            if a and b and state is not None:
                with state.lock:
                    if poly_mode.get('wrist') and not drag:
                        poly_draft.append(a)
                        print(f"[vision] ROI vertex {a} "
                              f"({len(poly_draft)} pts; Enter closes, "
                              f"Esc cancels)", flush=True)
                    elif drag:
                        x0, y0 = min(a[0], b[0]), min(a[1], b[1])
                        box = (x0, y0, abs(a[0] - b[0]) + 1,
                               abs(a[1] - b[1]) + 1)
                        if next_drag_self['wrist'] or shift:
                            # wrist self-zone: gripper/arm conservative mask —
                            # camera is rigid-mounted so the zone holds across
                            # poses; draw it to cover ALL gripper open states
                            state.wrist_rois.self_zones.append(PolygonRoi(
                                f'self{len(state.wrist_rois.self_zones)}',
                                rect_to_polygon(box), 'self'))
                            state.invalidate_selections('self-zone added')
                            next_drag_self['wrist'] = False
                            print(f"[vision] wrist self-zone {box} "
                                  f"(v{state.wrist_rois.version}) — press 'w' "
                                  "to save", flush=True)
                        elif ctrl:
                            state.clean_roi = box
                            state.wrist_rois.clean = PolygonRoi(
                                'clean', rect_to_polygon(box), 'clean')
                            state.invalidate_selections('clean ROI changed')
                            print(f"[vision] clean fit ROI {box}", flush=True)
                        elif alt:
                            state.wrist_rois.exclusions.append(PolygonRoi(
                                f'ex{len(state.wrist_rois.exclusions)}',
                                rect_to_polygon(box), 'exclude'))
                            state.invalidate_selections('exclusion added')
                            print(f"[vision] exclusion ROI {box} "
                                  f"(v{state.wrist_rois.version})", flush=True)
                        else:
                            state.table_roi = box
                            state.wrist_rois.search = PolygonRoi(
                                'search', rect_to_polygon(box), 'search')
                            state.invalidate_selections('search ROI changed')
                            print(f"[vision] search ROI {box} "
                                  f"(v{state.wrist_rois.version})", flush=True)
                    elif shift:
                        state.pending_add.append(a)
                    elif alt:
                        edit_mask(a, positive=True)
                    elif ctrl:
                        edit_mask(a, positive=False)
                    else:
                        select_wrist(a)
                return
        _apply_global_mouse(down, up, drag, flags)

    def _push_g_roi_mask(gframe):
        """Deprecated per-frame push — replaced by versioned snapshots in
        gwork.submit(). Kept for call sites that only changed ROI content."""
        pass

    def _apply_global_mouse(down, up, drag, flags):
        nonlocal g_selected, g_manual, g_objects
        ctrl = bool(flags & cv2.EVENT_FLAG_CTRLKEY)
        shift = bool(flags & cv2.EVENT_FLAG_SHIFTKEY)
        alt = bool(flags & cv2.EVENT_FLAG_ALTKEY)
        rect = panel_rects['global']
        if rect:
            a, b = hit(rect, *down), hit(rect, *up)
            if a and b and last_g_frame is not None \
                    and state.g_rois is not None:
                if drag:
                    x0, y0 = min(a[0], b[0]), min(a[1], b[1])
                    box = (x0, y0, abs(a[0] - b[0]) + 1,
                           abs(a[1] - b[1]) + 1)
                    if next_drag_self['global'] or shift:
                        # self-zone: the arm in the GLOBAL view — valid only
                        # while the pose stays fixed; plane/motion warnings
                        # clear it automatically below
                        state.g_rois.self_zones.append(PolygonRoi(
                            f'self{len(state.g_rois.self_zones)}',
                            rect_to_polygon(box), 'self'))
                        next_drag_self['global'] = False
                        print('[vision] global self-zone added — fixed-pose '
                              'only; invalidated if the arm moves; '
                              "press 'w' to save", flush=True)
                    elif alt:
                        state.g_rois.exclusions.append(PolygonRoi(
                            f'ex{len(state.g_rois.exclusions)}',
                            rect_to_polygon(box), 'exclude'))
                    else:
                        state.g_rois.search = PolygonRoi(
                            'search', rect_to_polygon(box), 'search')
                        gwork.op(lambda s: setattr(s, 'roi', box))
                    state.g_rois.bump()
                    gwork.op(lambda s: s.suppressed.clear())
                    state.lock_g.cancel()
                    state.assoc.clear('global ROI changed')
                    print(f"[vision] global ROI {box} "
                          f"(v{state.g_rois.version})", flush=True)
                elif shift:
                    # queued manual add on the worker — result arrives in
                    # g_manual on next published scan result, never blocking
                    gwork.op(lambda s, f=last_g_frame.copy(),
                             uu=a[0], vv=a[1]: s.add_at(f, uu, vv))
                    print('[vision] global manual-add queued at '
                          f'({a[0]},{a[1]})', flush=True)
                elif ctrl:
                    gwork.op(lambda s, f=last_g_frame.copy(),
                             uu=a[0], vv=a[1]: s.teach_colour(f, uu, vv))
                    print('[vision] global colour-teach queued', flush=True)
                else:
                    pick_global(a, last_g_frame)

    def select_wrist(uv):
        u, v = uv
        # same validity window the loop uses, re-evaluated at CLICK time —
        # stale data must not probe, cancel, or select
        if time.monotonic() > shown.get('valid_until', 0):
            print('[vision] 结果已过期/不可用，未选择 — 等待新的分析结果',
                  flush=True)
            return
        res = shown['res']
        bound = shown['bound']
        inside = []
        if bound and res is not None and res.instances:
            inside = [i for i in res.instances
                      if 0 <= v < i.cand.mask.shape[0]
                      and 0 <= u < i.cand.mask.shape[1] and i.cand.mask[v, u]]
            # a result computed under an older ROI version is not a
            # candidate source — its masks may not exist in the new ROI
            if inside and res.roi_version != state.wrist_rois.version:
                print(f"[vision] result is from ROI v{res.roi_version}, "
                      f"current v{state.wrist_rois.version} — wait for new "
                      "analysis", flush=True)
                return
        with state.lock:
            if not inside:
                # background click: clear the selection honestly, then probe
                if state.lock_w.record is not None:
                    state.lock_w.cancel()
                    print('[vision] background click — selection cleared',
                          flush=True)
                state.selected = None
                state.probe = uv
                chosen = None
            else:
                # overlapping candidates: repeated click CYCLES — never a
                # silent pick of one of several
                ids = [i.track_id for i in inside]
                cur = (state.lock_w.record.track_id
                       if state.lock_w.record else None)
                nxt = inside[0]
                if cur in ids and len(inside) > 1:
                    nxt = inside[(ids.index(cur) + 1) % len(inside)]
                rec = state.lock_w.select(
                    'wrist', nxt, res.frame_seq,
                    res.roi_version, res.frame_seq, u, v,
                    t_capture=res.t_capture)
                state.selected = nxt.label
                chosen = nxt.label
                overlap_note = (f' — {len(inside)} overlapping candidates, '
                                'click again to cycle') if len(inside) > 1 else ''
                print(f"[vision] select S{rec.selection_id} "
                      f"{nxt.label}(track {nxt.track_id}) "
                      f"frame={rec.frame_seq} roi_v={rec.roi_version} "
                      f"result={rec.result_seq}{overlap_note}", flush=True)
        src_mm, src_k = shown['mm'], shown['k']
        if chosen is None and src_mm is not None and src_k is not None:
            z, xyz = depth_view._probe(src_mm, u, v, src_k)
            print(f"[vision] probe ({u},{v}) "
                  + ("no depth" if z is None else
                     f"Z {z:.0f} mm X {xyz[0]:+.0f} Y {xyz[1]:+.0f}"), flush=True)
        if chosen:
            inst = next(i for i in res.instances if i.label == chosen)
            m = inst.metrics
            pt = (", ".join(f"{x:+.3f}" for x in m.surface_point_camera_m)
                  if m and m.surface_point_camera_m else "N/A")
            trunc = ' 轮廓不完整' if inst.cand.edge_truncated else ''
            print(f"[vision] {inst.label} Z {inst.z_text()} H {inst.h_text()} "
                  f"valid {(m.valid_depth_ratio * 100 if m else 0):.0f}% "
                  f"可见表面代表点_cam_m({pt}) src={inst.cand.source} "
                  f"graspability={inst.graspability}{trunc}", flush=True)

    def pick_global(uv, gframe):
        nonlocal g_selected
        u, v = uv
        # same rule as the wrist: an untrusted global stream must not
        # select or clear a selection — the click window is the stream's
        # own capture age, re-evaluated now
        if time.monotonic() > g_valid_until:
            print('[vision] 结果已过期/不可用，未选择 — 等待新的分析结果',
                  flush=True)
            return
        inside = [o for o in g_objects + g_manual
                  if o.mask is not None and o.mask[v, u]]
        if not inside:
            with state.lock:
                if state.lock_g.record is not None:
                    state.lock_g.cancel()
                    state.assoc.clear('global selection cleared')
            g_selected = None
            return
        ids = [o.track_id for o in inside]
        cur = (state.lock_g.record.track_id
               if state.lock_g.record else None)
        nxt = inside[0]
        if cur in ids and len(inside) > 1:
            nxt = inside[(ids.index(cur) + 1) % len(inside)]
        with state.lock:
            # roi_version must name the ROI set the candidate actually came
            # from: the current version only while the published scan is
            # current, otherwise the (older) version that produced it
            roi_ver = (state.g_rois.version
                       if state.g_rois is not None
                       and g_res_roi_ver == state.g_rois.version
                       else g_res_roi_ver)
            rec = state.lock_g.select(
                'global', nxt, getattr(gframe, 'seq', 0),
                roi_ver, g_scan_seq, u, v,
                t_capture=g_snap_t)
            g_selected = nxt.label
            # cross-camera link: only while a wrist selection exists —
            # always 'user_confirmed', never presented as geometric proof
            if state.lock_w.record is not None:
                a = state.assoc.link_user(state.lock_w.record.selection_id,
                                          rec.selection_id)
                print(f"[vision] assoc S{a.wrist_selection_id}<->"
                      f"S{a.global_selection_id} USER-CONFIRMED "
                      "(not a geometric verification)", flush=True)
        print(f"[vision] select S{rec.selection_id} {nxt.label}(global) "
              f"roi_v={rec.roi_version} — 2D only, no depth", flush=True)

    def edit_mask(uv, positive):
        """Pos/neg-point mask correction on the LOCKED instance, recorded
        via mask_version. A display/measurement edit — the worker's copy is
        untouched and will re-derive the mask next frame."""
        u, v = uv
        res = shown['res']
        rec = state.lock_w.record
        if res is None or rec is None:
            return
        inst = next((i for i in res.instances
                     if i.track_id == rec.track_id), None)
        if inst is None:
            return
        disk = np.zeros(inst.cand.mask.shape, np.uint8)
        cv2.circle(disk, (u, v), 8, 1, -1)
        if positive:
            inst.cand.mask |= disk.astype(bool)
        else:
            inst.cand.mask &= ~disk.astype(bool)
        if not inst.cand.mask.any():
            inst.cand.mask |= disk.astype(bool)  # never leave an empty mask
        inst.cand.contour = _contour(inst.cand.mask)
        inst.cand.bbox = tuple(cv2.boundingRect(
            inst.cand.mask.astype(np.uint8)))
        inst.cand.mask_version += 1
        state.lock_w.mask_version += 1
        print(f"[vision] mask {'+' if positive else '-'}edit at ({u},{v}) "
              f"v{inst.cand.mask_version} — display/measure only, "
              "worker re-derives next frame", flush=True)

    cv2.setMouseCallback(win, on_mouse)
    print("[vision] wrist: drag=search ROI ctrl+drag=clean alt+drag=exclude "
          "click=select(cycle overlaps) shift+click=add alt/ctrl+click=pos/neg "
          "mask edit p=polygon mode | global: drag=ROI alt+drag=exclude "
          "click=select(+assoc) shift+click=add ctrl+click=teach colour | "
          "c=cancel w=save ROI l=load ROI x=remove r=reset s=snapshot "
          "q=quit | K=self-calib B=table-ref T=show-hidden | "
          "Enter/Space/Ctrl+C latch stop", flush=True)

    ui_n, ui_t, ui_fps = 0, time.monotonic(), 0.0
    g_last_scan = 0.0   # legacy; rescan interval now gated inside gwork
    try:
        while True:
            key = cv2.waitKey(1) & 255
            now = time.monotonic()
            # Enter ALWAYS latches the stop request first — polygon drafts
            # close on 'f', so editing never swallows the stop key
            if key in STOP_KEYS and stop['key'] is None:
                stop['key'], stop['at'] = STOP_KEYS[key], now
                print(f"[vision] '{stop['key']}' in the viewer -> stop requested "
                      "(the controller latches it; this preview keeps running)",
                      flush=True)
            if key in (27, ord('q')) or cv2.getWindowProperty(
                    win, cv2.WND_PROP_VISIBLE) < 1:
                break
            if quitting['sig']:
                print('[vision] terminated — cleaning up', flush=True)
                break
            # orphaned: the parent (rs_prepare) is gone, and with it the
            # health-file dir — holding the cameras orphaned would block
            # every later launch, so exit through the normal cleanup path
            if args.health_file and \
                    not Path(args.health_file).parent.exists():
                print('[vision] parent gone (health dir removed) — exiting',
                      flush=True)
                break
            ui_n += 1
            if now - ui_t >= 1.0:
                ui_fps = ui_n / (now - ui_t)
                ui_n, ui_t = 0, now
            pkt = wrist.latest()
            if pkt is None:
                if args.health_file:
                    _write_health(args.health_file, camera_health(
                        now, 0.0, 0.0, 0, wrist.error, stop['key'],
                        stop['at'] or None))
                cv2.waitKey(30)
                continue
            if state is None or (state.h, state.w) != pkt.rgb.shape[:2]:
                state = UiState(cfg, pkt.rgb.shape[:2])
                if args.roi:
                    state.table_roi = tuple(int(v) for v in args.roi.split(','))
                if args.clean_roi:
                    state.clean_roi = tuple(int(v) for v in args.clean_roi.split(','))
                # persisted ROI wins when the file exists (resolution-checked)
                roi_file = roi_dir / 'wrist.json'
                if roi_file.exists():
                    try:
                        # no worker exists yet (no in-flight results), so the
                        # file version is kept: version 0 keeps the legacy
                        # --roi/--clean-roi rect path in snapshot() working
                        state.wrist_rois = RoiSet.load(
                            roi_file, resolution=(state.w, state.h))
                        print(f"[vision] wrist ROI loaded v"
                              f"{state.wrist_rois.version} from {roi_file}",
                              flush=True)
                    except Exception as exc:
                        print(f"[vision] wrist ROI file rejected: {exc}",
                              flush=True)
                # P1/P2 persisted masks — resolution-checked, recalibrate
                # when the camera or mount changed
                sm = load_self_mask(roi_dir / 'wrist_self.npz',
                                    (state.h, state.w))
                if sm is not None:
                    state.static_self = sm
                    print(f"[vision] static self-mask loaded "
                          f"({int(sm.sum())} px)", flush=True)
                worker = InferWorker(cfg, state, refiner)
                worker.ref_path = roi_dir / 'wrist_ref.npz'
                from vision.scene import PlaneState as _PS
                _ref = load_ref(worker.ref_path, (state.h, state.w), _PS)
                if _ref is not None:
                    state.ref = _ref
                    print('[vision] empty-table reference loaded', flush=True)
                # one-time calibration hint: what is missing and which key
                # records it (purely informational)
                missing = []
                if sm is None:
                    missing.append('self-mask — K (move gripper open/closed)')
                if _ref is None:
                    missing.append('empty-table ref — B on bare table')
                has_clean = state.wrist_rois.clean is not None or (
                    state.wrist_rois.version == 0
                    and state.clean_roi is not None)
                if not has_clean:
                    missing.append('clean ROI — ctrl+drag bare table, then w')
                if not state.wrist_rois.self_zones:
                    missing.append('self-zone — shift+drag gripper, then w')
                if missing:
                    print('[vision] calibration missing: '
                          + ', '.join(missing), flush=True)
                worker.start()
            moving = check_motion(pkt)
            if not moving:
                worker.submit(pkt)      # paused during motion: no stale work

            frame, gts, gfps, gerr = camera.latest() if camera else (None, 0, 0, None)
            if frame is not None:
                last_g_frame = frame
                gr = state.g_rois_for(frame.shape[:2])
                gfile = roi_dir / 'global.json'
                if gfile.exists() and gr.version == 0:
                    try:
                        loaded = RoiSet.load(
                            gfile, resolution=gr.resolution)
                        loaded.version = max(loaded.version,
                                             gr.version) + 1
                        state.g_rois = loaded
                        gr = loaded
                    except Exception as exc:
                        print(f"[vision] global ROI file rejected: {exc}",
                              flush=True)
                # immutable ROI snapshot + version, newest frame only —
                # the worker never touches UI state and never blocks it
                gwork.submit(frame, gr.search_mask(frame.shape[:2]),
                             gr.version, t_capture=gts)
            gsnap = gwork.result()
            g_objects = gsnap.objects
            g_scan_seq, g_res_roi_ver = gsnap.scan_seq, gsnap.roi_version
            g_snap_t = gsnap.t_capture
            # a scan computed under an older ROI version is not usable this
            # iteration — no draw, pick or lock update from stale geometry
            if state.g_rois is not None \
                    and g_res_roi_ver != state.g_rois.version:
                g_objects = []
            # THE global validity rule — display, clicks, lock updates and
            # saved bundles share it. A live stream with a dead detector
            # does NOT keep old boxes fresh; the click deadline is the
            # earlier of the stream deadline and the result deadline.
            g_ok, g_reason, g_valid_until = global_validity(
                now, gts, gerr, camera is not None, gsnap,
                state.g_rois.version if state.g_rois is not None else None,
                args.global_detect,
                stale_ms=cfg.inference.stale_ms,
                stream_stale_ms=cfg.inference.stream_stale_ms)

            res = worker.result()
            stream_dead = ((now - pkt.t_capture) * 1000.0
                           > cfg.inference.stream_stale_ms) or bool(wrist.error)
            fm = view_mode['forced']
            # THE one validity rule: display, clicks, lock updates,
            # coordinate output and saved bundles share it. Everything
            # keys off capture time — a UI refresh never extends it.
            wv = result_validity(
                res, now, stale_ms=cfg.inference.stale_ms,
                stream_stale_ms=cfg.inference.stream_stale_ms,
                last_capture_t=pkt.t_capture, capture_error=wrist.error,
                current_roi_version=state.wrist_rois.version,
                moving=moving, stable_since=motion['stable_since'])
            bound = wv.ok and fm != 'live'
            with state.lock:
                sel = state.selected if wv.ok else None
            if wv.reason == 'capture_error':
                banner = "WRIST CAPTURE ERROR"
            elif wv.reason == 'stream_stale':
                banner = "WRIST STREAM STALE"
            elif wv.reason == 'result_stale':
                banner = "RESULT STALE - not a valid target"
            elif wv.reason == 'camera_moving':
                banner = (f"MOVING (diff {motion['diff']:.1f}) - preview "
                          "only, analysis resumes ~0.3s after stable")
            elif fm == 'live':
                banner = "LIVE preview - 'v' for analysis view"
            elif not wv.ok and wv.reason != 'no_result':
                banner = (f"RESULT UNUSABLE ({wv.reason}) - not a valid "
                          "target")
            else:
                banner = ""
            if bound:
                show_rgb = draw_wrist(res.rgb, res, sel, False, banner,
                                      disp_w=args.panel_width * 2,
                                      show_hidden=state.show_hidden,
                                      diag=diag['on'])
                show_dep = draw_depth(res, args_like, mode, objects_only,
                                      edges, res.rgb if blend else None,
                                      sel, False, banner)
                shown.update(bound=True, mm=res.mm, k=res.k, res=res,
                             valid_until=min(
                                 res.t_capture
                                 + cfg.inference.stale_ms / 1000.0,
                                 pkt.t_capture
                                 + cfg.inference.stream_stale_ms / 1000.0),
                             roi_version=res.roi_version)
            else:
                live = SceneResult(pkt.seq, pkt.t_capture, pkt.t_capture,
                                   pkt.rgb, pkt.mm, pkt.mm_view, pkt.valid,
                                   pkt.k, _bad_plane("waiting first inference"
                                                     if res is None else
                                                     "result not re-usable on new frame"),
                                   None, None, table_roi=state.table_roi,
                                   clean_roi=state.clean_roi,
                                   search_poly=(state.wrist_rois.search.points
                                                if state.wrist_rois.search
                                                else None),
                                   exclusion_polys=[e.points for e in
                                                    state.wrist_rois.exclusions],
                                   self_polys=[s.points for s in
                                               state.wrist_rois.self_zones],
                                   roi_version=state.wrist_rois.version)
                show_rgb = draw_wrist(pkt.rgb, live, None, False, banner,
                                      disp_w=args.panel_width * 2)
                show_dep = draw_depth(live, args_like, mode, False,
                                      edges, None, None, False, banner)
                shown.update(bound=False, mm=pkt.mm, k=pkt.k, res=None,
                             valid_until=0.0, roi_version=0)

            # ---------- target lock + association housekeeping ----------
            with state.lock:
                rec_w = state.lock_w.record
                if rec_w is not None:
                    # only a VALID result is an observation: an unbound /
                    # hidden / moving / stale / old-ROI frame must not
                    # count as either a hit or a miss (fm='live' still
                    # counts — the data itself is trusted)
                    if wv.ok:
                        matched = next(
                            (i for i in res.instances
                             if i.track_id == rec_w.track_id), None)
                        ambiguous = False
                        if matched is not None:
                            am = matched.cand.mask
                            for o in res.instances:
                                if o.track_id == rec_w.track_id:
                                    continue
                                inter = (am & o.cand.mask).sum()
                                if inter > 0.35 * min(
                                        am.sum(), o.cand.mask.sum() or 1):
                                    ambiguous = True
                                    break
                            ambiguous = ambiguous or \
                                matched.cand.suspected_multi
                        mok = bool(matched is not None and matched.metrics
                                   and matched.metrics.status == 'ok')
                        state.lock_w.update(matched, mok, ambiguous,
                                            frame_seq=res.frame_seq,
                                            t_capture=res.t_capture,
                                            now=now)
                    # wrist view moved? plane-change warnings invalidate the
                    # selection, the cross-camera link AND the global
                    # self-zone (a fixed-pose mask is void once the arm moves)
                    if view_moved(res):
                        state.lock_w.invalidate('wrist view moved')
                        state.assoc.clear('wrist view moved')
                        if state.g_rois is not None and \
                                state.g_rois.self_zones:
                            state.g_rois.self_zones.clear()
                            state.g_rois.bump()
                            print('[vision] arm moved — global self-zone '
                                  'invalidated; redraw after posing '
                                  "(shift+drag or 'g' + drag)", flush=True)
                # expiry runs EVERY loop — a target goes 'expired' the
                # moment its data can't be trusted, no new frame needed
                state.lock_w.tick(now, wv.ok, wv.reason)
                rec_g = state.lock_g.record
                # same rule as the wrist: only a scan result produced under
                # the current ROI version is an observation
                if rec_g is not None and g_ok:
                    g_now = next((o for o in g_objects + g_manual
                                  if o.track_id == rec_g.track_id), None)
                    state.lock_g.update(g_now, False,
                                        any(o.uncertain for o in
                                            g_objects + g_manual
                                            if o.track_id == rec_g.track_id),
                                        frame_seq=g_scan_seq,
                                        t_capture=g_snap_t,
                                        now=now)
                state.lock_g.tick(now, g_ok, g_reason)
                a = state.assoc.update(
                    state.lock_w.state,
                    state.lock_g.record is not None and
                    state.lock_g.state not in ('lost', 'expired'),
                    now)

            if key == ord('o'):
                objects_only = not objects_only
            elif key == ord('m'):
                mode = 'height' if mode == 'depth' else 'depth'
            elif key == ord('e'):
                edges = not edges
            elif key == ord('b'):
                blend = not blend
            elif key == ord('a'):
                if last_g_frame is not None:
                    gwork.op(lambda s: setattr(s, 'last_scan', 0.0))
                    gr = state.g_rois
                    gwork.submit(last_g_frame,
                                 gr.search_mask(last_g_frame.shape[:2])
                                 if gr else None,
                                 gr.version if gr else 0,
                                 t_capture=gts)
            elif key == ord('v'):
                order = [None, 'live', 'analysis']
                i = (order.index(view_mode['forced']) + 1) % len(order)
                view_mode['forced'] = order[i]
                print(f"[vision] view mode: "
                      f"{view_mode['forced'] or 'auto (live while moving, analysis when stable)'}",
                      flush=True)
            elif key == ord('K'):
                # P1 self-calibration: ~30 frames, gripper OPEN then CLOSED
                worker.calib_active = True
                worker.calib, worker.calib_n = None, 0
                def _save_self(m, _p=roi_dir / 'wrist_self.npz'):
                    save_self_mask(_p, m, m.shape)
                    with state.lock:
                        state.static_self = m
                    print(f"[vision] self-mask saved → {_p} "
                          f"({int(m.sum())} px)", flush=True)
                worker.on_self_calib = _save_self
                print('[vision] self-calibration: move the gripper OPEN and '
                      'CLOSED while it collects ~30 frames…', flush=True)
            elif key == ord('B'):
                worker.ref_rec = RefRecorder(cfg.reference.record_frames)
                print(f'[vision] recording empty-table reference '
                      f'({cfg.reference.record_frames} frames)…', flush=True)
            elif key == ord('T'):
                with state.lock:
                    state.show_hidden = not state.show_hidden
                print(f"[vision] hidden candidates "
                      f"{'shown' if state.show_hidden else 'hidden'}",
                      flush=True)
            elif key == ord('d'):
                diag['on'] = not diag['on']
                print(f"[vision] diagnostics "
                      f"{'ON — extent tint, rejected reasons, flying px' if diag['on'] else 'OFF'}",
                      flush=True)
            elif key == ord('g'):
                next_drag_self['wrist'] = next_drag_self['global'] = True
                print('[vision] next DRAG draws a SELF-ZONE (magenta): cover '
                      'the gripper/arm conservatively — wrist zone survives '
                      'poses (rigid mount), global zone is fixed-pose only',
                      flush=True)
            elif key == ord('p'):
                # freeform polygon mode: clicks add vertices on the wrist
                # panel; 'f' finishes/closes the polygon, Esc cancels.
                # Enter NEVER closes — it always latches the stop request.
                poly_mode['wrist'] = not poly_mode['wrist']
                poly_draft.clear()
                print(f"[vision] polygon draft "
                      f"{'ON — click vertices on wrist panel, f to close' if poly_mode['wrist'] else 'OFF'}",
                      flush=True)
            elif key == ord('f') and poly_mode['wrist']:
                if len(poly_draft) >= 3:
                    state.wrist_rois.search = PolygonRoi(
                        'search', list(poly_draft), 'search')
                    problems = state.wrist_rois.validate()
                    if problems:
                        state.wrist_rois.search = None
                        print(f"[vision] polygon REJECTED: "
                              f"{'; '.join(problems)}", flush=True)
                    else:
                        state.invalidate_selections('polygon ROI changed')
                        print(f"[vision] polygon ROI v"
                              f"{state.wrist_rois.version} "
                              f"({len(poly_draft)} vertices)", flush=True)
                    poly_mode['wrist'] = False
                    poly_draft.clear()
            elif key == ord('c'):
                with state.lock:
                    state.lock_w.cancel()
                    state.lock_g.cancel()
                    state.assoc.clear('cancelled')
                    state.selected = None
                    g_selected = None
                print("[vision] all selections cancelled", flush=True)
            elif key == ord('w'):
                try:
                    state.wrist_rois.save(roi_dir / 'wrist.json')
                    print(f"[vision] wrist ROI saved v"
                          f"{state.wrist_rois.version}", flush=True)
                    if state.g_rois is not None:
                        state.g_rois.save(roi_dir / 'global.json')
                        print(f"[vision] global ROI saved v"
                              f"{state.g_rois.version}", flush=True)
                except Exception as exc:
                    print(f"[vision] ROI save rejected: {exc}", flush=True)
            elif key == ord('l'):
                try:
                    loaded = RoiSet.load(
                        roi_dir / 'wrist.json',
                        resolution=(state.w, state.h))
                    # monotonic version: a loaded set can never reuse a
                    # number an in-flight result might carry
                    loaded.version = max(loaded.version,
                                         state.wrist_rois.version) + 1
                    state.wrist_rois = loaded
                    state.invalidate_selections('ROI file loaded')
                    print(f"[vision] wrist ROI loaded v"
                          f"{state.wrist_rois.version}", flush=True)
                    if (roi_dir / 'global.json').exists() \
                            and state.g_rois is not None:
                        loaded = RoiSet.load(
                            roi_dir / 'global.json',
                            resolution=state.g_rois.resolution)
                        loaded.version = max(loaded.version,
                                             state.g_rois.version) + 1
                        state.g_rois = loaded
                        state.lock_g.cancel()
                        state.assoc.clear('global ROI file loaded')
                except Exception as exc:
                    print(f"[vision] ROI load rejected: {exc}", flush=True)
            elif key == ord('r'):
                state.set_shape(pkt.rgb.shape[:2])
                gwork.op(lambda s: setattr(s, 'roi', None))
                gwork.op(lambda s: setattr(s, 'roi_poly_mask', None))
                g_objects = []
                poly_mode['wrist'] = False
                poly_draft.clear()
            elif key == ord('x'):
                if bound and sel and res:
                    inst = next((i for i in res.instances if i.label == sel), None)
                    if inst is not None:
                        with state.lock:
                            state.suppressed.append(inst.cand.mask.copy())
                            if state.lock_w.record and \
                                    state.lock_w.record.track_id == inst.track_id:
                                state.lock_w.cancel()
                        worker.tracker.drop(inst.track_id)
                        print(f"[vision] {sel} 已排除", flush=True)
                if g_selected:
                    ob = next((o for o in g_objects + g_manual
                               if o.label == g_selected), None)
                    if ob is not None and ob.mask is not None:
                        gwork.op(lambda s, b=ob.bbox: s.suppressed.append(b))
                        gwork.op(lambda s, t=ob.track_id: s.tracker.drop(t))
                        g_manual = [o for o in g_manual if o.label != g_selected]
                        g_objects = [o for o in g_objects if o.label != g_selected]
                        with state.lock:
                            if state.lock_g.record and \
                                    state.lock_g.record.track_id == ob.track_id:
                                state.lock_g.cancel()
                            state.assoc.clear('object removed')
                        print(f"[vision] {g_selected} 已排除", flush=True)
            elif key == ord('s'):
                if bound and res is not None:
                    val = {"ok": bool(wv.ok),
                           "result_age_ms": res.age_ms(now),
                           "stream_age_ms": (now - pkt.t_capture) * 1000.0}
                    out = save_bundle(Path(args.snapshot_dir), res,
                                      last_g_frame,
                                      g_objects + g_manual if g_ok else [],
                                      cfg, sel, (show_rgb, show_dep),
                                      validity=val)
                    print(f"[vision] saved {out}", flush=True)
                else:
                    print('[vision] 没有未过期的结果，未保存', flush=True)

            if args.health_file:
                _write_health(args.health_file, camera_health(
                    now, pkt.t_capture, gts, pkt.seq, gerr, stop['key'],
                    stop['at'] or None))

            h, w = pkt.rgb.shape[:2]
            pw, ph = args.panel_width, round(args.panel_width * h / w)
            cap_fps = 0.0 if stream_dead else wrist.fps
            age = res.age_ms(now) if res else -1
            titles = [f'Wrist RGB | cap {cap_fps:.1f}fps ui {ui_fps:.0f} '
                      f'| infer {worker.hz:.1f}Hz '
                      f'{res.infer_ms():.0f}ms' if res else 'Wrist RGB',
                      f'Wrist depth {"objects" if objects_only else mode}'
                      f' | age {age:.0f}ms (capture-based)'
                      + ('' if wv.ok
                         else ' | targets INVALID')
                      + (' | LIVE' if fm == 'live' else '')
                      + (' | MOVING' if moving else '')]
            # ----- layout: main column (wrist RGB over global video) and a
            # narrow right sidebar (small depth view + selected-target info)
            main_w = pw * 2
            side_w = max(240, int(main_w * 0.30))
            rgb_panel, rrect = tile(show_rgb, titles[0], main_w,
                                    round(main_w * h / w))
            panel_rects['wrist'] = [rrect]

            gshow = (draw_global(last_g_frame,
                                 g_objects + g_manual if g_ok else [],
                                 g_selected if g_ok else None,
                                 None, state.g_rois)
                     if last_g_frame is not None
                     else np.zeros((round(main_w * 0.75), main_w, 3), np.uint8))
            gtitle = (f'Global video | cam {gfps:.1f}fps '
                      + (f'| scan {gwork.hz:.1f}Hz {gwork.last_ms:.0f}ms '
                         f'| G-objects {len(g_objects)}'
                         if args.global_detect else '| video only '
                         '(detect off — --global-detect to enable)')
                      if camera else 'Insta360 N/A')
            gpanel, grect = tile(gshow, gtitle, main_w,
                                 round(main_w * gshow.shape[0]
                                       / gshow.shape[1]))
            gx, gy, gw, gh, giw, gih = grect
            panel_rects['global'] = (gx, gy + rgb_panel.shape[0],
                                     gw, gh, giw, gih)

            dep_panel, _drect = tile(show_dep, titles[1], side_w,
                                     round(side_w * h / w))
            left = np.vstack((rgb_panel, gpanel))
            right = np.vstack((dep_panel,
                               _info_panel(state, res, sel, side_w,
                                           left.shape[0] - dep_panel.shape[0])))
            # pad the shorter column to equal heights — no stretch, no crop
            if right.shape[0] < left.shape[0]:
                right = np.vstack((right, np.full(
                    (left.shape[0] - right.shape[0], side_w, 3), 24, np.uint8)))
            elif left.shape[0] < right.shape[0]:
                left = np.vstack((left, np.full(
                    (right.shape[0] - left.shape[0], main_w, 3), 24, np.uint8)))
            view = np.hstack((left, right))
            footer = np.full((66, view.shape[1], 3), 24, np.uint8)
            if stop['key']:
                status = (f"STOP REQUESTED ({stop['key']}) - latched for the "
                          "controller; this window keeps running")
                colour = (40, 80, 230)
            else:
                status = ''
                colour = (230, 230, 230)
                if res is not None:
                    p = res.plane
                    status = (f"plane {'ok' if p.ok else 'N/A'} "
                              f"σ={p.resid_sigma_mm:.1f}mm inl={p.inlier_ratio:.2f} "
                              f"| instances {len(res.instances)} "
                              f"| {'targets OK' if wv.ok else 'targets INVALID'}")
                    if res.warnings:
                        status += ' | ' + '; '.join(res.warnings[:2])[:80]
            # combined dual-camera + lock + association line — the spec's
            # "综合判断" as explicit state, not a merged score
            parts = []
            parts.append(f"W {'online' if not stream_dead else 'STALE'}"
                         f"{len(res.instances) if res else 0}obj")
            parts.append(f"G {'online' if gerr is None else 'N/A'}"
                         f"{len(g_objects)}obj")
            with state.lock:
                lw = state.lock_w
                if lw.record is not None:
                    parts.append(
                        f"sel S{lw.record.selection_id}:{lw.record.label} "
                        f"{'EXPIRED' if lw.state == 'expired' else lw.state}"
                        + (f" age{lw.output(now=now).get('data_age_ms', 0):.0f}ms"
                           if lw.state not in ('none',) else ''))
                    if lw.state == 'lost' and state.lock_g.record is not None:
                        parts.append('global-selected, wrist blind')
                if state.lock_g.record is not None:
                    lg = state.lock_g
                    parts.append(f"g-sel S{lg.record.selection_id}:"
                                 f"{lg.record.label} "
                                 f"{'EXPIRED' if lg.state == 'expired' else lg.state}")
                a = state.assoc.current
                if a is not None:
                    parts.append(f"assoc {a.status}({a.source})")
            cv2.putText(footer, ' | '.join(parts)[:150], (8, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, .4, (255, 220, 120), 1)
            cv2.putText(footer, status, (8, 18), cv2.FONT_HERSHEY_SIMPLEX,
                        .42, colour, 1)
            cv2.putText(
                footer,
                'drag=ROI alt+drag=exclude p=polygon c=cancel w/l=save/load ROI '
                'alt/ctrl+click=mask +/- x=remove s=snap | vision only — '
                'never a motion command | views not synchronized',
                (8, 42), cv2.FONT_HERSHEY_SIMPLEX, .4, (200, 200, 200), 1)
            view = np.vstack((view, footer))
            cv2.imshow(win, view)
            if not shown.get('sized'):
                cv2.resizeWindow(win, view.shape[1], view.shape[0])
                shown['sized'] = True
    finally:
        if worker is not None:
            worker.stop_event.set()
            worker.join(timeout=2)
        wrist.close()
        if camera is not None:
            camera.close()
        refiner.close()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
