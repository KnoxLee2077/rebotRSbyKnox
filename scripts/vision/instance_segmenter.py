"""Instance-mask refinement.

Stage 1 (always available): GeometryRefiner — light cleanup of the depth
candidates, nothing more.

Stage 2 (optional): Sam2Refiner — SAM 2.1 image predictor prompted by the
depth candidates' expanded boxes plus reliable interior points. The image
embedding is computed once per frame and reused for every object. A SAM mask
that barely overlaps its depth candidate, swallows the table, or explodes in
area is rejected and the geometry mask is kept instead.

SAM can run in-process (same interpreter, `inproc`) or in a separate
environment (`subprocess`, default) so the camera environment stays untouched.
"""
from __future__ import annotations

import pickle
import select
import subprocess
import sys
import threading
from pathlib import Path

import cv2
import numpy as np

from .scene import Candidate
from .table_segmentation import _contour


class GeometryRefiner:
    name = "geometry"
    version = "depth-cc-1.0"

    def refine(self, rgb, candidates: list[Candidate], ctx: dict) -> list[Candidate]:
        for c in candidates:
            c.contour = _contour(c.mask)
            # Keep upstream provenance — 'depth-thin' (open-kernel salvage)
            # and 'manual' (operator pick) both flow through this stage and
            # are still honoured downstream ('~' label, hidden-filter
            # bypass, tracker pre-confirm). Only a stale 'sam' claim is
            # reset: the geometry pass never pretends to have refined.
            if c.source == "sam":
                c.source = "depth"
        return candidates

    def close(self):
        pass


def _expand_box(box, frac, shape):
    x, y, w, h = box
    H, W = shape
    ex, ey = w * frac, h * frac
    x0 = max(0, x - ex)
    y0 = max(0, y - ey)
    x1 = min(W, x + w + ex)
    y1 = min(H, y + h + ey)
    return [float(x0), float(y0), float(x1), float(y1)]


def mask_acceptable(mask, cand_mask, table_mask, other_masks, *,
                    min_iou: float, max_growth: float, max_table: float,
                    max_neighbor: float) -> tuple[bool, str]:
    """Reject a SAM mask that misses its depth candidate, swallows the table,
    explodes in area, or covers a neighbouring candidate."""
    mask = np.asarray(mask).astype(bool)
    cand_mask = np.asarray(cand_mask).astype(bool)
    if table_mask is not None:
        table = np.asarray(table_mask).astype(bool)
        if table.shape == mask.shape and mask.any():
            cov = float(np.logical_and(mask, table).sum()) / max(int(mask.sum()), 1)
            if cov > max_table:
                return False, f"吞入桌面 {cov:.2f}"
    for other in other_masks or []:
        other = np.asarray(other).astype(bool)
        if other.shape != mask.shape or not other.any():
            continue
        stolen = float(np.logical_and(mask, other).sum()) / max(int(other.sum()), 1)
        if stolen > max_neighbor:
            return False, f"吞入邻近物体 {stolen:.2f}"
    inter = int(np.logical_and(mask, cand_mask).sum())
    union = int(np.logical_or(mask, cand_mask).sum())
    iou = inter / max(union, 1)
    growth = float(mask.sum()) / max(int(cand_mask.sum()), 1)
    if growth > max_growth:
        return False, f"面积膨胀 {growth:.1f}"
    if iou < min_iou:
        return False, f"与深度候选重叠过低 iou={iou:.2f}"
    return True, ""


def prompt_points(cand: Candidate, height: np.ndarray | None,
                  n_pos: int, n_neg: int, shape):
    """Positive points: reliable interior pixels (high-above-table, inside the
    eroded mask) — never the box centre. Negative points: just outside the
    candidate on the table (height ~ 0)."""
    pos, neg = [], []
    interior = cand.interior if cand.interior.any() else cand.mask
    vs, us = np.nonzero(interior)
    if len(us):
        if height is not None and np.isfinite(height[interior]).any():
            order = np.argsort(np.nan_to_num(height[vs, us], nan=-1e9))[::-1]
            step = max(1, len(order) // max(1, n_pos))
            for i in order[::step][:n_pos]:
                pos.append([float(us[i]), float(vs[i])])
        else:
            step = max(1, len(us) // max(1, n_pos))
            for i in range(0, len(us), step)[:n_pos]:
                pos.append([float(us[i]), float(vs[i])])
    ring = cv2.dilate(cand.mask.astype(np.uint8),
                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
                      ).astype(bool) & ~cand.mask
    if height is not None:
        ring &= np.abs(np.nan_to_num(height, nan=1e9)) < 5.0
    vs, us = np.nonzero(ring)
    if len(us):
        pick = np.linspace(0, len(us) - 1, min(n_neg, len(us))).astype(int)
        for i in pick:
            neg.append([float(us[i]), float(vs[i])])
    return pos, neg


class _InProcSam:
    """SAM2 image predictor inside this interpreter."""
    name = "sam2.1-tiny(inproc)"

    def __init__(self, cfg):
        import torch
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        device = cfg.device
        if str(device).startswith("cuda") and not torch.cuda.is_available():
            device = "cpu"
            print("[vision] CUDA unavailable; SAM image predictor on CPU", flush=True)
        model = build_sam2(cfg.model_cfg, cfg.checkpoint, device=device)
        self.predictor = SAM2ImagePredictor(model)
        self._seq = None

    def infer(self, seq, rgb_bgr, prompts):
        if seq != self._seq:
            self.predictor.set_image(rgb_bgr[..., ::-1])  # once per frame
            self._seq = seq
        out = []
        for p in prompts:
            masks, scores, _ = self.predictor.predict(
                point_coords=np.array(p["points"]) if p["points"] else None,
                point_labels=np.array(p["labels"]) if p["labels"] else None,
                box=np.array(p["box"]),
                multimask_output=True)
            out.append(masks[int(np.argmax(scores))])
        return out


class _ProcSam:
    """SAM2 in a separate python environment; request/response over pipes."""
    name = "sam2.1-tiny(proc)"

    def __init__(self, cfg, on_proc=None):
        py = cfg.python
        if not py or not Path(py).exists():
            raise RuntimeError(f"SAM python not found: {py}")
        worker = Path(__file__).resolve().with_name("sam_worker.py")
        # stderr is inherited so a long load is visible, and does not share
        # the length-prefixed stdout protocol. bufsize=0 keeps stdout a raw
        # FileIO so select() never races bytes already pulled into a buffer.
        self._timeout = float(getattr(cfg, "rpc_timeout_s", 60.0))
        self.proc = subprocess.Popen(
            [py, "-u", str(worker)], bufsize=0,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        if on_proc is not None:
            on_proc(self.proc)
        self._lock = threading.Lock()
        hello = {"op": "init", "checkpoint": cfg.checkpoint,
                 "model_cfg": cfg.model_cfg, "device": cfg.device}
        try:
            resp = self._rpc(hello)
        except Exception:
            # a failed handshake must not leak the worker — it answers
            # not-ok and keeps looping on stdin otherwise
            self.close()
            raise
        device = resp.get("device") or cfg.device
        print(f"[vision] SAM worker device: {device}", flush=True)

    def _read_exact(self, n):
        # select-bounded read: a hung worker used to block infer forever —
        # now the clock runs out, the process is reaped by the caller
        r = self.proc.stdout
        buf = bytearray()
        while len(buf) < n:
            if not select.select([r], [], [], self._timeout)[0]:
                raise TimeoutError(
                    f"sam worker no response within {self._timeout:g}s")
            chunk = r.read(n - len(buf))
            if not chunk:
                raise EOFError("sam worker closed stdout")
            buf += chunk
        return bytes(buf)

    def _rpc(self, msg):
        w = self.proc.stdin
        data = pickle.dumps(msg)
        w.write(len(data).to_bytes(4, "big") + data)
        w.flush()
        try:
            n = int.from_bytes(self._read_exact(4), "big")
            resp = pickle.loads(self._read_exact(n))
        except Exception:
            # dead or wedged worker — reap it so callers see a clean failure
            self.close()
            raise
        if not resp.get("ok"):
            raise RuntimeError(resp.get("error", "sam worker error"))
        return resp

    def infer(self, seq, rgb_bgr, prompts):
        with self._lock:
            ok, buf = cv2.imencode(".jpg", rgb_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
            resp = self._rpc({"op": "infer", "seq": seq,
                              "jpg": buf.tobytes(), "shape": rgb_bgr.shape,
                              "prompts": prompts})
            return [np.unpackbits(np.frombuffer(m, np.uint8))[:int(np.prod(shape))]
                    .reshape(shape).astype(bool)
                    for m, shape in resp["masks"]]

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()            # SIGTERM ignored -> reap it


class Sam2Refiner:
    name = "sam2"
    version = "sam2.1_hiera_tiny"

    def __init__(self, cfg, on_proc=None):
        self.cfg = cfg
        self.runner = (_ProcSam(cfg, on_proc=on_proc) if cfg.mode == "subprocess"
                       else _InProcSam(cfg))

    def refine(self, rgb, candidates, ctx):
        height = ctx.get("height")
        table_mask = ctx.get("table_mask")
        seq = ctx.get("seq", 0)
        prompts, metas = [], []
        for c in candidates:
            if c.suspected_multi:
                continue  # ambiguous blobs stay geometry-only + flagged
            pos, neg = prompt_points(c, height, self.cfg.pos_points,
                                     self.cfg.neg_points, rgb.shape[:2])
            if not pos:
                continue
            prompts.append({"box": _expand_box(c.bbox, self.cfg.box_expand,
                                             rgb.shape[:2]),
                            "points": pos + neg,
                            "labels": [1] * len(pos) + [0] * len(neg)})
            metas.append(c)
        if not prompts:
            return candidates
        try:
            masks = self.runner.infer(seq, rgb, prompts)
        except Exception as exc:
            for c in metas:
                c.sam_failed = True
            ctx.setdefault("warnings", []).append(f"SAM 推理失败: {exc}")
            return candidates
        for cand, mask in zip(metas, masks):
            others = [c.mask for c in candidates if c is not cand]
            self._accept_or_reject(cand, mask, table_mask, others)
            # observability: every evaluated proposal is counted once —
            # accepted as 'sam_accepted', geometry fallback as 'sam_fallback'
            # (with the rejection reason in warnings). The sidebar/bundle
            # reject table shows whether SAM is really doing work.
            rj = ctx.get("rejects")
            if rj is not None:
                key = 'sam_fallback' if cand.sam_failed else 'sam_accepted'
                rj[key] = rj.get(key, 0) + 1
            if cand.sam_failed and cand.sam_reject_reason:
                ctx.setdefault("warnings", []).append(
                    f"SAM 保留几何掩膜: {cand.sam_reject_reason}")
        return candidates

    def _accept_or_reject(self, cand: Candidate, mask, table_mask, other_masks):
        manual = cand.source == "manual"
        ok, reason = mask_acceptable(
            mask, cand.mask, table_mask, other_masks,
            min_iou=self.cfg.manual_min_iou if manual else self.cfg.min_iou_vs_depth,
            max_growth=(self.cfg.manual_max_area_growth if manual
                        else self.cfg.max_area_growth),
            max_table=self.cfg.max_table_coverage,
            max_neighbor=self.cfg.max_neighbor_overlap)
        if not ok:
            cand.sam_failed = True
            cand.sam_reject_reason = reason
            return
        cand.mask = np.asarray(mask).astype(bool)
        cand.contour = _contour(cand.mask)
        x, y, w, h = cv2.boundingRect(cand.mask.astype(np.uint8))
        cand.bbox = (x, y, w, h)
        # Erosion uses the configured radius later, at full resolution.
        cand.interior = cand.mask.copy()
        cand.skip_measure = False
        cand.source = "sam"

    def close(self):
        if hasattr(self.runner, "close"):
            self.runner.close()


def build_refiner(cfg) -> object:
    """SAM if enabled and usable, else the always-available geometry stage.

    This blocks on model load. The live viewer uses RefinerHandle instead so
    the window and the stop keys stay responsive while weights load.
    """
    if not cfg.enabled:
        return GeometryRefiner()
    try:
        return Sam2Refiner(cfg)
    except Exception as exc:
        print(f"[vision] SAM unavailable ({exc}); falling back to geometry",
              flush=True)
        return GeometryRefiner()


class RefinerHandle:
    """Geometry immediately; SAM swapped in when its process finishes loading."""

    def __init__(self, cfg):
        self.cfg = cfg
        self._lock = threading.Lock()
        self.refiner = GeometryRefiner()
        self.state = "off" if not cfg.enabled else "loading"
        self.error = ""
        self._proc = None
        self._thread = None
        if cfg.enabled:
            self._thread = threading.Thread(target=self._load, name="sam-load",
                                            daemon=True)
            self._thread.start()

    def _on_proc(self, proc):
        self._proc = proc

    def _load(self):
        try:
            ref = Sam2Refiner(self.cfg, on_proc=self._on_proc)
        except Exception as exc:
            with self._lock:
                self.state = "failed"
                self.error = f"{type(exc).__name__}: {exc}"
            print(f"[vision] SAM unavailable ({exc}); geometry only", flush=True)
            return
        with self._lock:
            self.refiner = ref
            self.state = "ready"
        print(f"[vision] SAM ready: {ref.name} {ref.version}", flush=True)

    def current(self):
        with self._lock:
            return self.refiner

    def close(self):
        proc = self._proc
        if proc is not None and proc.poll() is None:
            proc.terminate()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        with self._lock:
            ref = self.refiner
        try:
            ref.close()
        except Exception:
            pass
