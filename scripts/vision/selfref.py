"""P1 static self-mask calibration + P2 empty-table reference frame.

Both are recorded interactively from live frames, saved under config/roi/,
and applied BEFORE connected components run — fixed clutter (the robot
itself, power strips, cables, the arm base) never becomes a candidate.
"""
from pathlib import Path

import cv2
import numpy as np


# ------------------------------------------------------------- self mask --
def bottom_edge_connected(mask, rows=1):
    """Sub-mask of components touching the BOTTOM image edge — on this
    mount the gripper always enters the wrist frame from below. Near parts
    reaching the left/right/top edge are objects, NOT the robot, and must
    never grow into the permanent self-mask."""
    m = mask.astype(np.uint8)
    n, lab, _, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = np.zeros(mask.shape, bool)
    rows = max(1, min(int(rows), mask.shape[0]))
    for i in range(1, n):
        comp = lab == i
        if comp[-rows:].any():
            out |= comp
    return out


def self_calib_acc(acc, mm, valid, max_z_mm):
    """Union of near (z<max_z) bottom-edge-connected pixels across
    calibration frames — gripper open AND closed both contribute their
    silhouettes. The z gate is used HERE only, to bound the gripper
    silhouette while it is being recorded; it never gates candidates."""
    near = valid & np.isfinite(mm) & (mm > 0) & (mm < max_z_mm)
    u = bottom_edge_connected(near)
    return u if acc is None else (acc | u)


def finish_self_mask(union, dilate_px):
    if union is None or not union.any():
        return None
    if dilate_px > 0:
        # catches the sliver of fingertip the silhouette missed; kept small
        # (5 px) on purpose — larger would fill the gap between the jaws
        # and hide anything held there
        kern = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (dilate_px * 2 + 1,) * 2)
        union = cv2.dilate(union.astype(np.uint8), kern).astype(bool)
    return union


def save_self_mask(path: Path, mask, shape, meta=''):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, mask=mask.astype(np.uint8),
                        height=shape[0], width=shape[1], meta=meta)


def load_self_mask(path: Path, shape):
    try:
        d = np.load(path, allow_pickle=False)
    except Exception:
        return None
    m = np.asarray(d.get('mask', np.zeros(0)), np.uint8).astype(bool)
    if (int(d['height']), int(d['width'])) != tuple(shape) or not m.any():
        return None                       # resolution changed → recalibrate
    return m


# ------------------------------------------------- empty-table reference --
class RefRecorder:
    """Accumulates per-pixel height maps for the empty scene, then produces
    a median map + MAD sigma + the plane it was recorded against."""

    def __init__(self, need):
        self.need = need
        self.buf = []
        self.plane = None

    def add(self, height, plane):
        if height is None or not np.isfinite(height).any() or not plane.ok:
            return len(self.buf)
        self.buf.append(height.astype(np.float32))
        if self.plane is None:
            self.plane = plane
        return len(self.buf)

    @property
    def done(self):
        return len(self.buf) >= self.need

    def finish(self):
        """Returns dict(median, sigma, plane) or None when unusable."""
        if len(self.buf) < 3 or self.plane is None:
            return None
        arr = np.stack(self.buf)
        med = np.nanmedian(arr, axis=0)
        mad = np.nanmedian(np.abs(arr - med[None, :, :]), axis=0)
        sigma = 1.4826 * np.where(np.isfinite(mad), mad, np.nan)
        return {'median': med, 'sigma': sigma, 'plane': self.plane,
                'shape': med.shape}


def save_ref(path: Path, ref):
    """Persist the reference with its recording plane — reloaded on start
    and carried inside snapshot bundles for offline replay."""
    path.parent.mkdir(parents=True, exist_ok=True)
    p = ref['plane']
    np.savez_compressed(
        path, median=np.nan_to_num(ref['median'], nan=np.nan),
        sigma=np.nan_to_num(ref['sigma'], nan=np.nan),
        n=np.asarray(p.n, np.float64), d=np.float64(p.d),
        resid=np.float64(getattr(p, 'resid_sigma_mm', np.nan)))


def load_ref(path: Path, shape, plane_cls):
    """Reload a saved reference (recorded at INFERENCE scale — the shape
    arg is informational only; process() resizes to its working scale).
    None when the file is missing or corrupt."""
    try:
        d = np.load(path, allow_pickle=False)
    except Exception:
        return None
    med = np.asarray(d.get('median', np.zeros(0)), np.float32)
    if med.ndim != 2 or not med.size:
        return None
    sig = np.asarray(d['sigma'], np.float32)
    pl = plane_cls(n=np.asarray(d['n'], np.float64),
                   d=float(d['d']), ok=True,
                   resid_sigma_mm=float(d.get('resid', np.nan)))
    return {'median': med, 'sigma': sig, 'plane': pl, 'shape': med.shape}


def ref_invalid(ref, plane, cfg):
    """The reference is bound to the scene it was recorded in. A confirmed
    change in the fitted plane (camera or table moved) voids it. A single
    frame with NO plane does not — occlusion is transient, not motion."""
    if ref is None or not plane.ok:
        return False
    rp = ref['plane']
    n1 = np.asarray(rp.n, np.float64)
    n2 = np.asarray(plane.n, np.float64)
    n1 = n1 / np.linalg.norm(n1)
    n2 = n2 / np.linalg.norm(n2)
    dot = abs(float(np.dot(n1, n2)))
    ang = np.degrees(np.arccos(np.clip(dot, -1.0, 1.0)))
    if ang > cfg.plane_normal_deg:
        return True
    if abs(rp.d - plane.d) > cfg.plane_d_mm:   # plane.d is already mm
        return True
    return False


def changed_by_ref(height, ref, cfg):
    """Pixels significantly ABOVE their recorded reference height — the new
    objects. Reference-invalid pixels count as changed only if they now
    have finite height (something appeared there)."""
    if ref is None or height is None:
        return np.ones(height.shape, bool) if height is not None else None
    med, sig = ref['median'], ref['sigma']
    finite = np.isfinite(height)
    diff = np.where(finite & np.isfinite(med), height - med, np.nan)
    thr = np.where(np.isfinite(sig),
                   np.maximum(cfg.diff_min_mm,
                              cfg.diff_sigma_mult * sig),
                   cfg.diff_min_mm)
    new = finite & ((diff > thr) | ~np.isfinite(med))
    return new
