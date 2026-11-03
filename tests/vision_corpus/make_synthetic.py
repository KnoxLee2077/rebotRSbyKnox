#!/usr/bin/env python3
"""Regenerate the synthetic corpus payloads — deterministic, no camera.

Writes rgb.png / depth_mm.npy / valid.png / meta.json (+ self_mask.png where
a case needs one) into tests/vision_corpus/cases/<case_id>/. These files are
git-ignored on purpose (see .gitignore): they are GENERATED artifacts, and
the same command must reproduce them byte-for-byte on any machine:

    python tests/vision_corpus/make_synthetic.py           # all cases
    python tests/vision_corpus/make_synthetic.py synth_empty_desk ...

Determinism: numpy default_rng streams are stable across numpy versions;
cv2.imwrite PNG encoding and np.save are byte-stable. Scene layout is fixed
by integer constants below — no randomness is left unseeded.

Scenes are built at the real wrist geometry (848x530, factory intrinsics)
so pixel-based gates (min_area_px, open_px, thin_area_px) mean the same
thing here as on hardware. The table is a tilted plane ~330-435mm deep so
the fit is a real RANSAC job, not a frontal slab.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from vision.depth_metrics import rays, valid_mask          # noqa: E402

W, H = 848, 530
# Factory intrinsics of the wrist camera (same as the real bundles record).
K = {"fx": 407.8253479003906, "fy": 408.0997314453125,
     "cx": 424.1702880859375, "cy": 265.1065368652344,
     "width": W, "height": H}
RX, RY, _ = rays((H, W), K)

# Same rect the production roi_default [0.10,0.30,0.95,0.98] lands on at
# this resolution — written into meta.json so a yaml default change can
# never silently move a case's search region.
TABLE_ROI = [84, 159, 720, 360]

TABLE_BGR = (160, 152, 146)      # grey-beige table
OBJ_BGR = (50, 60, 190)          # red-brick object paint
SELF_BGR = (40, 40, 42)          # dark gripper paint


def _plane_mm(n, d, noise=0.35, seed=3):
    """Depth of a tilted plane along each camera ray + gaussian noise.

    n,d describe n·p + d = 0 in camera frame (mm). Pixels whose ray would
    meet the plane behind the camera get 0 (invalid).
    """
    nn = np.asarray(n, np.float64)
    nn = nn / np.linalg.norm(nn)
    denom = nn[0] * RX + nn[1] * RY + nn[2]
    z = np.where(np.abs(denom) > 1e-9, -d / denom, 0.0)
    z = np.where((z > 0) & np.isfinite(z), z, 0.0)
    rng = np.random.default_rng(seed)
    mm = z + rng.normal(0, noise, (H, W))
    return np.where(z > 0, mm, 0.0).astype(np.float32)


def _lift(mm, x0, y0, w, h, delta):
    """Raise a rect `delta` mm toward the camera (object top above table)."""
    out = mm.copy()
    out[y0:y0 + h, x0:x0 + w] -= delta
    return out


def _base_rgb():
    rgb = np.zeros((H, W, 3), np.uint8)
    rgb[:] = TABLE_BGR
    return rgb


def _paint(rgb, x0, y0, w, h, bgr=OBJ_BGR):
    rgb[y0:y0 + h, x0:x0 + w] = bgr
    return rgb


def _meta(notes):
    return {"intrinsics": K, "table_roi": list(TABLE_ROI),
            "clean_roi": None, "generator": "make_synthetic.py",
            "notes": notes}


# --- standard scenes --------------------------------------------------------

def _table_mid():
    """Table normal tilted ~17.5°: depth ~435mm at ROI top, ~333mm bottom."""
    return _plane_mm((0, -0.3007, -0.9537), 380)


def _table_far():
    """Steeper tilt ~20.5°: ~503mm at ROI top (past far_depth_mm=420)."""
    return _plane_mm((0, -0.35, -0.9367), 430)


# --- case builders ----------------------------------------------------------
# Each returns (rgb, mm, meta, extra_files) — extra_files are extra PNG
# payloads (e.g. a self-mask) written next to the standard three.

def case_empty_desk():
    return _base_rgb(), _table_mid(), _meta(
        "clean tilted table ~330-435mm, no objects"), {}


def case_multi_object():
    rgb = _base_rgb()
    mm = _table_mid()
    for (x, y, s, lf) in ((200, 300, 50, 50), (450, 350, 45, 70),
                          (600, 280, 40, 40)):
        mm = _lift(mm, x, y, s, s, lf)
        rgb = _paint(rgb, x, y, s, s)
    return rgb, mm, _meta("three raised boxes 40-50px, lift 40-70mm"), {}


def case_far_small():
    """~18mm object at z~468mm — under min_area_px, survives only via the
    far-depth area relax; lands as an uncertain candidate."""
    rgb = _base_rgb()
    mm = _table_far()
    mm = _lift(mm, 400, 170, 18, 18, 30)
    rgb = _paint(rgb, 400, 170, 18, 18)
    return rgb, mm, _meta("18x18 box lift 30mm on the far table part"), {}


def case_plane_fail():
    """Uniform noise depth — no planar consensus, honest plane failure."""
    rng = np.random.default_rng(11)
    mm = rng.uniform(200, 700, (H, W)).astype(np.float32)
    return _base_rgb(), mm, _meta("uniform 200-700mm noise; no plane"), {}


def case_thin_bar():
    """~2mm x ~130mm bar, 12mm above the table — the 3px open kernel erases
    it; the thin-salvage channel must recover it (uncertain, cable-hidden)."""
    rgb = _base_rgb()
    mm = _table_mid()
    mm = _lift(mm, 350, 300, 130, 2, 12)
    rgb = _paint(rgb, 350, 300, 130, 2)
    return rgb, mm, _meta("2x130px bar lift 12mm — open-erased, thin path"), {}


def case_small_degraded():
    """~4mm-wide bar: survives open as a hairline whose eroded interior is
    empty — must measure 'degraded' on the uneroded mask, never n/a."""
    rgb = _base_rgb()
    mm = _table_mid()
    mm = _lift(mm, 350, 300, 150, 4, 12)
    rgb = _paint(rgb, 350, 300, 150, 4)
    return rgb, mm, _meta("4x150px bar lift 12mm — degraded measure"), {}


def case_small_lost():
    """~14mm box at ~380mm: below min_area_px with no far relax — the honest
    miss the rejects table must count (below_min_area), not a silent zero."""
    rgb = _base_rgb()
    mm = _table_mid()
    mm = _lift(mm, 400, 300, 14, 14, 30)
    rgb = _paint(rgb, 400, 300, 14, 14)
    return rgb, mm, _meta("14x14 box lift 30mm — below detection floor"), {}


def case_near_held():
    """Floating 40x40 block at z=120 (held/floating exemption path) plus a
    normal on-table box. Near objects are candidates like any other."""
    rgb = _base_rgb()
    mm = _table_mid()
    mm[240:280, 300:340] = 140.0
    rgb[240:280, 300:340] = SELF_BGR
    mm = _lift(mm, 600, 300, 50, 50, 50)
    rgb = _paint(rgb, 600, 300, 50, 50)
    return rgb, mm, _meta("held 40x40 block z=140 + one table box"), {}


def case_self_mask():
    """Same scene as near_held but the near block is covered by a calibrated
    static self-mask: excluded from the search ROI before components run."""
    rgb, mm, meta, _ = case_near_held()
    sm = np.zeros((H, W), np.uint8)
    sm[235:285, 295:345] = 255
    meta = _meta("near_held scene + self_mask.png covers the near block")
    meta["self_mask"] = "self_mask.png"
    return rgb, mm, meta, {"self_mask.png": sm}


def case_thin_speckle():
    """2x140px fragment lifted only 10mm: its P90 height (~10.2mm) clears the
    8mm threshold but sits inside the 3mm speckle margin — the margin gate
    must drop it as depth noise, not salvage it as a phantom thin object."""
    rgb = _base_rgb()
    mm = _table_mid()
    mm = _lift(mm, 350, 300, 140, 2, 10)
    rgb = _paint(rgb, 350, 300, 140, 2)
    return rgb, mm, _meta("2x140px bar lift 10mm — inside the speckle band"), {}


def case_far_thin():
    """2x25px (50px) bar on the far table (z~473mm, past far_depth_mm=420):
    erased by the open kernel and below thin_area_px=60 — the far-relax
    floor (60*0.35=21) never applies because the thin_min check runs first
    (deferred ordering issue, see Phase-B assessment). Pins the drop and
    the below_thin_area counter that makes it observable."""
    rgb = _base_rgb()
    mm = _table_far()
    mm = _lift(mm, 400, 200, 25, 2, 15)
    rgb = _paint(rgb, 400, 200, 25, 2)
    return rgb, mm, _meta("2x25px far bar z~473 — under the thin floor"), {}


def case_sam_mock():
    """multi_object payload replayed under sam.mode='mock': the corpus mock
    transport returns an ellipse inscribed in each prompt box, so every
    depth candidate is adopted with source 'sam'."""
    rgb, mm, meta, extra = case_multi_object()
    meta = _meta("three raised boxes — sam.mode=mock smoke case")
    return rgb, mm, meta, extra


CASES = {
    "synth_empty_desk": case_empty_desk,
    "synth_multi_object": case_multi_object,
    "synth_far_small": case_far_small,
    "synth_plane_fail": case_plane_fail,
    "synth_thin_bar": case_thin_bar,
    "synth_small_degraded": case_small_degraded,
    "synth_small_lost": case_small_lost,
    "synth_near_held": case_near_held,
    "synth_self_mask": case_self_mask,
    "synth_thin_speckle": case_thin_speckle,
    "synth_far_thin": case_far_thin,
    "synth_sam_mock": case_sam_mock,
}


def main(case_ids=None):
    root = Path(__file__).resolve().parent
    for case_id, build in CASES.items():
        if case_ids and case_id not in case_ids:
            continue
        d = root / "cases" / case_id
        d.mkdir(parents=True, exist_ok=True)
        rgb, mm, meta, extra = build()
        cv2.imwrite(str(d / "rgb.png"), rgb)
        np.save(str(d / "depth_mm.npy"), mm.astype(np.float32))
        cv2.imwrite(str(d / "valid.png"),
                    valid_mask(mm).astype(np.uint8) * 255)
        (d / "meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
        for name, img in extra.items():
            cv2.imwrite(str(d / name), img)
        print(f"[corpus] wrote {case_id} -> {d}", flush=True)


if __name__ == "__main__":
    main(set(sys.argv[1:]) or None)
