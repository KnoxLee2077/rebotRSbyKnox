"""Shared result types. Everything is expressed in the wrist RGB-aligned
pixel frame: depth in millimetres, 3-D points in metres in the camera frame.
These types say nothing about grasps — every object is only a *candidate*."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np


@dataclass
class FramePacket:
    """One synchronized RGB + aligned-depth pair from the wrist camera."""
    seq: int
    t_capture: float            # time.monotonic() at capture
    hw_ts_ms: float | None      # hardware timestamp if the SDK provides one
    rgb: np.ndarray             # (H, W, 3) uint8 BGR
    mm: np.ndarray              # (H, W) float32 measurement depth, mm, raw aligned
    valid: np.ndarray           # (H, W) bool: measured, finite, > 0
    mm_view: np.ndarray         # (H, W) float32 display depth (SDK filtered); may equal mm
    k: dict | None              # color intrinsics {fx, fy, cx, cy, width, height}


@dataclass
class PlaneState:
    ok: bool
    reason: str = ""
    n: np.ndarray | None = None     # unit normal, camera side positive
    d: float | None = None          # plane offset so n·p + d = 0, mm
    resid_sigma_mm: float = float("nan")
    inlier_ratio: float = 0.0
    n_inliers: int = 0

    def height(self, xyz_mm: np.ndarray) -> np.ndarray:
        """Signed distance to plane (mm) for (…, 3) camera-frame points."""
        return xyz_mm @ self.n + self.d


@dataclass
class Candidate:
    mask: np.ndarray                # (H, W) bool at full RGB resolution
    contour: np.ndarray             # (N, 1, 2) int32 for cv2
    bbox: tuple                     # x, y, w, h
    interior: np.ndarray            # (H, W) bool, eroded measurement region
    peak_h_mm: float = float("nan")
    suspected_multi: bool = False   # looks like touching objects we cannot split
    source: str = "depth"           # depth | sam | manual
    sam_failed: bool = False
    sam_reject_reason: str = ""
    suppressed: bool = False        # operator removed it
    uncertain: bool = False         # thin, clicked without usable height, or otherwise not trusted
    skip_measure: bool = False      # interior must stay empty: do not measure surrounding table depth
    edge_truncated: bool = False    # mask touches the ROI boundary — contour incomplete by definition
    mask_version: int = 0           # >0 after pos/neg-point manual edits


@dataclass
class InstanceMetrics:
    status: str                     # ok | insufficient | empty_interior
    reason: str = ""
    z_mm: float | None = None       # median depth of object surface along the axis
    height_mm: float | None = None  # robust height above table (P90 of valid points)
    valid_depth_ratio: float = 0.0
    interior_px: int = 0
    surface_point_camera_m: tuple | None = None  # visible-surface rep point, camera frame, metres


@dataclass
class Instance:
    label: str                      # W01, G01, ...
    track_id: int
    cand: Candidate
    metrics: InstanceMetrics | None = None
    graspability: str = "unverified"
    missed: int = 0

    def z_text(self) -> str:
        return f"{self.metrics.z_mm:.0f} mm" if self.metrics and self.metrics.z_mm is not None else "N/A"

    def h_text(self) -> str:
        return f"{self.metrics.height_mm:.0f} mm" if self.metrics and self.metrics.height_mm is not None else "N/A"


@dataclass
class SceneResult:
    """Everything the UI draws for one wrist frame — only ever shown on the
    frame it was computed from, identified by frame_seq."""
    frame_seq: int
    t_capture: float
    t_done: float
    rgb: np.ndarray                 # the exact frame the masks came from
    mm: np.ndarray
    mm_view: np.ndarray
    valid: np.ndarray
    k: dict | None
    plane: PlaneState
    height_map: np.ndarray | None   # signed height above plane, mm, nan invalid
    obj_mask: np.ndarray | None     # union of candidate masks
    instances: list = field(default_factory=list)
    table_roi: tuple | None = None  # x, y, w, h used for this result
    clean_roi: tuple | None = None
    search_poly: list | None = None    # polygon vertices actually used
    exclusion_polys: list = field(default_factory=list)
    self_polys: list = field(default_factory=list)  # robot/gripper zones
    auto_self: np.ndarray | None = None   # self-mask (static and/or flood)
    rgb_ghosts: list = field(default_factory=list)  # rgb-only ghosts 'nd?'
    tentative: list = field(default_factory=list)   # unconfirmed tracks
    table_extent: np.ndarray | None = None          # 'is-table' full-res
    flying: np.ndarray | None = None                # noise pixels excluded
    rejected: list = field(default_factory=list)    # (mask, reason) drops
    roi_version: int = 0               # ROI set version this result used
    warnings: list = field(default_factory=list)
    rejects: dict = field(default_factory=dict)   # where candidates were lost
    model_versions: dict = field(default_factory=dict)
    hw_ts_ms: float | None = None

    def age_ms(self, now: float) -> float:
        """Age from IMAGE CAPTURE time, not inference completion — a slow
        pipeline must show its age, not look fresh."""
        return (now - self.t_capture) * 1000.0

    def infer_ms(self) -> float:
        """Wall time the pipeline spent computing this result."""
        return (self.t_done - self.t_capture) * 1000.0


def presentation(result: SceneResult | None, now: float, stale_ms: float) -> dict:
    """How the UI may use a result.

    source 'result' shows the frame the masks were computed on.
    source 'live' shows the newest capture and must not be painted with those masks.
    targets_valid is false when the result is missing or older than stale_ms:
    an expired result is not a target.
    """
    if result is None:
        return {"source": "live", "draw_masks": False, "targets_valid": False,
                "stale": False}
    stale = result.age_ms(now) > float(stale_ms)
    if stale:
        return {"source": "live", "draw_masks": False, "targets_valid": False,
                "stale": True}
    return {"source": "result", "draw_masks": True, "targets_valid": True,
            "stale": False}


def allow_mask_on_frame(result: SceneResult | None, frame_seq: int,
                        now: float, stale_ms: float,
                        current_roi_version: int | None = None) -> bool:
    """A mask may be drawn only on its own frame, and only while the result is fresh.

    current_roi_version, when given, also binds the mask to the ROI set it
    was computed under — a result from an older ROI version is not usable.
    """
    if result is None or result.frame_seq != frame_seq:
        return False
    if current_roi_version is not None \
            and result.roi_version != current_roi_version:
        return False
    return bool(presentation(result, now, stale_ms)["draw_masks"])


class Validity(NamedTuple):
    ok: bool
    reason: str          # '' when ok


def view_moved(result) -> bool:
    """Plane-change warnings on a result mean the wrist view — hence every
    measurement derived from that frame — moved; the result's geometry is
    void even while it is still fresh."""
    return result is not None and any(
        '作废' in w or '视角变化' in w or 'moved' in w
        for w in result.warnings)


def result_validity(result, now, *, stale_ms, stream_stale_ms,
                    last_capture_t, capture_error=None,
                    current_roi_version=None, moving=False,
                    stable_since=0.0) -> Validity:
    """THE one target-validity check shared by display, clicks, lock
    updates, coordinate output and saved bundles.

    `now` and `last_capture_t` are monotonic CAPTURE-clock times — a UI
    refresh never extends validity; the moment the data behind a target
    can no longer be trusted the target is not valid, even if no newer
    frame exists to replace it. Checks run in order, first failure wins.
    """
    if capture_error:
        return Validity(False, 'capture_error')
    if (now - last_capture_t) * 1000.0 > float(stream_stale_ms):
        return Validity(False, 'stream_stale')
    if result is None:
        return Validity(False, 'no_result')
    if result.age_ms(now) > float(stale_ms):
        return Validity(False, 'result_stale')
    if current_roi_version is not None \
            and result.roi_version != current_roi_version:
        return Validity(False, 'roi_version')
    if moving:
        return Validity(False, 'camera_moving')
    if stable_since != 0 and result.t_capture < stable_since:
        return Validity(False, 'pre_motion')
    if view_moved(result):
        return Validity(False, 'view_moved')
    return Validity(True, '')


@dataclass
class GlobalObject:
    """2-D candidate on the Insta360 view. No depth exists for it; never
    carries wrist measurements and never shares wrist identities."""
    label: str
    track_id: int
    mask: np.ndarray | None
    contour: np.ndarray
    bbox: tuple
    uncertain: bool = False
    suppressed: bool = False
