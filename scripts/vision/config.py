"""Load config/vision_objects.yaml into typed dataclasses with safe fallbacks."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import warnings

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PATH = ROOT / "config" / "vision_objects.yaml"


@dataclass
class CameraCfg:
    near_mm: float = 100.0
    far_mm: float = 500.0
    display_filters: bool = True


@dataclass
class InferenceCfg:
    scale: float = 1.0
    every_n_frames: int = 1
    stale_ms: float = 2000.0
    stream_stale_ms: float = 1000.0


@dataclass
class TableCfg:
    roi_default: list = field(default_factory=lambda: [0.10, 0.30, 0.95, 0.98])
    clean_roi_default: list = field(default_factory=list)
    max_depth_mm: float = 700.0
    ransac_trials: int = 140
    ransac_samples: int = 4000
    inlier_tol_mm: float = 4.0
    min_points: int = 800
    min_inlier_ratio: float = 0.30
    max_sigma_mm: float = 6.0
    refit_exclude_objects: bool = True
    motion_normal_deg: float = 8.0
    motion_offset_mm: float = 30.0


@dataclass
class CandidateCfg:
    height_min_mm: float = 8.0
    resid_mult: float = 3.0
    max_height_mm: float = 800.0
    open_px: int = 3
    close_px: int = 5
    min_area_px: int = 250
    erode_px: int = 2
    erode_iter: int = 1
    split_min_peak_dist_px: int = 25
    split_min_peak_h_mm: float = 15.0
    watershed_enable: bool = True
    manual_min_height_mm: float = 3.0
    manual_box_px: int = 24
    # far/thin object handling — relax the pixel-area rule by depth, and
    # salvage thin components erased by the morphology open kernel
    far_depth_mm: float = 420.0     # objects beyond this may be smaller
    far_area_factor: float = 0.35   # min_area_px * factor at far depths
    thin_area_px: int = 60          # min salvageable erased-component area
    thin_max_add: int = 8           # cap salvaged thin candidates per frame
    speckle_margin_mm: float = 3.0  # thin-salvage must clear the threshold by this
    # P1 static self-mask (calibrated 'K' once per mount; the z gate applies
    # to CALIBRATION ONLY — only z < self_max_z_mm pixels CONNECTED to the
    # bottom frame edge can be part of the robot itself)
    self_max_z_mm: float = 180.0
    self_dilate_px: int = 5
    # no near-depth search gate — pixels at any depth can form candidates.
    # min_object_z_mm now only marks the gripper-workspace depth at which the
    # physical-area gate stops applying (close objects are small in mm).
    min_object_z_mm: float = 150.0
    # held/floating candidates: median z below held_z_frac of the LOCAL
    # table depth + median height above held_min_h_mm → skip on-table gates
    held_z_frac: float = 0.75
    held_min_h_mm: float = 15.0
    # colour flood self-mask is a fallback only — the calibrated static
    # mask ('K' to record) is the real self-exclusion
    self_flood: bool = False
    # ---- off-table / noise rejection -----------------------------------
    # table extent: largest closed+hole-filled inlier component must cover
    # at least this fraction of the search ROI, else no candidates at all
    extent_min_frac: float = 0.25
    extent_close_px: int = 7
    # support: candidate's outer ring must overlap table inliers
    support_min: float = 0.4
    support_ring_px: int = 8
    # >30% of the mask outside the table extent → 'off_table'
    off_table_frac: float = 0.30
    # flying pixels: 5x5 depth range above max(abs_mm, rel*z) excluded
    fly_abs_mm: float = 15.0
    fly_rel: float = 0.04
    # sparse cluster: <50% of the mask truly above the height threshold
    sparse_ratio: float = 0.5
    # physical min area: pixels²·z²/(fx·fy) in mm² (~14x14mm default)
    min_area_mm2: float = 200.0
    # ref-dead fallback: edge-touching + P90 height over this → tall_at_edge
    # (uses obj_filter.max_object_height_mm)


@dataclass
class RefCfg:
    """P2 empty-table reference: per-pixel median height of the empty scene.
    Candidates must exceed the reference by diff_min / sigma — fixed clutter
    (power strip, cables, base) matches the reference and drops out."""
    record_frames: int = 20
    diff_min_mm: float = 8.0
    diff_sigma_mult: float = 3.0
    plane_normal_deg: float = 2.0   # ref invalid when plane normal moves
    plane_d_mm: float = 5.0         # or when plane distance moves
    ref_max_frac: float = 0.6       # 'everything changed' sanity cap


@dataclass
class FilterCfg:
    """P3 physical size/shape gates, evaluated in millimetres — never pixels."""
    cable_min_w_mm: float = 8.0
    cable_aspect: float = 6.0
    max_edge_mm: float = 300.0
    max_object_height_mm: float = 200.0
    shadow_dab: float = 8.0         # P4: |dL| big & |dab| small = shadow
    # max_object_height_mm applies to ON-TABLE candidates only; a held or
    # floating surface is judged by the depth-side rules, not by its height
    # over the table.


@dataclass
class RgbScanCfg:
    """Wrist RGB supplemental channel: Lab-colour-difference candidates that
    do NOT need depth — thin objects, depth-holed objects, objects whose
    depth is one blob but whose RGB boundary is clear. 2-D only until the
    depth side confirms them."""
    enable: bool = True
    color_diff_min: float = 22.0    # Lab distance vs table colour
    open_px: int = 3
    min_area_px: int = 220          # at INFERENCE scale
    max_area_frac: float = 0.6      # reject 'the table itself'
    max_count: int = 8
    merge_iou: float = 0.5          # drop RGB cand overlapping a depth cand
    edge_band_px: int = 8           # ROI rim treated as curtain/border noise
    edge_touch_frac: float = 0.35   # rim share above this drops the blob


@dataclass
class MeasureCfg:
    min_valid_ratio: float = 0.6
    min_valid_px: int = 50
    outlier_mad_mult: float = 3.0
    outlier_min_width_mm: float = 10.0
    height_percentile: float = 90.0
    min_interior_px: int = 8


@dataclass
class TrackingCfg:
    iou_thr: float = 0.25
    max_centroid_frac: float = 0.12
    max_missed_frames: int = 8
    # tentative→confirmed: a track must match in confirm_n of the last
    # confirm_m DISTINCT frames before it earns a label
    confirm_m: int = 6
    confirm_n: int = 4


@dataclass
class SamCfg:
    enabled: bool = False
    mode: str = "subprocess"          # subprocess | inproc
    python: str = ""
    checkpoint: str = ""
    model_cfg: str = ""
    device: str = "cuda"
    box_expand: float = 0.15
    pos_points: int = 3
    neg_points: int = 2
    min_iou_vs_depth: float = 0.35
    max_table_coverage: float = 0.6
    max_area_growth: float = 6.0
    max_neighbor_overlap: float = 0.30
    manual_min_iou: float = 0.02
    manual_max_area_growth: float = 25.0
    rpc_timeout_s: float = 60.0      # kill a worker that stops answering


@dataclass
class GlobalCfg:
    roi_default: list = field(default_factory=lambda: [0.05, 0.25, 0.95, 0.98])
    rescan_every_s: float = 1.0
    color_diff_min: float = 18.0
    min_area_frac: float = 0.002
    open_px: int = 5
    iou_thr: float = 0.25
    max_missed_frames: int = 10
    border_band_px: int = 12
    edge_touch_frac: float = 0.45   # rim share above this is curtain/border noise


@dataclass
class SelectionCfg:
    stable_frames: int = 3        # consecutive matched frames -> 'stable'
    lost_frames: int = 4          # consecutive misses -> 'lost'
    ambig_iou: float = 0.35       # overlap fraction treated as ambiguity
    size_jump: float = 2.5        # per-frame area ratio treated as suspicious


@dataclass
class VisionConfig:
    camera: CameraCfg = field(default_factory=CameraCfg)
    inference: InferenceCfg = field(default_factory=InferenceCfg)
    table: TableCfg = field(default_factory=TableCfg)
    candidates: CandidateCfg = field(default_factory=CandidateCfg)
    measure: MeasureCfg = field(default_factory=MeasureCfg)
    tracking: TrackingCfg = field(default_factory=TrackingCfg)
    sam: SamCfg = field(default_factory=SamCfg)
    global_cam: GlobalCfg = field(default_factory=GlobalCfg)
    selection: SelectionCfg = field(default_factory=SelectionCfg)
    rgb_scan: RgbScanCfg = field(default_factory=RgbScanCfg)
    reference: RefCfg = field(default_factory=RefCfg)
    obj_filter: FilterCfg = field(default_factory=FilterCfg)
    path: str = ""


def _fill(section: str, dc, data: dict):
    if not isinstance(data, dict):
        return dc
    keys = dc.__dataclass_fields__
    for key, val in data.items():
        if key in keys:
            setattr(dc, key, val)
        else:
            # silent drops are how speckle_margin_mm died — warn, never
            # hard-fail, so forward-compat yaml still loads
            warnings.warn(
                f"vision yaml: unknown key '{section}.{key}' ignored",
                stacklevel=3)
    return dc


def load_config(path: str | Path | None = None) -> VisionConfig:
    cfg = VisionConfig()
    p = Path(path) if path else DEFAULT_PATH
    cfg.path = str(p)
    if not p.exists():
        return cfg
    data = yaml.safe_load(p.read_text()) or {}
    for section, dc in (
            ("camera", cfg.camera), ("inference", cfg.inference),
            ("table", cfg.table), ("candidates", cfg.candidates),
            ("measure", cfg.measure), ("tracking", cfg.tracking),
            ("sam", cfg.sam), ("global_cam", cfg.global_cam),
            ("selection", cfg.selection), ("rgb_scan", cfg.rgb_scan),
            ("reference", cfg.reference), ("obj_filter", cfg.obj_filter)):
        _fill(section, dc, data.get(section))
    return cfg
