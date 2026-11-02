"""Hand-eye calibration interface.

T_base_camera(q) = T_base_flange(q) @ T_flange_camera

Rules baked in:
- 'file loaded' / 'file declares verified' / 'verified record exists' are
  three separate things. A legacy npz with a bare matrix is imported only
  through the explicit compatibility path and stays UNVERIFIED.
- The transform direction is not guessed from the key name: files must
  declare source_frame (a camera frame) and target_frame (a flange-like
  frame) consistent with p_flange = T @ p_camera — inverted declarations
  are rejected, never silently flipped.
- Internal units are metres. units='mm' files are importable ONLY through
  the recorded explicit conversion; missing or unknown units cannot pass
  the metadata path.
- 'verified' must be a real bool scalar — strings/arrays/numbers raise.
- Which camera frame the extrinsic refers to (rgb_optical / depth_optical /
  camera_body) matters for aligned-depth projections and is checked, not
  defaulted.
- Joint state must be timestamped WITH the image. A small |dt| proves
  correspondence but not freshness — with t_now provided, stale captures
  are reported 'outdated'; without t_now freshness is 'not assessed'.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .model import FLANGE_FRAME, RobotModel
from .solve import validate_se3

# Camera frame kinds for depth-projected points:
#   'rgb_optical'  - Orbbec RGB optical frame (z forward, x right, y down)
#   'depth_optical'- depth optical frame (may differ from RGB)
#   'camera_body'  - rigid body frame of the camera itself
CAMERA_FRAME_KINDS = ('rgb_optical', 'depth_optical', 'camera_body', 'unknown')
CAMERA_SOURCE_FRAMES = ('rgb_optical', 'depth_optical', 'camera_body')
# flange-like frames the wrist camera is bolted to (target of the transform)
FLANGE_TARGET_FRAMES = ('flange', 'link6', 'wrist')

Matrix_key_candidates = ('T_flange_camera', 'T_result', 'T_cam2gripper')


@dataclass
class HandEye:
    T_flange_camera: np.ndarray  # (4,4): p_flange = T @ p_camera (METRES)
    camera_frame: str            # which camera frame the transform refers to
    source: str
    verified: bool               # strict bool from file metadata
    status: str
    meta: dict = field(default_factory=dict)


def _strict_bool(v, name):
    """Return v as bool only if it really IS a bool scalar."""
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    raise ValueError(
        f'{name} must be a bool scalar, got {type(v).__name__}: {v!r}')


def _check_frames(meta, path):
    src, tgt = meta.get('source_frame'), meta.get('target_frame')
    if src is None and tgt is None:
        return False  # no frame declarations -> legacy path
    if src not in CAMERA_SOURCE_FRAMES:
        raise ValueError(
            f'{path}: source_frame {src!r} is not a camera frame '
            f'{CAMERA_SOURCE_FRAMES} (transform direction is camera->flange)')
    if tgt not in FLANGE_TARGET_FRAMES:
        raise ValueError(
            f'{path}: target_frame {tgt!r} is not a flange-like frame '
            f'{FLANGE_TARGET_FRAMES} — if the file holds the INVERSE '
            'transform (flange->camera), invert it before storing')
    return True


def _apply_units(T, meta, path):
    """Scale the translation to metres per the declared units."""
    u = meta.get('units')
    if u in (None, 'm'):
        if u is None:
            return None  # missing units -> caller decides (legacy path)
        return T, ''
    if u == 'mm':
        T = T.copy()
        T[:3, 3] = T[:3, 3] / 1000.0
        return T, 'mm->m translation divided by 1000'
    raise ValueError(f'{path}: unsupported units {u!r} (allowed: m, mm)')


def load_hand_eye(path, *, assumed_semantics=None,
                  assumed_units=None, camera_frame=None) -> HandEye | None:
    """Load a hand_eye.npz with strict metadata validation.

    Full-metadata path requires: a recognised matrix key, SE(3) validity,
    units ('m', or 'mm' with recorded conversion), source_frame (a camera
    frame), target_frame (a flange-like frame). 'verified' when present
    must be a strict bool scalar.

    Files missing required metadata load ONLY via the explicit legacy
    declaration `assumed_semantics='flange_camera'` (+ optional
    `assumed_units='m'|'mm'`) and are verified=False either way.

    `camera_frame` sets which camera frame the matrix refers to; when the
    file also declares it, they must agree.
    """
    if path is None:
        return None
    path = Path(path)
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as data:
        keys = set(data.files)
        key = next((k for k in Matrix_key_candidates if k in keys), None)
        if key is None:
            raise ValueError(f'{path}: no recognised transform key '
                             f'{Matrix_key_candidates}')
        T = np.asarray(data[key], float)
        explicit_key = (key == 'T_flange_camera')
        meta = {}
        for k in ('source_frame', 'target_frame', 'camera_frame', 'verified',
                  'units', 'stamp', 'method'):
            if k in keys:
                v = data[k]
                meta[k] = v.item() if v.ndim == 0 else v.tolist()
        errors = []
        if 'errors' in keys:
            errors = np.asarray(data['errors']).tolist()
    err = validate_se3(T, name=str(path))
    if err is not None:
        raise ValueError(err)

    # --- metadata validation (hard errors, never silently fixed) ---
    frames_declared = _check_frames(meta, path)
    if 'verified' in meta:
        meta['verified'] = _strict_bool(meta['verified'], f'{path}: verified')
    unit_result = _apply_units(T, meta, path)
    if unit_result is None and assumed_units in ('m', 'mm'):
        meta['units'] = assumed_units
        unit_result = _apply_units(T, meta, path)
    if unit_result is not None:
        T, conv = unit_result
        if conv:
            meta['unit_conversion'] = conv

    complete = explicit_key and frames_declared and unit_result is not None
    if not complete:
        if assumed_semantics != 'flange_camera':
            missing = [n for n, ok in
                       (('explicit key', explicit_key),
                        ('frame metadata', frames_declared),
                        ('units', unit_result is not None)) if not ok]
            raise ValueError(
                f'{path}: incomplete metadata (missing: {", ".join(missing)}) '
                "— legacy import requires assumed_semantics='flange_camera' "
                "(and assumed_units='m'|'mm' when units are absent), passed "
                'only if the file really holds p_flange = T @ p_camera '
                'in the declared units')
    frame_kind = camera_frame or meta.get('camera_frame', 'unknown')
    if frame_kind not in CAMERA_FRAME_KINDS:
        raise ValueError(
            f'camera_frame {frame_kind!r} not in {CAMERA_FRAME_KINDS}')
    if 'camera_frame' in meta and camera_frame and \
            meta['camera_frame'] != camera_frame:
        raise ValueError(
            f'camera_frame mismatch: file declares {meta["camera_frame"]!r}, '
            f'caller passed {camera_frame!r} — fix one, do not guess')
    meta['camera_frame'] = frame_kind
    if errors:
        meta['errors_px'] = errors
    verified = meta.get('verified', False) and complete
    if verified:
        status = ('verified (file declares a completed check — still file-'
                  'declared, not an independent verification)')
    elif complete:
        status = 'loaded — metadata present, not yet verified'
    else:
        status = 'loaded — LEGACY file, semantics assumed, UNVERIFIED'
    return HandEye(T_flange_camera=T, camera_frame=frame_kind,
                   source=str(path), verified=verified, status=status,
                   meta=meta)


@dataclass
class CameraConversion:
    """Result of a camera->base conversion: the point plus honesty fields."""
    point: np.ndarray | None
    sync_status: str          # 'matched'|'stale'|'outdated'|'unknown'
    dt_s: float | None
    camera_frame: str
    verified: bool
    status: str
    freshness: str = 'not assessed'   # 'age checked'|'age not assessed'|'no stamps'


def t_base_camera(robot: RobotModel, q6,
                  hand_eye: HandEye | None) -> np.ndarray | None:
    """Camera frame in base_link at THIS joint state, or None if uncalibrated."""
    if hand_eye is None:
        return None
    T_flange = robot.placement(q6, FLANGE_FRAME).homogeneous
    return T_flange @ hand_eye.T_flange_camera


def camera_point_to_base(robot: RobotModel, q6_at_capture,
                         hand_eye: HandEye | None, p_cam, *,
                         image_stamp=None, state_stamp=None,
                         max_dt_s=0.2, t_now=None,
                         max_age_s=None) -> CameraConversion:
    """Surface point from the wrist camera -> base_link.

    q6_at_capture must be the joint state captured WITH the image.
    |image_stamp - state_stamp| <= max_dt_s proves correspondence; passing
    t_now + max_age_s additionally proves the capture is FRESH — a matched
    but hour-old capture reports 'outdated', not 'matched'.
    """
    if hand_eye is None:
        return CameraConversion(None, 'unknown', None, 'none', False,
                                'no hand-eye calibration loaded',
                                'no stamps')
    dt = None
    sync = 'unknown'
    fresh = 'no stamps'
    if image_stamp is not None and state_stamp is not None:
        try:
            dt = abs(float(image_stamp) - float(state_stamp))
        except (TypeError, ValueError):
            dt = None
        if dt is not None and math.isfinite(dt):
            sync = 'matched' if dt <= max_dt_s else 'stale'
            if t_now is not None and max_age_s is not None:
                age = abs(float(t_now) - max(float(image_stamp),
                                             float(state_stamp)))
                fresh = 'age checked'
                if age > max_age_s:
                    sync = 'outdated'
            else:
                fresh = 'age not assessed (t_now/max_age_s not given)'
    T = t_base_camera(robot, q6_at_capture, hand_eye)
    p = np.asarray(p_cam, float)
    if p.shape != (3,) or not np.all(np.isfinite(p)):
        raise ValueError('camera point must be 3 finite numbers (metres)')
    point = T[:3, :3] @ p + T[:3, 3]
    return CameraConversion(point, sync, dt, hand_eye.camera_frame,
                            hand_eye.verified, hand_eye.status, fresh)
