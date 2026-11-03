"""Target lock state machine — selection_id separate from detection ids.

A detection label (W03, track_id 7) is volatile: it can vanish, merge, split
or be recycled. A SELECTION is the user's decision to track "that object" —
it gets its own selection_id and an explicit state machine instead of just
a bool.

Observation input is UNIFIED for both cameras through `_obs()`:
wrist Instance (has .cand.mask + metrics) and GlobalObject (has .mask,
never depth) are both normalised to (mask, track_id, label) — a global
observation can never produce localization_valid=True, no matter how
stable the lock is.

States:
    none        - nothing selected
    pending     - selected, waiting for stable observation across frames
    stable_ok   - identity stable AND localization (valid depth) valid
    stable_nod  - identity stable, depth insufficient (2-D identity kept)
    uncertain   - occlusion / ambiguity suspected (split, merge, similar
                  candidates); identity may not be unique
    lost        - target vanished; last reliable contour kept as a
                  TIME-STAMPED REFERENCE only — never reported as current,
                  and NEVER auto-recovered by a lookalike (v1 rule: user
                  must re-select)
    expired     - the data behind the target stopped being trustworthy
                  (stream stale, no fresh observation in max_age_ms);
                  identity kept for display only, terminal like 'lost' —
                  only a new select() makes the lock usable again

Other rules this implements:
  - stability counts distinct NEW observation frames — re-feeding the same
    frame_seq never accumulates stability
  - the target disappearing must never silently re-lock a nearby object
  - `execution_permitted` is ALWAYS False — vision is not a command
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np

STATES = ('none', 'pending', 'stable_ok', 'stable_nod', 'uncertain',
          'lost', 'expired')

STABLE_FRAMES = 3          # consecutive matched NEW frames before 'stable'
LOST_FRAMES = 4            # consecutive misses before 'lost'
AMBIG_IOU = 0.35           # another instance overlapping this much => ambiguous
SIZE_JUMP = 2.5            # area ratio change per frame above this => suspicious


def _obs(inst):
    """Normalise wrist Instance or GlobalObject to (mask, track_id, label).
    Raises a clear error on anything else — no silent field-miss crashes."""
    if inst is None:
        return None
    if hasattr(inst, 'cand'):
        return inst.cand.mask, inst.track_id, inst.label
    if hasattr(inst, 'mask') and hasattr(inst, 'track_id') \
            and hasattr(inst, 'label'):
        return inst.mask, inst.track_id, inst.label
    raise TypeError(f'unsupported observation type {type(inst).__name__}: '
                    'need .cand/.mask+.track_id+.label')


@dataclass
class SelectionRecord:
    """What a click committed — bound to the exact frame it happened on."""
    selection_id: int
    camera: str                # 'wrist' | 'global'
    frame_seq: int
    roi_version: int
    result_seq: int            # inference result version the mask came from
    track_id: int
    label: str
    u: int
    v: int
    t_selected: float


@dataclass
class TargetLock:
    """One user-locked target on ONE camera (wrist or global)."""
    stable_frames: int = STABLE_FRAMES
    lost_frames: int = LOST_FRAMES
    ambig_iou: float = AMBIG_IOU
    size_jump: float = SIZE_JUMP
    depth_capable: bool = True   # False for the 2-D-only global camera
    max_age_ms: float = 2000.0   # observation expiry (capture-time based)
    _next_id: ClassVar[int] = 0

    def __post_init__(self):
        self.state = 'none'
        self.record: SelectionRecord | None = None
        self.last_good = None            # (t, mask-copy) reference snapshot
        self._streak = 0
        self._missed = 0
        self._area_ref = 0.0
        self._seen_seq: set = set()      # distinct frames counted for stability
        self._last_obs_t = None          # capture t of the last real observation
        self.reason = ''
        self.mask_version = 0

    # ------------------------------------------------ select / deselect
    def select(self, camera, inst, frame_seq, roi_version, result_seq, u, v,
               now=None, t_capture=None):
        mask, track_id, label = _obs(inst)
        TargetLock._next_id += 1
        now = time.monotonic() if now is None else now
        self.record = SelectionRecord(TargetLock._next_id, camera, frame_seq,
                                      roi_version, result_seq, track_id,
                                      label, u, v, now)
        self._last_obs_t = t_capture if t_capture is not None else now
        self.state = 'pending'
        self._streak = 0
        self._missed = 0
        self._seen_seq = set()
        self._area_ref = float(mask.sum())
        self.reason = 'selected — waiting for stable observation'
        self.mask_version = 0
        return self.record

    def cancel(self):
        self.state = 'none'
        self.record = None
        self.last_good = None
        self._seen_seq = set()
        self._last_obs_t = None
        self.reason = 'cancelled by user'

    def invalidate(self, reason):
        """Externally void the selection (ROI/view/geometry changed): same
        terminal semantics as 'lost' — last_good kept as reference only,
        never self-recovers, re-selection requires user confirmation."""
        if self.record is not None and self.state != 'none':
            self.state = 'lost'
            self.reason = (f'invalidated: {reason}; re-selection requires '
                           'user confirmation')

    # ------------------------------------------------ per-loop expiry
    def tick(self, now, usable=True, reason=''):
        """Expiry check the caller runs every UI loop: the target stops
        being usable the moment its data can't be trusted — even when no
        new frame arrives. `usable` is the shared result/stream validity;
        freshness ages from the last real observation's CAPTURE time
        (misses never refresh it). 'expired' is terminal like 'lost'."""
        if self.record is None or self.state in ('none', 'lost', 'expired'):
            return
        if not usable:
            self._expire(reason or 'data not usable')
            return
        if self._last_obs_t is not None \
                and (now - self._last_obs_t) * 1000.0 > self.max_age_ms:
            self._expire(
                f'no fresh observation for '
                f'{(now - self._last_obs_t) * 1000.0:.0f} ms')

    def _expire(self, reason):
        self.state = 'expired'
        self.reason = (f'expired: {reason} — '
                       '已过期，重新点击确认后才能使用')

    # ------------------------------------------------ per-frame update
    def update(self, inst, metrics_ok: bool, ambiguous: bool,
               frame_seq: int | None = None, now=None, t_capture=None):
        """Called every fresh inference frame while a selection exists.

        inst      : wrist Instance or GlobalObject (matched), or None
        metrics_ok: valid depth/measurement this frame (always False for
                    the depth-less global camera)
        frame_seq : inference result seq — the same seq twice is ONE
                    observation, it must not add stability again
        t_capture : capture time of the frame inst was observed in —
                    only a hit refreshes the expiry clock
        """
        if self.state == 'none' or self.record is None:
            return
        now = time.monotonic() if now is None else now
        # Once lost or expired the lock never self-recovers — a lookalike
        # reappearing is not the user's object until they re-select it.
        if self.state in ('lost', 'expired'):
            return
        # distinct-frame gating for BOTH branches: the same result seq
        # re-sent is ONE observation — no extra stability, no extra miss.
        # frame_seq=None keeps the legacy every-call-counts behaviour.
        if frame_seq is not None:
            if frame_seq in self._seen_seq:
                return
            self._seen_seq.add(frame_seq)
            if len(self._seen_seq) > 64:
                newest = max(self._seen_seq)
                self._seen_seq = {s for s in self._seen_seq
                                  if s > newest - 64}
        if inst is None:
            self._missed += 1
            self._streak = 0
            if self._missed >= self.lost_frames:
                self.state = 'lost'
                self.reason = (f'target missed {self._missed} frames — lost; '
                               're-selection requires user confirmation '
                               '(last good contour kept as reference only)')
            else:
                self.state = 'uncertain'
                self.reason = f'target missing {self._missed} frames'
            return
        mask, _, _ = _obs(inst)
        self._missed = 0
        self._last_obs_t = t_capture if t_capture is not None else now
        area = float(mask.sum())
        if self._area_ref > 0:
            jump = max(area, self._area_ref) / max(1.0, min(area, self._area_ref))
        else:
            jump = 1.0
        self._area_ref = area
        self.last_good = (now, mask.copy())
        if ambiguous:
            self.state = 'uncertain'
            self.reason = 'ambiguity: overlapping/similar candidates present'
            self._streak = 0
            return
        if jump > self.size_jump:
            self.state = 'uncertain'
            self.reason = f'sudden area change x{jump:.1f} — possible ' \
                          'split/merge or occlusion'
            self._streak = 0
            return
        self._streak += 1
        # 2-D cameras can reach stable_nod at best: depth is not a thing
        loc_ok = metrics_ok and self.depth_capable
        if self._streak >= self.stable_frames or self.state in \
                ('stable_ok', 'stable_nod'):
            self.state = 'stable_ok' if loc_ok else 'stable_nod'
            self.reason = ('identity stable; ' +
                           ('depth valid' if loc_ok
                            else 'depth insufficient — 2-D identity only'))
        else:
            self.state = 'pending'
            self.reason = f'confirming identity ({self._streak}/' \
                          f'{self.stable_frames})'

    # ------------------------------------------------ output record
    def output(self, inst=None, assoc=None, now=None):
        """Structured target record. Self-protecting even when tick() was
        not called: freshness is recomputed here from the last real
        observation's capture time. localization_valid means a measured
        3-D point on THIS track is fresh AND usable right now — never
        derived from last_good, never true on a camera without depth."""
        if self.record is None:
            return None
        now = time.monotonic() if now is None else now
        age_ms = (now - self._last_obs_t) * 1000.0 \
            if self._last_obs_t is not None else 0.0
        fresh = self._last_obs_t is not None and age_ms <= self.max_age_ms
        inst_ok = (inst is not None
                   and _obs(inst)[1] == self.record.track_id
                   and getattr(inst, 'metrics', None)
                   and inst.metrics.status == 'ok'
                   and inst.metrics.surface_point_camera_m is not None)
        identity_valid = (self.state in ('pending', 'stable_ok', 'stable_nod')
                          and fresh)
        has_depth = (self.state == 'stable_ok' and self.depth_capable
                     and fresh and inst_ok)
        return {
            'selection_id': self.record.selection_id,
            'camera': self.record.camera,
            'track_id': self.record.track_id,
            'label': self.record.label,
            'frame_seq': self.record.frame_seq,
            'roi_version': self.record.roi_version,
            'mask_version': self.mask_version,
            'state': self.state,
            'reason': self.reason,
            'data_age_ms': age_ms,
            'expired': self.state == 'expired',
            'identity_valid': identity_valid,
            'localization_valid': has_depth,
            'association_valid': bool(
                assoc is not None and assoc.get('status') == 'linked'
                and self.state in ('stable_ok', 'stable_nod') and fresh),
            'association': assoc,
            'surface_point_camera_m': (
                inst.metrics.surface_point_camera_m if has_depth else None),
            'execution_permitted': False,   # always — vision is not a command
        }
