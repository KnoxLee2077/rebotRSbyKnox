"""Cross-camera target association — graded, provenance always recorded.

Without a trusted cross-camera calibration the ONLY link we can honestly
claim is 'user_confirmed': the operator clicked the same physical object in
both views. That link is recorded with its source — never labelled as a
geometrically verified correspondence. With a real extrinsic + intrinsics +
time correspondence the link becomes 'geometric' and reports residuals.

An association can degrade to 'uncertain' (occlusion suspected, similar
objects present, sudden jump) or 'broken' (either side lost), and the
status flows back to the selection record's association_valid.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass
class Association:
    wrist_selection_id: int | None
    global_selection_id: int | None
    source: str                 # 'user_confirmed' | 'geometric' | 'none'
    status: str                 # 'linked' | 'uncertain' | 'broken' | 'none'
    t_linked: float
    residual_m: float | None = None
    note: str = ''
    history: list = field(default_factory=list)

    def degrade(self, status, note):
        if self.status != status:
            self.history.append((time.monotonic(), self.status, status, note))
        self.status = status
        self.note = note

    def to_dict(self):
        return {'wrist_selection_id': self.wrist_selection_id,
                'global_selection_id': self.global_selection_id,
                'source': self.source, 'status': self.status,
                't_linked': self.t_linked, 'residual_m': self.residual_m,
                'note': self.note}


class AssocStore:
    """Holds the at-most-one live association + its provenance."""

    def __init__(self):
        self.current: Association | None = None

    def link_user(self, wrist_sel_id, global_sel_id, note=''):
        """User clicked the same object in both views — an honest but
        non-geometric link."""
        self.current = Association(
            wrist_selection_id=wrist_sel_id,
            global_selection_id=global_sel_id,
            source='user_confirmed', status='linked',
            t_linked=time.monotonic(),
            note=note or 'operator clicked same object in both views — '
                        'NOT a geometric verification')
        return self.current

    def link_geometric(self, wrist_sel_id, global_sel_id, residual_m,
                       note=''):
        """Extrinsic-projected correspondence — only callable when a real
        calibration exists; residual is the projection error, metres."""
        self.current = Association(
            wrist_selection_id=wrist_sel_id,
            global_selection_id=global_sel_id,
            source='geometric', status='linked',
            t_linked=time.monotonic(), residual_m=residual_m,
            note=note or 'projected correspondence via calibration')
        return self.current

    def update(self, wrist_state, global_present, now=None):
        """Degrade/revive the link from both sides' health."""
        a = self.current
        if a is None:
            return None
        if not global_present or wrist_state in ('lost', 'expired'):
            a.degrade('broken',
                      f'wrist {wrist_state}'
                      if wrist_state in ('lost', 'expired')
                      else 'global side not reporting the object')
        elif wrist_state == 'uncertain':
            a.degrade('uncertain', 'wrist identity ambiguous')
        elif wrist_state in ('stable_ok', 'stable_nod'):
            if a.status != 'linked':
                a.degrade('linked', 'both sides healthy again')
        else:  # pending — link exists but not yet confirmed stable
            a.degrade('uncertain', 'wrist side still confirming')
        return a

    def clear(self, note=''):
        if self.current is not None:
            self.current.degrade('broken', note or 'cleared')
            self.history = self.current.history
        self.current = None
