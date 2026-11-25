"""GripperContactEstimator — contact detection on FRESH position samples.

Local addition for reBot-DevArm-Grasp. Not in provenance lock; registered in
scripts/verify_sources.py comments.

Why this shape (post-review, replaces a slope-regression draft):

* The signal is old and scarce, not noisy. ``gripper_tick`` reads a CACHED
  motor snapshot; the motorbridge API has no feedback_sequence/age (see
  utils/teach_lock.py header), so ``st is not None`` cannot prove a sample
  is new. A regression over ~40 window points may hold ~5 independent
  samples — its confidence is fictional. This estimator therefore treats
  an EXACT-repeat pos as "not a sample": only pos changes advance the
  estimate, and a pos bit-frozen for ``stale_unknown_s`` yields
  ``"unknown"`` — never contact evidence (AGENTS.md §4).
* Firmware ``vel`` is not consumed at all (RobStride mechVel is not rad/s,
  actuator/rebotarm.py get_velocities note; the offline check keeps the
  old rule only as a comparison replica).
* Contact = speed drop RELATIVE to the free-close baseline, not an
  absolute threshold. While freely closing the jaw feeds a baseline
  median ``v_free`` (only samples that prove free motion, |v_H| >=
  arm_vel); contact is ``v_H < max(v_floor, drop_ratio * v_free)``
  sustained for ``confirm_s`` of elapsed sample time (the span between
  fresh samples telescopes, so sparse feedback does not stretch the
  confirm) with the position staying within ``eps_pos`` of the quiet
  anchor. Soft objects still trigger — just later, which is correct.
* Arming replaces ``startup_dist``: the judge arms once |v_H| >=
  ``arm_vel_rad_s`` has been seen (real motion proven), plus a
  ``transient_s`` blanking right after reset (start transient / blocked-
  at-start). A wide object that stops the jaw before 0.30 rad of travel
  is now covered instead of being masked by the moved gate. Fallback:
  if after ``arm_timeout_s`` the jaw never reached arm_vel but has really
  TRAVELLED — net displacement over the last ``arm_persist_s`` >=
  ``arm_disp_rad`` — it arms on the ``v_floor`` threshold alone, so a jaw
  that always closes slowly can still be judged instead of hanging until
  grasp timeout. Net displacement is used instead of a slow-velocity band
  because encoder-noise displacement is bounded (~sqrt(2)*sigma) and can
  never flicker the gate open, whereas a velocity threshold sits inside
  the noise band's tail. ``armed_via`` reports "speed"/"fallback"/None so
  shadow logs can measure the unarmed rate (if nonzero on real data this
  whole scheme needs re-thinking).
* Three verdicts, not a forced bool: ``"contact"`` | ``"unknown"`` |
  None. "unknown" is edge-fired once per stale episode; the driver keeps
  closing, so it falls through to the existing grasp() timeout fallback
  (empty is still the driver's first-priority hard-stop branch — NOT
  judged here).
* torq is diagnostic only (|torq| / |close_torque| -> ``torq_ratio``).
  The readback torque is uncalibrated on this rig; it is recorded for
  shadow logs and is NOT a gate until real data shows it separates.

Control-thread safe: pure math, a few hundred float ops per fresh tick,
no motor I/O — the driver feeds (pos, torq, dt, fresh) and owns commands.
``fresh`` is only the driver's st-is-None hint; the estimator's own
exact-repeat check is the real freshness test.

Known honest limitation: a perfectly bit-frozen encoder during a REAL
stall is indistinguishable from dead feedback — it goes "unknown", not
"contact". Whether the stalled gripper actually bit-freezes is a Layer-0
measurement question (see scripts/checks/gripper_contact_offline_check.py).

ALL numeric defaults are UNCALIBRATED initial values pending the Layer-0
measurement pass (real grasp traces -> update-rate / repeat-rate /
quantization / free-speed statistics). Calibrate from labeled replays,
then write the source data into config/default.yaml's contact comments.
"""

from __future__ import annotations

import math
from collections import deque
from statistics import median
from typing import Deque, Optional, Tuple

from utils.teach_lock import FROZEN_S   # feedback-stale bound, measured + margin


class GripperContactEstimator:
    """Per-tick contact detector fed by the driver during STATE_CLOSING.

    ``update`` returns ``"contact"`` at most once per ``reset``,
    ``"unknown"`` once per bit-frozen episode, else None. The hard-stop /
    empty-grasp verdict stays the driver's first branch.
    """

    MAX_SAMPLE_DT = 0.1   # teach_lock max_valid_sample_dt (s)

    def __init__(
        self,
        *,
        horizon_s: float = 0.10,
        confirm_s: float = 0.15,
        drop_ratio: float = 0.25,
        v_floor_rad_s: float = 0.02,
        arm_vel_rad_s: float = 0.20,
        transient_s: float = 0.05,
        eps_pos_rad: float = 0.01,
        stale_unknown_s: float = FROZEN_S,
        arm_timeout_s: float = 0.8,
        arm_persist_s: float = 0.25,
        arm_disp_rad: float = 0.01,
        close_torque: Optional[float] = None,
    ) -> None:
        self._H = float(horizon_s)
        self._confirm_s = float(confirm_s)
        self._drop_ratio = float(drop_ratio)
        self._v_floor = abs(float(v_floor_rad_s))
        self._arm_vel = abs(float(arm_vel_rad_s))
        self._transient_s = float(transient_s)
        self._eps_pos = abs(float(eps_pos_rad))
        self._stale_unknown_s = float(stale_unknown_s)
        self._arm_timeout_s = float(arm_timeout_s)
        self._arm_persist_s = float(arm_persist_s)
        self._arm_disp_rad = abs(float(arm_disp_rad))
        self._close_torque = abs(float(close_torque)) if close_torque else 0.0
        if not self._H > 0.0:
            raise ValueError("horizon_s must be > 0")
        if self._confirm_s < 0.0:
            raise ValueError("confirm_s must be >= 0")
        if not 0.0 < self._drop_ratio < 1.0:
            raise ValueError("drop_ratio must be in (0, 1)")
        self.reset(0.0, 1.0, 0.0)

    # ------------------------------------------------------------------
    # arming (called by the driver when grasp() enters CLOSING)
    # ------------------------------------------------------------------

    def reset(self, start_pos: float, open_sign: float, hard_stop_angle: float) -> None:
        """Re-arm for one close. The three args are LOG CONTEXT only —
        arming is velocity-based (there is no moved/startup gate), and the
        hard stop stays the driver's first-priority branch."""
        self._start_pos = float(start_pos)
        self._open_sign = 1.0 if float(open_sign) >= 0.0 else -1.0
        self._hard_stop_angle = float(hard_stop_angle)
        self._t = 0.0                       # accumulated valid-dt time
        self._last_seen_pos: Optional[float] = None
        self._last_pos = float(start_pos)
        self._hist: Deque[Tuple[float, float]] = deque()   # fresh (t, pos)
        self._baseline: Deque[float] = deque(maxlen=600)   # |v_H| of free motion
        self._armed = False
        self._armed_via: Optional[str] = None     # "speed" | "fallback"
        self._stale_s = 0.0
        self._unknown_open = False
        self._quiet_since: Optional[float] = None
        self._quiet_anchor = 0.0
        self._fired = False
        self._fresh_count = 0
        self._repeat_count = 0
        # diagnostics
        self._v_h = float("nan")
        self._v_free = float("nan")
        self._torq_ratio = float("nan")

    # ------------------------------------------------------------------
    # diagnostics (read-only, for shadow logging / offline comparison)
    # ------------------------------------------------------------------

    @property
    def v_rad_s(self) -> float:
        """|v_H|, horizon-displacement speed of the last fresh sample."""
        return self._v_h

    @property
    def v_free_rad_s(self) -> float:
        """Running free-close baseline (median of free-motion |v_H|)."""
        return self._v_free

    @property
    def last_pos(self) -> float:
        return self._last_pos

    @property
    def torq_ratio(self) -> float:
        """|torq_meas| / |close_torque|, last fresh sample (diagnostic)."""
        return self._torq_ratio

    @property
    def armed(self) -> bool:
        return self._armed

    @property
    def armed_via(self) -> Optional[str]:
        """How the judge armed: "speed" (saw |v_H| >= arm_vel), "fallback"
        (travelled by arm_timeout_s, judged on v_floor), or None."""
        return self._armed_via

    @property
    def stale_s(self) -> float:
        """Length of the current non-fresh run (exact repeats / dead feedback)."""
        return self._stale_s

    @property
    def unknown(self) -> bool:
        """True while the stale run exceeds stale_unknown_s."""
        return self._stale_s >= self._stale_unknown_s

    @property
    def confirm_elapsed_s(self) -> float:
        """Elapsed sample time since the quiet span began."""
        return 0.0 if self._quiet_since is None else self._t - self._quiet_since

    @property
    def t_accum(self) -> float:
        """Accumulated valid-dt time since reset."""
        return self._t

    @property
    def fresh_samples(self) -> int:
        return self._fresh_count

    @property
    def repeats(self) -> int:
        return self._repeat_count

    # ------------------------------------------------------------------
    # per-tick update
    # ------------------------------------------------------------------

    def _ref_before(self, cutoff: float):
        """Newest (t, pos) sample at or before `cutoff`; oldest sample when
        the whole history is younger. NOTE: linear scan over the hist deque
        — O(samples in `keep`) per fresh tick. Bounded (~H/dt typically <=
        50 items); keep is capped at max(1.0, 3H) so enlarging H linearly
        enlarges this loop — if H is ever raised well past 0.1 s, bisect
        instead of scanning."""
        ref = self._hist[0]
        for s in reversed(self._hist):
            if s[0] <= cutoff:
                return s
        return ref

    def _horizon_speed(self) -> Optional[float]:
        """|pos_now - pos_ref| / (t_now - t_ref), ref = newest sample at or
        before t_now - H (oldest available when the history is shorter).
        Needs >= H/2 of actual fresh span — else None (insufficient data)."""
        t_now = self._t
        ref = self._ref_before(t_now - self._H)
        span = t_now - ref[0]
        if span < 0.5 * self._H:
            return None
        return abs(self._last_pos - ref[1]) / span

    def _displacement_since(self, lookback_s: float) -> float:
        """Net |pos_now - pos_ref| over the last `lookback_s` of fresh time.
        Unlike a velocity band this is immune to encoder dither: noise
        displacement stays bounded (~sqrt(2)*sigma) while real travel
        accumulates linearly."""
        ref = self._ref_before(self._t - lookback_s)
        return abs(self._last_pos - ref[1])

    def update(self, pos: float, torq: float, dt: float, fresh: bool = True) -> Optional[str]:
        if not (dt > 0.0) or dt > self.MAX_SAMPLE_DT:
            return None            # bad tick: no time advance, nothing counts
        self._t += dt
        pos_f = float(pos)
        new_sample = bool(fresh) and math.isfinite(pos_f) and pos_f != self._last_seen_pos
        self._last_seen_pos = pos_f
        if not new_sample:
            # Not a fresh observation: a cached replay, a dead-feedback hold,
            # or an exactly repeated encoder value. It stores NOTHING and
            # judges NOTHING — only the stale clock grows.
            self._repeat_count += 1
            self._stale_s += dt
            if self._stale_s >= self._stale_unknown_s and not self._unknown_open:
                self._unknown_open = True
                return "unknown"
            return None

        # ---- fresh sample ----
        self._stale_s = 0.0
        self._unknown_open = False
        self._fresh_count += 1
        self._last_pos = pos_f
        if self._close_torque > 0.0:
            self._torq_ratio = abs(float(torq)) / self._close_torque
        self._hist.append((self._t, pos_f))
        keep = self._t - max(1.0, 3.0 * self._H)
        while self._hist and self._hist[0][0] < keep:
            self._hist.popleft()
        v_h = self._horizon_speed()
        if v_h is None:
            return None                       # not enough fresh span yet
        self._v_h = v_h
        if v_h >= self._arm_vel:
            self._armed = True
            self._armed_via = "speed"
            self._baseline.append(v_h)        # only free motion feeds the baseline
            self._v_free = float(median(self._baseline))
        elif (not self._armed and self._t >= self._arm_timeout_s
                and self._displacement_since(self._arm_persist_s)
                >= self._arm_disp_rad):
            # Fallback arming: the jaw never reached free-flight speed but
            # has really travelled in the last arm_persist_s (slow close) —
            # arm on v_floor alone so a full stop can still be judged
            # instead of blind timeout. Displacement, not a velocity band:
            # encoder noise has bounded displacement and can't flicker this
            # gate open. Baseline stays untouched (all its samples are >=
            # arm_vel), so thresh below resolves to v_floor.
            self._armed = True
            self._armed_via = "fallback"
        if self._t < self._transient_s or not self._armed:
            self._quiet_since = None
            return None
        thresh = (self._v_floor if not self._baseline
                  else max(self._v_floor, self._drop_ratio * self._v_free))
        if v_h < thresh:
            if self._quiet_since is None:
                self._quiet_since = self._t
                self._quiet_anchor = pos_f
            elif abs(pos_f - self._quiet_anchor) >= self._eps_pos:
                self._quiet_since = None      # creeping, not stopped — re-anchor next time
            # elapsed sample time since the quiet span began — identical to
            # summing the gaps between fresh samples, so a sparse feedback
            # rate does NOT stretch the confirm window.
            if (self._quiet_since is not None and not self._fired
                    and self._t - self._quiet_since >= self._confirm_s):
                self._fired = True
                return "contact"
        else:
            self._quiet_since = None
        return None
