"""Single-writer SeqLock shared-state proxies — task book 20261124-01 T5.

The six shared 6-vectors the 500 Hz loop and Python business code both
touch (E3: five whole-array re-assignment sites that would silently
de-alias under cpp, plus the per-tick ``[:]`` writers) are moved behind
data descriptors:

  controller:  ``_q_target``  ``_qd_target``  ``_vlim_override`` (None=off)
  arm_group:   ``_mit_kp``    ``_mit_kd``      ``_pv_vlim``

``install_rt_state_proxies`` swaps ``__class__`` for a cached dynamic
subclass carrying the descriptors, so ``isinstance`` checks keep working
and every pre-existing write site — whole assignment, ``[:]``, ``[i]``,
``.fill`` — commits through the cmd slot instead of mutating a private
ndarray the RT thread cannot see.

Semantics (seqlock_vec.hpp):
  * cmd slot   — written ONLY by Python, epoch-bumped per commit;
  * state slot — written ONLY by the RT thread; Python reads it once the
                 RT thread adopted the pending cmd epoch;
  * reads      — pending cmd while it is newer than the adopted state
                 (read-your-own-write), the live state value afterwards;
  * writes     — 6 finite doubles (or ``None`` for ``_vlim_override``)
                 else ``ValueError`` and the last good value is kept;
  * multiple Python writers of one channel serialise on a per-channel
                 lock (read-modify-commit for partial writes).

Business-code gate: nothing may rely on *in-place propagation through a
held ndarray alias* (``np.copyto``/``out=`` on these attributes) — the
proxy snapshot makes every read a consistent copy and every write a
commit. Verified sites: ``SetpointStream.tick`` (alias + ``[:]`` writes
-> commits, exactly the E6 mechanism), ``safe_exit._fade_and_disable``
``group._mit_kp[:]`` (python backend path), ``teach_flow:148`` whole
re-assignment, ``estop.safe_home`` ``_vlim_override`` assign/None.
"""
from __future__ import annotations

import threading
from typing import Any, Optional

import numpy as np

_CONTROLLER_CHANNELS = (
    ("_q_target", "q_target", False),
    ("_qd_target", "qd_target", False),
    ("_vlim_override", "vlim", True),
)
_GROUP_CHANNELS = (
    ("_mit_kp", "mit_kp", False),
    ("_mit_kd", "mit_kd", False),
    ("_pv_vlim", "pv_vlim", False),
)

_SUBCLASS_CACHE: dict[tuple[type, tuple], type] = {}
_LOCKS: dict[int, dict[str, threading.Lock]] = {}
_LOCKS_GUARD = threading.Lock()


def _locks_for(shared: Any) -> dict[str, threading.Lock]:
    """Per-(shared-state, channel) Python-writer locks."""
    key = id(shared)
    with _LOCKS_GUARD:
        d = _LOCKS.get(key)
        if d is None:
            d = {name: threading.Lock()
                 for name in shared.channel_names()}
            _LOCKS[key] = d
        return d


class SyncedVec6Proxy:
    """Array-like view of one shared channel. Every array protocol read
    returns a fresh consistent snapshot; every mutation commits through
    the cmd slot (read-modify-commit under the channel lock)."""

    __slots__ = ("_shared", "_ch")

    def __init__(self, shared: Any, channel: str) -> None:
        object.__setattr__(self, "_shared", shared)
        object.__setattr__(self, "_ch", channel)

    def __setattr__(self, key, value) -> None:
        raise AttributeError(
            "SyncedVec6Proxy is an immutable view; mutate via item "
            "assignment (p[i] = v) which commits through the cmd slot")

    # -- snapshots ---------------------------------------------------------
    def _snapshot(self) -> Optional[np.ndarray]:
        v, _ep = self._shared.read(self._ch)
        if v is None:
            return None
        return np.asarray(v, dtype=np.float64).copy()

    def _commit(self, arr: np.ndarray) -> None:
        locks = _locks_for(self._shared)
        with locks[self._ch]:
            self._shared.commit(self._ch, np.asarray(arr, dtype=np.float64))

    # -- read side ----------------------------------------------------------
    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        snap = self._snapshot()
        if snap is None:
            snap = np.zeros(6, dtype=np.float64)
        return snap.astype(dtype) if dtype is not None else snap

    def __getitem__(self, key):
        snap = self._snapshot()
        if snap is None:
            return np.zeros(6)[key]
        return snap[key]

    def __len__(self) -> int:
        return 6

    def __iter__(self):
        snap = self._snapshot()
        return iter(np.zeros(6) if snap is None else snap)

    def __repr__(self) -> str:
        return f"SyncedVec6Proxy({self._ch}, {self._snapshot()!r})"

    def __eq__(self, other):
        return np.asarray(self) == np.asarray(other)

    def __ne__(self, other):
        return np.asarray(self) != np.asarray(other)

    def __bool__(self) -> bool:
        snap = self._snapshot()
        return bool(snap is not None and np.any(snap))

    @property
    def shape(self):
        return (6,)

    @property
    def dtype(self):
        return np.dtype(np.float64)

    @property
    def size(self):
        return 6

    @property
    def ndim(self):
        return 1

    def copy(self) -> np.ndarray:
        snap = self._snapshot()
        return np.zeros(6) if snap is None else snap

    def tolist(self) -> list:
        return self.copy().tolist()

    def reshape(self, *args) -> np.ndarray:
        return self.copy().reshape(*args)

    def astype(self, dtype) -> np.ndarray:
        return self.copy().astype(dtype)

    # -- write side ---------------------------------------------------------
    def __setitem__(self, key, value) -> None:
        locks = _locks_for(self._shared)
        with locks[self._ch]:
            snap = self._snapshot()
            if snap is None:
                snap = np.zeros(6, dtype=np.float64)
            snap[key] = value
            self._shared.commit(self._ch, snap)

    def fill(self, value) -> None:
        self._commit(np.full(6, float(value), dtype=np.float64))

    def _inplace(self, op) -> "SyncedVec6Proxy":
        locks = _locks_for(self._shared)
        with locks[self._ch]:
            snap = self._snapshot()
            if snap is None:
                snap = np.zeros(6, dtype=np.float64)
            snap = op(snap)
            self._shared.commit(self._ch, np.asarray(snap, dtype=np.float64))
        return self

    def __iadd__(self, other):
        return self._inplace(lambda s: s + np.asarray(other))

    def __isub__(self, other):
        return self._inplace(lambda s: s - np.asarray(other))

    def __imul__(self, other):
        return self._inplace(lambda s: s * np.asarray(other))

    def __itruediv__(self, other):
        return self._inplace(lambda s: s / np.asarray(other))


class _RtVec6Descriptor:
    """Data descriptor installed on the dynamic subclass; shadows the
    stale instance-attribute ndarray left in ``__dict__``."""

    __slots__ = ("channel", "nullable")

    def __init__(self, channel: str, nullable: bool) -> None:
        self.channel = channel
        self.nullable = nullable

    def __get__(self, obj, objtype=None):
        if obj is None:
            return self
        shared = obj.__dict__["_rt_shared"]
        if self.nullable:
            v, _ep = shared.read(self.channel)
            if v is None:
                return None
        return SyncedVec6Proxy(shared, self.channel)

    def __set__(self, obj, value) -> None:
        shared = obj.__dict__["_rt_shared"]
        if value is None:
            if not self.nullable:
                raise ValueError(
                    f"shared channel {self.channel} does not accept None")
            locks = _locks_for(shared)
            with locks[self.channel]:
                shared.commit(self.channel, None)
            return
        arr = np.asarray(value, dtype=np.float64).reshape(-1)
        locks = _locks_for(shared)
        with locks[self.channel]:
            shared.commit(self.channel, arr)


def _proxy_subclass(cls: type, channels) -> type:
    key = (cls, tuple(c for _, c, _ in channels))
    sub = _SUBCLASS_CACHE.get(key)
    if sub is None:
        ns = {attr: _RtVec6Descriptor(ch, nullable)
              for attr, ch, nullable in channels}
        ns["__doc__"] = (f"RT-synced subclass of {cls.__name__}: "
                         f"{[a for a, _, _ in channels]} route through "
                         "RtSharedState (task book 20261124-01 T5).")
        sub = type(f"RTSynced{cls.__name__}", (cls,), ns)
        _SUBCLASS_CACHE[key] = sub
    return sub


def install_rt_state_proxies(arm: Any, arm_group: Any, controller: Any,
                             rt_core: Any) -> dict:
    """Install the SeqLock proxies on ``controller`` and ``arm_group``.

    Must run BEFORE ``arm_group.mode_mit(...)`` in ``GraspDriver.start()``:
    the five E3 whole-re-assignment sites (mode_mit's ``_mit_kp/_mit_kd``,
    mode_pos_vel's ``_pv_vlim``, safe_home's ``_vlim_override``,
    move_to_ik's ``_q_target``) then commit through the descriptors
    instead of swapping a private ndarray.

    ``rt_core`` is either a compiled ``RtSharedState`` (offline tests) or
    an ``RtLoopCore`` exposing ``.shared``. The slots are seeded with the
    objects' current values, then ``sync_baseline()`` adopts them as the
    RT baseline (the install commit itself is not an external write).
    """
    shared = getattr(rt_core, "shared", rt_core)
    if shared is None:
        raise ValueError("install_rt_state_proxies: rt_core.shared is None")

    # Seed every channel from the object's CURRENT value, while the raw
    # instance attributes are still reachable.
    for attr, ch, _nul in _CONTROLLER_CHANNELS:
        cur = getattr(controller, attr, None)
        shared.commit(ch, None if cur is None
                      else np.asarray(cur, dtype=np.float64))
    for attr, ch, _nul in _GROUP_CHANNELS:
        cur = getattr(arm_group, attr, None)
        shared.commit(ch, None if cur is None
                      else np.asarray(cur, dtype=np.float64))

    controller.__dict__["_rt_shared"] = shared
    arm_group.__dict__["_rt_shared"] = shared
    controller.__class__ = _proxy_subclass(
        type(controller), _CONTROLLER_CHANNELS)
    arm_group.__class__ = _proxy_subclass(
        type(arm_group), _GROUP_CHANNELS)

    shared.sync_baseline()
    return {
        "controller_class": type(controller).__name__,
        "arm_group_class": type(arm_group).__name__,
        "channels": list(shared.channel_names()),
    }


def proxies_installed(*objs: Any) -> bool:
    return all("_rt_shared" in getattr(o, "__dict__", {}) for o in objs)
