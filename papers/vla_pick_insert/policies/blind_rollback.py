"""SafeLoop-style blind joint-space rollback baseline (paper Section IV-B).

Replays recently visited joint waypoints in reverse order without expanding the
wrist camera frustum, without querying the global camera, and without ever
commanding gripper opening during rollback. Never imports torch/lerobot.
"""
from __future__ import annotations

import dataclasses
import time
from typing import Callable, Optional, Sequence

import numpy as np


@dataclasses.dataclass(frozen=True)
class BlindRollbackConfig:
    max_history: int = 64
    min_joint_dist_rad: float = 0.02
    rollback_steps: int = 6


@dataclasses.dataclass
class RollbackResult:
    ok: bool
    steps_replayed: int
    target_q: Optional[np.ndarray] = None
    elapsed_s: float = 0.0
    detail: str = ""


class BlindRollbackController:
    """History-buffer reverse waypoint replay without FOV expansion."""

    def __init__(self, cfg: Optional[BlindRollbackConfig] = None) -> None:
        self.cfg = cfg or BlindRollbackConfig()
        self._history: list[tuple[np.ndarray, float, Optional[float]]] = []

    def reset(self) -> None:
        self._history.clear()

    def __len__(self) -> int:
        return len(self._history)

    def record(
        self,
        q_rad: Sequence[float],
        grip_pos: float,
        t_mono: Optional[float] = None,
    ) -> bool:
        """Append joint waypoint if distinct by >= ``min_joint_dist_rad``."""
        q = np.asarray(q_rad, dtype=np.float64).reshape(-1)
        if q.shape != (6,) or not np.all(np.isfinite(q)):
            raise ValueError("q_rad must be finite length-6")
        if self._history:
            dist = float(np.max(np.abs(q - self._history[-1][0])))
            if dist < float(self.cfg.min_joint_dist_rad):
                return False
        self._history.append((q.copy(), float(grip_pos), None if t_mono is None else float(t_mono)))
        if len(self._history) > int(self.cfg.max_history):
            del self._history[: len(self._history) - int(self.cfg.max_history)]
        return True

    def rollback(
        self,
        *,
        current_q: Sequence[float],
        move_to_q_fn: Callable[[np.ndarray], None],
        estop_check_fn: Optional[Callable[[], None]] = None,
        steps: Optional[int] = None,
        clock_fn: Callable[[], float] = time.perf_counter,
    ) -> RollbackResult:
        """Replay up to ``steps`` prior waypoints in reverse without opening gripper."""
        t0 = float(clock_fn())
        q_cur = np.asarray(current_q, dtype=np.float64).reshape(6)
        if not self._history:
            return RollbackResult(
                ok=False, steps_replayed=0, target_q=None,
                elapsed_s=max(0.0, float(clock_fn()) - t0), detail="empty_history",
            )
        n_steps = max(1, int(self.cfg.rollback_steps if steps is None else steps))
        # Drop trailing entries identical to current_q so rollback actually retreats.
        waypoints = [q for q, _g, _t in self._history]
        if waypoints and float(np.max(np.abs(waypoints[-1] - q_cur))) < float(self.cfg.min_joint_dist_rad):
            waypoints = waypoints[:-1]
        if not waypoints:
            return RollbackResult(
                ok=False, steps_replayed=0, target_q=None,
                elapsed_s=max(0.0, float(clock_fn()) - t0), detail="empty_history",
            )
        chosen = list(reversed(waypoints[-n_steps:]))
        replayed = 0
        last_q = q_cur
        for q_wp in chosen:
            if estop_check_fn is not None:
                estop_check_fn()
            move_to_q_fn(q_wp.copy())
            last_q = q_wp.copy()
            replayed += 1
        return RollbackResult(
            ok=True,
            steps_replayed=replayed,
            target_q=last_q,
            elapsed_s=max(0.0, float(clock_fn()) - t0),
            detail="ok",
        )
