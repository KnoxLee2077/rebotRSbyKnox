"""Measured fold/return path helpers for safe_exit (L2).

Ported verbatim (same numbers, same checks) from
``backup/pre-purge-20261107`` — the tag's ``src/rebot_rs/route_latch.py``
and ``src/rebot_rs/safety.py``, which are the implementations ``cmd_home``
proved on real hardware. Only the error style changed: ``SystemExit``
becomes ``ValueError`` so library callers decide how to fail.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Optional

import numpy as np

# ---- safety.py (backup tag) -------------------------------------------------
ARM_JOINTS = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")
POSITION_LIMIT_RAD = 3.0 * math.pi
TICK_S = 0.01
_DT = TICK_S
FADE_S = 0.6
SEGMENT_MIN_S = 0.5


def span(a: Any, b: Any) -> float:
    return max(abs(x - y) for x, y in zip(a, b))


def smooth(x: float) -> float:
    """Smoothstep: zero slope at both ends, no gain-derivative step."""
    x = max(0.0, min(1.0, x))
    return x * x * (3 - 2 * x)


def deg_line(pose: Any) -> str:
    return " ".join(f"{name}={math.degrees(value):+.1f}"
                    for name, value in zip(ARM_JOINTS, pose))


# ---- route_latch.py (backup tag) --------------------------------------------
TEACH_JUMP_RAD = math.radians(60.0)
TEACH_REST_ZERO_RAD = math.radians(10.0)
LIFT_REST_TOL_JOINT1_RAD = math.radians(30.0)   # wrist fold tolerance (4/5)
LIFT_MAX_POINTS = 200
LIFT_MIN_TARGET_RAD = math.radians(3.0)


def rest_is_folded(pose: Any) -> bool:
    """Folded = pitch joints flat. joints 2/3 support the arm, 4/5 the
    wrist; yaw joints 1/6 may sit anywhere."""
    limits = (math.pi, TEACH_REST_ZERO_RAD, TEACH_REST_ZERO_RAD,
              LIFT_REST_TOL_JOINT1_RAD, LIFT_REST_TOL_JOINT1_RAD, math.pi)
    return all(abs(q) <= lim for q, lim in zip(pose, limits))


def landed_supported(measured: Any) -> bool:
    """The folded links carry the arm at rest iff joints 2/3 lie near 0."""
    return (abs(measured[1]) <= TEACH_REST_ZERO_RAD
            and abs(measured[2]) <= TEACH_REST_ZERO_RAD)


def segment_duration(a: Any, b: Any, speed: float) -> float:
    # Each segment has zero endpoint velocity; the quintic min-jerk profile
    # (utils.smooth_motion._mj, also estop._min_jerk_s) peaks at 1.875x
    # average. The old 1.5 was the smoothstep figure and understated the
    # real peak joint speed by 25% (configured 0.2 rad/s ran as 0.25).
    return max(SEGMENT_MIN_S, 1.875 * span(a, b) / speed)


def dedupe_poses(poses: Any) -> list:
    out = [list(poses[0])]
    for pose in poses[1:]:
        if span(pose, out[-1]) > 1e-4:
            out.append(list(pose))
    return out


def load_lift_path(path_file: Any) -> tuple[list, list, list]:
    """Read + validate the taught fold/observe path -> (rest, points, home).

    Same validation as the tag's ``route_latch.load_lift_path``; 'home' is
    returned explicitly (the tag reads it as ``points[-1]`` and requires a
    stored one to agree within a degree). ``ValueError`` replaces
    ``SystemExit``.
    """
    path_file = Path(path_file)
    try:
        data = json.loads(path_file.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ValueError(f"no taught path at {path_file}")
    except (OSError, ValueError) as exc:
        raise ValueError(f"cannot read the taught path {path_file}: {exc}")
    if not isinstance(data, dict) or data.get("joints") != list(ARM_JOINTS):
        raise ValueError(f"{path_file} is not a joint1-joint6 lift path")

    def pose(value: Any, label: str) -> list:
        usable = (isinstance(value, list) and len(value) == len(ARM_JOINTS)
                  and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                          and math.isfinite(v) and abs(v) <= POSITION_LIMIT_RAD
                          for v in value))
        if not usable:
            raise ValueError(
                f"{path_file}: {label} is not six usable angles")
        return [float(v) for v in value]

    rest = pose(data.get("rest"), "rest")
    if not rest_is_folded(rest):
        raise ValueError(
            f"{path_file}: the taught rest {deg_line(rest)} is not the folded "
            "rest pose (joints 2/3 ~0 deg, 4/5 ~30 deg after zeroing)")
    raw = data.get("points")
    if not isinstance(raw, list) or not raw or len(raw) > LIFT_MAX_POINTS:
        raise ValueError(f"{path_file} has no usable points")
    points = [pose(item, f"point {i}") for i, item in enumerate(raw, start=1)]
    for i, (before, after) in enumerate(zip([rest] + points, points), start=1):
        if span(before, after) > TEACH_JUMP_RAD:
            raise ValueError(
                f"{path_file}: point {i} is more than "
                f"{math.degrees(TEACH_JUMP_RAD):.0f} deg from the one before it")
    if span(points[-1], rest) < LIFT_MIN_TARGET_RAD:
        raise ValueError(f"{path_file}: the taught pose is the rest pose")
    home = pose(data.get("home"), "home") if "home" in data else list(points[-1])
    if span(home, points[-1]) > math.radians(1.0):
        raise ValueError(f"{path_file}: home does not match the last point")
    return rest, points, home


def _scurve_params(L: float, V: float, A: float, J: float) -> tuple[float, float, float]:
    """Time-optimal rest→rest S-curve limits for arc length L.

    Returns ``(Ap, Tc, Tcruise)``: accel peak Ap (≤ A), const-accel time Tc
    and cruise time Tcruise at peak velocity Vp (Vp ≤ V). Three regimes:

    * accel saturates, no cruise — L large enough that the const-accel time
      solved from L = 2·x_lobe(A, Tc) still peaks below V;
    * accel saturates + cruise at V — the usual long-segment case;
    * velocity binds before accel (V < A²/J) — Ap = √(V·J); short L is a
      pure jerk triangle (Ap = (L·J²/2)^⅓), longer L adds cruise at V.
    """
    if V >= A * A / J:
        # no-cruise candidate: L = 2·x_lobe(A, Tc) is quadratic in Tc
        Tc_nc = (-3.0 * A / J + math.sqrt(A * A / (J * J) + 4.0 * L / A)) / 2.0
        if Tc_nc >= 0.0 and A * A / J + A * Tc_nc <= V * (1.0 + 1e-9):
            return A, Tc_nc, 0.0
        # cruise at V: Vp = V fixes Tc, leftover distance cruises
        Tc = max(0.0, V / A - A / J)
        x_acc = A ** 3 / J ** 2 + 1.5 * A * A * Tc / J + 0.5 * A * Tc * Tc
        Tcr = (L - 2.0 * x_acc) / V
        if Tcr >= 0.0:
            return A, Tc, Tcr
    # velocity-limited regime (also the tiny-L fallthrough above)
    Lcrit = 2.0 * V ** 1.5 / math.sqrt(J)
    if L <= Lcrit:
        return (0.5 * L * J * J) ** (1.0 / 3.0), 0.0, 0.0
    Ap = math.sqrt(V * J)
    x_lobe = Ap ** 3 / J ** 2
    return Ap, 0.0, max(0.0, (L - 2.0 * x_lobe) / V)


def _scurve_phases(Ap: float, Tc: float, Tcr: float, J: float) -> list[tuple[float, float, float, float]]:
    """(dur, v_start, a_start, jerk) phases of the symmetric S-curve.

    accel lobe: jerk+ (0→Ap) → const Ap (Tc) → jerk- (Ap→0); optional
    cruise at Vp; then the time-mirrored decel lobe. v/a stay continuous
    and the profile ends at v = a = 0 exactly."""
    Tj = Ap / J
    v_a1 = Ap * Ap / (2.0 * J)
    phases = [(Tj, 0.0, 0.0, J)]
    if Tc > 0.0:
        phases.append((Tc, v_a1, Ap, 0.0))
    v_lobe = v_a1 + Ap * Tc
    phases.append((Tj, v_lobe, Ap, -J))
    Vp = v_lobe + Ap * Ap / (2.0 * J)
    if Tcr > 0.0:
        phases.append((Tcr, Vp, 0.0, 0.0))
    phases.append((Tj, Vp, 0.0, -J))
    v_d1 = Vp - Ap * Ap / (2.0 * J)
    if Tc > 0.0:
        phases.append((Tc, v_d1, -Ap, 0.0))
    phases.append((Tj, v_d1 - Ap * Tc, -Ap, J))
    return phases


def _scurve_eval(phases: list, ts: np.ndarray, L: float) -> np.ndarray:
    """Arc position s(t) for the piecewise-polynomial S-curve (saturates at L)."""
    durs = np.array([p[0] for p in phases])
    edges = np.concatenate([[0.0], np.cumsum(durs)])
    s_start = [0.0]
    for dur, v0, a0, j in phases[:-1]:
        s_start.append(s_start[-1] + v0 * dur + 0.5 * a0 * dur * dur + (j / 6.0) * dur ** 3)
    su = np.zeros(len(ts), dtype=np.float64)
    for i, (dur, v0, a0, j) in enumerate(phases):
        hi = edges[i + 1] if i < len(phases) - 1 else np.inf
        mask = (ts >= edges[i]) & (ts < hi)
        if not np.any(mask):
            continue
        tau = np.clip(ts[mask] - edges[i], 0.0, dur)
        su[mask] = s_start[i] + v0 * tau + 0.5 * a0 * tau * tau + (j / 6.0) * tau ** 3
    return np.minimum(su, L)


def _min_jerk_s(tau: np.ndarray) -> np.ndarray:
    return 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5


def _resample(P: np.ndarray, ds: float) -> np.ndarray:
    d = np.linalg.norm(np.diff(P, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(d)])
    L = float(s[-1])
    if L < 1e-9:
        return P[:1].copy()
    m = max(2, int(math.ceil(L / ds)) + 1)
    su = np.linspace(0.0, L, m)
    return np.stack([np.interp(su, s, P[:, j]) for j in range(P.shape[1])], axis=1)


def _corner_cuts(R: np.ndarray, corner_deg: float, w: int = 5) -> list[int]:
    n = len(R)
    if n < 2 * w + 2:
        return []
    cos_lim = math.cos(math.radians(corner_deg))
    cuts = []
    k = w
    while k < n - w:
        a = R[k] - R[k - w]
        b = R[k + w] - R[k]
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na > 1e-9 and nb > 1e-9 and float(a @ b) / (na * nb) < cos_lim:
            cuts.append(k)
            k += w
        else:
            k += 1
    return cuts


def _vel_acc(Q: np.ndarray, stride: int = 5) -> tuple[float, float]:
    if len(Q) < 2:
        return 0.0, 0.0
    v = np.diff(Q, axis=0) / _DT
    vpk = float(np.max(np.abs(v)))
    if len(Q) <= 2 * stride:
        return vpk, 0.0
    vs = (Q[stride:] - Q[:-stride]) / (stride * _DT)
    a = (vs[stride:] - vs[:-stride]) / (stride * _DT)
    return vpk, float(np.max(np.abs(a))) if len(a) else 0.0


def _time_segment(R: np.ndarray, vel: float, acc: float, profile: str = "minjerk",
                  jerk: Optional[float] = None) -> np.ndarray:
    """Arc-length playback of a resampled piece (rest→rest).

    ``profile="minjerk"`` (default) is the original quintic — every existing
    caller (retrace planning included) gets bit-identical output.
    ``profile="scurve"`` uses the jerk-limited S-curve with cruise from
    :func:`scurve_time_scale`; ``jerk`` is the joint-space jerk limit in
    rad/s³ (None → acc / 0.3 s).
    """
    if len(R) < 2:
        return R[:1].copy()
    d = np.linalg.norm(np.diff(R, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(d)])
    L = float(s[-1])
    if L < 1e-6:
        return R[[0, -1]].copy()
    dq_ds = np.max(np.abs(np.diff(R, axis=0)), axis=1) / np.maximum(d, 1e-12)
    m1 = float(np.max(dq_ds)) if len(dq_ds) else 1.0
    if profile == "scurve":
        jrk = float(jerk) if jerk is not None else float(acc) / 0.3
        V, Ac = float(vel), float(acc)
        for _ in range(10):
            _, su = scurve_time_scale(L, m1, V, Ac, jrk)
            Q = np.stack([np.interp(su, s, R[:, j]) for j in range(R.shape[1])], axis=1)
            vpk, apk = _vel_acc(Q)
            f = max(1.0, vpk / vel, math.sqrt(max(apk, 0.0) / acc))
            if f <= 1.0 + 1e-6:
                return Q
            V /= f
            Ac /= f
            jrk /= f
    Tseg = max(1.875 * L * m1 / vel, math.sqrt(5.7735 * L * m1 / acc), 0.3)
    for _ in range(12):
        n = max(2, int(math.ceil(Tseg / _DT)) + 1)
        tau = np.linspace(0.0, 1.0, n)
        su = L * _min_jerk_s(tau)
        Q = np.stack([np.interp(su, s, R[:, j]) for j in range(R.shape[1])], axis=1)
        vpk, apk = _vel_acc(Q)
        f = max(1.0, vpk / vel, math.sqrt(max(apk, 0.0) / acc))
        if f <= 1.0 + 1e-6:
            return Q
        Tseg *= f * 1.02
    return Q


def scurve_time_scale(L: float, m1: float, vel: float, acc: float, jerk: float) -> tuple[float, np.ndarray]:
    """Jerk-limited S-curve arc-length profile (the fast replacement for the
    min-jerk quintic on long straight shots: cruise at the speed cap instead
    of a symmetric slow ramp).

    ``L`` arc length, ``m1`` = max |dq/ds| joint-per-arc factor (same
    convention as :func:`_time_segment`), ``vel``/``acc``/``jerk`` are the
    JOINT-space limits (rad/s, rad/s², rad/s³) — they are divided by m1 to
    get arc-domain limits exactly like the min-jerk path does for vel/acc.

    Returns ``(T_seconds, su)`` where ``su`` samples the arc position at
    ``ceil(T/_DT)+1`` uniform times spanning [0, T] — drop-in for
    :func:`_time_segment`'s ``L * _min_jerk_s(tau)``."""
    m1c = max(float(m1), 1e-9)
    V = max(float(vel), 1e-6) / m1c
    A = max(float(acc), 1e-6) / m1c
    J = max(float(jerk), 1e-6) / m1c
    Ap, Tc, Tcr = _scurve_params(float(L), V, A, J)
    phases = _scurve_phases(Ap, Tc, Tcr, J)
    T = max(sum(p[0] for p in phases), 0.3)
    n = max(2, int(math.ceil(T / _DT)) + 1)
    ts = np.linspace(0.0, T, n)
    return T, _scurve_eval(phases, ts, float(L))


def _arc_dev_deg(A: Any, B: Any, n: int = 2001) -> float:
    """Max per-joint |A(u) − B(u)| in degrees with u = normalized arc length.

    Both polylines are reparameterized by arc-length fraction and sampled
    on a common grid — the measure of how far a planned path strays from
    the taught one regardless of speed profile."""
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    # arc-length resampling gives each polyline its own row count — only
    # the joint dimension must match.
    if A.ndim != 2 or B.ndim != 2 or A.shape[1] != B.shape[1] or len(A) < 2 or len(B) < 2:
        return 0.0

    def _frac(P: np.ndarray) -> np.ndarray:
        d = np.linalg.norm(np.diff(P, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(d)])
        return s / max(float(s[-1]), 1e-12)

    ua, ub = _frac(A), _frac(B)
    su = np.linspace(0.0, 1.0, int(n))
    qa = np.stack([np.interp(su, ua, A[:, j]) for j in range(A.shape[1])], axis=1)
    qb = np.stack([np.interp(su, ub, B[:, j]) for j in range(B.shape[1])], axis=1)
    return float(np.degrees(np.max(np.abs(qa - qb))))


def plan_fold_descent(
    route: Any,
    vel: float,
    acc: float,
    *,
    corner_deg: float = 20.0,
    smooth_w: int = 1,
    profile: str = "minjerk",
    jerk: Optional[float] = None,
) -> tuple[Optional[Any], float]:
    """Continuous playback of the taught fold corridor — the same path
    ``_run_leg`` walks per-segment, but resampled and driven as a few long
    rest→rest pieces that stop only at real corners (M1+M2).

    Waypoints get a light centered moving average (``smooth_w`` radius) so
    the ±10–20° manual-teach wiggles (e.g. J4 reversing three times) no
    longer force a stop — the smoothed polyline stays within ~7° of every
    taught point, inside the corridor that was physically walked. The
    resample → corner-cut → piecewise ``_time_segment`` machinery is the
    e-stop retrace's own (utils.estop), and every piece is still a
    rest→rest profile whose joint peaks ``vel``/``acc`` bounds are enforced
    by _time_segment itself; safe_exit additionally runs estop.verify_traj
    on the result before streaming.

    ``profile`` selects the piece profile inside estop._time_segment:
    "minjerk" (default, unchanged) or "scurve" (jerk-limited S-curve with
    cruise — ``jerk`` is the joint-space jerk limit rad/s³).

    Returns ``(trajectory at _DT (10 ms), max_dev_deg)`` — the max
    per-joint deviation of the (smoothed) played polyline from the taught
    route, measured on arc-length-resampled polylines — or ``(None, 0.0)``
    on empty input."""
    P = np.asarray(route, dtype=np.float64)
    if len(P) < 2:
        return (P.copy() if len(P) else None), 0.0
    S = P.copy()
    w = max(0, int(smooth_w))
    for k in range(1, len(P) - 1):
        lo, hi = max(0, k - w), min(len(P), k + w + 1)
        S[k] = P[lo:hi].mean(axis=0)
    dev_deg = _arc_dev_deg(_resample(P, 0.002), _resample(S, 0.002))
    R = _resample(S, 0.002)
    cuts = [0] + _corner_cuts(R, float(corner_deg)) + [len(R) - 1]
    out = [R[0][None, :]]
    for a, b in zip(cuts[:-1], cuts[1:]):
        pc = R[a:b + 1]
        if float(np.sum(np.linalg.norm(np.diff(pc, axis=0), axis=1))) < 1e-5:
            continue
        Q = _time_segment(pc, float(vel), float(acc), profile=profile, jerk=jerk)
        out.append(Q[1:] if np.max(np.abs(Q[0] - out[-1][-1])) < 1e-6 else Q)
    return np.vstack(out), dev_deg
