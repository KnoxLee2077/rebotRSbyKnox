"""L1 tabletop 3D object representation + Antipodal 6-DoF grasp sampling.

Task book 20261208-03c (Rev.1) T1 — pure-Python reference kernels for the
``--grasp-3d`` candidate source. Phase 1 keeps every algorithm in Python so
the behaviour is locked before any C++ port (Phase 2 T5 stays gated by the
task book's four Go/No-Go criteria — measured >=10 ms pipeline hotspot,
quantified multi-view gain, >=2-week API freeze, and a bit-exact RNG spec).

Determinism contract (a C++ port must reproduce candidate lists
item-for-item within 1e-9):
  * All sampling flows through ``SplitMix64`` — the exact state advance,
    ``nextF64`` (``(u >> 11) * 2**-53``), the unbiased ``nextBounded``
    rejection loop (``threshold = (2**64 - n) mod n``) and the partial
    Fisher-Yates ``choice_indices`` are pinned down here and locked by
    reference vectors in tests/test_tabletop_antipodal_3d.py.
  * No numpy RNG anywhere in this module.

Connected-component parity note (deviation from the task book wording):
``cpp_core.spatial_3d_core::occConnectedComponentsStatsCore`` is an
XY-projection 8-connected labeller — the 3-D occupancy first collapses to
a column height map, then components run on XY. The pure-Python fallback
``_xy_cc_labels`` implements the SAME XY-8 semantics so
``use_cpp_cc=True/False`` produce identical clusterings; a 3-D
26-neighbour BFS could never bit-match the C++ labels.

Plane convention follows ``vision_cloud_math.fit_table_plane_base`` /
``cpp_backend.probe_table_plane``: a plane is ``n . p + d = 0`` with unit
``n`` and ``n_z > 0``, so a positive signed height means "above the table".

L1: numpy-only numerics, no IO, no state machines; may consume the sibling
L1 kernel ``cpp_backend`` (``require_cpp_spatial_3d``). Local base-frame
point extraction itself lives in ``vision_cloud_math.mask_cloud_base``
and is invoked by the L3 caller (``attitude_candidates``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

try:
    from . import cpp_backend as _cpp_backend
except ImportError:  # pragma: no cover - flat import when run from utils/
    import cpp_backend as _cpp_backend


# ---------------------------------------------------------------------------
# SplitMix64 — the exact PRNG spec shared with the future C++ port
# ---------------------------------------------------------------------------

class SplitMix64:
    """Bit-exact SplitMix64 PRNG (state += golden gamma, murmur3 finalizer).

    Reference vectors for ``SplitMix64(seed=0).next_u64()`` — locked by
    tests/test_tabletop_antipodal_3d.py, and the same values must come out
    of the C++ port:

        [0] 0xe220a8397b1dcdaf   (f64 = 0.88331080821364261)
        [1] 0x6e789e6aa1b965f4   (f64 = 0.43152799704850997)
        [2] 0x06c45d188009454f   (f64 = 0.026433771592597743)
        [3] 0xf88bb8a8724c81ec   (f64 = 0.97088197815382848)
        [4] 0x1b39896a51a8749b   (f64 = 0.10634669156721244)
    """

    MASK = 0xFFFFFFFFFFFFFFFF

    __slots__ = ("_state",)

    def __init__(self, seed: int = 0) -> None:
        self._state = int(seed) & self.MASK

    def next_u64(self) -> int:
        self._state = (self._state + 0x9E3779B97F4A7C15) & self.MASK
        z = self._state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & self.MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & self.MASK
        return (z ^ (z >> 31)) & self.MASK

    def next_f64(self) -> float:
        """uniform [0, 1) — C++: ``static_cast<double>(nextU64() >> 11) * 0x1.0p-53``."""
        return (self.next_u64() >> 11) * (2.0 ** -53)

    def next_bounded(self, n: int) -> int:
        """Unbiased uniform in [0, n): reject ``r < threshold`` with
        ``threshold = (2**64 - n) mod n`` (Lemire boundary-rejection)."""
        n = int(n)
        if n <= 0:
            raise ValueError(f"next_bounded requires n > 0, got {n}")
        threshold = ((1 << 64) - n) % n
        while True:
            r = self.next_u64()
            if r >= threshold:
                return r % n

    def choice_indices(self, n: int, k: int) -> list[int]:
        """First ``k`` draws of a partial Fisher-Yates shuffle of
        ``range(n)``: ``for i in range(k): j = i + next_bounded(n - i);
        swap(pool[i], pool[j]); return pool[:k]`` — deterministic,
        replacement-free."""
        n, k = int(n), int(k)
        if not (0 <= k <= n):
            raise ValueError(f"choice_indices requires 0 <= k <= n, got k={k}, n={n}")
        pool = list(range(n))
        for i in range(k):
            j = i + self.next_bounded(n - i)
            pool[i], pool[j] = pool[j], pool[i]
        return pool[:k]


# ---------------------------------------------------------------------------
# shared geometry helpers
# ---------------------------------------------------------------------------

def _unit(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).ravel()
    n = float(np.linalg.norm(v))
    if not math.isfinite(n) or n < 1e-12:
        return np.asarray(fallback, dtype=np.float64).copy()
    return v / n


def _plane_nd(table_plane: Any) -> tuple[np.ndarray, float]:
    """Normalize a table plane into ``(unit n with n_z > 0, d)`` for
    ``n . p + d = 0``; positive signed height = above the table.

    Accepts the ``fit_table_plane_base`` dict ``{"n", "d"}``, a bare
    ``(n, d)`` pair, or the ``cpp_backend.probe_table_plane`` triple
    ``("plane", n, d)`` (whose normal is ``[a, b, -1]`` for
    ``z = a*x + b*y + c`` and gets sign-normalized here)."""
    if table_plane is None:
        raise ValueError("table_plane is required")
    if isinstance(table_plane, dict):
        n = np.asarray(table_plane["n"], dtype=np.float64).ravel()
        d = float(table_plane["d"])
    elif isinstance(table_plane, (tuple, list)) and len(table_plane) == 3 \
            and str(table_plane[0]) == "plane":
        n = np.asarray(table_plane[1], dtype=np.float64).ravel()
        d = float(table_plane[2])
    elif isinstance(table_plane, (tuple, list)) and len(table_plane) == 2:
        n = np.asarray(table_plane[0], dtype=np.float64).ravel()
        d = float(table_plane[1])
    else:
        raise ValueError("table_plane must be {'n','d'}, (n, d) or ('plane', n, d)")
    if n.shape != (3,) or not np.all(np.isfinite(n)) or not math.isfinite(d):
        raise ValueError("table_plane needs a finite (3,) normal and finite d")
    nz = float(np.linalg.norm(n))
    if nz < 1e-12:
        raise ValueError("table_plane normal is degenerate")
    n = n / nz
    d = d / nz
    if float(n[2]) < 0.0:
        n, d = -n, -d
    if float(n[2]) < 1e-3:
        raise ValueError("table_plane normal must have n_z >= 1e-3 (not a horizontal-ish table)")
    return n, d


def _finite_points(points: Any, name: str, *, filter_nonfinite: bool = True) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"{name} must have shape (N, 3), got {pts.shape}")
    if filter_nonfinite:
        pts = pts[np.all(np.isfinite(pts), axis=1)]
    elif not np.all(np.isfinite(pts)):
        raise ValueError(f"{name} must be finite")
    return pts


def _radius_neighbors(pts: np.ndarray, radius_m: float, max_k: int) -> list[np.ndarray]:
    """Voxel-hash radius search; per-point hits sorted by (dist, index) —
    fully deterministic, no scipy dependency."""
    vox = np.floor(pts / float(radius_m)).astype(np.int64)
    cell: dict[tuple[int, int, int], list[int]] = {}
    for i, k in enumerate(vox):
        cell.setdefault((int(k[0]), int(k[1]), int(k[2])), []).append(i)
    r2 = float(radius_m) ** 2
    out: list[np.ndarray] = []
    for i, p in enumerate(pts):
        v = vox[i]
        cand: list[int] = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    cand.extend(cell.get((int(v[0]) + dx, int(v[1]) + dy, int(v[2]) + dz), ()))
        if not cand:
            out.append(np.array([i], dtype=np.int64))
            continue
        ca = np.asarray(cand, dtype=np.int64)
        d2 = np.sum((pts[ca] - p) ** 2, axis=1)
        keep = d2 <= r2
        cc, dd = ca[keep], d2[keep]
        order = np.lexsort((cc, dd))
        out.append(cc[order][: int(max_k)])
    return out


# ---------------------------------------------------------------------------
# TabletopObject3D + voxel connected-component segmentation
# ---------------------------------------------------------------------------

@dataclass
class TabletopObject3D:
    """One segmented tabletop object (PCA OBB over the kept base points)."""

    obj_id: int
    voxel_count: int
    center_base: np.ndarray            # (3,) point centroid, base frame
    extents_m: np.ndarray              # (3,) side lengths along obb_axes
    obb_axes: np.ndarray               # (3,3) right-handed axes, det = +1
    z_min_m: float
    z_max_m: float
    footprint_area_m2: float
    points_base: Optional[np.ndarray] = None  # (M,3) kept points


def _pca_obb(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(centroid, axes, extents): covariance eigendecomposition with the
    descending-variance columns sign-canonicalized (largest-|component|
    entry positive) and det forced to +1."""
    c = points.mean(axis=0)
    q = points - c
    cov = (q.T @ q) / max(float(len(points)), 1.0)
    _w, V = np.linalg.eigh(cov)
    axes = V[:, ::-1]
    for k in range(3):
        j = int(np.argmax(np.abs(axes[:, k])))
        if float(axes[j, k]) < 0.0:
            axes[:, k] = -axes[:, k]
    if float(np.linalg.det(axes)) < 0.0:
        axes[:, 2] = -axes[:, 2]
    proj = q @ axes
    return c, axes, np.maximum(proj.max(axis=0) - proj.min(axis=0), 0.0)


def _xy_cc_labels(keys: np.ndarray) -> np.ndarray:
    """Pure-Python twin of ``occConnectedComponentsStatsCore``'s labelling
    (see the module docstring parity note): XY columns carrying >=1 voxel
    are foreground; 8-connected components over columns assign every
    point in the column the component id. Labels are 1..K in
    deterministic first-scan order."""
    cols: dict[tuple[int, int], None] = {}
    for ix, iy in keys[:, :2]:
        cols[(int(ix), int(iy))] = None
    lab_map: dict[tuple[int, int], int] = {}
    next_id = 0
    for col in sorted(cols):
        if col in lab_map:
            continue
        next_id += 1
        lab_map[col] = next_id
        stack = [col]
        while stack:
            cx, cy = stack.pop()
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nb = (cx + dx, cy + dy)
                    if nb in cols and nb not in lab_map:
                        lab_map[nb] = next_id
                        stack.append(nb)
    return np.array(
        [lab_map[(int(ix), int(iy))] for ix, iy in keys[:, :2]],
        dtype=np.int64)


def extract_tabletop_objects_3d(
    points_base: Any,
    table_plane: Any,
    *,
    voxel_size_m: float = 0.008,
    min_height_m: float = 0.008,
    max_height_m: float = 0.35,
    min_points: int = 30,
    use_cpp_cc: bool = False,
) -> list[TabletopObject3D]:
    """Band-filter + voxel connected-component segmentation of tabletop
    objects in the base frame.

    ``points_base``: (N, 3) metres, base frame (non-finite rows dropped —
    fail-closed on shape, tolerant on sensor NaNs).
    ``table_plane``: any form accepted by ``_plane_nd``; points at signed
    height in ``[min_height_m, max_height_m]`` are kept.
    ``use_cpp_cc``: True routes the labelling through
    ``cpp_backend.require_cpp_spatial_3d().occ_connected_components_stats_core``;
    False runs the identical XY-8 semantics in pure Python (parity twin).
    Objects are sorted by their lexicographic minimum voxel key —
    identical ordering on both paths. Components under ``min_points``
    points are dropped."""
    pts = _finite_points(points_base, "points_base", filter_nonfinite=True)
    if not (math.isfinite(voxel_size_m) and float(voxel_size_m) > 0.0):
        raise ValueError("voxel_size_m must be finite and > 0")
    if not (0.0 <= float(min_height_m) < float(max_height_m)):
        raise ValueError("need 0 <= min_height_m < max_height_m")
    min_points = int(min_points)
    if min_points <= 0:
        raise ValueError("min_points must be > 0")
    n_pl, d_pl = _plane_nd(table_plane)
    if len(pts) == 0:
        return []
    h = pts @ n_pl + d_pl
    pts = pts[(h >= float(min_height_m)) & (h <= float(max_height_m))]
    if len(pts) < min_points:
        return []

    keys = np.floor(pts / float(voxel_size_m)).astype(np.int64)
    if use_cpp_cc:
        lo = keys.min(axis=0)
        occ = np.zeros(tuple((keys.max(axis=0) - lo + 1).tolist()), dtype=bool)
        occ[tuple((keys - lo).T)] = True
        res = _cpp_backend.require_cpp_spatial_3d() \
            .occ_connected_components_stats_core(occ, 1)
        lab2d = np.asarray(res["labels"], dtype=np.int64)
        comp = lab2d[keys[:, 0] - lo[0], keys[:, 1] - lo[1]]
    else:
        comp = _xy_cc_labels(keys)

    ranked: list[tuple[tuple[int, int, int], TabletopObject3D]] = []
    for cid in np.unique(comp[comp > 0]):
        sel = comp == cid
        if int(sel.sum()) < min_points:
            continue
        c_pts = pts[sel]
        c_keys = keys[sel]
        u_keys = np.unique(c_keys, axis=0)
        c, axes, ext = _pca_obb(c_pts)
        kmin = tuple(int(v) for v in u_keys.min(axis=0))
        ranked.append((kmin, TabletopObject3D(
            obj_id=0,
            voxel_count=int(len(u_keys)),
            center_base=c,
            extents_m=ext,
            obb_axes=axes,
            z_min_m=float(c_pts[:, 2].min()),
            z_max_m=float(c_pts[:, 2].max()),
            footprint_area_m2=float(len(np.unique(c_keys[:, :2], axis=0)))
            * float(voxel_size_m) ** 2,
            points_base=c_pts)))
    ranked.sort(key=lambda kv: kv[0])
    out = [o for _, o in ranked]
    for i, o in enumerate(out):
        o.obj_id = i
    return out


# ---------------------------------------------------------------------------
# LocalRoiSurfaceFuser — 80^3 @ 2 mm weighted local surface fusion
# ---------------------------------------------------------------------------

class LocalRoiSurfaceFuser:
    """Weighted ROI voxel grid for multi-view local surface fusion
    (default ``80³ @ 2 mm`` per the task book).

    Each ``fuse_frame`` adds ``weight`` to every voxel the frame's points
    hit (per-voxel total clipped at ``max_weight``); ``extract_points``
    returns the centres of voxels whose accumulated weight reaches
    ``min_weight``. Fusion is deliberately positional-only — normals are
    re-estimated on the fused cloud by ``estimate_surface_normals_pca``."""

    def __init__(
        self,
        center_base: Any,
        *,
        grid_dim: int = 80,
        voxel_size_m: float = 0.002,
    ) -> None:
        c = np.asarray(center_base, dtype=np.float64).ravel()
        if c.shape != (3,) or not np.all(np.isfinite(c)):
            raise ValueError("center_base must be a finite (3,) vector")
        self.grid_dim = int(grid_dim)
        if not (16 <= self.grid_dim <= 160):
            raise ValueError("grid_dim must be in [16, 160]")
        self.voxel_size_m = float(voxel_size_m)
        if not (0.001 <= self.voxel_size_m <= 0.01):
            raise ValueError("voxel_size_m must be in [0.001, 0.01]")
        self.center_base = c
        self._origin = c - 0.5 * self.grid_dim * self.voxel_size_m
        self._w = np.zeros((self.grid_dim,) * 3, dtype=np.float64)
        self._n_frames = 0

    @property
    def n_frames(self) -> int:
        return self._n_frames

    @property
    def weights(self) -> np.ndarray:
        return self._w

    def fuse_frame(
        self,
        points_base: Any,
        *,
        weight: float = 1.0,
        max_weight: float = 10.0,
    ) -> int:
        """Accumulate one base-frame cloud; returns #voxels touched."""
        pts = _finite_points(points_base, "points_base", filter_nonfinite=True)
        if not (math.isfinite(weight) and float(weight) > 0.0):
            raise ValueError("weight must be finite and > 0")
        if not (math.isfinite(max_weight) and float(max_weight) > 0.0):
            raise ValueError("max_weight must be finite and > 0")
        idx = np.floor((pts - self._origin) / self.voxel_size_m).astype(np.int64)
        inside = np.all((idx >= 0) & (idx < self.grid_dim), axis=1)
        idx = idx[inside]
        if len(idx):
            np.add.at(self._w, tuple(idx.T), float(weight))
            np.minimum(self._w, float(max_weight), out=self._w)
        self._n_frames += 1
        return int(len(idx))

    def extract_points(self, *, min_weight: float = 1.0) -> np.ndarray:
        """Occupied voxel centres (M, 3); empty -> (0, 3)."""
        if not (math.isfinite(min_weight) and float(min_weight) > 0.0):
            raise ValueError("min_weight must be finite and > 0")
        idx = np.argwhere(self._w >= float(min_weight))
        if len(idx) == 0:
            return np.zeros((0, 3), dtype=np.float64)
        return self._origin + (idx.astype(np.float64) + 0.5) * self.voxel_size_m

    def occupied_voxel_count(self, *, min_weight: float = 1.0) -> int:
        return int(np.count_nonzero(self._w >= float(min_weight)))


# ---------------------------------------------------------------------------
# Surface normals via neighbourhood PCA
# ---------------------------------------------------------------------------

def estimate_surface_normals_pca(
    points: Any,
    *,
    radius_m: float = 0.012,
    max_k: int = 24,
    view_origin_base: Optional[Any] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-point surface normal + curvature from local PCA.

    The normal is the smallest-eigenvalue eigenvector of the covariance of
    the ``radius_m`` neighbourhood (capped at ``max_k`` nearest samples);
    ``curvature = lambda_min / sum(lambda)``. Orientation is unified by
    ``view_origin_base - p`` (toward the camera) when given, else by
    ``p - centroid`` (outward). Returns ``(normals (N,3), curvatures (N,))``;
    degenerate neighbourhoods (<3 samples) fall back to +Z."""
    pts = _finite_points(points, "points", filter_nonfinite=False)
    if not (math.isfinite(radius_m) and float(radius_m) > 0.0):
        raise ValueError("radius_m must be finite and > 0")
    if int(max_k) < 3:
        raise ValueError("max_k must be >= 3")
    vo = None
    if view_origin_base is not None:
        vo = np.asarray(view_origin_base, dtype=np.float64).ravel()
        if vo.shape != (3,) or not np.all(np.isfinite(vo)):
            raise ValueError("view_origin_base must be a finite (3,) vector")
    gc = pts.mean(axis=0) if len(pts) else np.zeros(3)
    z_hat = np.array([0.0, 0.0, 1.0])
    normals = np.zeros_like(pts)
    curv = np.zeros(len(pts), dtype=np.float64)
    for i, idx in enumerate(_radius_neighbors(pts, radius_m, max_k)):
        nb = pts[idx]
        n = z_hat.copy()
        if len(nb) >= 3:
            c = nb.mean(axis=0)
            cov = (nb - c).T @ (nb - c) / float(len(nb))
            w, V = np.linalg.eigh(cov)
            n = V[:, 0]
            den = float(w.sum())
            curv[i] = float(w[0] / den) if den > 1e-18 else 0.0
        ref = (vo - pts[i]) if vo is not None else (pts[i] - gc)
        if float(n @ ref) < 0.0:
            n = -n
        normals[i] = _unit(n, z_hat)
    return normals, curv


# ---------------------------------------------------------------------------
# Antipodal 6-DoF grasp sampling (SplitMix64-seeded)
# ---------------------------------------------------------------------------

# Deterministic approach-angle ring around the closing axis.
_APPROACH_ANGLES_DEG = (0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0)


def _strided_take(arr: np.ndarray, cap: int) -> np.ndarray:
    """Deterministic evenly-strided subsample of a sorted index array —
    preserves coverage across the whole distance range instead of keeping
    only the nearest ``cap`` entries."""
    if len(arr) <= cap:
        return arr
    idx = np.unique(np.round(np.linspace(0, len(arr) - 1, int(cap))).astype(np.int64))
    return arr[idx]


def sample_antipodal_grasps_6dof(
    points: Any,
    normals: Any,
    table_plane: Any,
    *,
    finger_half_thickness_m: float = 0.008,
    finger_len_m: float = 0.088,
    max_jaw_width_m: float = 0.085,
    min_jaw_width_m: float = 0.008,
    friction_cos_min: float = 0.88,
    max_candidates: int = 48,
    seed: int = 42,
    tcp_offset_m: float = 0.0,
    finger_half_span_m: float = 0.04,
    max_approach_z: float = 0.5,
    table_clear_m: float = 0.0,
    anchor_cap: Optional[int] = None,
    partner_cap: int = 256,
) -> list[dict[str, Any]]:
    """Sample antipodal 6-DoF grasp candidates on a local surface cloud.

    Pipeline (all randomness through ``SplitMix64(seed)``):

    1. ``anchors = rng.choice_indices(N, min(N, anchor_cap))`` —
       deterministic anchor subsample (default cap
       ``max(64, 3 * max_candidates)``).
    2. Per anchor, radius-ball partners inside ``max_jaw_width_m`` are
       strided-subsampled to ``partner_cap`` (order (dist, index)).
    3. A pair ``(i, j)`` (canonical i < j, closing axis
       ``c = (p_j - p_i) / |p_j - p_i|``) is accepted when the jaw width
       lies in ``[min_jaw_width_m, max_jaw_width_m]`` and BOTH friction
       margins hold: ``-(n_i . c) >= friction_cos_min`` and
       ``+(n_j . c) >= friction_cos_min``; ``antipodal_cos`` is the min.
    4. Each accepted pair spawns up to ``len(_APPROACH_ANGLES_DEG)``
       approach frames: tool_x ``a = u*cos phi + v*sin phi`` in the plane
       perpendicular to ``c`` (deterministic ``(u, v)`` basis anchored on
       +Z), tool_y ``= c``, tool_z ``= a x c``; the TCP sits at
       ``midpoint - a * tcp_offset_m`` so the fingertip plane lands on the
       contact. A frame is dropped when ``a_z > max_approach_z``
       (impossible-from-below) or when any of the 8 finger-slab corners
       (``mid`` and ``mid - a*finger_len_m``, +/- half span on ``c``,
       +/- half thickness on tool_z) dips below
       ``table_clear_m`` above ``table_plane``.
    5. TCP rotations pass ``canonicalize_parallel_gripper_tcp_rotation``
       (L0, same convention the steepest/param sources use).

    Candidates emit in pair order sorted by ``(-antipodal_cos, (i, j))``,
    then approach-angle order, capped at ``max_candidates`` — fully
    deterministic given (points, normals, table_plane, seed, params).
    Returns a list of dicts with ``T_tcp``, ``jaw_width_m``,
    ``antipodal_cos``, ``score`` (= antipodal_cos), ``approach_axis``,
    ``closing_axis``, ``midpoint_base``, ``pair``, ``approach_deg``.
    """
    from .transforms import canonicalize_parallel_gripper_tcp_rotation \
        as _canon_tcp  # L0 import — legal from L1

    pts = _finite_points(points, "points", filter_nonfinite=False)
    nrm = _finite_points(normals, "normals", filter_nonfinite=False)
    if len(pts) != len(nrm):
        raise ValueError("points and normals must have the same length")
    M = len(pts)
    if M < 2:
        return []
    lens = np.linalg.norm(nrm, axis=1)
    if float(lens.min()) < 1e-9:
        raise ValueError("normals must be non-zero")
    nrm = nrm / lens[:, None]
    n_pl, d_pl = _plane_nd(table_plane)
    if not (0.0 < float(min_jaw_width_m) <= float(max_jaw_width_m)):
        raise ValueError("need 0 < min_jaw_width_m <= max_jaw_width_m")
    if not (0.0 < float(friction_cos_min) <= 1.0):
        raise ValueError("friction_cos_min must be in (0, 1]")
    if not (float(finger_half_thickness_m) > 0.0 and float(finger_len_m) > 0.0
            and float(finger_half_span_m) > 0.0):
        raise ValueError("finger dims must be > 0")
    if not (float(tcp_offset_m) >= 0.0):
        raise ValueError("tcp_offset_m must be >= 0")
    max_candidates = int(max_candidates)
    if max_candidates <= 0:
        raise ValueError("max_candidates must be > 0")

    rng = SplitMix64(seed)
    if anchor_cap is None:
        anchor_cap = max(64, 3 * max_candidates)
    anchors = rng.choice_indices(M, min(M, max(1, int(anchor_cap))))
    nbrs = _radius_neighbors(pts, float(max_jaw_width_m), 1 << 30)

    pairs: dict[tuple[int, int], tuple[float, np.ndarray]] = {}
    for a in anchors:
        a = int(a)
        for j in _strided_take(nbrs[a], int(partner_cap)):
            j = int(j)
            if j == a:
                continue
            i_lo, i_hi = (a, j) if a < j else (j, a)
            key = (i_lo, i_hi)
            if key in pairs:
                continue
            dv = pts[i_hi] - pts[i_lo]
            dist = float(np.linalg.norm(dv))
            if not (float(min_jaw_width_m) <= dist <= float(max_jaw_width_m)):
                continue
            c = dv / dist
            cos_v = min(-float(nrm[i_lo] @ c), float(nrm[i_hi] @ c))
            if cos_v < float(friction_cos_min):
                continue
            pairs[key] = (float(cos_v), c, float(dist))

    ordered = sorted(pairs.items(), key=lambda kv: (-kv[1][0], kv[0]))
    pair_budget = max(int(max_candidates), 64)
    z_hat = np.array([0.0, 0.0, 1.0])
    out: list[dict[str, Any]] = []
    for (i, j), (cos_v, c, dist) in ordered[:pair_budget]:
        if len(out) >= max_candidates:
            break
        mid = 0.5 * (pts[i] + pts[j])
        ref = z_hat if abs(float(c[2])) < 0.9 else np.array([1.0, 0.0, 0.0])
        u = _unit(ref - float(ref @ c) * c, np.array([0.0, 1.0, 0.0]))
        v = np.cross(c, u)  # (u, v, c) right-handed: u x v = c
        for ang_deg in _APPROACH_ANGLES_DEG:
            if len(out) >= max_candidates:
                break
            ang = math.radians(ang_deg)
            a = u * math.cos(ang) + v * math.sin(ang)
            if float(a[2]) > float(max_approach_z):
                continue
            tz = np.cross(a, c)
            back = mid - a * float(finger_len_m)
            slab_ok = True
            for end in (mid, back):
                for s_c in (-1.0, 1.0):
                    for s_z in (-1.0, 1.0):
                        pc = (end + s_c * float(finger_half_span_m) * c
                              + s_z * float(finger_half_thickness_m) * tz)
                        if float(pc @ n_pl + d_pl) < float(table_clear_m):
                            slab_ok = False
            if not slab_ok:
                continue
            T = np.eye(4)
            T[:3, :3] = _canon_tcp(np.column_stack([a, c, tz]))
            T[:3, 3] = mid - a * float(tcp_offset_m)
            out.append({
                "T_tcp": T,
                "jaw_width_m": float(dist),
                "antipodal_cos": float(cos_v),
                "score": float(cos_v),
                "approach_axis": a.copy(),
                "closing_axis": c.copy(),
                "midpoint_base": mid.copy(),
                "pair": (int(i), int(j)),
                "approach_deg": float(ang_deg),
            })
    return out
