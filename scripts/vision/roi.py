"""Polygon ROI system — per camera, persisted, versioned.

Roles per camera:
  'search'    - object search zone (polygon)
  'exclude'   - fixed equipment exclusion zones (list of polygons)
  'clean'     - clean-table region for plane fitting (wrist only)

Rules enforced here:
  - a polygon must be closed, simple (no self-intersections), >= 3 vertices,
    area >= min_area_frac of the frame, fully inside bounds.
  - any ROI edit bumps `version` — callers must invalidate selections and
    associations made under older versions.
  - `truncated_by_edge(mask)` marks candidates cut by an ROI boundary —
    their contour is incomplete by definition; we do NOT pretend a mask is
    complete because its centre stayed inside.
  - ROIs are VISUAL search bounds, never a motion/safety limit for the arm.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

MIN_VERTICES = 3
MIN_AREA_FRAC = 0.005      # polygon must cover >=0.5% of the frame
EPS = 1e-9


def _seg_intersect(p1, p2, p3, p4):
    """Proper segment intersection test (collinear touching = no)."""
    def ccw(a, b, c):
        return (c[1] - a[1]) * (b[0] - a[0]) - (b[1] - a[1]) * (c[0] - a[0])
    d1 = ccw(p3, p4, p1)
    d2 = ccw(p3, p4, p2)
    d3 = ccw(p1, p2, p3)
    d4 = ccw(p1, p2, p4)
    return ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0))


def polygon_area(pts) -> float:
    p = np.asarray(pts, float)
    if len(p) < MIN_VERTICES:
        return 0.0
    return abs(np.dot(p[:, 0], np.roll(p[:, 1], 1))
               - np.dot(p[:, 1], np.roll(p[:, 0], 1))) / 2.0


def is_simple_polygon(pts) -> bool:
    """No two non-adjacent edges may properly intersect."""
    p = [tuple(map(float, q)) for q in pts]
    n = len(p)
    if n < MIN_VERTICES:
        return False
    # reject duplicate / near-duplicate vertices
    for i in range(n):
        for j in range(i + 1, n):
            if abs(p[i][0] - p[j][0]) < EPS and abs(p[i][1] - p[j][1]) < EPS:
                return False
    edges = [(p[i], p[(i + 1) % n]) for i in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            # adjacent edges share a vertex — skip
            if j == i or (i + 1) % n == j or (j + 1) % n == i or \
                    (i == 0 and j == n - 1):
                continue
            if _seg_intersect(*edges[i], *edges[j]):
                return False
    return True


@dataclass
class PolygonRoi:
    """A named polygon in pixel coordinates."""
    name: str
    points: list               # [(x,y), ...] pixels
    role: str                  # 'search' | 'exclude' | 'clean'

    def mask(self, shape) -> np.ndarray:
        m = np.zeros(shape, np.uint8)
        if len(self.points) >= MIN_VERTICES:
            cv2.fillPoly(m, [np.asarray(self.points, np.int32)], 1)
        return m.astype(bool)

    def contains(self, u, v) -> bool:
        return cv2.pointPolygonTest(
            np.asarray(self.points, np.float32), (float(u), float(v)),
            False) >= 0

    def edge_band(self, width_px=2) -> int:
        return width_px


@dataclass
class RoiSet:
    """All ROIs of one camera + persistence metadata."""
    camera: str                # 'wrist' | 'global' — identity, not a path
    resolution: tuple          # (W, H) pixels
    version: int = 0
    search: PolygonRoi | None = None
    exclusions: list = field(default_factory=list)
    clean: PolygonRoi | None = None
    self_zones: list = field(default_factory=list)   # robot/gripper itself

    def validate(self):
        """Hard rejection of illegal polygons. Returns problems list."""
        problems = []
        frame_area = self.resolution[0] * self.resolution[1]
        for poly in ([self.search] if self.search else []) + \
                self.exclusions + self.self_zones + \
                ([self.clean] if self.clean else []):
            if poly is None:
                continue
            p = poly.points
            if len(p) < MIN_VERTICES:
                problems.append(f'{poly.role}:{poly.name} < {MIN_VERTICES}顶点')
                continue
            if not is_simple_polygon(p):
                problems.append(f'{poly.role}:{poly.name} 自交多边形被拒绝')
            if polygon_area(p) < MIN_AREA_FRAC * frame_area:
                problems.append(f'{poly.role}:{poly.name} 面积过小被拒绝')
            for (x, y) in p:
                if not (0 <= x < self.resolution[0] and
                        0 <= y < self.resolution[1]):
                    problems.append(f'{poly.role}:{poly.name} 顶点越界')
                    break
        return problems

    def bump(self):
        self.version += 1

    def search_mask(self, shape) -> np.ndarray:
        m = np.zeros(shape, bool)
        if self.search is not None:
            m |= self.search.mask(shape)
        for ex in self.exclusions:
            m &= ~ex.mask(shape)
        for sz in self.self_zones:
            m &= ~sz.mask(shape)        # the arm/gripper is never a candidate
        return m

    def clean_mask(self, shape) -> np.ndarray | None:
        return self.clean.mask(shape) if self.clean else None

    def truncated_by_edge(self, mask: np.ndarray, band_px=3) -> bool:
        """True if the mask touches the search polygon boundary — its true
        contour extends beyond what we can see. Compare against the mask
        rasterised at the same resolution."""
        if self.search is None:
            return False
        bound = self.search.mask(mask.shape)
        edge = bound ^ cv2.erode(bound.astype(np.uint8),
                                 np.ones((2 * band_px + 1,) * 2, np.uint8),
                                 iterations=1).astype(bool)
        return bool((mask & edge).any())

    # ---------- persistence ----------
    def to_dict(self):
        return {
            'camera': self.camera,
            'resolution': list(self.resolution),
            'version': self.version,
            'search': self.search.points if self.search else None,
            'exclusions': [e.points for e in self.exclusions],
            'clean': self.clean.points if self.clean else None,
            'self_zones': [s.points for s in self.self_zones],
        }

    @classmethod
    def from_dict(cls, d):
        def poly(role, pts, name):
            return PolygonRoi(name, [tuple(map(float, p)) for p in pts],
                              role) if pts else None
        rs = cls(camera=d['camera'], resolution=tuple(d['resolution']),
                 version=int(d.get('version', 0)),
                 search=poly('search', d.get('search'), 'search'),
                 exclusions=[poly('exclude', p, f'ex{i}')
                             for i, p in enumerate(d.get('exclusions', []))],
                 clean=poly('clean', d.get('clean'), 'clean'),
                 self_zones=[poly('self', p, f'self{i}')
                             for i, p in enumerate(d.get('self_zones', []))])
        return rs

    def save(self, path: Path):
        problems = self.validate()
        if problems:
            raise ValueError('ROI 非法，拒绝保存: ' + '; '.join(problems))
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False,
                                   indent=1))

    @classmethod
    def load(cls, path: Path, resolution=None):
        rs = cls.from_dict(json.loads(Path(path).read_text()))
        if resolution and tuple(resolution) != rs.resolution:
            raise ValueError(
                f'ROI 分辨率不匹配: 文件 {rs.resolution} vs 当前 {resolution} '
                '— 分辨率改变后 ROI 必须重建，不自动缩放')
        problems = rs.validate()
        if problems:
            raise ValueError('ROI 文件含非法多边形: ' + '; '.join(problems))
        return rs


def rect_to_polygon(rect):
    """(x, y, w, h) pixel rect -> 4-vertex polygon (drag-ROI fast path)."""
    x, y, w, h = rect
    return [(x, y), (x + w - 1, y), (x + w - 1, y + h - 1), (x, y + h - 1)]
