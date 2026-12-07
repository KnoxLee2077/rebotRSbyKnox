"""L3 RS URDF visual/STL manifest parser for the 1:1 digital twin (20261202-03)."""
from __future__ import annotations

import math
from pathlib import Path
import re
from typing import Any, Optional
import xml.etree.ElementTree as ET

import numpy as np

_UTILS = Path(__file__).resolve()
_DEVARM_ROOT = _UTILS.parents[1]
_REFERENCE_ROOT = _UTILS.parents[2]
_REPO_ROOT = _UTILS.parents[3]
DEFAULT_URDF = (_REFERENCE_ROOT / "reBotArm_control_py" / "urdf" / "RS" / "urdf" / "ReBot_Arm_RS.urdf").resolve()
SOFT_GRIPPER_MESH_DIR = (_REPO_ROOT / "hardware" / "soft_gripper" / "meshes").resolve()
_MESH_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")

# 1-for-1 visual mesh + black PLA/TPU color overrides for the installed
# 1-rail-base-2_3 + Fin-Ray Soft Gripper CAD hardware (2026-12-07).
_SOFT_GRIPPER_OVERRIDES: dict[tuple[str, str], tuple[str, Path, list[float]]] = {
    ("gripper_end", "pla7_green"): (
        "rail_base_2_3",
        SOFT_GRIPPER_MESH_DIR / "rail_base_2_3.stl",
        [0.095, 0.100, 0.108, 1.0],
    ),
    ("gripper_left", "pla_left"): (
        "soft_gripper_left",
        SOFT_GRIPPER_MESH_DIR / "soft_gripper_left.stl",
        [0.082, 0.087, 0.094, 1.0],
    ),
    ("gripper_right", "pla_right"): (
        "soft_gripper_right",
        SOFT_GRIPPER_MESH_DIR / "soft_gripper_right.stl",
        [0.082, 0.087, 0.094, 1.0],
    ),
}


def _rpy_matrix(rpy: list[float]) -> np.ndarray:
    r, p, y = [float(v) for v in rpy]
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([
        [cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr],
        [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr],
        [-sp, cp*sr, cp*cr],
    ], dtype=np.float64)


def _origin(el: Any) -> list[list[float]]:
    xyz = [0.0, 0.0, 0.0]; rpy = [0.0, 0.0, 0.0]
    if el is not None:
        xyz = [float(v) for v in str(el.attrib.get("xyz", "0 0 0")).split()[:3]]
        rpy = [float(v) for v in str(el.attrib.get("rpy", "0 0 0")).split()[:3]]
    T = np.eye(4); T[:3, :3] = _rpy_matrix(rpy); T[:3, 3] = xyz
    return [[float(v) for v in row] for row in T]


def _rgba(el: Any, named: dict[str, list[float]]) -> list[float]:
    if el is None:
        return [0.65, 0.65, 0.65, 1.0]
    col = el.find("color")
    if col is not None and col.attrib.get("rgba"):
        return [float(v) for v in col.attrib["rgba"].split()[:4]]
    return list(named.get(str(el.attrib.get("name", "")), [0.65, 0.65, 0.65, 1.0]))


class UrdfMeshAssets:
    """Whitelist-safe parsed visual manifest and binary STL reader."""

    def __init__(self, urdf_path: Optional[str | Path] = None, *, use_soft_gripper: bool = True) -> None:
        self.urdf_path = Path(urdf_path or DEFAULT_URDF).resolve()
        if not self.urdf_path.is_file():
            raise FileNotFoundError(f"RS URDF not found: {self.urdf_path}")
        self.use_soft_gripper = bool(use_soft_gripper)
        self._soft_gripper_applied = False
        self.urdf_dir = self.urdf_path.parent
        self.asset_root = self.urdf_dir.parent.resolve()  # RS/ (contains urdf/ and meshes/)
        self._links: list[dict[str, Any]] = []
        self._meshes: dict[str, Path] = {}
        self._robot_name: str = "ReBot_Arm_RS"
        self._parse()

    def _resolve_mesh(self, filename: str) -> Path:
        if not filename or filename.startswith(("package://", "file://", "/")):
            raise ValueError(f"unsafe mesh filename in URDF: {filename!r}")
        p = (self.urdf_dir / filename).resolve()
        try:
            p.relative_to(self.asset_root)
        except ValueError as exc:
            raise ValueError(f"mesh path escapes RS asset root: {filename!r}") from exc
        if p.suffix.lower() != ".stl" or not p.is_file():
            raise FileNotFoundError(f"URDF visual STL missing: {p}")
        return p

    def _parse(self) -> None:
        root = ET.parse(self.urdf_path).getroot()
        self._robot_name = str(root.attrib.get("name") or "ReBot_Arm_RS")
        named: dict[str, list[float]] = {}
        for m in root.findall("material"):
            c = m.find("color")
            if c is not None and c.attrib.get("rgba"):
                named[str(m.attrib.get("name", ""))] = [float(v) for v in c.attrib["rgba"].split()[:4]]
        allow_override = (
            self.use_soft_gripper
            and (self.urdf_path == DEFAULT_URDF)
            and all(p.is_file() for _mid, p, _col in _SOFT_GRIPPER_OVERRIDES.values())
        )
        links = []
        for link in root.findall("link"):
            lname = str(link.attrib["name"])
            visuals = []
            for idx, vis in enumerate(link.findall("visual")):
                mesh = vis.find("geometry/mesh")
                if mesh is None:
                    continue
                fn = str(mesh.attrib.get("filename", ""))
                path = self._resolve_mesh(fn)
                mesh_id = path.stem
                rgba = _rgba(vis.find("material"), named)
                if allow_override and (lname, mesh_id) in _SOFT_GRIPPER_OVERRIDES:
                    ov_id, ov_path, ov_rgba = _SOFT_GRIPPER_OVERRIDES[(lname, mesh_id)]
                    ov_resolved = ov_path.resolve()
                    ov_resolved.relative_to(SOFT_GRIPPER_MESH_DIR)
                    if ov_resolved.suffix.lower() != ".stl" or not ov_resolved.is_file():
                        raise FileNotFoundError(f"soft gripper STL missing: {ov_resolved}")
                    mesh_id = ov_id
                    path = ov_resolved
                    fn = f"soft_gripper/{ov_resolved.name}"
                    rgba = list(ov_rgba)
                    self._soft_gripper_applied = True
                if not _MESH_ID_RE.match(mesh_id):
                    raise ValueError(f"unsafe mesh id: {mesh_id!r}")
                if mesh_id in self._meshes and self._meshes[mesh_id] != path:
                    raise ValueError(f"duplicate mesh id: {mesh_id}")
                self._meshes[mesh_id] = path
                scale = [float(v) for v in str(mesh.attrib.get("scale", "1 1 1")).split()[:3]]
                visuals.append({
                    "mesh_id": mesh_id,
                    "filename": fn,
                    "origin_mat4": _origin(vis.find("origin")),
                    "rgba": rgba,
                    "scale": scale,
                    "bytes": int(path.stat().st_size),
                    "visual_index": idx,
                })
            if visuals:
                links.append({"name": lname, "visuals": visuals})
        self._links = links

    @property
    def manifest(self) -> dict[str, Any]:
        visuals = sum(len(l["visuals"]) for l in self._links)
        return {
            "robot": self._robot_name,
            "urdf_path": str(self.urdf_path),
            "gripper_variant": "soft_finray_black" if self._soft_gripper_applied else "stock_urdf",
            "link_count": len(self._links),
            "visual_count": visuals,
            "mesh_count": len(self._meshes),
            "links": self._links,
        }

    def mesh_bytes(self, mesh_id: str) -> bytes:
        if not _MESH_ID_RE.match(str(mesh_id)) or mesh_id not in self._meshes:
            raise KeyError(f"unknown or unsafe mesh id: {mesh_id!r}")
        return self._meshes[mesh_id].read_bytes()


def load_rs_urdf_manifest(
    urdf_path: Optional[str | Path] = None,
    *,
    use_soft_gripper: bool = True,
) -> dict[str, Any]:
    return UrdfMeshAssets(urdf_path, use_soft_gripper=use_soft_gripper).manifest
