#!/usr/bin/env python3
"""Render double-column 1x4 Figure 1 (fig1_motivation) from ReBot_Arm_RS URDF.

Implements the IEEE double-column (516 pt x 204 pt) academic clay-render layout:
  - Uniform matte cool-grey clay links + dark slate jaws (color reserved for objects & callouts).
  - Discrete semi-transparent motion-trail poses with crisp contours (no flat color blobs).
  - Exact 3D 4-corner frustum pyramid from calibrated Gemini 305 intrinsics + hand_eye.npz.
  - 21-deg elevated forearm/wrist/object ROI crop, 3D tabletop grid, soft contact shadows,
    and front-facing cutaway cylindrical pen holder.
  - Strictly outer-margin leader callouts (zero text overlapping the 3D scene) using
    analytical symbols (optional --metrics-json hook for P3 empirical rollout stats).

Strictly control-env compatible (never imports torch, lerobot, or transformers).
"""
from __future__ import annotations

import argparse
import base64
import ctypes
import hashlib
import io
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
from typing import Any, Optional, Sequence
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import Image
import pinocchio as pin
from scipy.optimize import least_squares


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_URDF = REPO_ROOT / "reference" / "reBotArm_control_py" / "urdf" / "RS" / "urdf" / "ReBot_Arm_RS.urdf"
DEFAULT_HAND_EYE = (
    REPO_ROOT / "reference" / "reBot-DevArm-Grasp" / "config" / "calibration" / "orbbec_gemini2" / "hand_eye.npz"
)
DEFAULT_INTRINSICS = (
    REPO_ROOT / "reference" / "reBot-DevArm-Grasp" / "config" / "calibration" / "orbbec_gemini2" / "intrinsics.npz"
)
DEFAULT_OUT_DIR = REPO_ROOT / "papers" / "vla_pick_insert" / "manuscript" / "figs"
DEFAULT_MANIFEST = DEFAULT_OUT_DIR / "frames_manifest.json"
PEN_ORANGE_RGB = (0.88, 0.42, 0.14)
GXX_BIN = Path("/home/knox/miniforge3/envs/rebot-ros/bin/g++")

PENDING_HATCH_PATTERN_SVG = (
    '<pattern id="pending-hatch" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
    '<line x1="0" y1="0" x2="0" y2="8" stroke="#CBD5E1" stroke-width="1.2"/>'
    "</pattern>"
)

STL_DTYPE = np.dtype([("n", "<f4", (3,)), ("v", "<f4", (3, 3)), ("attr", "<u2")])

# Academic clay-render PBR materials: (r, g, b, roughness, metallic)
CLAY_BODY_PBR = (0.79, 0.82, 0.86, 0.72, 0.06)
CLAY_JOINT_PBR = (0.68, 0.72, 0.77, 0.68, 0.08)
CLAY_JAW_PBR = (0.31, 0.36, 0.43, 0.52, 0.14)

_CPP_RASTER_SRC = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>

extern "C" {

void rasterize_mesh_pbr(
    int32_t n_tris,
    const float* sx,
    const float* sy,
    const float* sz,
    const float* nx,
    const float* ny,
    const float* nz,
    const float* mat,
    const int32_t* pid,
    int32_t width,
    int32_t height,
    float* out_rgba,
    float* out_zbuf,
    int32_t* out_pid
) {
    const float kx = 0.45f, ky = 0.74f, kz = 0.50f;
    const float klen = std::sqrt(kx * kx + ky * ky + kz * kz);
    const float lx0 = kx / klen, ly0 = ky / klen, lz0 = kz / klen;

    const float fx = -0.74f, fy = 0.30f, fz = 0.60f;
    const float flen = std::sqrt(fx * fx + fy * fy + fz * fz);
    const float lx1 = fx / flen, ly1 = fy / flen, lz1 = fz / flen;

    const float rx = 0.12f, ry = 0.66f, rz = -0.74f;
    const float rlen = std::sqrt(rx * rx + ry * ry + rz * rz);
    const float lx2 = rx / rlen, ly2 = ry / rlen, lz2 = rz / rlen;

    const float hx = lx0, hy = ly0, hz = lz0 + 1.0f;
    const float hlen = std::sqrt(hx * hx + hy * hy + hz * hz);
    const float hvx = hx / hlen, hvy = hy / hlen, hvz = hz / hlen;

    for (int32_t t = 0; t < n_tris; ++t) {
        const float x0 = sx[3 * t + 0], y0 = sy[3 * t + 0], z0 = sz[3 * t + 0];
        const float x1 = sx[3 * t + 1], y1 = sy[3 * t + 1], z1 = sz[3 * t + 1];
        const float x2 = sx[3 * t + 2], y2 = sy[3 * t + 2], z2 = sz[3 * t + 2];

        float area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
        if (std::fabs(area) < 1e-5f) continue;

        float ax1 = x1, ay1 = y1, az1 = z1;
        float ax2 = x2, ay2 = y2, az2 = z2;
        if (area < 0.0f) {
            area = -area;
            ax1 = x2; ay1 = y2; az1 = z2;
            ax2 = x1; ay2 = y1; az2 = z1;
        }
        const float inv_area = 1.0f / area;

        int32_t minx = std::max(0, static_cast<int32_t>(std::floor(std::min({x0, ax1, ax2}))));
        int32_t maxx = std::min(width - 1, static_cast<int32_t>(std::ceil(std::max({x0, ax1, ax2}))));
        int32_t miny = std::max(0, static_cast<int32_t>(std::floor(std::min({y0, ay1, ay2}))));
        int32_t maxy = std::min(height - 1, static_cast<int32_t>(std::ceil(std::max({y0, ay1, ay2}))));
        if (minx > maxx || miny > maxy) continue;

        float tnx = nx[t], tny = ny[t], tnz = nz[t];
        if (tnz < 0.0f) {
            tnx = -tnx; tny = -tny; tnz = -tnz;
        }

        const float base_r = mat[5 * t + 0];
        const float base_g = mat[5 * t + 1];
        const float base_b = mat[5 * t + 2];
        const float rough  = mat[5 * t + 3];
        const float metal  = mat[5 * t + 4];
        const int32_t part = pid[t];

        const float hemi = 0.5f * tny + 0.5f;
        const float amb_r = 0.36f + 0.18f * hemi;
        const float amb_g = 0.37f + 0.19f * hemi;
        const float amb_b = 0.39f + 0.21f * hemi;

        const float ndl0 = std::max(0.0f, tnx * lx0 + tny * ly0 + tnz * lz0);
        const float ndl1 = std::max(0.0f, tnx * lx1 + tny * ly1 + tnz * lz1);
        const float ndl2 = std::max(0.0f, tnx * lx2 + tny * ly2 + tnz * lz2);
        const float fresnel = std::pow(1.0f - std::max(0.0f, tnz), 3.0f);

        const float diff_scale = 1.0f - 0.50f * metal;
        const float l_r = amb_r + (0.58f * ndl0 + 0.24f * ndl1 + 0.12f * ndl2) * diff_scale;
        const float l_g = amb_g + (0.57f * ndl0 + 0.25f * ndl1 + 0.13f * ndl2) * diff_scale;
        const float l_b = amb_b + (0.55f * ndl0 + 0.27f * ndl1 + 0.16f * ndl2) * diff_scale;

        const float shininess = 8.0f + 84.0f * (1.0f - rough) * (1.0f - rough);
        const float ndh0 = std::max(0.0f, tnx * hvx + tny * hvy + tnz * hvz);
        const float spec_i = (0.10f + 0.50f * metal + 0.16f * (1.0f - rough)) * std::pow(ndh0, shininess);
        const float rim_spec = (0.05f + 0.10f * metal) * fresnel;

        const float sr = (1.0f - metal) * 1.0f + metal * base_r;
        const float sg = (1.0f - metal) * 1.0f + metal * base_g;
        const float sb = (1.0f - metal) * 1.0f + metal * base_b;

        const float col_r = std::min(1.0f, base_r * l_r + sr * (spec_i + rim_spec));
        const float col_g = std::min(1.0f, base_g * l_g + sg * (spec_i + rim_spec));
        const float col_b = std::min(1.0f, base_b * l_b + sb * (spec_i + rim_spec));

        for (int32_t y = miny; y <= maxy; ++y) {
            const float py = static_cast<float>(y) + 0.5f;
            const int32_t row_off = y * width;
            for (int32_t x = minx; x <= maxx; ++x) {
                const float px = static_cast<float>(x) + 0.5f;
                const float w0 = (ax1 - px) * (ay2 - py) - (ay1 - py) * (ax2 - px);
                if (w0 < -1e-4f) continue;
                const float w1 = (ax2 - px) * (y0 - py) - (ay2 - py) * (x0 - px);
                if (w1 < -1e-4f) continue;
                const float w2 = area - w0 - w1;
                if (w2 < -1e-4f) continue;

                const float z = (w0 * z0 + w1 * az1 + w2 * az2) * inv_area;
                const int32_t idx = row_off + x;
                if (z > out_zbuf[idx]) {
                    out_zbuf[idx] = z;
                    out_pid[idx] = part;
                    out_rgba[4 * idx + 0] = col_r;
                    out_rgba[4 * idx + 1] = col_g;
                    out_rgba[4 * idx + 2] = col_b;
                    out_rgba[4 * idx + 3] = 1.0f;
                }
            }
        }
    }
}

}  // extern "C"
"""

_RASTER_LIB: Optional[ctypes.CDLL] = None


def _get_raster_lib() -> ctypes.CDLL:
    global _RASTER_LIB
    if _RASTER_LIB is not None:
        return _RASTER_LIB
    digest = hashlib.sha256(_CPP_RASTER_SRC.encode("utf-8")).hexdigest()[:12]
    so_path = Path(f"/tmp/rebot_pbr_raster_{digest}.so")
    if not so_path.exists():
        cpp_path = Path(f"/tmp/rebot_pbr_raster_{digest}.cpp")
        cpp_path.write_text(_CPP_RASTER_SRC, encoding="utf-8")
        compiler = str(GXX_BIN) if GXX_BIN.exists() else (shutil.which("g++") or "g++")
        subprocess.run(
            [compiler, "-O3", "-shared", "-fPIC", "-std=c++17", str(cpp_path), "-o", str(so_path)],
            check=True,
        )
    lib = ctypes.CDLL(str(so_path))
    f32p = ctypes.POINTER(ctypes.c_float)
    i32p = ctypes.POINTER(ctypes.c_int32)
    lib.rasterize_mesh_pbr.argtypes = [
        ctypes.c_int32, f32p, f32p, f32p, f32p, f32p, f32p, f32p, i32p,
        ctypes.c_int32, ctypes.c_int32, f32p, f32p, i32p,
    ]
    lib.rasterize_mesh_pbr.restype = None
    _RASTER_LIB = lib
    return lib


def _load_binary_stl(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open("rb") as f:
        f.seek(80)
        n = struct.unpack("<I", f.read(4))[0]
        arr = np.frombuffer(f.read(n * 50), dtype=STL_DTYPE)
    v = np.ascontiguousarray(arr["v"], dtype=np.float32)
    e1 = v[:, 1] - v[:, 0]
    e2 = v[:, 2] - v[:, 0]
    fn = np.cross(e1, e2)
    nl = np.linalg.norm(fn, axis=1, keepdims=True)
    fn = np.where(nl > 1e-10, fn / np.maximum(nl, 1e-10), arr["n"])
    return v, np.ascontiguousarray(fn, dtype=np.float32)


def _make_cylinder_frustum(
    p0: Sequence[float],
    p1: Sequence[float],
    r0: float,
    r1: float,
    n_seg: int = 44,
) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(p0, dtype=np.float64)
    b = np.asarray(p1, dtype=np.float64)
    axis = b - a
    L = float(np.linalg.norm(axis))
    if L < 1e-7:
        return np.zeros((0, 3, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)
    ez = axis / L
    ref = np.array([1.0, 0.0, 0.0]) if abs(ez[0]) < 0.85 else np.array([0.0, 1.0, 0.0])
    ex = np.cross(ez, ref)
    ex /= np.linalg.norm(ex)
    ey = np.cross(ez, ex)

    th = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    c, s = np.cos(th), np.sin(th)
    ring0 = a[None, :] + r0 * (c[:, None] * ex[None, :] + s[:, None] * ey[None, :])
    ring1 = b[None, :] + r1 * (c[:, None] * ex[None, :] + s[:, None] * ey[None, :])

    tris = []
    for i in range(n_seg):
        j = (i + 1) % n_seg
        tris.append([ring0[i], ring0[j], ring1[j]])
        tris.append([ring0[i], ring1[j], ring1[i]])
        if r0 > 1e-6:
            tris.append([a, ring0[j], ring0[i]])
        if r1 > 1e-6:
            tris.append([b, ring1[i], ring1[j]])
    v = np.asarray(tris, dtype=np.float32)
    fn = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    nl = np.linalg.norm(fn, axis=1, keepdims=True)
    fn = fn / np.maximum(nl, 1e-10)
    return v, fn.astype(np.float32)


def make_pen_mesh(
    p_tail: Sequence[float],
    p_tip: Sequence[float],
    body_rgb: tuple[float, float, float],
    radius: float = 0.0072,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    a = np.asarray(p_tail, dtype=np.float64)
    b = np.asarray(p_tip, dtype=np.float64)
    p_col0 = a + 0.76 * (b - a)
    p_col1 = a + 0.89 * (b - a)

    v1, n1 = _make_cylinder_frustum(a, p_col0, radius, radius, n_seg=44)
    v2, n2 = _make_cylinder_frustum(p_col0, p_col1, radius * 1.04, radius * 0.92, n_seg=44)
    v3, n3 = _make_cylinder_frustum(p_col1, b, radius * 0.68, radius * 0.16, n_seg=44)

    m1 = np.tile(np.array([*body_rgb, 0.22, 0.06], dtype=np.float32), (len(v1), 1))
    m2 = np.tile(np.array([0.14, 0.16, 0.20, 0.36, 0.10], dtype=np.float32), (len(v2), 1))
    m3 = np.tile(np.array([0.11, 0.13, 0.16, 0.30, 0.08], dtype=np.float32), (len(v3), 1))

    V = np.concatenate([v1, v2, v3], axis=0)
    N = np.concatenate([n1, n2, n3], axis=0)
    M = np.concatenate([m1, m2, m3], axis=0)
    P = np.full(len(V), 30, dtype=np.int32)
    return V, N, M, P


def make_cutaway_cup_mesh(
    center_xy: tuple[float, float] = (0.355, 0.0),
    r_in: float = 0.042,
    wall: float = 0.0045,
    height: float = 0.098,
    base_thick: float = 0.006,
    theta_start_deg: float = 11.0,
    theta_end_deg: float = 221.0,
    n_seg: int = 48,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build 3D cutaway cup whose 150-deg open face points directly at azim=-64 deg camera."""
    cx, cy = center_xy
    r_out = r_in + wall
    ths = np.linspace(math.radians(theta_start_deg), math.radians(theta_end_deg), n_seg + 1)
    c, s = np.cos(ths), np.sin(ths)

    def pt(r: float, idx: int, z: float) -> np.ndarray:
        return np.array([cx + r * c[idx], cy + r * s[idx], z], dtype=np.float64)

    tris_outer: list[Any] = []
    tris_inner: list[Any] = []
    tris_cut: list[Any] = []
    c_in = np.array([cx, cy, base_thick], dtype=np.float64)
    c_bot = np.array([cx, cy, 0.0], dtype=np.float64)

    for i in range(n_seg):
        o00, o10, o01, o11 = pt(r_out, i, 0.0), pt(r_out, i + 1, 0.0), pt(r_out, i, height), pt(r_out, i + 1, height)
        tris_outer.extend([[o00, o10, o11], [o00, o11, o01]])
        i00, i10, i01, i11 = pt(r_in, i, base_thick), pt(r_in, i + 1, base_thick), pt(r_in, i, height), pt(r_in, i + 1, height)
        tris_inner.extend([[i00, i11, i10], [i00, i01, i11]])
        tris_cut.extend([[o01, o11, i11], [o01, i11, i01]])
        tris_inner.append([c_in, i00, i10])
        tris_outer.append([c_bot, o10, o00])

    # Close front base chord across cutaway gap so floor looks clean
    p_bot_l0 = pt(r_out, 0, 0.0)
    p_bot_ln = pt(r_out, n_seg, 0.0)
    p_in_l0 = pt(r_in, 0, base_thick)
    p_in_ln = pt(r_in, n_seg, base_thick)
    tris_inner.extend([[c_in, p_in_ln, p_in_l0]])
    tris_outer.extend([[c_bot, p_bot_l0, p_bot_ln]])

    for idx in (0, n_seg):
        p_out0 = pt(r_out, idx, 0.0)
        p_out1 = pt(r_out, idx, height)
        p_in0 = pt(r_in, idx, base_thick)
        p_in1 = pt(r_in, idx, height)
        p_bi = pt(r_in, idx, 0.0)
        tris_cut.extend([[p_out0, p_out1, p_in1], [p_out0, p_in1, p_in0], [p_out0, p_in0, p_bi]])
        tris_cut.extend([[c_bot, p_bi, p_in0], [c_bot, p_in0, c_in]])
    # Front base cutaway slice face
    tris_cut.extend([[p_bot_l0, p_in_l0, p_in_ln], [p_bot_l0, p_in_ln, p_bot_ln]])

    def _finish(tri_list: list[Any], pbr: tuple[float, float, float, float, float], pid: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        v = np.asarray(tri_list, dtype=np.float32)
        fn = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
        nl = np.linalg.norm(fn, axis=1, keepdims=True)
        fn = (fn / np.maximum(nl, 1e-10)).astype(np.float32)
        m = np.tile(np.array(pbr, dtype=np.float32), (len(v), 1))
        p = np.full(len(v), pid, dtype=np.int32)
        return v, fn, m, p

    vo, no, mo, po = _finish(tris_outer, (0.58, 0.65, 0.73, 0.46, 0.12), 40)
    vi, ni, mi, pi = _finish(tris_inner, (0.31, 0.37, 0.45, 0.72, 0.04), 41)
    vc, nc, mc, pc = _finish(tris_cut, (0.87, 0.90, 0.94, 0.36, 0.05), 42)
    return (
        np.concatenate([vo, vi, vc], axis=0),
        np.concatenate([no, ni, nc], axis=0),
        np.concatenate([mo, mi, mc], axis=0),
        np.concatenate([po, pi, pc], axis=0),
    )


class ReBotClayRenderer:
    """Academic clay-render URDF + calibrated intrinsics/hand-eye renderer."""

    def __init__(
        self,
        urdf_path: Path = DEFAULT_URDF,
        hand_eye_path: Path = DEFAULT_HAND_EYE,
        intrinsics_path: Path = DEFAULT_INTRINSICS,
    ) -> None:
        self.lib = _get_raster_lib()
        urdf_dir = urdf_path.resolve().parent
        pkg_dirs = [str(urdf_dir), str(urdf_dir.parent)]
        self.model, _, self.vmodel = pin.buildModelsFromUrdf(str(urdf_path), pkg_dirs)
        self.data = self.model.createData()
        self.vdata = self.vmodel.createData()
        self.tcp_fid = self.model.getFrameId("gripper_end")

        he = np.load(hand_eye_path, allow_pickle=True)
        self.T_he = np.asarray(he["T_result"], dtype=np.float64)

        intr = np.load(intrinsics_path, allow_pickle=True)
        self.K_cam = np.asarray(intr["camera_matrix"], dtype=np.float64)
        self.K_cam_inv = np.linalg.inv(self.K_cam)
        res = intr["resolution"]
        self.cam_w, self.cam_h = int(res[0]), int(res[1])

        urdf_mats = self._parse_urdf_visual_materials(urdf_path)
        self._meshes: list[dict[str, Any]] = []
        for g in self.vmodel.geometryObjects:
            v, n = _load_binary_stl(Path(g.meshPath))
            mat_name = urdf_mats.get(Path(g.meshPath).name, "")
            if int(g.parentJoint) in (7, 8):
                pbr = CLAY_JAW_PBR
            elif "motor" in Path(g.meshPath).name or mat_name in ("rs_base_black", "rs_motor_black"):
                pbr = CLAY_JOINT_PBR
            else:
                pbr = CLAY_BODY_PBR
            self._meshes.append(
                {
                    "v": v,
                    "n": n,
                    "pbr": np.asarray(pbr, dtype=np.float32),
                    "part_id": int(g.parentJoint) + 1,
                }
            )

    @staticmethod
    def _parse_urdf_visual_materials(urdf_path: Path) -> dict[str, str]:
        root = ET.fromstring(urdf_path.read_text(encoding="utf-8"))
        out: dict[str, str] = {}
        for vis in root.findall(".//visual"):
            mesh = vis.find("./geometry/mesh")
            mat = vis.find("./material")
            if mesh is not None and mat is not None and mat.attrib.get("name"):
                out[Path(mesh.attrib["filename"]).name] = mat.attrib["name"]
        return out

    def fk_tcp(self, q6: Sequence[float]) -> np.ndarray:
        q = np.zeros(self.model.nq, dtype=np.float64)
        q[:6] = np.asarray(q6, dtype=np.float64)
        pin.forwardKinematics(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        oMf = self.data.oMf[self.tcp_fid]
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = oMf.rotation
        T[:3, 3] = oMf.translation
        return T

    def fk_cam(self, q6: Sequence[float]) -> np.ndarray:
        return self.fk_tcp(q6) @ self.T_he

    def compute_3d_frustum_pyramid(
        self, q6: Sequence[float], table_z: float = 0.0
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (o_C[3], table_corners[4,3]) from calibrated K_cam & T_he."""
        T_cam = self.fk_cam(q6)
        o_C = T_cam[:3, 3].copy()
        R_cb = T_cam[:3, :3]
        corners = []
        for u, v in ((0.0, 0.0), (float(self.cam_w), 0.0), (float(self.cam_w), float(self.cam_h)), (0.0, float(self.cam_h))):
            dc = self.K_cam_inv @ np.array([u, v, 1.0], dtype=np.float64)
            db = R_cb @ (dc / np.linalg.norm(dc))
            dz = min(float(db[2]), -0.08)
            t = (table_z - o_C[2]) / dz
            p = o_C + t * db
            p[2] = table_z
            corners.append(p)
        return o_C, np.asarray(corners, dtype=np.float64)

    def solve_tcp(self, p_des: Sequence[float], pitch_deg: float, seed: Sequence[float]) -> np.ndarray:
        p_des_arr = np.asarray(p_des, dtype=np.float64)
        seed_arr = np.asarray(seed, dtype=np.float64)
        lo = self.model.lowerPositionLimit[:6] + 0.05
        hi = self.model.upperPositionLimit[:6] - 0.05
        th = math.radians(pitch_deg)
        R_des = np.array(
            [[math.cos(th), 0.0, math.sin(th)], [0.0, 1.0, 0.0], [-math.sin(th), 0.0, math.cos(th)]],
            dtype=np.float64,
        )

        def _res(q6: np.ndarray) -> np.ndarray:
            T = self.fk_tcp(q6)
            ep = (T[:3, 3] - p_des_arr) * 14.0
            er = pin.log3(T[:3, :3].T @ R_des) * 2.2
            reg = 0.04 * (q6 - seed_arr)
            return np.concatenate([ep, er, reg])

        sol = least_squares(_res, seed_arr, bounds=(lo, hi), max_nfev=350)
        return np.asarray(sol.x, dtype=np.float64)

    @staticmethod
    def build_ortho_camera(azim_deg: float = -64.0, elev_deg: float = 21.0) -> np.ndarray:
        az = math.radians(azim_deg)
        el = math.radians(elev_deg)
        fwd = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)], dtype=np.float64)
        fwd /= np.linalg.norm(fwd)
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        right = np.cross(world_up, fwd)
        right /= np.linalg.norm(right)
        up = np.cross(fwd, right)
        up /= np.linalg.norm(up)
        return np.vstack([right, up, fwd]).astype(np.float32)

    @staticmethod
    def project_points(
        pts_world: np.ndarray,
        R_view: np.ndarray,
        target_xyz: Sequence[float],
        px_per_m: float,
        cx_px: float,
        cy_px: float,
    ) -> np.ndarray:
        rel = np.asarray(pts_world, dtype=np.float64) - np.asarray(target_xyz, dtype=np.float64)
        cam = rel @ R_view.astype(np.float64).T
        u = cx_px + cam[:, 0] * px_per_m
        v = cy_px - cam[:, 1] * px_per_m
        return np.column_stack([u, v])

    def _collect_robot_triangles(
        self,
        q6: Sequence[float],
        jaw_open_m: float,
        *,
        min_part_id: int = 1,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        q = np.zeros(self.model.nq, dtype=np.float64)
        q[:6] = np.asarray(q6, dtype=np.float64)
        g_half = float(np.clip(jaw_open_m * 0.5, 0.0, 0.043))
        if self.model.nq >= 8:
            q[6] = g_half
            q[7] = g_half
        pin.forwardKinematics(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        pin.updateGeometryPlacements(self.model, self.data, self.vmodel, self.vdata)

        v_list, n_list, m_list, p_list = [], [], [], []
        for item, oMg in zip(self._meshes, self.vdata.oMg):
            if int(item["part_id"]) < int(min_part_id):
                continue
            R = oMg.rotation.astype(np.float32)
            t = oMg.translation.astype(np.float32)
            vw = item["v"] @ R.T + t
            nw = item["n"] @ R.T
            cnt = len(vw)
            v_list.append(vw)
            n_list.append(nw)
            m_list.append(np.broadcast_to(item["pbr"], (cnt, 5)))
            p_list.append(np.full(cnt, item["part_id"], dtype=np.int32))
        return (
            np.concatenate(v_list, axis=0),
            np.concatenate(n_list, axis=0),
            np.concatenate(m_list, axis=0),
            np.concatenate(p_list, axis=0),
        )

    def render_scene_rgba(
        self,
        trail_poses: Sequence[tuple[Sequence[float], float, float]],
        extra_meshes: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
        *,
        R_view: np.ndarray,
        target_xyz: Sequence[float],
        width_px: int,
        height_px: int,
        px_per_m: float,
        cx_px: float,
        cy_px: float,
        ssaa: int = 3,
        min_part_id: int = 1,
    ) -> np.ndarray:
        """Render discrete clay trail poses (alpha 0.18->0.36->1.0) + 3D props with SSAO."""
        ss = int(ssaa)
        W, H = int(width_px) * ss, int(height_px) * ss
        ppm = float(px_per_m) * ss
        cx, cy = float(cx_px) * ss, float(cy_px) * ss

        final_rgba = np.zeros((H, W, 4), dtype=np.float32)

        def _raster_layer(
            V_w: np.ndarray,
            N_w: np.ndarray,
            M_tri: np.ndarray,
            P_id: np.ndarray,
            alpha_mul: float,
            add_ssao: bool,
        ) -> None:
            rel = V_w - np.asarray(target_xyz, dtype=np.float32)
            V_cam = rel @ R_view.T
            N_cam = N_w @ R_view.T
            sx = np.ascontiguousarray(cx + V_cam[:, :, 0] * ppm, dtype=np.float32)
            sy = np.ascontiguousarray(cy - V_cam[:, :, 1] * ppm, dtype=np.float32)
            sz = np.ascontiguousarray(V_cam[:, :, 2], dtype=np.float32)
            nx = np.ascontiguousarray(N_cam[:, 0], dtype=np.float32)
            ny = np.ascontiguousarray(N_cam[:, 1], dtype=np.float32)
            nz = np.ascontiguousarray(N_cam[:, 2], dtype=np.float32)
            mat = np.ascontiguousarray(M_tri, dtype=np.float32)
            pid = np.ascontiguousarray(P_id, dtype=np.int32)

            rgba = np.zeros((H, W, 4), dtype=np.float32)
            zbuf = np.full((H, W), -1e9, dtype=np.float32)
            idbuf = np.zeros((H, W), dtype=np.int32)

            self.lib.rasterize_mesh_pbr(
                ctypes.c_int32(len(V_w)),
                sx.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                sy.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                sz.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                nx.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ny.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                nz.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                mat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                pid.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ctypes.c_int32(W),
                ctypes.c_int32(H),
                rgba.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                zbuf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                idbuf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            )

            fg = rgba[:, :, 3] > 0.5
            if np.any(fg):
                if add_ssao:
                    z_fill = np.where(fg, zbuf, 0.0)
                    w_fg = fg.astype(np.float32)
                    ao_accum = np.ones((H, W), dtype=np.float32)
                    for sigma, weight in ((2.8 * ss, 0.20), (7.5 * ss, 0.15)):
                        k = max(3, int(round(sigma * 3.0)) | 1)
                        num = cv2.GaussianBlur(z_fill, (k, k), sigma)
                        den = np.maximum(cv2.GaussianBlur(w_fg, (k, k), sigma), 1e-4)
                        occ = np.clip((num / den - zbuf) * 14.0, 0.0, 1.0)
                        ao_accum -= weight * occ
                    rgba[:, :, :3] = np.clip(rgba[:, :, :3] * np.clip(ao_accum, 0.70, 1.0)[:, :, None], 0.0, 1.0)

                # Crisp technical CAD silhouette/part contour on every discrete pose (even trails!)
                dz_x = np.abs(np.diff(zbuf, axis=1, prepend=zbuf[:, :1]))
                dz_y = np.abs(np.diff(zbuf, axis=0, prepend=zbuf[:1, :]))
                dp_x = np.diff(idbuf, axis=1, prepend=idbuf[:, :1]) != 0
                dp_y = np.diff(idbuf, axis=0, prepend=idbuf[:1, :]) != 0
                edge = fg & ((dz_x > 0.014) | (dz_y > 0.014) | dp_x | dp_y)
                rgba[edge, :3] *= 0.62

            if alpha_mul < 0.999:
                rgba[:, :, 3] *= float(alpha_mul)

            a_src = rgba[:, :, 3:4]
            a_dst = final_rgba[:, :, 3:4]
            out_a = a_src + a_dst * (1.0 - a_src)
            safe_a = np.maximum(out_a, 1e-6)
            final_rgba[:, :, :3] = (rgba[:, :, :3] * a_src + final_rgba[:, :, :3] * a_dst * (1.0 - a_src)) / safe_a
            final_rgba[:, :, 3:4] = out_a

        # Discrete semi-transparent trail poses oldest -> newest
        for q6, jaw, alpha_val in trail_poses:
            if alpha_val < 0.999:
                Vr, Nr, Mr, Pr = self._collect_robot_triangles(q6, jaw, min_part_id=min_part_id)
                _raster_layer(Vr, Nr, Mr, Pr, alpha_mul=alpha_val, add_ssao=False)

        # Final solid pose + 3D props together in one shared Z-buffer
        sv, sn, sm, sp = [], [], [], []
        for q6, jaw, alpha_val in trail_poses:
            if alpha_val >= 0.999:
                Vr, Nr, Mr, Pr = self._collect_robot_triangles(q6, jaw, min_part_id=min_part_id)
                sv.append(Vr); sn.append(Nr); sm.append(Mr); sp.append(Pr)
        for Ve, Ne, Me, Pe in extra_meshes:
            sv.append(Ve); sn.append(Ne); sm.append(Me); sp.append(Pe)
        if sv:
            _raster_layer(
                np.concatenate(sv, axis=0),
                np.concatenate(sn, axis=0),
                np.concatenate(sm, axis=0),
                np.concatenate(sp, axis=0),
                alpha_mul=1.0,
                add_ssao=True,
            )

        rgba_u8 = np.clip(final_rgba * 255.0, 0.0, 255.0).astype(np.uint8)
        pil_img = Image.fromarray(rgba_u8, mode="RGBA").resize(
            (int(width_px), int(height_px)),
            resample=Image.Resampling.LANCZOS,
        )
        return np.asarray(pil_img, dtype=np.uint8)

    def render_perspective_rgba(
        self,
        q6: Sequence[float],
        jaw_open_m: float,
        extra_meshes: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
        *,
        T_cam: np.ndarray,
        K: np.ndarray,
        cam_w: int,
        cam_h: int,
        out_w: int,
        out_h: int,
        ssaa: int = 3,
        min_part_id: int = 6,
        near_m: float = 0.02,
    ) -> np.ndarray:
        """Render exact pinhole perspective wrist-camera view via shared PBR+SSAO rasterizer."""
        ss = int(ssaa)
        W, H = int(out_w) * ss, int(out_h) * ss
        sx_scale = float(W) / float(cam_w)
        sy_scale = float(H) / float(cam_h)

        sv, sn, sm, sp = [], [], [], []
        Vr, Nr, Mr, Pr = self._collect_robot_triangles(q6, jaw_open_m, min_part_id=min_part_id)
        sv.append(Vr); sn.append(Nr); sm.append(Mr); sp.append(Pr)
        for Ve, Ne, Me, Pe in extra_meshes:
            sv.append(Ve); sn.append(Ne); sm.append(Me); sp.append(Pe)

        V_w = np.concatenate(sv, axis=0)
        N_w = np.concatenate(sn, axis=0)
        M_tri = np.concatenate(sm, axis=0)
        P_id = np.concatenate(sp, axis=0)

        T_inv = np.linalg.inv(np.asarray(T_cam, dtype=np.float64))
        R_wc = T_inv[:3, :3].astype(np.float32)
        t_wc = T_inv[:3, 3].astype(np.float32)

        V_c = V_w @ R_wc.T + t_wc
        N_c = N_w @ R_wc.T

        valid = np.all(V_c[:, :, 2] > float(near_m), axis=1)
        if not np.any(valid):
            return np.zeros((int(out_h), int(out_w), 4), dtype=np.uint8)

        V_c = V_c[valid]
        N_c = N_c[valid]
        M_tri = M_tri[valid]
        P_id = P_id[valid]

        fx, fy = float(K[0, 0]), float(K[1, 1])
        cx, cy = float(K[0, 2]), float(K[1, 2])
        inv_z = 1.0 / V_c[:, :, 2]
        sx = np.ascontiguousarray((fx * (V_c[:, :, 0] * inv_z) + cx) * sx_scale, dtype=np.float32)
        sy = np.ascontiguousarray((fy * (V_c[:, :, 1] * inv_z) + cy) * sy_scale, dtype=np.float32)
        # Negate depth so closer geometry has larger z (maximizes z-buffer + SSAO match)
        sz = np.ascontiguousarray(-V_c[:, :, 2], dtype=np.float32)

        # Map camera optical (+x right, +y down, +z fwd) normals to rasterizer (+x right, +y up, +z viewer)
        nx = np.ascontiguousarray(N_c[:, 0], dtype=np.float32)
        ny = np.ascontiguousarray(-N_c[:, 1], dtype=np.float32)
        nz = np.ascontiguousarray(-N_c[:, 2], dtype=np.float32)
        mat = np.ascontiguousarray(M_tri, dtype=np.float32)
        pid = np.ascontiguousarray(P_id, dtype=np.int32)

        rgba = np.zeros((H, W, 4), dtype=np.float32)
        zbuf = np.full((H, W), -1e9, dtype=np.float32)
        idbuf = np.zeros((H, W), dtype=np.int32)

        self.lib.rasterize_mesh_pbr(
            ctypes.c_int32(len(V_c)),
            sx.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            sy.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            sz.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            nx.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ny.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            nz.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            mat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            pid.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.c_int32(W),
            ctypes.c_int32(H),
            rgba.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            zbuf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            idbuf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )

        fg = rgba[:, :, 3] > 0.5
        if np.any(fg):
            z_fill = np.where(fg, zbuf, 0.0)
            w_fg = fg.astype(np.float32)
            ao_accum = np.ones((H, W), dtype=np.float32)
            for sigma, weight in ((2.6 * ss, 0.18), (6.5 * ss, 0.14)):
                k = max(3, int(round(sigma * 3.0)) | 1)
                num = cv2.GaussianBlur(z_fill, (k, k), sigma)
                den = np.maximum(cv2.GaussianBlur(w_fg, (k, k), sigma), 1e-4)
                occ = np.clip((num / den - zbuf) * 14.0, 0.0, 1.0)
                ao_accum -= weight * occ
            rgba[:, :, :3] = np.clip(rgba[:, :, :3] * np.clip(ao_accum, 0.70, 1.0)[:, :, None], 0.0, 1.0)

            dz_x = np.abs(np.diff(zbuf, axis=1, prepend=zbuf[:, :1]))
            dz_y = np.abs(np.diff(zbuf, axis=0, prepend=zbuf[:1, :]))
            dp_x = np.diff(idbuf, axis=1, prepend=idbuf[:, :1]) != 0
            dp_y = np.diff(idbuf, axis=0, prepend=idbuf[:1, :]) != 0
            edge = fg & ((dz_x > 0.012) | (dz_y > 0.012) | dp_x | dp_y)
            rgba[edge, :3] *= 0.62

        rgba_u8 = np.clip(rgba * 255.0, 0.0, 255.0).astype(np.uint8)
        pil_img = Image.fromarray(rgba_u8, mode="RGBA").resize(
            (int(out_w), int(out_h)),
            resample=Image.Resampling.LANCZOS,
        )
        return np.asarray(pil_img, dtype=np.uint8)


def _table_grid_svg(
    proj_fn: Any,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    step: float = 0.05,
) -> str:
    """Generate faint 3D perspective tabletop grid lines on z=0."""
    lines = []
    xs = np.arange(x_range[0], x_range[1] + 1e-6, step)
    ys = np.arange(y_range[0], y_range[1] + 1e-6, step)
    for x in xs:
        uv = proj_fn([[x, y_range[0], 0.0], [x, y_range[1], 0.0]])
        lines.append(f'<line x1="{uv[0,0]:.1f}" y1="{uv[0,1]:.1f}" x2="{uv[1,0]:.1f}" y2="{uv[1,1]:.1f}" stroke="#E2E8F0" stroke-width="0.9"/>')
    for y in ys:
        uv = proj_fn([[x_range[0], y, 0.0], [x_range[1], y, 0.0]])
        lines.append(f'<line x1="{uv[0,0]:.1f}" y1="{uv[0,1]:.1f}" x2="{uv[1,0]:.1f}" y2="{uv[1,1]:.1f}" stroke="#E2E8F0" stroke-width="0.9"/>')
    return "\n      ".join(lines)


def _contact_shadow_svg(
    proj_fn: Any,
    center_xy: tuple[float, float],
    rx_m: float,
    ry_m: float,
    n_pts: int = 24,
) -> str:
    """Render soft multi-layer elliptical contact shadow projected on z=0."""
    ths = np.linspace(0.0, 2.0 * math.pi, n_pts, endpoint=False)
    cx, cy = center_xy
    polys = []
    for scale, op in ((1.35, 0.07), (1.0, 0.12), (0.65, 0.18)):
        pts = np.column_stack([cx + rx_m * scale * np.cos(ths), cy + ry_m * scale * np.sin(ths), np.zeros(n_pts)])
        uv = proj_fn(pts)
        pstr = " ".join(f"{u:.1f},{v:.1f}" for u, v in uv)
        polys.append(f'<polygon points="{pstr}" fill="#0F172A" fill-opacity="{op}"/>')
    return "\n      ".join(polys)


def _frustum_svg(
    proj_fn: Any,
    o_C: np.ndarray,
    corners: np.ndarray,
    stroke_hex: str,
    fill_hex: str,
) -> str:
    """Render true 3D 4-corner frustum pyramid wireframe + shaded tabletop footprint."""
    o_uv = proj_fn([o_C])[0]
    c_uv = proj_fn(corners)
    quad_pts = " ".join(f"{u:.1f},{v:.1f}" for u, v in c_uv)
    rays = "\n      ".join(
        f'<line x1="{o_uv[0]:.1f}" y1="{o_uv[1]:.1f}" x2="{u:.1f}" y2="{v:.1f}" '
        f'stroke="{stroke_hex}" stroke-width="1.2" stroke-opacity="0.72" stroke-dasharray="4 3"/>'
        for u, v in c_uv
    )
    return (
        f'<polygon points="{quad_pts}" fill="{fill_hex}" fill-opacity="0.16" '
        f'stroke="{stroke_hex}" stroke-width="1.4" stroke-linejoin="round"/>\n      '
        f'{rays}\n      '
        f'<circle cx="{o_uv[0]:.1f}" cy="{o_uv[1]:.1f}" r="3.6" fill="{stroke_hex}" stroke="#FFFFFF" stroke-width="1.1"/>'
    )


def _rgba_to_data_uri(rgba: np.ndarray) -> str:
    img = Image.fromarray(rgba, mode="RGBA")
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def load_cropped_photo_uri(
    path: Optional[Path],
    crop_box: Optional[tuple[int, int, int, int]],
    out_size: tuple[int, int],
) -> Optional[str]:
    """Load real captured image, crop cleanly in pixel space, and encode as PNG URI."""
    if path is None or not Path(path).exists():
        return None
    im = Image.open(path).convert("RGB")
    if crop_box is None:
        x0, y0, x1, y1 = 0, 0, im.width, im.height
    else:
        x0, y0, x1, y1 = crop_box
        x0 = max(0, min(im.width - 1, int(x0)))
        y0 = max(0, min(im.height - 1, int(y0)))
        x1 = max(x0 + 1, min(im.width, int(x1)))
        y1 = max(y0 + 1, min(im.height, int(y1)))
    cropped = im.crop((x0, y0, x1, y1)).resize(out_size, resample=Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    cropped.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def load_manifest_slot(
    manifest_path: Optional[Path],
    slot_key: str,
    out_size: tuple[int, int],
) -> tuple[Optional[str], dict[str, Any]]:
    """Read capture slot metadata from frames_manifest.json and encode image if present."""
    if manifest_path is None or not Path(manifest_path).exists():
        return None, {}
    data = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    slot = dict(data.get("slots", {}).get(slot_key, {}))
    raw_path = slot.get("path")
    if not raw_path:
        return None, slot
    p = Path(str(raw_path))
    if not p.is_absolute():
        cand = Path(manifest_path).parent / p
        p = cand if cand.exists() else (REPO_ROOT / p)
    crop = slot.get("crop")
    crop_box = (
        (int(crop[0]), int(crop[1]), int(crop[2]), int(crop[3]))
        if isinstance(crop, (list, tuple)) and len(crop) == 4
        else None
    )
    return load_cropped_photo_uri(p, crop_box, out_size), slot


def _svg_escape(text: str) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def placeholder_box_svg(
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str,
    *,
    pattern_id: str = "pending-hatch",
    title_size: float = 10.6,
    sub_size: float = 9.4,
) -> str:
    """Render an unmistakable diagonal-hatched light-grey pending capture placeholder."""
    cx = x + 0.5 * w
    cy = y + 0.5 * h
    t_esc = _svg_escape(title)
    s_esc = _svg_escape(subtitle)
    if s_esc:
        # Wrap subtitle cleanly into at most 2 short lines if needed inside narrow slots
        max_chars = max(12, int(w / max(4.6, sub_size * 0.50)))
        words = s_esc.split(" ")
        lines: list[str] = []
        cur = ""
        for wd in words:
            cand = wd if not cur else f"{cur} {wd}"
            if len(cand) <= max_chars or not cur:
                cur = cand
            else:
                lines.append(cur)
                cur = wd
        if cur:
            lines.append(cur)
        lines = lines[:2]
        if len(lines) == 1:
            t_y = cy - 3.5
            sub_svg = (
                f'<text x="{cx:.1f}" y="{cy + 10.0:.1f}" text-anchor="middle" '
                f'font-family="Nimbus Roman, Times New Roman, serif" font-size="{sub_size:.1f}px" '
                f'font-style="italic" fill="#475569">{lines[0]}</text>'
            )
        else:
            t_y = cy - 9.0
            sub_svg = (
                f'<text x="{cx:.1f}" y="{cy + 4.5:.1f}" text-anchor="middle" '
                f'font-family="Nimbus Roman, Times New Roman, serif" font-size="{sub_size:.1f}px" '
                f'font-style="italic" fill="#475569">{lines[0]}</text>'
                f'<text x="{cx:.1f}" y="{cy + 16.5:.1f}" text-anchor="middle" '
                f'font-family="Nimbus Roman, Times New Roman, serif" font-size="{sub_size:.1f}px" '
                f'font-style="italic" fill="#475569">{lines[1]}</text>'
            )
    else:
        t_y = cy + 3.5
        sub_svg = ""
    return (
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="#F1F5F9"/>'
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="url(#{pattern_id})" '
        f'stroke="#64748B" stroke-width="1.1" stroke-dasharray="4 2.5"/>'
        f'<text x="{cx:.1f}" y="{t_y:.1f}" text-anchor="middle" '
        f'font-family="Nimbus Roman, Times New Roman, serif" font-size="{title_size:.1f}px" '
        f'font-weight="700" fill="#334155">{t_esc}</text>'
        f'{sub_svg}'
    )


def render_cropped_gripper_side_rgba(
    cad: ReBotClayRenderer,
    q6: Sequence[float],
    jaw_open_m: float = 0.068,
    *,
    width_px: int = 128,
    height_px: int = 92,
    px_per_m: float = 520.0,
) -> tuple[np.ndarray, Any]:
    """Render strictly cropped wrist+gripper side view (link6 + jaws) using shared Fig.1 shader."""
    R_side = cad.build_ortho_camera(azim_deg=-90.0, elev_deg=4.0)
    T_tcp = cad.fk_tcp(q6)
    tgt = T_tcp[:3, 3] + np.array([0.0, 0.0, 0.032], dtype=np.float64)
    cx_px, cy_px = width_px * 0.46, height_px * 0.56
    rgba = cad.render_scene_rgba(
        [(q6, jaw_open_m, 1.0)],
        [],
        R_view=R_side,
        target_xyz=tgt,
        width_px=width_px,
        height_px=height_px,
        px_per_m=px_per_m,
        cx_px=cx_px,
        cy_px=cy_px,
        ssaa=3,
        min_part_id=6,
    )

    def _proj(pts3d: Sequence[Sequence[float]]) -> np.ndarray:
        return cad.project_points(np.asarray(pts3d, dtype=np.float64), R_side, tgt, px_per_m, cx_px, cy_px)

    return rgba, _proj


def build_fig1_svg(
    *,
    urdf_path: Path = DEFAULT_URDF,
    hand_eye_path: Path = DEFAULT_HAND_EYE,
    intrinsics_path: Path = DEFAULT_INTRINSICS,
    metrics_json: Optional[Path] = None,
) -> str:
    cad = ReBotClayRenderer(urdf_path=urdf_path, hand_eye_path=hand_eye_path, intrinsics_path=intrinsics_path)
    R_view = cad.build_ortho_camera(azim_deg=-64.0, elev_deg=21.0)

    metrics: dict[str, Any] = {}
    if metrics_json is not None and metrics_json.exists():
        metrics = json.loads(metrics_json.read_text(encoding="utf-8"))

    # Solve ReBot-Arm RS poses for the 2x2 vertically aligned pure-render comparison
    seed_pick = np.array([0.0, 1.15, 0.70, -0.45, 0.0, 0.0], dtype=np.float64)
    q_a1_prev2 = cad.solve_tcp([0.215, 0.0, 0.115], pitch_deg=46.0, seed=seed_pick)
    q_a1_prev1 = cad.solve_tcp([0.242, 0.0, 0.055], pitch_deg=52.0, seed=q_a1_prev2)
    q_a1_curr = cad.solve_tcp([0.264, 0.0, 0.004], pitch_deg=58.0, seed=q_a1_prev1)

    q_b1_shield = cad.solve_tcp([0.262, 0.0, 0.044], pitch_deg=54.0, seed=seed_pick)
    q_b1_mid = cad.solve_tcp([0.240, 0.0, 0.116], pitch_deg=48.0, seed=q_b1_shield)
    q_b1_ret = cad.solve_tcp([0.220, 0.0, 0.192], pitch_deg=42.0, seed=q_b1_mid)

    seed_ins = np.array([0.0, 0.90, 0.30, -0.10, 0.0, 0.0], dtype=np.float64)
    q_a2_prev = cad.solve_tcp([0.304, 0.0, 0.214], pitch_deg=76.0, seed=seed_ins)
    q_a2_curr = cad.solve_tcp([0.300, 0.0, 0.168], pitch_deg=77.0, seed=q_a2_prev)
    q_b2_curr = cad.solve_tcp([0.355, 0.0, 0.172], pitch_deg=84.0, seed=seed_ins)

    # Compact double-column 2x2 aligned grid: 1032 x 460 px -> 516 pt x 230 pt
    # Pure URDF renders fill full card width (492 x 152 px); 1 concise conclusion line per card!
    VP_W, VP_H = 492, 152
    C1_VX, C2_VX = 12.0, 528.0
    R1_VY, R2_VY = 50.0, 276.0

    # Framing tuned so arm + pen + frustum + cup fill 492x152 generously without clipping
    tgt_pick = np.array([0.320, -0.020, 0.108], dtype=np.float64)
    ppm_pick = 318.0
    cx_pick, cy_pick = 232.0, 88.0

    tgt_ins = np.array([0.322, 0.0, 0.142], dtype=np.float64)
    ppm_ins = 540.0
    cx_ins, cy_ins = 246.0, 78.0

    # Consistent orange pen across all 4 panels
    pen_rolled = make_pen_mesh([0.392, -0.042, 0.0072], [0.492, -0.042, 0.0072], body_rgb=PEN_ORANGE_RGB)
    cup_mesh = make_cutaway_cup_mesh(center_xy=(0.355, 0.0), r_in=0.042, wall=0.0045, height=0.098)

    T_tcp_a2 = cad.fk_tcp(q_a2_curr)
    T_tcp_b2 = cad.fk_tcp(q_b2_curr)
    pen_a2 = make_pen_mesh(T_tcp_a2[:3, 3] - 0.024 * T_tcp_a2[:3, 0], T_tcp_a2[:3, 3] + 0.074 * T_tcp_a2[:3, 0], body_rgb=PEN_ORANGE_RGB)
    pen_b2 = make_pen_mesh(T_tcp_b2[:3, 3] - 0.024 * T_tcp_b2[:3, 0], T_tcp_b2[:3, 3] + 0.082 * T_tcp_b2[:3, 0], body_rgb=PEN_ORANGE_RGB)

    img_a1 = cad.render_scene_rgba(
        [(q_a1_prev2, 0.068, 0.18), (q_a1_prev1, 0.068, 0.35), (q_a1_curr, 0.068, 1.0)],
        [pen_rolled],
        R_view=R_view, target_xyz=tgt_pick, width_px=VP_W, height_px=VP_H,
        px_per_m=ppm_pick, cx_px=cx_pick, cy_px=cy_pick, ssaa=3,
    )
    # Include subtle 25%-opacity open-jaw ghost on (a2) to depict 102 mm > 84 mm D_in
    img_a2 = cad.render_scene_rgba(
        [(q_a2_prev, 0.024, 0.18), (q_a2_curr, 0.086, 0.25), (q_a2_curr, 0.024, 1.0)],
        [cup_mesh, pen_a2],
        R_view=R_view, target_xyz=tgt_ins, width_px=VP_W, height_px=VP_H,
        px_per_m=ppm_ins, cx_px=cx_ins, cy_px=cy_ins, ssaa=3,
    )
    img_b1 = cad.render_scene_rgba(
        [(q_b1_shield, 0.068, 0.22), (q_b1_mid, 0.068, 0.38), (q_b1_ret, 0.068, 1.0)],
        [pen_rolled],
        R_view=R_view, target_xyz=tgt_pick, width_px=VP_W, height_px=VP_H,
        px_per_m=ppm_pick, cx_px=cx_pick, cy_px=cy_pick, ssaa=3,
    )
    img_b2 = cad.render_scene_rgba(
        [(q_b2_curr, 0.024, 1.0)],
        [cup_mesh, pen_b2],
        R_view=R_view, target_xyz=tgt_ins, width_px=VP_W, height_px=VP_H,
        px_per_m=ppm_ins, cx_px=cx_ins, cy_px=cy_ins, ssaa=3,
    )

    uris = [_rgba_to_data_uri(im) for im in (img_a1, img_a2, img_b1, img_b2)]

    def make_proj(vx: float, vy: float, tgt: np.ndarray, ppm: float, cx: float, cy: float) -> Any:
        def _p(pts3d: Sequence[Sequence[float]]) -> np.ndarray:
            return cad.project_points(np.asarray(pts3d, dtype=np.float64), R_view, tgt, ppm, cx, cy) + np.array([vx, vy])
        return _p

    p_a1 = make_proj(C1_VX, R1_VY, tgt_pick, ppm_pick, cx_pick, cy_pick)
    p_a2 = make_proj(C2_VX, R1_VY, tgt_ins, ppm_ins, cx_ins, cy_ins)
    p_b1 = make_proj(C1_VX, R2_VY, tgt_pick, ppm_pick, cx_pick, cy_pick)
    p_b2 = make_proj(C2_VX, R2_VY, tgt_ins, ppm_ins, cx_ins, cy_ins)

    # Calibrated 3D frustums
    o_a1, c_a1 = cad.compute_3d_frustum_pyramid(q_a1_curr, table_z=0.0)
    o_b1, c_b1 = cad.compute_3d_frustum_pyramid(q_b1_ret, table_z=0.0)
    o_b1_sh, _ = cad.compute_3d_frustum_pyramid(q_b1_shield, table_z=0.0)
    frust_a1 = _frustum_svg(p_a1, o_a1, c_a1, "#A62626", "#C53030")
    frust_b1 = _frustum_svg(p_b1, o_b1, c_b1, "#1F6E6C", "#2C7A7B")

    a1_scuff = p_a1([cad.fk_tcp(q_a1_curr)[:3, 3]])[0]
    a1_pen = p_a1([[0.442, -0.042, 0.008]])[0]
    a1_trail = p_a1([cad.fk_tcp(q_a1_curr)[:3, 3], cad.fk_tcp(q_a1_prev1)[:3, 3], cad.fk_tcp(q_a1_prev2)[:3, 3]])

    a2_rim = p_a2([[0.355 - 0.042, 0.0, 0.098]])[0]
    a2_jaw_l, a2_jaw_r = p_a2([[0.300, -0.046, 0.212], [0.300, 0.046, 0.212]])

    b1_safe_poly = p_b1([[0.21, -0.05, 0.036], [0.36, -0.05, 0.036], [0.36, 0.05, 0.036], [0.21, 0.05, 0.036]])
    b1_safe_pts = " ".join(f"{u:.1f},{v:.1f}" for u, v in b1_safe_poly)
    b1_safe_edge = p_b1([[0.21, -0.05, 0.036], [0.36, -0.05, 0.036]])
    b1_o_sh = p_b1([o_b1_sh])[0]
    b1_o_ret = p_b1([o_b1])[0]
    b1_pen = p_b1([[0.442, -0.042, 0.008]])[0]

    b2_cam = p_b2([cad.fk_cam(q_b2_curr)[:3, 3]])[0]
    b2_tip = p_b2([T_tcp_b2[:3, 3] + 0.082 * T_tcp_b2[:3, 0]])[0]
    b2_rim_c = p_b2([[0.355, 0.0, 0.098]])[0]

    grid_a1 = _table_grid_svg(p_a1, (0.04, 0.62), (-0.26, 0.26), step=0.06)
    grid_a2 = _table_grid_svg(p_a2, (0.08, 0.56), (-0.24, 0.24), step=0.05)
    grid_b1 = _table_grid_svg(p_b1, (0.04, 0.62), (-0.26, 0.26), step=0.06)
    grid_b2 = _table_grid_svg(p_b2, (0.08, 0.56), (-0.24, 0.24), step=0.05)

    sh_a1 = _contact_shadow_svg(p_a1, (0.442, -0.042), 0.055, 0.012) + "\n      " + _contact_shadow_svg(p_a1, (0.264, 0.0), 0.032, 0.025)
    sh_b1 = _contact_shadow_svg(p_b1, (0.442, -0.042), 0.055, 0.012)
    sh_a2 = _contact_shadow_svg(p_a2, (0.355, 0.0), 0.050, 0.046)
    sh_b2 = _contact_shadow_svg(p_b2, (0.355, 0.0), 0.050, 0.046)

    a2_summary = str(
        metrics.get(
            "a2_summary",
            '[3] OOD drift + <tspan class="math">ε</tspan><tspan class="sub">HE</tspan> strikes rim; wide open span (102 mm &gt; 84 mm).',
        )
    )

    svg = f"""<?xml version="1.0" encoding="UTF-8" standalone="no"?>
<svg xmlns="http://www.w3.org/2000/svg"
     xmlns:xlink="http://www.w3.org/1999/xlink"
     viewBox="0 0 1032 460" width="516pt" height="230pt">
  <defs>
    <marker id="arr-red" viewBox="0 0 10 8" refX="8.4" refY="4" markerWidth="5.4" markerHeight="4.2" orient="auto">
      <path d="M 0.5,0.8 L 9.0,4 L 0.5,7.2 L 2.2,4 Z" fill="#A62626"/>
    </marker>
    <marker id="arr-teal" viewBox="0 0 10 8" refX="8.4" refY="4" markerWidth="5.4" markerHeight="4.2" orient="auto">
      <path d="M 0.5,0.8 L 9.0,4 L 0.5,7.2 L 2.2,4 Z" fill="#1F6E6C"/>
    </marker>
    <marker id="arr-dim" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="4.2" markerHeight="4.2" orient="auto-start-reverse">
      <path d="M 1,1 L 7,4 L 1,7 Z" fill="#334155"/>
    </marker>
    <clipPath id="clip-a1"><rect x="{C1_VX}" y="{R1_VY}" width="{VP_W}" height="{VP_H}"/></clipPath>
    <clipPath id="clip-a2"><rect x="{C2_VX}" y="{R1_VY}" width="{VP_W}" height="{VP_H}"/></clipPath>
    <clipPath id="clip-b1"><rect x="{C1_VX}" y="{R2_VY}" width="{VP_W}" height="{VP_H}"/></clipPath>
    <clipPath id="clip-b2"><rect x="{C2_VX}" y="{R2_VY}" width="{VP_W}" height="{VP_H}"/></clipPath>
    <style>
      .grp-red   {{ font-family: 'Nimbus Roman', 'Times New Roman', 'Liberation Serif', serif; font-size: 14.5px; font-weight: 700; fill: #9B2226; }}
      .grp-teal  {{ font-family: 'Nimbus Roman', 'Times New Roman', 'Liberation Serif', serif; font-size: 14.5px; font-weight: 700; fill: #1F6E6C; }}
      .pan-t     {{ font-family: 'Nimbus Roman', 'Times New Roman', 'Liberation Serif', serif; font-size: 13.6px; font-weight: 700; fill: #111111; }}
      .c-ink     {{ font-family: 'Nimbus Roman', 'Times New Roman', 'Liberation Serif', serif; font-size: 12.6px; font-weight: 700; fill: #111111; }}
      .c-red     {{ font-family: 'Nimbus Roman', 'Times New Roman', 'Liberation Serif', serif; font-size: 12.6px; font-weight: 700; fill: #9B2226; }}
      .c-teal    {{ font-family: 'Nimbus Roman', 'Times New Roman', 'Liberation Serif', serif; font-size: 12.6px; font-weight: 700; fill: #1F6E6C; }}
      .c-sub     {{ font-family: 'Nimbus Roman', 'Times New Roman', 'Liberation Serif', serif; font-size: 12.2px; font-weight: 400; fill: #334155; }}
      .ftr       {{ font-family: 'Nimbus Roman', 'Times New Roman', 'Liberation Serif', serif; font-size: 12.2px; font-weight: 400; fill: #1E293B; }}
      .math      {{ font-family: 'Nimbus Roman', 'Times New Roman', 'Liberation Serif', serif; font-style: italic; font-weight: 400; }}
      .sub       {{ font-size: 74%; baseline-shift: sub; }}
      .sup       {{ font-size: 74%; baseline-shift: super; }}
      .ldr       {{ stroke: #334155; stroke-width: 0.9; fill: none; }}
      .ldr-red   {{ stroke: #A62626; stroke-width: 0.95; fill: none; }}
      .ldr-teal  {{ stroke: #1F6E6C; stroke-width: 0.95; fill: none; }}
    </style>
  </defs>

  <rect x="0" y="0" width="1032" height="460" fill="#FFFFFF"/>

  <!-- ======================================================================= -->
  <!-- ROW (a): BASELINE (COLUMN-ALIGNED OVER ROW b)                           -->
  <!-- ======================================================================= -->
  <line x1="8" y1="4" x2="1024" y2="4" stroke="#111111" stroke-width="1.4"/>
  <rect x="8" y="6" width="1016" height="19" fill="#FDF3F3"/>
  <text x="16" y="20" class="grp-red">(a) Baseline: Vanilla 2D VLA &amp; Blind Joint Rollback</text>
  <line x1="8" y1="25" x2="1024" y2="25" stroke="#A62626" stroke-width="0.95"/>

  <!-- Card (a1): Col 1 (Pick & Recovery) -->
  <rect x="8" y="28" width="500" height="196" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="0.9"/>
  <line x1="8" y1="48" x2="508" y2="48" stroke="#E2E8F0" stroke-width="0.8"/>
  <text x="16" y="42.5" class="pan-t">(a1) Tabletop Scuff [1] &amp; Narrow-FOV Loss [2]</text>
  <g clip-path="url(#clip-a1)">
    <rect x="{C1_VX}" y="{R1_VY}" width="{VP_W}" height="{VP_H}" fill="#F9FAFB"/>
    {grid_a1}
    {sh_a1}
    {frust_a1}
    <image x="{C1_VX}" y="{R1_VY}" width="{VP_W}" height="{VP_H}" href="{uris[0]}" xlink:href="{uris[0]}"/>
    <path d="M {a1_trail[0,0]:.1f},{a1_trail[0,1]:.1f} Q {a1_trail[1,0]+12:.1f},{a1_trail[1,1]-12:.1f} {a1_trail[2,0]:.1f},{a1_trail[2,1]:.1f}" fill="none" stroke="#A62626" stroke-width="1.8" stroke-dasharray="4 3" marker-end="url(#arr-red)"/>
    <circle cx="{a1_scuff[0]:.1f}" cy="{a1_scuff[1]:.1f}" r="4.2" fill="#A62626" stroke="#FFFFFF" stroke-width="1.1"/>
    <rect x="{max(16.0, a1_trail[2,0]-116):.1f}" y="{max(R1_VY+4, a1_trail[2,1]-18):.1f}" width="92" height="15" fill="#F9FAFB" fill-opacity="0.90"/>
    <text x="{max(18.0, a1_trail[2,0]-114):.1f}" y="{max(R1_VY+15, a1_trail[2,1]-6):.1f}" class="c-red">[2] Blind <tspan class="math">q</tspan>(<tspan class="math">t−k</tspan>)</text>
    <rect x="{min(C1_VX+VP_W-114, a1_pen[0]+18):.1f}" y="{a1_pen[1]-9:.1f}" width="106" height="15" fill="#F9FAFB" fill-opacity="0.88"/>
    <text x="{min(C1_VX+VP_W-112, a1_pen[0]+20):.1f}" y="{a1_pen[1]+3:.1f}" class="c-sub">Displaced orange pen</text>
  </g>
  <line x1="8" y1="204" x2="508" y2="204" stroke="#E2E8F0" stroke-width="0.8"/>
  <rect x="8" y="204" width="500" height="20" fill="#FAFBFC"/>
  <text x="16" y="218" class="ftr">
    <tspan class="c-red">[1]</tspan> Table scuff (no <tspan class="math">z</tspan><tspan class="sub">safe</tspan> bound);&#160;&#160;<tspan class="c-red">[2]</tspan> Blind rollback misses pen outside narrow close FOV.
  </text>

  <!-- Card (a2): Col 2 (Insert & Rim) -->
  <rect x="524" y="28" width="500" height="196" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="0.9"/>
  <line x1="524" y1="48" x2="1024" y2="48" stroke="#E2E8F0" stroke-width="0.8"/>
  <text x="532" y="42.5" class="pan-t">(a2) OOD Spatial Drift &amp; Rim Collision [3]</text>
  <g clip-path="url(#clip-a2)">
    <rect x="{C2_VX}" y="{R1_VY}" width="{VP_W}" height="{VP_H}" fill="#F9FAFB"/>
    {grid_a2}
    {sh_a2}
    <image x="{C2_VX}" y="{R1_VY}" width="{VP_W}" height="{VP_H}" href="{uris[1]}" xlink:href="{uris[1]}"/>
    <line x1="{a2_jaw_l[0]:.1f}" y1="{a2_jaw_l[1]:.1f}" x2="{a2_jaw_r[0]:.1f}" y2="{a2_jaw_r[1]:.1f}" stroke="#334155" stroke-width="1.3" marker-start="url(#arr-dim)" marker-end="url(#arr-dim)"/>
    <circle cx="{a2_rim[0]:.1f}" cy="{a2_rim[1]:.1f}" r="4.5" fill="#A62626" stroke="#FFFFFF" stroke-width="1.1"/>
    <text x="{a2_jaw_r[0]+10:.1f}" y="{a2_jaw_r[1]+4:.1f}" class="c-ink"><tspan class="math">w</tspan><tspan class="sub">jaw</tspan> &gt; <tspan class="math">D</tspan><tspan class="sub">in</tspan></text>
    <line x1="{a2_rim[0]-6:.1f}" y1="{a2_rim[1]:.1f}" x2="{a2_rim[0]-28:.1f}" y2="{a2_rim[1]:.1f}" class="ldr-red"/>
    <text x="{a2_rim[0]-92:.1f}" y="{a2_rim[1]+4:.1f}" class="c-red">Rim strike</text>
  </g>
  <line x1="524" y1="204" x2="1024" y2="204" stroke="#E2E8F0" stroke-width="0.8"/>
  <rect x="524" y="204" width="500" height="20" fill="#FAFBFC"/>
  <text x="532" y="218" class="ftr">{a2_summary}</text>

  <!-- ======================================================================= -->
  <!-- ROW (b): OURS (STRICTLY COLUMN-ALIGNED BELOW ROW a)                     -->
  <!-- ======================================================================= -->
  <rect x="8" y="232" width="1016" height="19" fill="#EDF7F6"/>
  <text x="16" y="246" class="grp-teal">(b) Ours: Dual-Stage Geometric Shielding &amp; Active Partial Retreat</text>
  <line x1="8" y1="251" x2="1024" y2="251" stroke="#1F6E6C" stroke-width="0.95"/>

  <!-- Card (b1): Col 1 (aligned under a1!) -->
  <rect x="8" y="254" width="500" height="196" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="0.9"/>
  <line x1="8" y1="274" x2="508" y2="274" stroke="#E2E8F0" stroke-width="0.8"/>
  <text x="16" y="268.5" class="pan-t">(b1) Floor Chunk Shield [1] &amp; Partial Retreat [2]</text>
  <g clip-path="url(#clip-b1)">
    <rect x="{C1_VX}" y="{R2_VY}" width="{VP_W}" height="{VP_H}" fill="#F9FAFB"/>
    {grid_b1}
    {sh_b1}
    <polygon points="{b1_safe_pts}" fill="#64748B" fill-opacity="0.14" stroke="#1E293B" stroke-width="1.3" stroke-dasharray="5 3"/>
    {frust_b1}
    <image x="{C1_VX}" y="{R2_VY}" width="{VP_W}" height="{VP_H}" href="{uris[2]}" xlink:href="{uris[2]}"/>
    <line x1="{b1_o_sh[0]:.1f}" y1="{b1_o_sh[1]:.1f}" x2="{b1_o_ret[0]+4:.1f}" y2="{b1_o_ret[1]+5:.1f}" stroke="#1F6E6C" stroke-width="2.0" marker-end="url(#arr-teal)"/>
    <line x1="{b1_safe_edge[0,0]:.1f}" y1="{b1_safe_edge[0,1]+2:.1f}" x2="{b1_safe_edge[0,0]-14:.1f}" y2="{b1_safe_edge[0,1]+12:.1f}" class="ldr"/>
    <rect x="18" y="{b1_safe_edge[0,1]+9:.1f}" width="110" height="16" fill="#F9FAFB" fill-opacity="0.90"/>
    <text x="20" y="{b1_safe_edge[0,1]+21:.1f}" class="c-ink">[1] <tspan class="math">z</tspan><tspan class="sub">safe</tspan> floor band</text>
    <rect x="{min(C1_VX+VP_W-116, b1_pen[0]+18):.1f}" y="{b1_pen[1]-9:.1f}" width="108" height="16" fill="#F9FAFB" fill-opacity="0.90"/>
    <text x="{min(C1_VX+VP_W-114, b1_pen[0]+20):.1f}" y="{b1_pen[1]+3:.1f}" class="c-teal">Pen re-acquired [2]</text>
  </g>
  <line x1="8" y1="430" x2="508" y2="430" stroke="#E2E8F0" stroke-width="0.8"/>
  <rect x="8" y="430" width="500" height="20" fill="#FAFBFC"/>
  <text x="16" y="444" class="ftr">
    <tspan class="c-teal">[1]</tspan> Reject unsafe chunks;&#160;&#160;<tspan class="c-teal">[2]</tspan> Retreat (<tspan class="math">d</tspan><tspan class="sub">obs</tspan>=0.30 m, <tspan class="math">θ</tspan>=25°) + global Δ<tspan class="math">q</tspan><tspan class="sub">1</tspan> recovers FOV.
  </text>

  <!-- Card (b2): Col 2 (aligned under a2!) -->
  <rect x="524" y="254" width="500" height="196" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="0.9"/>
  <line x1="524" y1="274" x2="1024" y2="274" stroke="#E2E8F0" stroke-width="0.8"/>
  <text x="532" y="268.5" class="pan-t">(b2) Same-Frame {{C}} Tip–Rim Gate [3]</text>
  <g clip-path="url(#clip-b2)">
    <rect x="{C2_VX}" y="{R2_VY}" width="{VP_W}" height="{VP_H}" fill="#F9FAFB"/>
    {grid_b2}
    {sh_b2}
    <image x="{C2_VX}" y="{R2_VY}" width="{VP_W}" height="{VP_H}" href="{uris[3]}" xlink:href="{uris[3]}"/>
    <circle cx="{b2_cam[0]:.1f}" cy="{b2_cam[1]:.1f}" r="3.6" fill="#1F6E6C" stroke="#FFFFFF" stroke-width="1.1"/>
    <line x1="{b2_cam[0]:.1f}" y1="{b2_cam[1]:.1f}" x2="{b2_tip[0]:.1f}" y2="{b2_tip[1]:.1f}" stroke="#1F6E6C" stroke-width="1.3" stroke-dasharray="3.5 2.5"/>
    <line x1="{b2_cam[0]:.1f}" y1="{b2_cam[1]:.1f}" x2="{b2_rim_c[0]:.1f}" y2="{b2_rim_c[1]:.1f}" stroke="#1F6E6C" stroke-width="1.3" stroke-dasharray="3.5 2.5"/>
    <circle cx="{b2_tip[0]:.1f}" cy="{b2_tip[1]:.1f}" r="3.6" fill="#D97706" stroke="#FFFFFF" stroke-width="1.1"/>
    <circle cx="{b2_rim_c[0]:.1f}" cy="{b2_rim_c[1]:.1f}" r="3.6" fill="#1F6E6C" stroke="#FFFFFF" stroke-width="1.1"/>
    <line x1="{b2_rim_c[0]:.1f}" y1="{b2_tip[1]+8:.1f}" x2="{b2_rim_c[0]:.1f}" y2="{b2_rim_c[1]+22:.1f}" stroke="#1F6E6C" stroke-width="2.0" marker-end="url(#arr-teal)"/>
    <text x="{b2_cam[0]+10:.1f}" y="{b2_cam[1]+4:.1f}" class="c-teal">Frame {{C}}</text>
    <line x1="{b2_rim_c[0]-8:.1f}" y1="{b2_rim_c[1]+2:.1f}" x2="{b2_rim_c[0]-28:.1f}" y2="{b2_rim_c[1]+2:.1f}" class="ldr-teal"/>
    <text x="{b2_rim_c[0]-130:.1f}" y="{b2_rim_c[1]+6:.1f}" class="c-ink">Rim <tspan class="math">ĉ</tspan><tspan class="sub">C</tspan>, tip <tspan class="math">p</tspan><tspan class="sub">C</tspan><tspan class="sup">tip</tspan></text>
  </g>
  <line x1="524" y1="430" x2="1024" y2="430" stroke="#E2E8F0" stroke-width="0.8"/>
  <rect x="524" y="430" width="500" height="20" fill="#FAFBFC"/>
  <text x="532" y="444" class="ftr">
    <tspan class="c-teal">[3]</tspan> <tspan class="math">Δp</tspan><tspan class="sub">xy</tspan> = (<tspan class="math">ĉ</tspan><tspan class="sub">C</tspan> − <tspan class="math">p</tspan><tspan class="sub">C</tspan><tspan class="sup">tip</tspan>)<tspan class="sub">xy</tspan> → 0 cancels <tspan class="math">ε</tspan><tspan class="sub">HE</tspan> via locked-<tspan class="math">R</tspan> Huber IRLS.
  </text>

  <!-- Bottom Booktabs Rule -->
  <line x1="8" y1="455" x2="1024" y2="455" stroke="#111111" stroke-width="1.3"/>
</svg>
"""
    return svg


def _export_pdf_and_png_via_chrome(svg_text: str, pdf_path: Path, png_path: Path) -> None:
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    pdftoppm = shutil.which("pdftoppm")
    if not chrome or not pdftoppm:
        raise RuntimeError("google-chrome and pdftoppm are required for vector PDF/PNG export")

    with tempfile.TemporaryDirectory(prefix="fig1_chrome_") as td:
        html_path = Path(td) / "fig1.html"
        html_doc = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8"/>
<style>
  @page {{ size: 516pt 230pt; margin: 0; }}
  html, body {{ margin: 0; padding: 0; width: 516pt; height: 230pt; overflow: hidden; background: #ffffff; }}
  svg {{ display: block; width: 516pt; height: 230pt; }}
</style>
</head>
<body>
{svg_text}
</body>
</html>"""
        html_path.write_text(html_doc, encoding="utf-8")
        subprocess.run(
            [
                chrome,
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                "--no-pdf-header-footer",
                f"--print-to-pdf={pdf_path}",
                html_path.as_uri(),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        subprocess.run(
            [pdftoppm, "-png", "-r", "360", "-singlefile", str(pdf_path), str(png_path.with_suffix(""))],
            check=True,
        )


def render_fig1(
    out_dir: Path = DEFAULT_OUT_DIR,
    *,
    urdf_path: Path = DEFAULT_URDF,
    hand_eye_path: Path = DEFAULT_HAND_EYE,
    intrinsics_path: Path = DEFAULT_INTRINSICS,
    metrics_json: Optional[Path] = None,
) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    svg_text = build_fig1_svg(
        urdf_path=urdf_path,
        hand_eye_path=hand_eye_path,
        intrinsics_path=intrinsics_path,
        metrics_json=metrics_json,
    )
    svg_path = out_dir / "fig1_motivation.svg"
    pdf_path = out_dir / "fig1_motivation.pdf"
    png_path = out_dir / "fig1_motivation.png"

    svg_path.write_text(svg_text, encoding="utf-8")
    _export_pdf_and_png_via_chrome(svg_text, pdf_path, png_path)
    return {"svg": svg_path, "pdf": pdf_path, "png": png_path}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    ap.add_argument("--hand-eye", type=Path, default=DEFAULT_HAND_EYE)
    ap.add_argument("--intrinsics", type=Path, default=DEFAULT_INTRINSICS)
    ap.add_argument("--metrics-json", type=Path, default=None)
    return ap


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    paths = render_fig1(
        args.out_dir,
        urdf_path=args.urdf,
        hand_eye_path=args.hand_eye,
        intrinsics_path=args.intrinsics,
        metrics_json=args.metrics_json,
    )
    print({k: str(v) for k, v in paths.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
