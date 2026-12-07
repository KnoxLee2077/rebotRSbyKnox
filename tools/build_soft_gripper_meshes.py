#!/usr/bin/env python3
"""Convert user's Fin-Ray soft gripper CAD STEP files into URDF-aligned binary STLs.

Outputs (meters, local link frames matching ReBot_Arm_RS.urdf):
  - hardware/soft_gripper/meshes/rail_base_2_3.stl      (gripper_end, replaces pla7_green.STL)
  - hardware/soft_gripper/meshes/soft_gripper_left.stl  (gripper_left, replaces pla_left.STL)
  - hardware/soft_gripper/meshes/soft_gripper_right.stl (gripper_right, replaces pla_right.STL)
"""
from __future__ import annotations

import math
from pathlib import Path
import re
import struct
from typing import Any

import numpy as np
from scipy.interpolate import BSpline

REPO_ROOT = Path(__file__).resolve().parents[1]
CAD_DIR = REPO_ROOT / "hardware" / "soft_gripper"
MESH_OUT_DIR = CAD_DIR / "meshes"


def _parse_step_entities(path: Path) -> dict[int, str]:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    idx = raw.find("DATA;")
    if idx >= 0:
        raw = raw[idx:]
    raw = re.sub(r"/\*.*?\*/", "", raw, flags=re.S)
    ents: dict[int, str] = {}
    for m in re.finditer(r"#(\d+)\s*=\s*([^;]+);", raw):
        ents[int(m.group(1))] = " ".join(m.group(2).split())
    return ents


def _split_args(s: str) -> list[str]:
    out: list[str] = []
    cur: list[str] = []
    depth = 0
    in_str = False
    for ch in s:
        if ch == "'":
            in_str = not in_str
            cur.append(ch)
        elif not in_str:
            if ch == "(":
                depth += 1
                cur.append(ch)
            elif ch == ")":
                depth -= 1
                cur.append(ch)
            elif ch == "," and depth == 0:
                out.append("".join(cur).strip())
                cur = []
            else:
                cur.append(ch)
        else:
            cur.append(ch)
    if cur:
        out.append("".join(cur).strip())
    return out


def _parse_call(body: str) -> tuple[str, list[str]]:
    i = body.find("(")
    if i < 0 or not body.endswith(")"):
        return "", []
    return body[:i].strip(), _split_args(body[i + 1 : -1])


def _refs_in(s: str) -> list[int]:
    return [int(x) for x in re.findall(r"#(\d+)", s)]


def _floats_in(s: str) -> list[float]:
    inner = s.strip()
    if inner.startswith("(") and inner.endswith(")"):
        inner = inner[1:-1]
    return [float(x) for x in _split_args(inner) if x]


def _ints_in(s: str) -> list[int]:
    inner = s.strip()
    if inner.startswith("(") and inner.endswith(")"):
        inner = inner[1:-1]
    return [int(x) for x in _split_args(inner) if x]


def _poly_area_2d(pts: np.ndarray) -> float:
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _pt_in_tri_2d(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> bool:
    v0, v1, v2 = c - a, b - a, p - a
    d00 = float(np.dot(v0, v0))
    d01 = float(np.dot(v0, v1))
    d02 = float(np.dot(v0, v2))
    d11 = float(np.dot(v1, v1))
    d12 = float(np.dot(v1, v2))
    denom = d00 * d11 - d01 * d01
    if abs(denom) < 1e-18:
        return False
    u = (d11 * d02 - d01 * d12) / denom
    v = (d00 * d12 - d01 * d02) / denom
    return u >= -1e-9 and v >= -1e-9 and (u + v) <= 1.0 + 1e-9


def _dedup_loop_2d(pts: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    out = []
    for p in pts:
        if not out or math.hypot(float(p[0] - out[-1][0]), float(p[1] - out[-1][1])) > tol:
            out.append(p)
    while len(out) > 1 and math.hypot(float(out[0][0] - out[-1][0]), float(out[0][1] - out[-1][1])) <= tol:
        out.pop()
    return np.asarray(out, dtype=np.float64)


def _seg_intersect_proper(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> bool:
    def orient(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> float:
        return float((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))

    o1, o2, o3, o4 = orient(a, b, c), orient(a, b, d), orient(c, d, a), orient(c, d, b)
    return (o1 * o2 < -1e-12) and (o3 * o4 < -1e-12)


def _merge_holes_2d(outer: np.ndarray, holes: list[np.ndarray]) -> np.ndarray:
    poly = [outer[i] for i in range(len(outer))]
    rem = []
    for h in holes:
        if len(h) < 3:
            continue
        if _poly_area_2d(h) > 0:
            h = h[::-1]
        rem.append(h)
    rem.sort(key=lambda h: float(np.max(h[:, 0])), reverse=True)
    for h in rem:
        hi = int(np.argmax(h[:, 0]))
        hp = h[hi]
        n = len(poly)
        cands = sorted(range(n), key=lambda i: float(math.hypot(poly[i][0] - hp[0], poly[i][1] - hp[1])))
        best = cands[0]
        for ci in cands:
            op = poly[ci]
            blocked = False
            for k in range(n):
                k2 = (k + 1) % n
                if k == ci or k2 == ci:
                    continue
                if _seg_intersect_proper(hp, op, poly[k], poly[k2]):
                    blocked = True
                    break
            if not blocked:
                best = ci
                break
        h_rot = [h[(hi + k) % len(h)] for k in range(len(h))]
        poly = poly[: best + 1] + h_rot + [hp, poly[best]] + poly[best + 1 :]
    return np.asarray(poly, dtype=np.float64)


def _ear_clip_2d(pts: np.ndarray) -> list[tuple[int, int, int]]:
    n = len(pts)
    if n < 3:
        return []
    idx = list(range(n))
    tris: list[tuple[int, int, int]] = []
    guard = 0
    while len(idx) > 3 and guard < n * 4:
        guard += 1
        clipped = False
        m = len(idx)
        for i in range(m):
            ia, ib, ic = idx[(i - 1) % m], idx[i], idx[(i + 1) % m]
            a, b, c = pts[ia], pts[ib], pts[ic]
            cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            if cross <= 1e-12:
                continue
            ok = True
            for j in idx:
                if j in (ia, ib, ic):
                    continue
                if (
                    math.hypot(pts[j][0] - a[0], pts[j][1] - a[1]) < 1e-9
                    or math.hypot(pts[j][0] - b[0], pts[j][1] - b[1]) < 1e-9
                    or math.hypot(pts[j][0] - c[0], pts[j][1] - c[1]) < 1e-9
                ):
                    continue
                if _pt_in_tri_2d(pts[j], a, b, c):
                    ok = False
                    break
            if ok:
                tris.append((ia, ib, ic))
                idx.pop(i)
                clipped = True
                break
        if not clipped:
            for i in range(len(idx)):
                ia, ib, ic = idx[(i - 1) % len(idx)], idx[i], idx[(i + 1) % len(idx)]
                a, b, c = pts[ia], pts[ib], pts[ic]
                if abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) <= 1e-10:
                    idx.pop(i)
                    clipped = True
                    break
            if not clipped:
                for i in range(len(idx)):
                    ia, ib, ic = idx[(i - 1) % len(idx)], idx[i], idx[(i + 1) % len(idx)]
                    a, b, c = pts[ia], pts[ib], pts[ic]
                    if (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]) > 0:
                        tris.append((ia, ib, ic))
                        idx.pop(i)
                        clipped = True
                        break
                if not clipped:
                    break
    if len(idx) == 3:
        tris.append((idx[0], idx[1], idx[2]))
    return tris


def tessellate_step(path: Path, *, n_circle: int = 24, n_bspline: int = 12) -> tuple[int, int, np.ndarray]:
    """Tessellate all ADVANCED_FACE entities in an AP203/AP214 STEP file (mm)."""
    ents = _parse_step_entities(path)
    pt_cache: dict[int, np.ndarray] = {}

    def get_vec(eid: int) -> np.ndarray:
        if eid in pt_cache:
            return pt_cache[eid]
        _, args = _parse_call(ents[eid])
        v = np.asarray(_floats_in(args[1]), dtype=np.float64)
        pt_cache[eid] = v
        return v

    def get_axis2(eid: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        _, args = _parse_call(ents[eid])
        o = get_vec(_refs_in(args[1])[0])
        z = get_vec(_refs_in(args[2])[0])
        z = z / np.linalg.norm(z)
        if len(args) >= 4 and _refs_in(args[3]):
            x = get_vec(_refs_in(args[3])[0])
            x = x - np.dot(x, z) * z
            x = x / np.linalg.norm(x)
        else:
            ref = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            x = np.cross(z, ref)
            x = x / np.linalg.norm(x)
        y = np.cross(z, x)
        return o, x, y, z

    def sample_oriented_edge(oe_id: int) -> list[np.ndarray]:
        _, oe_args = _parse_call(ents[oe_id])
        ec_id = _refs_in(oe_args[3])[0]
        oe_dir = oe_args[4].strip() == ".T."
        _, ec_args = _parse_call(ents[ec_id])
        v1_id = _refs_in(ec_args[1])[0]
        v2_id = _refs_in(ec_args[2])[0]
        c_id = _refs_in(ec_args[3])[0]
        ec_same = ec_args[4].strip() == ".T."
        p1 = get_vec(_refs_in(_parse_call(ents[v1_id])[1][1])[0])
        p2 = get_vec(_refs_in(_parse_call(ents[v2_id])[1][1])[0])
        cname, cargs = _parse_call(ents[c_id])
        if cname == "LINE":
            pts = [p1, p2]
        elif cname == "CIRCLE":
            o, x, y, _z = get_axis2(_refs_in(cargs[1])[0])
            r = float(cargs[2])
            if v1_id == v2_id or np.linalg.norm(p1 - p2) < 1e-6:
                ang0 = math.atan2(float(np.dot(p1 - o, y)), float(np.dot(p1 - o, x)))
                span = 2.0 * math.pi if ec_same else -2.0 * math.pi
                angs = np.linspace(ang0, ang0 + span, n_circle + 1)
            else:
                a1 = math.atan2(float(np.dot(p1 - o, y)), float(np.dot(p1 - o, x)))
                a2 = math.atan2(float(np.dot(p2 - o, y)), float(np.dot(p2 - o, x)))
                if ec_same:
                    da = (a2 - a1) % (2.0 * math.pi)
                    if da < 1e-7:
                        da = 2.0 * math.pi
                    angs = np.linspace(a1, a1 + da, max(3, int(math.ceil(da / (2 * math.pi / n_circle))) + 1))
                else:
                    da = (a1 - a2) % (2.0 * math.pi)
                    if da < 1e-7:
                        da = 2.0 * math.pi
                    angs = np.linspace(a1, a1 - da, max(3, int(math.ceil(da / (2 * math.pi / n_circle))) + 1))
            pts = [o + r * (math.cos(float(a)) * x + math.sin(float(a)) * y) for a in angs]
        elif cname == "B_SPLINE_CURVE_WITH_KNOTS":
            deg = int(cargs[1])
            cp_ids = _refs_in(cargs[2])
            cps = np.asarray([get_vec(i) for i in cp_ids], dtype=np.float64)
            mults = _ints_in(cargs[6])
            knots_u = _floats_in(cargs[7])
            t = np.concatenate([[kv] * m for kv, m in zip(knots_u, mults)])
            bs = BSpline(t, cps, deg)
            us = np.linspace(float(knots_u[0]), float(knots_u[-1]), n_bspline + 1)
            pts = [bs(float(u)) for u in us]
            if np.linalg.norm(pts[0] - p1) > np.linalg.norm(pts[-1] - p1):
                pts = pts[::-1]
            pts[0], pts[-1] = p1, p2
        else:
            pts = [p1, p2]
        if not oe_dir:
            pts = pts[::-1]
        return pts

    def sample_bound(fb_id: int) -> tuple[bool, np.ndarray]:
        bname, bargs = _parse_call(ents[fb_id])
        el_id = _refs_in(bargs[1])[0]
        b_orient = bargs[2].strip() == ".T."
        _, el_args = _parse_call(ents[el_id])
        pts = []
        for oeid in _refs_in(el_args[1]):
            pts.extend(sample_oriented_edge(oeid)[:-1])
        if not b_orient:
            pts = pts[::-1]
        return bname == "FACE_OUTER_BOUND", np.asarray(pts, dtype=np.float64)

    tris_3d: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    n_faces = 0
    n_fail = 0
    for _eid, body in ents.items():
        fname, fargs = _parse_call(body)
        if fname != "ADVANCED_FACE":
            continue
        n_faces += 1
        b_ids = _refs_in(fargs[1])
        s_id = _refs_in(fargs[2])[0]
        same_sense = fargs[3].strip() == ".T."
        sname, sargs = _parse_call(ents[s_id])
        bounds = [sample_bound(bid) for bid in b_ids]

        if sname == "PLANE":
            o, x, _y, z = get_axis2(_refs_in(sargs[1])[0])
            n_out = z if same_sense else -z
            u_ax = x
            v_ax = np.cross(n_out, u_ax)
            loops2d = []
            for is_outer, pts3 in bounds:
                d = pts3 - o
                p2 = _dedup_loop_2d(np.column_stack([d @ u_ax, d @ v_ax]))
                if len(p2) >= 3:
                    loops2d.append((is_outer, abs(_poly_area_2d(p2)), p2))
            if not loops2d:
                n_fail += 1
                continue
            loops2d.sort(key=lambda item: (item[0], item[1]), reverse=True)
            outer = loops2d[0][2]
            if _poly_area_2d(outer) < 0:
                outer = outer[::-1]
            holes = [item[2] for item in loops2d[1:]]
            merged = _merge_holes_2d(outer, holes) if holes else outer
            tidx = _ear_clip_2d(merged)
            if not tidx:
                n_fail += 1
                continue
            p3_all = o + merged[:, 0:1] * u_ax + merged[:, 1:2] * v_ax
            for a, b, c in tidx:
                tris_3d.append((p3_all[a], p3_all[b], p3_all[c]))
        elif sname in ("CYLINDRICAL_SURFACE", "CONICAL_SURFACE"):
            o, x, y, z = get_axis2(_refs_in(sargs[1])[0])
            r0 = float(sargs[2])
            semi = float(sargs[3]) if sname == "CONICAL_SURFACE" else 0.0

            def eval_surf(th: float, h: float) -> np.ndarray:
                r = r0 + h * math.tan(semi)
                return o + r * (math.cos(th) * x + math.sin(th) * y) + h * z

            def to_th_h(pts3: np.ndarray) -> np.ndarray:
                d = pts3 - o
                return np.column_stack([np.unwrap(np.arctan2(d @ y, d @ x)), d @ z])

            if len(bounds) == 2:
                b0, b1 = to_th_h(bounds[0][1]), to_th_h(bounds[1][1])
                if np.ptp(b0[:, 0]) > 5.0 and np.ptp(b1[:, 0]) > 5.0 and np.ptp(b0[:, 1]) < 1e-3 and np.ptp(b1[:, 1]) < 1e-3:
                    h0, h1 = float(np.mean(b0[:, 1])), float(np.mean(b1[:, 1]))
                    if h0 > h1:
                        h0, h1 = h1, h0
                    angs = np.linspace(0.0, 2.0 * math.pi, n_circle + 1)
                    for k in range(n_circle):
                        p00, p10 = eval_surf(float(angs[k]), h0), eval_surf(float(angs[k + 1]), h0)
                        p01, p11 = eval_surf(float(angs[k]), h1), eval_surf(float(angs[k + 1]), h1)
                        if same_sense:
                            tris_3d.append((p00, p10, p11))
                            tris_3d.append((p00, p11, p01))
                        else:
                            tris_3d.append((p00, p11, p10))
                            tris_3d.append((p00, p01, p11))
                    continue

            ref_d = bounds[0][1] - o
            th_mid = float(np.mean(np.unwrap(np.arctan2(ref_d @ y, ref_d @ x))))
            loops2d = []
            for is_outer, pts3 in bounds:
                d = pts3 - o
                hs = d @ z
                ths = np.unwrap(np.arctan2(d @ y, d @ x))
                ths = ths + round((th_mid - float(np.mean(ths))) / (2.0 * math.pi)) * 2.0 * math.pi
                p2 = _dedup_loop_2d(np.column_stack([ths, hs]))
                if len(p2) >= 3:
                    loops2d.append((is_outer, abs(_poly_area_2d(p2)), p2))
            if not loops2d:
                n_fail += 1
                continue
            loops2d.sort(key=lambda item: (item[0], item[1]), reverse=True)
            outer = loops2d[0][2]
            if _poly_area_2d(outer) < 0:
                outer = outer[::-1]
            holes = [item[2] for item in loops2d[1:]]
            merged = _merge_holes_2d(outer, holes) if holes else outer
            tidx = _ear_clip_2d(merged)
            if not tidx:
                n_fail += 1
                continue
            p3_all = np.asarray([eval_surf(float(u), float(v)) for u, v in merged], dtype=np.float64)
            for a, b, c in tidx:
                if same_sense:
                    tris_3d.append((p3_all[a], p3_all[b], p3_all[c]))
                else:
                    tris_3d.append((p3_all[a], p3_all[c], p3_all[b]))
        else:
            n_fail += 1

    return n_faces, n_fail, np.asarray(tris_3d, dtype=np.float64)


def _rpy_mat(r: float, p: float, y: float) -> np.ndarray:
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    return (
        np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        @ np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
        @ np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    )


def write_binary_stl(path: Path, tris_m: np.ndarray, header_text: str) -> int:
    """Write standard little-endian binary STL in meters; skip degenerate triangles."""
    pts = np.asarray(tris_m, dtype=np.float64).reshape(-1, 3, 3)
    v0, v1, v2 = pts[:, 0, :], pts[:, 1, :], pts[:, 2, :]
    cross = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(cross, axis=1)
    keep = norms > 1e-14
    pts = pts[keep]
    nrm = (cross[keep] / norms[keep, None]).astype("<f4")
    vtx = pts.astype("<f4")
    n_tris = int(len(vtx))

    path.parent.mkdir(parents=True, exist_ok=True)
    hdr = header_text.encode("ascii", errors="ignore")[:80].ljust(80, b" ")
    dt = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    rec = np.zeros(n_tris, dtype=dt)
    rec["n"] = nrm
    rec["v"] = vtx
    with path.open("wb") as f:
        f.write(hdr)
        f.write(struct.pack("<I", n_tris))
        f.write(rec.tobytes())
    return n_tris


def build_all(out_dir: Path | None = None) -> dict[str, Any]:
    dst_dir = MESH_OUT_DIR if out_dir is None else Path(out_dir)

    # 1) 1-rail-base-2_3.stp -> gripper_end frame (replaces pla7_green.STL)
    nf_rb, fail_rb, tris_rb = tessellate_step(CAD_DIR / "1-rail-base-2_3.stp")
    assert fail_rb == 0, f"1-rail-base-2_3 fail={fail_rb}"
    R_rb = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    assert abs(float(np.linalg.det(R_rb)) - 1.0) < 1e-9
    rb_flat = tris_rb.reshape(-1, 3)
    rb_tcp_m = (((rb_flat - np.array([0.0, -169.1, -144.5])) @ R_rb.T + np.array([-88.21, 0.0, 0.0])) * 1e-3).reshape(
        -1, 3, 3
    )
    rb_pts = rb_tcp_m.reshape(-1, 3)
    assert -0.105 <= rb_pts[:, 0].min() <= -0.102 and -0.074 <= rb_pts[:, 0].max() <= -0.072, rb_pts.min(0)
    assert abs(rb_pts[:, 1].max() - 0.0905) < 0.003 and abs(rb_pts[:, 2].max() - 0.0340) < 0.002, rb_pts.max(0)
    n_rb_tris = write_binary_stl(dst_dir / "rail_base_2_3.stl", rb_tcp_m, "1-rail-base-2_3 TCP m")

    # 2) Soft_Gripper_Mount.step + Soft_Gripper_Finger.step -> gripper_left local frame (m)
    nf_mt, fail_mt, tris_mt = tessellate_step(CAD_DIR / "Soft_Gripper_Mount.step")
    nf_fg, fail_fg, tris_fg = tessellate_step(CAD_DIR / "Soft_Gripper_Finger.step")
    assert fail_mt == 0 and fail_fg == 0, f"mount fail={fail_mt}, finger fail={fail_fg}"

    fg_pts = tris_fg.reshape(-1, 3)
    # Finger -> Mount (det=+1): X_m = X_f - 94.21, Y_m = 141.13 - Y_f, Z_m = -Z_f
    fg_in_m = np.column_stack([fg_pts[:, 0] - 94.21, 141.13 - fg_pts[:, 1], -fg_pts[:, 2]])
    mt_pts = tris_mt.reshape(-1, 3)
    asm_m = np.vstack([mt_pts, fg_in_m])

    # Mount -> TCP at q_prism=0 (det=+1): X_tcp = Y_m - 49.81, Y_tcp = X_m - 19.70, Z_tcp = -Z_m
    asm_tcp_mm = np.column_stack([asm_m[:, 1] - 49.81, asm_m[:, 0] - 19.70, -asm_m[:, 2]])

    # TCP -> gripper_left local frame (ReBot_Arm_RS.urdf gripper_joint1)
    R_gl = _rpy_mat(1.5708, -1.5708, 0.0)
    t_gl = np.array([-41.939, -0.073385, 0.0], dtype=np.float64)
    left_local_m = (((asm_tcp_mm - t_gl) @ R_gl) * 1e-3).reshape(-1, 3, 3)

    # Verify round-trip back to TCP matches exact CAD envelope
    chk_left_tcp = left_local_m.reshape(-1, 3) @ R_gl.T + t_gl * 1e-3
    assert -0.0655 <= chk_left_tcp[:, 0].min() <= -0.0642, chk_left_tcp.min(0)
    assert 0.0280 <= chk_left_tcp[:, 0].max() <= 0.0292, chk_left_tcp.max(0)
    n_left_tris = write_binary_stl(dst_dir / "soft_gripper_left.stl", left_local_m, "Fin-Ray soft gripper left m")

    # 3) Right jaw: 180 deg rotation about local Z (det=+1)
    right_local_m = (left_local_m.reshape(-1, 3) @ np.diag([-1.0, -1.0, 1.0])).reshape(-1, 3, 3)
    R_gr = _rpy_mat(-1.5708, -1.5708, 0.0)
    t_gr = np.array([-41.939, +0.073385, 0.0], dtype=np.float64)
    chk_right_tcp = right_local_m.reshape(-1, 3) @ R_gr.T + t_gr * 1e-3
    assert 0.0280 <= chk_right_tcp[:, 0].max() <= 0.0292, chk_right_tcp.max(0)
    assert 0.0015 <= chk_right_tcp[:, 1].min() <= 0.0025, chk_right_tcp.min(0)
    n_right_tris = write_binary_stl(dst_dir / "soft_gripper_right.stl", right_local_m, "Fin-Ray soft gripper right m")

    return {
        "rail_base_2_3": {"faces": nf_rb, "tris": n_rb_tris, "tcp_min": rb_pts.min(0).tolist(), "tcp_max": rb_pts.max(0).tolist()},
        "soft_gripper_left": {
            "faces": nf_mt + nf_fg,
            "tris": n_left_tris,
            "tcp_min": chk_left_tcp.min(0).tolist(),
            "tcp_max": chk_left_tcp.max(0).tolist(),
        },
        "soft_gripper_right": {
            "faces": nf_mt + nf_fg,
            "tris": n_right_tris,
            "tcp_min": chk_right_tcp.min(0).tolist(),
            "tcp_max": chk_right_tcp.max(0).tolist(),
        },
    }


def main() -> int:
    stats = build_all()
    for name, info in stats.items():
        print(
            f"WROTE {MESH_OUT_DIR / (name + '.stl')}: tris={info['tris']} "
            f"tcp_min={np.round(info['tcp_min'], 4).tolist()} tcp_max={np.round(info['tcp_max'], 4).tolist()}"
        )
    print("BUILD_SOFT_GRIPPER_MESHES_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
