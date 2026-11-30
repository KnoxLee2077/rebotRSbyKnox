//! tristate_voxel.rs — L1 Rust kernels for planning tri-state voxel grid
//! and batched OBB corridor intersection counts (task book 20261130-03 T4).

use crate::scene3d::{edt_3d, extract_k_t, pool, validate_bounds};
use numpy::{ndarray::Array2, PyArray1, PyArray2, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;

pub(crate) const TRISTATE_UNKNOWN_UNSEEN: u8 = 0;
pub(crate) const TRISTATE_FREE: u8 = 1;
pub(crate) const TRISTATE_OCC: u8 = 2;
pub(crate) const TRISTATE_UNKNOWN_SHADOW: u8 = 3;

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_tristate_core(
    dm_m: &[f64],
    h: usize,
    w: usize,
    k: &[f64; 9],
    t_cb: &[f64; 16],
    ws_x: (f64, f64),
    ws_y: (f64, f64),
    ws_z: (f64, f64),
    vs: f64,
    inflation_m: f64,
    lo_d: f64,
    hi_d: f64,
    self_mask: Option<&[bool]>,
) -> (
    Vec<u8>,
    Vec<bool>,
    [usize; 3],
    [f64; 3],
    [usize; 9], // [voxels, unknown_unseen, free, occ, occ_raw, unknown_shadow, valid_depth_px, self_mask_px, depth_all_zero]
) {
    let nx = (((ws_x.1 - ws_x.0) / vs).ceil() as usize).max(1);
    let ny = (((ws_y.1 - ws_y.0) / vs).ceil() as usize).max(1);
    let nz = (((ws_z.1 - ws_z.0) / vs).ceil() as usize).max(1);
    let total = nx * ny * nz;
    let x0 = ws_x.0;
    let y0 = ws_y.0;
    let z0 = ws_z.0;

    let n_px = h * w;
    let mut valid_depth_img = vec![false; n_px];
    let mut valid_depth_px = 0usize;
    let mut self_mask_px = 0usize;
    for i in 0..n_px {
        let sm_i = self_mask.map(|m| m[i]).unwrap_or(false);
        if sm_i {
            self_mask_px += 1;
        }
        let d = dm_m[i];
        let v = d.is_finite() && d >= lo_d && d <= hi_d && !sm_i;
        valid_depth_img[i] = v;
        if v {
            valid_depth_px += 1;
        }
    }

    let (r00, r01, r02) = (t_cb[0], t_cb[1], t_cb[2]);
    let (r10, r11, r12) = (t_cb[4], t_cb[5], t_cb[6]);
    let (r20, r21, r22) = (t_cb[8], t_cb[9], t_cb[10]);
    let (tx, ty, tz) = (t_cb[3], t_cb[7], t_cb[11]);
    let fx = k[0];
    let fy = k[4];
    let cx = k[2];
    let cy = k[5];
    let tau = 0.5 * vs;

    let mut state = vec![TRISTATE_UNKNOWN_UNSEEN; total];
    let mut occ_raw = vec![false; total];
    pool().install(|| {
        state
            .par_chunks_mut(ny * nz)
            .zip(occ_raw.par_chunks_mut(ny * nz))
            .enumerate()
            .for_each(|(ix, (st_slice, occ_slice))| {
                let wx = x0 + (ix as f64 + 0.5) * vs - tx;
                for iy in 0..ny {
                    let wy = y0 + (iy as f64 + 0.5) * vs - ty;
                    for iz in 0..nz {
                        let wz = z0 + (iz as f64 + 0.5) * vs - tz;
                        let pcx = r00 * wx + r10 * wy + r20 * wz;
                        let pcy = r01 * wx + r11 * wy + r21 * wz;
                        let zc = r02 * wx + r12 * wy + r22 * wz;
                        if !zc.is_finite() || zc <= 1e-9 {
                            continue;
                        }
                        let uf = fx * pcx / zc + cx;
                        let vf = fy * pcy / zc + cy;
                        if !uf.is_finite() || !vf.is_finite() {
                            continue;
                        }
                        let ui = (uf + 0.5).floor() as isize;
                        let vi = (vf + 0.5).floor() as isize;
                        if ui < 0 || ui >= w as isize || vi < 0 || vi >= h as isize {
                            continue;
                        }
                        let pix = vi as usize * w + ui as usize;
                        if !valid_depth_img[pix] {
                            continue;
                        }
                        let dz = zc - dm_m[pix];
                        let loc = iy * nz + iz;
                        if dz.abs() <= tau {
                            st_slice[loc] = TRISTATE_OCC;
                            occ_slice[loc] = true;
                        } else if dz < -tau {
                            st_slice[loc] = TRISTATE_FREE;
                        } else {
                            st_slice[loc] = TRISTATE_UNKNOWN_SHADOW;
                        }
                    }
                }
            });
    });

    // Hit point forward-splat into occ_raw
    for v in 0..h {
        let vf = v as f64;
        for u in 0..w {
            let pix = v * w + u;
            if !valid_depth_img[pix] {
                continue;
            }
            let zhit = dm_m[pix];
            let xc = (u as f64 - cx) * zhit / fx;
            let yc = (vf - cy) * zhit / fy;
            let bx = r00 * xc + r01 * yc + r02 * zhit + tx;
            let by = r10 * xc + r11 * yc + r12 * zhit + ty;
            let bz = r20 * xc + r21 * yc + r22 * zhit + tz;
            let ix = ((bx - x0) / vs).floor() as isize;
            let iy = ((by - y0) / vs).floor() as isize;
            let iz = ((bz - z0) / vs).floor() as isize;
            if ix >= 0
                && (ix as usize) < nx
                && iy >= 0
                && (iy as usize) < ny
                && iz >= 0
                && (iz as usize) < nz
            {
                occ_raw[(ix as usize * ny + iy as usize) * nz + iz as usize] = true;
            }
        }
    }

    let any_occ_raw = occ_raw.iter().any(|&b| b);
    if inflation_m > 0.0 && any_occ_raw {
        let dist = edt_3d(&occ_raw, nx, ny, nz);
        let thr = inflation_m + 1e-12;
        for i in 0..total {
            if dist[i] * vs <= thr {
                state[i] = TRISTATE_OCC;
            }
        }
    } else if any_occ_raw {
        for i in 0..total {
            if occ_raw[i] {
                state[i] = TRISTATE_OCC;
            }
        }
    }

    let mut cnt_unseen = 0usize;
    let mut cnt_free = 0usize;
    let mut cnt_occ = 0usize;
    let mut cnt_shadow = 0usize;
    let mut cnt_occ_raw = 0usize;
    for i in 0..total {
        if occ_raw[i] {
            cnt_occ_raw += 1;
        }
        match state[i] {
            TRISTATE_UNKNOWN_UNSEEN => cnt_unseen += 1,
            TRISTATE_FREE => cnt_free += 1,
            TRISTATE_OCC => cnt_occ += 1,
            TRISTATE_UNKNOWN_SHADOW => cnt_shadow += 1,
            _ => {}
        }
    }

    (
        state,
        occ_raw,
        [nx, ny, nz],
        [x0, y0, z0],
        [
            total,
            cnt_unseen,
            cnt_free,
            cnt_occ,
            cnt_occ_raw,
            cnt_shadow,
            valid_depth_px,
            self_mask_px,
            if valid_depth_px == 0 { 1 } else { 0 },
        ],
    )
}

#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (
    depth_mm, k, t_cb, ws_x, ws_y, ws_z, voxel_size_m, inflation_m,
    min_depth_m, max_depth_m, self_mask=None
))]
pub(crate) fn build_planning_tristate_grid_core(
    py: Python<'_>,
    depth_mm: PyReadonlyArray2<'_, f64>,
    k: PyReadonlyArray2<'_, f64>,
    t_cb: PyReadonlyArray2<'_, f64>,
    ws_x: (f64, f64),
    ws_y: (f64, f64),
    ws_z: (f64, f64),
    voxel_size_m: f64,
    inflation_m: f64,
    min_depth_m: f64,
    max_depth_m: f64,
    self_mask: Option<PyReadonlyArray2<'_, bool>>,
) -> PyResult<Py<PyDict>> {
    let dm_a = depth_mm.as_array();
    let (h, w) = (dm_a.shape()[0], dm_a.shape()[1]);
    if h == 0 || w == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "depth_mm must be non-empty",
        ));
    }
    let dm_std = dm_a.as_standard_layout();
    let dm_m: Vec<f64> = dm_std.iter().map(|&v| v * 0.001).collect();

    let (k_arr, t_arr) = extract_k_t(k, t_cb)?;
    let mut k9 = [0f64; 9];
    k9.copy_from_slice(&k_arr);
    validate_bounds(ws_x, "workspace_x_m")?;
    validate_bounds(ws_y, "workspace_y_m")?;
    validate_bounds(ws_z, "workspace_z_m")?;
    if !voxel_size_m.is_finite() || voxel_size_m <= 0.0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "voxel_size_m must be finite and > 0",
        ));
    }
    if !inflation_m.is_finite() || inflation_m < 0.0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "inflation_m must be finite and >= 0",
        ));
    }
    if !min_depth_m.is_finite() || !max_depth_m.is_finite() || !(min_depth_m > 0.0 && max_depth_m > min_depth_m) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "min_depth_m/max_depth_m must satisfy 0 < min < max",
        ));
    }

    let sm_vec: Option<Vec<bool>> = match &self_mask {
        Some(a) => {
            let s = a.as_array();
            if s.shape() != [h, w] {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "self_mask shape must match depth_mm",
                ));
            }
            let s_std = s.as_standard_layout();
            Some(s_std.iter().copied().collect())
        }
        None => None,
    };

    let (state, occ_raw, shape, origin, counts) = py.detach(|| {
        build_tristate_core(
            &dm_m,
            h,
            w,
            &k9,
            &t_arr,
            ws_x,
            ws_y,
            ws_z,
            voxel_size_m,
            inflation_m,
            min_depth_m,
            max_depth_m,
            sm_vec.as_deref(),
        )
    });

    let stats = PyDict::new(py);
    stats.set_item("voxels", counts[0])?;
    stats.set_item("unknown_unseen", counts[1])?;
    stats.set_item("free", counts[2])?;
    stats.set_item("occ", counts[3])?;
    stats.set_item("occ_raw", counts[4])?;
    stats.set_item("unknown_shadow", counts[5])?;
    stats.set_item("valid_depth_px", counts[6])?;
    stats.set_item("self_mask_px", counts[7])?;
    stats.set_item("depth_all_zero", counts[8] != 0)?;

    let out = PyDict::new(py);
    out.set_item("grid", PyArray1::from_vec(py, state))?;
    out.set_item("occ_raw", PyArray1::from_vec(py, occ_raw))?;
    out.set_item("shape", vec![shape[0], shape[1], shape[2]])?;
    out.set_item("origin_m", vec![origin[0], origin[1], origin[2]])?;
    out.set_item("stats", stats)?;
    Ok(out.into())
}

#[inline]
pub(crate) fn obb_single_counts(
    grid: &[u8],
    shape: [usize; 3],
    origin: [f64; 3],
    vs: f64,
    r: &[f64; 9],
    center: [f64; 3],
    size_m: [f64; 3],
) -> [i64; 6] {
    // Columns: [free, occ, shadow, unseen, out, intersecting]
    let tol = [
        size_m[0] * 0.5 + 0.5 * vs,
        size_m[1] * 0.5 + 0.5 * vs,
        size_m[2] * 0.5 + 0.5 * vs,
    ];
    let mut lo = [0isize; 3];
    let mut hi = [0isize; 3];
    for d in 0..3 {
        let wh = r[d * 3].abs() * tol[0] + r[d * 3 + 1].abs() * tol[1] + r[d * 3 + 2].abs() * tol[2];
        let lo_f = (center[d] - wh - origin[d]) / vs - 0.5;
        let hi_f = (center[d] + wh - origin[d]) / vs - 0.5;
        lo[d] = (lo_f - 1e-9).ceil() as isize;
        hi[d] = (hi_f + 1e-9).floor() as isize;
        if hi[d] < lo[d] {
            return [0, 0, 0, 0, 1, 0];
        }
    }

    let sx = shape[0] as isize;
    let sy = shape[1] as isize;
    let sz = shape[2] as isize;
    let (mut free, mut occ, mut shadow, mut unseen, mut out_cnt, mut intersecting) =
        (0i64, 0i64, 0i64, 0i64, 0i64, 0i64);

    for ii in lo[0]..=hi[0] {
        let dx = origin[0] + (ii as f64 + 0.5) * vs - center[0];
        for jj in lo[1]..=hi[1] {
            let dy = origin[1] + (jj as f64 + 0.5) * vs - center[1];
            for kk in lo[2]..=hi[2] {
                let dz = origin[2] + (kk as f64 + 0.5) * vs - center[2];
                // local = (c - center) @ R
                let lx = dx * r[0] + dy * r[3] + dz * r[6];
                let ly = dx * r[1] + dy * r[4] + dz * r[7];
                let lz = dx * r[2] + dy * r[5] + dz * r[8];
                if lx.abs() <= tol[0] + 1e-12
                    && ly.abs() <= tol[1] + 1e-12
                    && lz.abs() <= tol[2] + 1e-12
                {
                    intersecting += 1;
                    if ii >= 0 && ii < sx && jj >= 0 && jj < sy && kk >= 0 && kk < sz {
                        let idx = (ii as usize * shape[1] + jj as usize) * shape[2] + kk as usize;
                        match grid[idx] {
                            TRISTATE_FREE => free += 1,
                            TRISTATE_OCC => occ += 1,
                            TRISTATE_UNKNOWN_SHADOW => shadow += 1,
                            _ => unseen += 1,
                        }
                    } else {
                        out_cnt += 1;
                    }
                }
            }
        }
    }
    if intersecting == 0 {
        return [0, 0, 0, 0, 1, 0];
    }
    [free, occ, shadow, unseen, out_cnt, intersecting]
}

#[pyfunction]
#[pyo3(signature = (grid, origin_m, voxel_size_m, r_mats, centers, sizes))]
pub(crate) fn obb_grid_counts_batch(
    py: Python<'_>,
    grid: PyReadonlyArray3<'_, u8>,
    origin_m: (f64, f64, f64),
    voxel_size_m: f64,
    r_mats: PyReadonlyArray3<'_, f64>,
    centers: PyReadonlyArray2<'_, f64>,
    sizes: PyReadonlyArray2<'_, f64>,
) -> PyResult<Py<PyArray2<i64>>> {
    if !voxel_size_m.is_finite() || voxel_size_m <= 0.0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "voxel_size_m must be finite and > 0",
        ));
    }
    if !origin_m.0.is_finite() || !origin_m.1.is_finite() || !origin_m.2.is_finite() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "origin_m must be finite",
        ));
    }
    let ga = grid.as_array();
    let shape = [ga.shape()[0], ga.shape()[1], ga.shape()[2]];
    if shape[0] == 0 || shape[1] == 0 || shape[2] == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "grid must be non-empty",
        ));
    }
    let g_std = ga.as_standard_layout();
    let g_vec: Vec<u8> = g_std.iter().copied().collect();

    let ra = r_mats.as_array();
    let ca = centers.as_array();
    let sa = sizes.as_array();
    let n = ra.shape()[0];
    if ra.shape()[1] != 3 || ra.shape()[2] != 3 || ca.shape() != [n, 3] || sa.shape() != [n, 3] {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "r_mats (N,3,3), centers (N,3), sizes (N,3) shape mismatch",
        ));
    }
    let r_std = ra.as_standard_layout();
    let c_std = ca.as_standard_layout();
    let s_std = sa.as_standard_layout();
    let r_vec: Vec<f64> = r_std.iter().copied().collect();
    let c_vec: Vec<f64> = c_std.iter().copied().collect();
    let s_vec: Vec<f64> = s_std.iter().copied().collect();

    let origin = [origin_m.0, origin_m.1, origin_m.2];
    let rows: Vec<[i64; 6]> = py.detach(|| {
        pool().install(|| {
            (0..n)
                .into_par_iter()
                .map(|i| {
                    let mut rm = [0f64; 9];
                    rm.copy_from_slice(&r_vec[i * 9..(i + 1) * 9]);
                    let ctr = [c_vec[i * 3], c_vec[i * 3 + 1], c_vec[i * 3 + 2]];
                    let sz = [s_vec[i * 3], s_vec[i * 3 + 1], s_vec[i * 3 + 2]];
                    obb_single_counts(&g_vec, shape, origin, voxel_size_m, &rm, ctr, sz)
                })
                .collect()
        })
    });

    let flat: Vec<i64> = rows.into_iter().flat_map(|r| r.into_iter()).collect();
    let a2 = Array2::from_shape_vec((n, 6), flat)
        .map_err(|_| pyo3::exceptions::PyValueError::new_err("obb counts reshape failed"))?;
    Ok(PyArray2::from_owned_array(py, a2).unbind())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tristate_and_obb_single_box_consistent() {
        // fx/fy = 8 keeps the workspace cone inside the 8x8 image so that
        // free/shadow carving actually engages (fx=500 would project every
        // workspace voxel outside the frame and produce zero free voxels).
        let k = [8.0, 0.0, 4.0, 0.0, 8.0, 4.0, 0.0, 0.0, 1.0];
        let t_cb = [
            1.0, 0.0, 0.0, 0.40,
            0.0, -1.0, 0.0, 0.0,
            0.0, 0.0, -1.0, 0.50,
            0.0, 0.0, 0.0, 1.0,
        ];
        let dm = vec![0.40f64; 8 * 8];
        let (st, _oraw, shape, origin, counts) = build_tristate_core(
            &dm,
            8,
            8,
            &k,
            &t_cb,
            (0.36, 0.44),
            (-0.04, 0.04),
            (0.0, 0.30),
            0.02,
            0.0,
            0.14,
            0.95,
            None,
        );
        assert!(counts[2] > 0); // free
        assert!(counts[3] > 0); // occ at z=0.10
        let eye = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let c = obb_single_counts(&st, shape, origin, 0.02, &eye, [0.40, 0.0, 0.10], [0.02, 0.02, 0.02]);
        assert!(c[1] > 0, "expected occ inside box at z=0.10: {c:?}");
    }
}
