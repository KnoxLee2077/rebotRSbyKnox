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
pub(crate) const TRISTATE_STALE: u8 = 4;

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

// ---------------------------------------------------------------------------
// N9: PersistentWorldMapCore — multi-view Log-Odds map + surface no-carve band
// ---------------------------------------------------------------------------

fn validate_vec3_finite(v: (f64, f64, f64), name: &str) -> PyResult<[f64; 3]> {
    if !v.0.is_finite() || !v.1.is_finite() || !v.2.is_finite() {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "{name} must be finite"
        )));
    }
    Ok([v.0, v.1, v.2])
}

#[pyclass]
pub(crate) struct PersistentWorldMapCore {
    nx: usize,
    ny: usize,
    nz: usize,
    total: usize,
    vs: f64,
    origin: [f64; 3],
    min_depth_m: f64,
    max_depth_m: f64,
    l_occ: i32,
    l_free: i32,
    l_min: i32,
    l_max: i32,
    occ_thresh: i32,
    free_thresh: i32,
    no_carve_band_m: f64,
    still_qd_rad_s: f64,
    skip_qd_rad_s: f64,
    moving_weight_scale: f64,
    inflation_m: f64,
    memory_tint_scale: f64,
    max_render_voxels: usize,
    log_odds: Vec<i8>,
    state: Vec<u8>,
    rgb: Vec<u8>,
    last_seen_seq: Vec<u32>,
    occ_inflated: Vec<bool>,
    esdf_m: Vec<f32>,
    dirty_edt: bool,
    seq: u32,
    n_skipped_fast: u64,
    last_integrate_ms: f64,
    last_edt_ms: f64,
}

impl PersistentWorldMapCore {
    #[allow(clippy::too_many_arguments)]
    fn integrate_core(
        &mut self,
        dm_m: &[f64],
        bgr: Option<&[u8]>,
        h: usize,
        w: usize,
        k: &[f64; 9],
        t_cb: &[f64; 16],
        self_mask: Option<&[bool]>,
        max_qd_rad_s: Option<f64>,
    ) -> (&'static str, f64, usize, usize, f64) {
        let t0 = std::time::Instant::now();
        if let Some(qd) = max_qd_rad_s {
            if qd.is_finite() && qd > self.skip_qd_rad_s {
                self.n_skipped_fast += 1;
                let (nc_occ, nc_free) = self.count_occ_free();
                return ("skipped", 0.0, nc_occ, nc_free, t0.elapsed().as_secs_f64() * 1000.0);
            }
        }
        let (mode, weight) = match max_qd_rad_s {
            Some(qd) if qd.is_finite() && qd > self.still_qd_rad_s => {
                ("moving", self.moving_weight_scale)
            }
            _ => ("still", 1.0),
        };
        let d_occ = ((self.l_occ as f64) * weight).round_ties_even() as i32;
        let d_free = ((self.l_free as f64) * weight).round_ties_even() as i32;
        self.seq = self.seq.saturating_add(1);
        let cur_seq = self.seq;

        let n_px = h * w;
        let mut valid_img = vec![false; n_px];
        for i in 0..n_px {
            let sm_i = self_mask.map(|m| m[i]).unwrap_or(false);
            let d = dm_m[i];
            valid_img[i] = d.is_finite() && d >= self.min_depth_m && d <= self.max_depth_m && !sm_i;
        }

        let (r00, r01, r02) = (t_cb[0], t_cb[1], t_cb[2]);
        let (r10, r11, r12) = (t_cb[4], t_cb[5], t_cb[6]);
        let (r20, r21, r22) = (t_cb[8], t_cb[9], t_cb[10]);
        let (tx, ty, tz) = (t_cb[3], t_cb[7], t_cb[11]);
        let fx = k[0];
        let fy = k[4];
        let cx = k[2];
        let cy = k[5];
        let tau = 0.5 * self.vs;
        let no_carve = self.no_carve_band_m;
        let nx = self.nx;
        let ny = self.ny;
        let nz = self.nz;
        let vs = self.vs;
        let [x0, y0, z0] = self.origin;
        let l_min = self.l_min;
        let l_max = self.l_max;
        let occ_thresh = self.occ_thresh;
        let free_thresh = self.free_thresh;

        let mut hit_this_frame = vec![false; self.total];
        let mut shadow_this_frame = vec![false; self.total];

        let ny_nz = ny * nz;
        let log_odds = &mut self.log_odds;
        let rgb = &mut self.rgb;
        let last_seen = &mut self.last_seen_seq;
        pool().install(|| {
            log_odds
                .par_chunks_mut(ny_nz)
                .zip(rgb.par_chunks_mut(ny_nz * 3))
                .zip(last_seen.par_chunks_mut(ny_nz))
                .zip(hit_this_frame.par_chunks_mut(ny_nz))
                .zip(shadow_this_frame.par_chunks_mut(ny_nz))
                .enumerate()
                .for_each(
                    |(ix, ((((lo_sl, rgb_sl), seq_sl), hit_sl), shd_sl))| {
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
                                if !valid_img[pix] {
                                    continue;
                                }
                                let dz = zc - dm_m[pix];
                                let loc = iy * nz + iz;
                                if dz.abs() <= tau {
                                    hit_sl[loc] = true;
                                    let nl = (lo_sl[loc] as i32 + d_occ).clamp(l_min, l_max) as i8;
                                    lo_sl[loc] = nl;
                                    seq_sl[loc] = cur_seq;
                                    if let Some(b_arr) = bgr {
                                        let p3 = pix * 3;
                                        rgb_sl[loc * 3] = b_arr[p3 + 2];
                                        rgb_sl[loc * 3 + 1] = b_arr[p3 + 1];
                                        rgb_sl[loc * 3 + 2] = b_arr[p3];
                                    }
                                } else if dz < -no_carve {
                                    let nl = (lo_sl[loc] as i32 - d_free).clamp(l_min, l_max) as i8;
                                    lo_sl[loc] = nl;
                                    seq_sl[loc] = cur_seq;
                                } else if dz > tau {
                                    shd_sl[loc] = true;
                                }
                            }
                        }
                    },
                );
        });

        // Deterministic forward-splat for oblique hit pixels not yet hit this frame
        for v in 0..h {
            let vf = v as f64;
            for u in 0..w {
                let pix = v * w + u;
                if !valid_img[pix] {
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
                    let idx = (ix as usize * ny + iy as usize) * nz + iz as usize;
                    if !hit_this_frame[idx] {
                        hit_this_frame[idx] = true;
                        let nl = (self.log_odds[idx] as i32 + d_occ).clamp(l_min, l_max) as i8;
                        self.log_odds[idx] = nl;
                        self.last_seen_seq[idx] = cur_seq;
                        if let Some(b_arr) = bgr {
                            let p3 = pix * 3;
                            self.rgb[idx * 3] = b_arr[p3 + 2];
                            self.rgb[idx * 3 + 1] = b_arr[p3 + 1];
                            self.rgb[idx * 3 + 2] = b_arr[p3];
                        }
                    }
                }
            }
        }

        let mut occ_changed = false;
        let mut nc_occ = 0usize;
        let mut nc_free = 0usize;
        for i in 0..self.total {
            let was_occ = self.state[i] == TRISTATE_OCC;
            let lo = self.log_odds[i] as i32;
            let ns = if lo >= occ_thresh {
                TRISTATE_OCC
            } else if lo <= free_thresh {
                TRISTATE_FREE
            } else if self.state[i] == TRISTATE_UNKNOWN_UNSEEN && shadow_this_frame[i] {
                TRISTATE_UNKNOWN_SHADOW
            } else {
                self.state[i]
            };
            self.state[i] = ns;
            let is_occ = ns == TRISTATE_OCC;
            if is_occ != was_occ {
                occ_changed = true;
            }
            if is_occ {
                nc_occ += 1;
            } else if ns == TRISTATE_FREE {
                nc_free += 1;
            }
        }
        if occ_changed {
            self.dirty_edt = true;
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.last_integrate_ms = ms;
        (mode, weight, nc_occ, nc_free, ms)
    }

    fn count_occ_free(&self) -> (usize, usize) {
        let mut o = 0usize;
        let mut f = 0usize;
        for &s in &self.state {
            if s == TRISTATE_OCC {
                o += 1;
            } else if s == TRISTATE_FREE {
                f += 1;
            }
        }
        (o, f)
    }

    fn ensure_edt(&mut self) {
        if !self.dirty_edt {
            return;
        }
        let t0 = std::time::Instant::now();
        let occ_bool: Vec<bool> = self.state.iter().map(|&s| s == TRISTATE_OCC).collect();
        if occ_bool.iter().any(|&b| b) {
            let edt = edt_3d(&occ_bool, self.nx, self.ny, self.nz);
            let vs = self.vs;
            let inf_thr = self.inflation_m + 1e-12;
            for i in 0..self.total {
                let d_m = edt[i] * vs;
                self.esdf_m[i] = d_m as f32;
                self.occ_inflated[i] = d_m <= inf_thr;
            }
        } else {
            self.esdf_m.fill(1.0);
            self.occ_inflated.fill(false);
        }
        self.dirty_edt = false;
        self.last_edt_ms = t0.elapsed().as_secs_f64() * 1000.0;
    }

    fn apply_obb(&mut self, r: &[f64; 9], center: [f64; 3], size_m: [f64; 3], stamp: bool, rgb_fill: [u8; 3]) {
        let tol = [
            size_m[0] * 0.5 + 0.5 * self.vs,
            size_m[1] * 0.5 + 0.5 * self.vs,
            size_m[2] * 0.5 + 0.5 * self.vs,
        ];
        let mut lo = [0isize; 3];
        let mut hi = [0isize; 3];
        let dims = [self.nx as isize, self.ny as isize, self.nz as isize];
        for d in 0..3 {
            let wh = r[d * 3].abs() * tol[0] + r[d * 3 + 1].abs() * tol[1] + r[d * 3 + 2].abs() * tol[2];
            let lo_f = (center[d] - wh - self.origin[d]) / self.vs - 0.5;
            let hi_f = (center[d] + wh - self.origin[d]) / self.vs - 0.5;
            lo[d] = ((lo_f - 1e-9).ceil() as isize).max(0);
            hi[d] = ((hi_f + 1e-9).floor() as isize).min(dims[d] - 1);
            if hi[d] < lo[d] {
                return;
            }
        }
        let mut changed = false;
        for ii in lo[0]..=hi[0] {
            let dx = self.origin[0] + (ii as f64 + 0.5) * self.vs - center[0];
            for jj in lo[1]..=hi[1] {
                let dy = self.origin[1] + (jj as f64 + 0.5) * self.vs - center[1];
                for kk in lo[2]..=hi[2] {
                    let dz = self.origin[2] + (kk as f64 + 0.5) * self.vs - center[2];
                    let lx = dx * r[0] + dy * r[3] + dz * r[6];
                    let ly = dx * r[1] + dy * r[4] + dz * r[7];
                    let lz = dx * r[2] + dy * r[5] + dz * r[8];
                    if lx.abs() <= tol[0] + 1e-12
                        && ly.abs() <= tol[1] + 1e-12
                        && lz.abs() <= tol[2] + 1e-12
                    {
                        let idx = (ii as usize * self.ny + jj as usize) * self.nz + kk as usize;
                        if stamp {
                            self.log_odds[idx] = self.l_max as i8;
                            self.state[idx] = TRISTATE_OCC;
                            self.rgb[idx * 3] = rgb_fill[0];
                            self.rgb[idx * 3 + 1] = rgb_fill[1];
                            self.rgb[idx * 3 + 2] = rgb_fill[2];
                            self.last_seen_seq[idx] = self.seq;
                        } else {
                            self.log_odds[idx] = self.l_min as i8;
                            self.state[idx] = TRISTATE_FREE;
                            self.last_seen_seq[idx] = self.seq;
                        }
                        changed = true;
                    }
                }
            }
        }
        if changed {
            self.dirty_edt = true;
        }
    }
}

#[pymethods]
impl PersistentWorldMapCore {
    #[allow(clippy::too_many_arguments)]
    #[new]
    #[pyo3(signature = (
        ws_x, ws_y, ws_z, voxel_size_m=0.008,
        min_depth_m=0.14, max_depth_m=0.95,
        l_occ=24, l_free=18, l_min=-100, l_max=100, occ_thresh=20, free_thresh=-15,
        no_carve_band_m=0.016, still_qd_rad_s=0.04, skip_qd_rad_s=0.80,
        moving_weight_scale=0.35, inflation_m=0.014, memory_tint_scale=0.55,
        max_render_voxels=24000
    ))]
    fn new(
        ws_x: (f64, f64),
        ws_y: (f64, f64),
        ws_z: (f64, f64),
        voxel_size_m: f64,
        min_depth_m: f64,
        max_depth_m: f64,
        l_occ: i32,
        l_free: i32,
        l_min: i32,
        l_max: i32,
        occ_thresh: i32,
        free_thresh: i32,
        no_carve_band_m: f64,
        still_qd_rad_s: f64,
        skip_qd_rad_s: f64,
        moving_weight_scale: f64,
        inflation_m: f64,
        memory_tint_scale: f64,
        max_render_voxels: usize,
    ) -> PyResult<Self> {
        validate_bounds(ws_x, "workspace_x_m")?;
        validate_bounds(ws_y, "workspace_y_m")?;
        validate_bounds(ws_z, "workspace_z_m")?;
        if !voxel_size_m.is_finite() || voxel_size_m <= 0.0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "voxel_size_m must be finite and > 0",
            ));
        }
        if !min_depth_m.is_finite() || !max_depth_m.is_finite() || !(min_depth_m > 0.0 && max_depth_m > min_depth_m) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "min_depth_m/max_depth_m invalid",
            ));
        }
        if !no_carve_band_m.is_finite() || no_carve_band_m < 0.0 {
            return Err(pyo3::exceptions::PyValueError::new_err("no_carve_band_m invalid"));
        }
        if !inflation_m.is_finite() || inflation_m < 0.0 {
            return Err(pyo3::exceptions::PyValueError::new_err("inflation_m invalid"));
        }
        if !(-127..0).contains(&l_min) || !(1..=127).contains(&l_max) || l_occ <= 0 || l_free <= 0 {
            return Err(pyo3::exceptions::PyValueError::new_err("log-odds params out of i8 bounds"));
        }
        let nx = (((ws_x.1 - ws_x.0) / voxel_size_m).ceil() as usize).max(1);
        let ny = (((ws_y.1 - ws_y.0) / voxel_size_m).ceil() as usize).max(1);
        let nz = (((ws_z.1 - ws_z.0) / voxel_size_m).ceil() as usize).max(1);
        let total = nx * ny * nz;
        Ok(Self {
            nx,
            ny,
            nz,
            total,
            vs: voxel_size_m,
            origin: [ws_x.0, ws_y.0, ws_z.0],
            min_depth_m,
            max_depth_m,
            l_occ,
            l_free,
            l_min,
            l_max,
            occ_thresh,
            free_thresh,
            no_carve_band_m,
            still_qd_rad_s,
            skip_qd_rad_s,
            moving_weight_scale,
            inflation_m,
            memory_tint_scale,
            max_render_voxels: max_render_voxels.max(100),
            log_odds: vec![0i8; total],
            state: vec![TRISTATE_UNKNOWN_UNSEEN; total],
            rgb: vec![0u8; total * 3],
            last_seen_seq: vec![0u32; total],
            occ_inflated: vec![false; total],
            esdf_m: vec![1.0f32; total],
            dirty_edt: false,
            seq: 0,
            n_skipped_fast: 0,
            last_integrate_ms: 0.0,
            last_edt_ms: 0.0,
        })
    }

    #[pyo3(signature = (depth_mm, color_bgr, k, t_cam2base_raw, self_mask=None, max_qd_rad_s=None))]
    fn integrate_frame(
        &mut self,
        py: Python<'_>,
        depth_mm: PyReadonlyArray2<'_, f64>,
        color_bgr: Option<PyReadonlyArray3<'_, u8>>,
        k: PyReadonlyArray2<'_, f64>,
        t_cam2base_raw: PyReadonlyArray2<'_, f64>,
        self_mask: Option<PyReadonlyArray2<'_, bool>>,
        max_qd_rad_s: Option<f64>,
    ) -> PyResult<Py<PyDict>> {
        let dm_a = depth_mm.as_array();
        let (h, w) = (dm_a.shape()[0], dm_a.shape()[1]);
        if h == 0 || w == 0 {
            return Err(pyo3::exceptions::PyValueError::new_err("depth_mm must be non-empty"));
        }
        let dm_std = dm_a.as_standard_layout();
        let dm_m: Vec<f64> = dm_std.iter().map(|&v| v * 0.001).collect();
        let (k_vec, t_arr) = extract_k_t(k, t_cam2base_raw)?;
        let mut k9 = [0f64; 9];
        k9.copy_from_slice(&k_vec);

        let bgr_vec: Option<Vec<u8>> = match &color_bgr {
            Some(c) => {
                let ca = c.as_array();
                if ca.shape() != [h, w, 3] {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "color_bgr shape must match depth_mm (H, W, 3)",
                    ));
                }
                let cs = ca.as_standard_layout();
                Some(cs.iter().copied().collect())
            }
            None => None,
        };
        let sm_vec: Option<Vec<bool>> = match &self_mask {
            Some(a) => {
                let s = a.as_array();
                if s.shape() != [h, w] {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "self_mask shape must match depth_mm",
                    ));
                }
                let ss = s.as_standard_layout();
                Some(ss.iter().copied().collect())
            }
            None => None,
        };

        let (mode, weight, nc_occ, nc_free, ms) = py.detach(|| {
            self.integrate_core(
                &dm_m,
                bgr_vec.as_deref(),
                h,
                w,
                &k9,
                &t_arr,
                sm_vec.as_deref(),
                max_qd_rad_s,
            )
        });
        let out = PyDict::new(py);
        out.set_item("mode", mode)?;
        out.set_item("weight", weight)?;
        out.set_item("seq", self.seq)?;
        out.set_item("n_occ_cells", nc_occ)?;
        out.set_item("n_free_cells", nc_free)?;
        out.set_item("n_skipped_fast", self.n_skipped_fast)?;
        out.set_item("integrate_ms", ms)?;
        Ok(out.into())
    }

    fn carve_obb(
        &mut self,
        r_mat: PyReadonlyArray2<'_, f64>,
        center: (f64, f64, f64),
        size_m: (f64, f64, f64),
    ) -> PyResult<()> {
        let ra = r_mat.as_array();
        if ra.shape() != [3, 3] {
            return Err(pyo3::exceptions::PyValueError::new_err("r_mat must have shape (3, 3)"));
        }
        let rs = ra.as_standard_layout();
        let mut r9 = [0f64; 9];
        r9.copy_from_slice(rs.as_slice().unwrap());
        let ctr = validate_vec3_finite(center, "center")?;
        let sz = validate_vec3_finite(size_m, "size_m")?;
        self.apply_obb(&r9, ctr, sz, false, [0, 0, 0]);
        Ok(())
    }

    #[pyo3(signature = (r_mat, center, size_m, rgb=(220, 140, 40)))]
    fn stamp_obb(
        &mut self,
        r_mat: PyReadonlyArray2<'_, f64>,
        center: (f64, f64, f64),
        size_m: (f64, f64, f64),
        rgb: (u8, u8, u8),
    ) -> PyResult<()> {
        let ra = r_mat.as_array();
        if ra.shape() != [3, 3] {
            return Err(pyo3::exceptions::PyValueError::new_err("r_mat must have shape (3, 3)"));
        }
        let rs = ra.as_standard_layout();
        let mut r9 = [0f64; 9];
        r9.copy_from_slice(rs.as_slice().unwrap());
        let ctr = validate_vec3_finite(center, "center")?;
        let sz = validate_vec3_finite(size_m, "size_m")?;
        self.apply_obb(&r9, ctr, sz, true, [rgb.0, rgb.1, rgb.2]);
        Ok(())
    }

    fn mark_stale_box(&mut self, lo_xyz: (f64, f64, f64), hi_xyz: (f64, f64, f64)) -> PyResult<usize> {
        let lo = validate_vec3_finite(lo_xyz, "lo_xyz")?;
        let hi = validate_vec3_finite(hi_xyz, "hi_xyz")?;
        let mut marked = 0usize;
        let mut occ_changed = false;
        for ix in 0..self.nx {
            let wx = self.origin[0] + (ix as f64 + 0.5) * self.vs;
            if wx < lo[0] || wx > hi[0] {
                continue;
            }
            for iy in 0..self.ny {
                let wy = self.origin[1] + (iy as f64 + 0.5) * self.vs;
                if wy < lo[1] || wy > hi[1] {
                    continue;
                }
                for iz in 0..self.nz {
                    let wz = self.origin[2] + (iz as f64 + 0.5) * self.vs;
                    if wz < lo[2] || wz > hi[2] {
                        continue;
                    }
                    let idx = (ix * self.ny + iy) * self.nz + iz;
                    if self.state[idx] == TRISTATE_OCC || self.state[idx] == TRISTATE_FREE {
                        if self.state[idx] == TRISTATE_OCC {
                            occ_changed = true;
                        }
                        self.state[idx] = TRISTATE_STALE;
                        self.log_odds[idx] = 0;
                        marked += 1;
                    }
                }
            }
        }
        if occ_changed {
            self.dirty_edt = true;
        }
        Ok(marked)
    }

    #[pyo3(signature = (r_mats, centers, sizes, use_inflated=true))]
    fn query_obb_batch(
        &mut self,
        py: Python<'_>,
        r_mats: PyReadonlyArray3<'_, f64>,
        centers: PyReadonlyArray2<'_, f64>,
        sizes: PyReadonlyArray2<'_, f64>,
        use_inflated: bool,
    ) -> PyResult<Py<PyArray2<i64>>> {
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

        let rows: Vec<[i64; 6]> = py.detach(|| {
            self.ensure_edt();
            let q_grid: Vec<u8> = if use_inflated {
                (0..self.total)
                    .map(|i| {
                        if self.occ_inflated[i] {
                            TRISTATE_OCC
                        } else {
                            self.state[i]
                        }
                    })
                    .collect()
            } else {
                self.state.clone()
            };
            let shape = [self.nx, self.ny, self.nz];
            let origin = self.origin;
            let vs = self.vs;
            pool().install(|| {
                (0..n)
                    .into_par_iter()
                    .map(|i| {
                        let mut rm = [0f64; 9];
                        rm.copy_from_slice(&r_vec[i * 9..(i + 1) * 9]);
                        let ctr = [c_vec[i * 3], c_vec[i * 3 + 1], c_vec[i * 3 + 2]];
                        let sz = [s_vec[i * 3], s_vec[i * 3 + 1], s_vec[i * 3 + 2]];
                        obb_single_counts(&q_grid, shape, origin, vs, &rm, ctr, sz)
                    })
                    .collect()
            })
        });
        let flat: Vec<i64> = rows.into_iter().flat_map(|r| r.into_iter()).collect();
        let a2 = Array2::from_shape_vec((n, 6), flat)
            .map_err(|_| pyo3::exceptions::PyValueError::new_err("obb counts reshape failed"))?;
        Ok(PyArray2::from_owned_array(py, a2).unbind())
    }

    #[pyo3(signature = (esdf_slice_z_m=0.060, t_level=None, min_height_m=0.009))]
    fn export_display(
        &mut self,
        py: Python<'_>,
        esdf_slice_z_m: f64,
        t_level: Option<PyReadonlyArray2<'_, f64>>,
        min_height_m: f64,
    ) -> PyResult<Py<PyDict>> {
        if !esdf_slice_z_m.is_finite() || !min_height_m.is_finite() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "esdf_slice_z_m and min_height_m must be finite",
            ));
        }
        let tl: Option<[f64; 16]> = match &t_level {
            Some(a) => {
                let ta = a.as_array();
                if ta.shape() != [4, 4] {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "t_level must have shape (4, 4)",
                    ));
                }
                let ts = ta.as_standard_layout();
                let mut arr = [0f64; 16];
                arr.copy_from_slice(ts.as_slice().unwrap());
                if !arr.iter().all(|v| v.is_finite()) {
                    return Err(pyo3::exceptions::PyValueError::new_err("t_level must be finite"));
                }
                Some(arr)
            }
            None => None,
        };

        let (occ_xyzrgb, unk_xyz, esdf_slice, slice_z_actual) = py.detach(|| {
            self.ensure_edt();
            let [x0, y0, z0] = self.origin;
            let vs = self.vs;
            let nx = self.nx;
            let ny = self.ny;
            let nz = self.nz;
            let cur_seq = self.seq;
            let tint = self.memory_tint_scale as f32;

            let mut occ_idx = Vec::new();
            let mut unk_idx = Vec::new();
            for i in 0..self.total {
                let iz = i % nz;
                let wz = z0 + (iz as f64 + 0.5) * vs;
                if self.state[i] == TRISTATE_OCC && wz >= min_height_m {
                    occ_idx.push(i);
                } else if self.state[i] == TRISTATE_UNKNOWN_SHADOW {
                    unk_idx.push(i);
                }
            }
            if occ_idx.len() > self.max_render_voxels {
                let step = (occ_idx.len() / self.max_render_voxels).max(1);
                occ_idx = occ_idx.into_iter().step_by(step).collect();
            }
            if unk_idx.len() > 35000 {
                let step = (unk_idx.len() / 35000).max(1);
                unk_idx = unk_idx.into_iter().step_by(step).collect();
            }

            let tx_pt = |wx: f64, wy: f64, wz: f64| -> [f32; 3] {
                if let Some(m) = tl {
                    [
                        (m[0] * wx + m[1] * wy + m[2] * wz + m[3]) as f32,
                        (m[4] * wx + m[5] * wy + m[6] * wz + m[7]) as f32,
                        (m[8] * wx + m[9] * wy + m[10] * wz + m[11]) as f32,
                    ]
                } else {
                    [wx as f32, wy as f32, wz as f32]
                }
            };

            let mut occ_flat = Vec::with_capacity(occ_idx.len() * 6);
            for &i in &occ_idx {
                let iz = i % nz;
                let iy = (i / nz) % ny;
                let ix = i / (ny * nz);
                let p = tx_pt(
                    x0 + (ix as f64 + 0.5) * vs,
                    y0 + (iy as f64 + 0.5) * vs,
                    z0 + (iz as f64 + 0.5) * vs,
                );
                let mut r = (self.rgb[i * 3] as f32) * (1.0 / 255.0);
                let mut g = (self.rgb[i * 3 + 1] as f32) * (1.0 / 255.0);
                let mut b = (self.rgb[i * 3 + 2] as f32) * (1.0 / 255.0);
                if self.last_seen_seq[i] < cur_seq {
                    r = (r * tint * 0.85).clamp(0.0, 1.0);
                    g = (g * tint * 0.95).clamp(0.0, 1.0);
                    b = (b * tint + 0.14).clamp(0.0, 1.0);
                }
                occ_flat.extend_from_slice(&[p[0], p[1], p[2], r, g, b]);
            }

            let mut unk_flat = Vec::with_capacity(unk_idx.len() * 3);
            for &i in &unk_idx {
                let iz = i % nz;
                let iy = (i / nz) % ny;
                let ix = i / (ny * nz);
                let p = tx_pt(
                    x0 + (ix as f64 + 0.5) * vs,
                    y0 + (iy as f64 + 0.5) * vs,
                    z0 + (iz as f64 + 0.5) * vs,
                );
                unk_flat.extend_from_slice(&p);
            }

            let iz_slice = (((esdf_slice_z_m - z0) / vs - 0.5).round_ties_even() as i64)
                .clamp(0, nz as i64 - 1) as usize;
            let slice_z_actual = z0 + (iz_slice as f64 + 0.5) * vs;
            let mut slice_flat = vec![0.0f32; nx * ny];
            for x in 0..nx {
                for y in 0..ny {
                    slice_flat[x * ny + y] = self.esdf_m[(x * ny + y) * nz + iz_slice];
                }
            }
            (occ_flat, unk_flat, slice_flat, slice_z_actual)
        });

        let out = PyDict::new(py);
        let n_occ_pts = occ_xyzrgb.len() / 6;
        let occ_arr = Array2::from_shape_vec((n_occ_pts, 6), occ_xyzrgb)
            .map_err(|_| pyo3::exceptions::PyValueError::new_err("occ reshape failed"))?;
        let n_unk_pts = unk_xyz.len() / 3;
        let unk_arr = Array2::from_shape_vec((n_unk_pts, 3), unk_xyz)
            .map_err(|_| pyo3::exceptions::PyValueError::new_err("unk reshape failed"))?;
        let esdf_arr = Array2::from_shape_vec((self.nx, self.ny), esdf_slice)
            .map_err(|_| pyo3::exceptions::PyValueError::new_err("esdf reshape failed"))?;
        out.set_item("occ_xyzrgb", PyArray2::from_owned_array(py, occ_arr))?;
        out.set_item("unk_xyz", PyArray2::from_owned_array(py, unk_arr))?;
        out.set_item("esdf_slice", PyArray2::from_owned_array(py, esdf_arr))?;
        out.set_item("esdf_slice_z_m", slice_z_actual)?;
        Ok(out.into())
    }

    fn reset(&mut self) {
        self.log_odds.fill(0);
        self.state.fill(TRISTATE_UNKNOWN_UNSEEN);
        self.rgb.fill(0);
        self.last_seen_seq.fill(0);
        self.occ_inflated.fill(false);
        self.esdf_m.fill(1.0);
        self.dirty_edt = false;
        self.seq = 0;
        self.n_skipped_fast = 0;
    }

    fn stats(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let (mut unseen, mut free, mut occ, mut shadow, mut stale) = (0usize, 0usize, 0usize, 0usize, 0usize);
        for &s in &self.state {
            match s {
                TRISTATE_UNKNOWN_UNSEEN => unseen += 1,
                TRISTATE_FREE => free += 1,
                TRISTATE_OCC => occ += 1,
                TRISTATE_UNKNOWN_SHADOW => shadow += 1,
                TRISTATE_STALE => stale += 1,
                _ => {}
            }
        }
        let d = PyDict::new(py);
        d.set_item("backend", "rust")?;
        d.set_item("seq", self.seq)?;
        d.set_item("shape", vec![self.nx, self.ny, self.nz])?;
        d.set_item("voxels", self.total)?;
        d.set_item("unseen", unseen)?;
        d.set_item("free", free)?;
        d.set_item("occ", occ)?;
        d.set_item("shadow", shadow)?;
        d.set_item("stale", stale)?;
        d.set_item("n_skipped_fast", self.n_skipped_fast)?;
        d.set_item("dirty_edt", self.dirty_edt)?;
        d.set_item("last_integrate_ms", self.last_integrate_ms)?;
        d.set_item("last_edt_ms", self.last_edt_ms)?;
        Ok(d.into())
    }

    fn snapshot_arrays(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let d = PyDict::new(py);
        d.set_item("log_odds", PyArray1::from_vec(py, self.log_odds.clone()))?;
        d.set_item("state", PyArray1::from_vec(py, self.state.clone()))?;
        d.set_item("last_seen_seq", PyArray1::from_vec(py, self.last_seen_seq.clone()))?;
        d.set_item("shape", vec![self.nx, self.ny, self.nz])?;
        Ok(d.into())
    }
}

#[cfg(test)]
mod live_map_tests {
    use super::*;

    fn make_cam() -> ([f64; 9], [f64; 16]) {
        let k = [8.0, 0.0, 4.0, 0.0, 8.0, 4.0, 0.0, 0.0, 1.0];
        let t = [
            1.0, 0.0, 0.0, 0.40,
            0.0, -1.0, 0.0, 0.0,
            0.0, 0.0, -1.0, 0.50,
            0.0, 0.0, 0.0, 1.0,
        ];
        (k, t)
    }

    fn make_map(no_carve_band_m: f64) -> PersistentWorldMapCore {
        PersistentWorldMapCore::new(
            (0.36, 0.44),
            (-0.04, 0.04),
            (0.0, 0.24),
            0.02,
            0.14,
            0.95,
            24,
            18,
            -100,
            100,
            20,
            -15,
            no_carve_band_m,
            0.04,
            0.80,
            0.35,
            0.02,
            0.55,
            24000,
        )
        .unwrap()
    }

    #[test]
    fn removed_object_ablates_back_to_free() {
        let (k, t) = make_cam();
        let mut mp = make_map(0.03);
        let occ_dm = vec![0.35f64; 64]; // z = 0.50 - 0.35 = 0.15 (voxel z index 7)
        for _ in 0..3 {
            mp.integrate_core(&occ_dm, None, 8, 8, &k, &t, None, Some(0.0));
        }
        let target_idx = (2 * mp.ny + 2) * mp.nz + 7; // z = 0.15
        assert_eq!(mp.state[target_idx], TRISTATE_OCC);
        let empty_dm = vec![0.49f64; 64]; // table floor z = 0.01 -> ray passes z=0.17 cleanly
        for _ in 0..8 {
            mp.integrate_core(&empty_dm, None, 8, 8, &k, &t, None, Some(0.0));
        }
        assert_eq!(mp.state[target_idx], TRISTATE_FREE);
    }

    #[test]
    fn no_carve_band_preserves_thin_wall_under_jitter() {
        let (k, t) = make_cam();
        let mut mp_prot = make_map(0.035);
        let mut mp_bare = make_map(0.010);
        let wall_dm = vec![0.35f64; 64]; // z = 0.15
        for _ in 0..2 {
            mp_prot.integrate_core(&wall_dm, None, 8, 8, &k, &t, None, Some(0.0));
            mp_bare.integrate_core(&wall_dm, None, 8, 8, &k, &t, None, Some(0.0));
        }
        let idx = (2 * mp_prot.ny + 2) * mp_prot.nz + 7; // z = 0.15
        assert_eq!(mp_prot.state[idx], TRISTATE_OCC);
        assert_eq!(mp_bare.state[idx], TRISTATE_OCC);
        // Second view sits +22mm behind (z = 0.128, dz = 0.128 - 0.15 = -0.022)
        let shifted_dm = vec![0.372f64; 64];
        for _ in 0..6 {
            mp_prot.integrate_core(&shifted_dm, None, 8, 8, &k, &t, None, Some(0.0));
            mp_bare.integrate_core(&shifted_dm, None, 8, 8, &k, &t, None, Some(0.0));
        }
        assert_eq!(mp_prot.state[idx], TRISTATE_OCC, "no_carve_band must protect thin wall");
        assert_eq!(mp_bare.state[idx], TRISTATE_FREE, "unprotected map must carve wall");
    }

    #[test]
    fn memory_persists_outside_frustum_and_skips_fast_motion() {
        let (k, t1) = make_cam();
        let mut mp = make_map(0.03);
        let dm = vec![0.35f64; 64];
        mp.integrate_core(&dm, None, 8, 8, &k, &t1, None, Some(0.0));
        let idx = (2 * mp.ny + 2) * mp.nz + 7;
        assert_eq!(mp.state[idx], TRISTATE_OCC);

        // Fast motion is skipped without changing state or seq
        let (mode, w, _, _, _) = mp.integrate_core(&dm, None, 8, 8, &k, &t1, None, Some(1.5));
        assert_eq!(mode, "skipped");
        assert_eq!(w, 0.0);
        assert_eq!(mp.n_skipped_fast, 1);

        // Shift camera far away so previous voxel falls outside frustum
        let t2 = [
            1.0, 0.0, 0.0, 0.90,
            0.0, -1.0, 0.0, 0.0,
            0.0, 0.0, -1.0, 0.50,
            0.0, 0.0, 0.0, 1.0,
        ];
        mp.integrate_core(&dm, None, 8, 8, &k, &t2, None, Some(0.0));
        assert_eq!(mp.state[idx], TRISTATE_OCC);
        assert!(mp.last_seen_seq[idx] < mp.seq);
    }

    #[test]
    fn stamp_carve_obb_and_inflated_edt_consistent() {
        let mut mp = make_map(0.03);
        let eye = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        mp.apply_obb(&eye, [0.40, 0.0, 0.11], [0.02, 0.02, 0.02], true, [220, 140, 40]);
        mp.ensure_edt();
        let idx_infl = (2 * mp.ny + 2) * mp.nz + 6; // adjacent +20mm above
        assert!(mp.occ_inflated[idx_infl]);
        mp.apply_obb(&eye, [0.40, 0.0, 0.11], [0.02, 0.02, 0.02], false, [0, 0, 0]);
        mp.ensure_edt();
        let idx_core = (2 * mp.ny + 2) * mp.nz + 5;
        assert_eq!(mp.state[idx_core], TRISTATE_FREE);
        assert!(!mp.occ_inflated[idx_infl]);
    }
}
