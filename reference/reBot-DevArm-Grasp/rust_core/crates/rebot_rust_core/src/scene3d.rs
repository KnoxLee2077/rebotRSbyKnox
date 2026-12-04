//! scene3d.rs — Rust kernels mirroring utils/scene_3d.py hot paths (task 20261129-03 T1).
//!
//! Parity contract: exact where Python is integer/bool logic; f64 within 1e-9,
//! f32 bit-exact or <=1 ULP. libm calls (cos/sin/hypot/sqrt) match CPython's
//! math module; np.rint -> f64::round_ties_even.

use numpy::{ndarray::Array2, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use rayon::prelude::*;
use std::sync::OnceLock;

pub const ABI_VERSION: u32 = 1;
pub const API_VERSION: &str = "rebot_rust_core/0.3.0";

pub(crate) fn pool() -> &'static rayon::ThreadPool {
    static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let threads = std::env::var("REBOT_RUST_THREADS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(4)
            .clamp(1, 8);
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("rebot-rust-{i}"))
            .build()
            .expect("rayon pool")
    })
}

// ---------------------------------------------------------------------------
// neighbor_support_filter — 8-neighbour depth-support remove mask (f32 exact)
// ---------------------------------------------------------------------------

pub fn neighbor_support_filter_core(
    mm: &[f32],
    valid: &[bool],
    h: usize,
    w: usize,
    tol_mm: f64,
    rel_tol: f64,
    min_count: i64,
) -> Vec<bool> {
    let n = h * w;
    let mut out = vec![false; n];
    if n == 0 || !valid.iter().any(|v| *v) {
        return out;
    }
    let tol_mm32 = tol_mm as f32;
    let rel32 = rel_tol as f32;
    let mut tol = vec![0f32; n];
    for i in 0..n {
        let z = if valid[i] && mm[i].is_finite() { mm[i] } else { 0.0 };
        tol[i] = tol_mm32.max(rel32 * z);
    }
    let min_c = min_count as u32;
    let rows: Vec<Vec<bool>> = pool().install(|| {
        (0..h)
            .into_par_iter()
            .map(|y| {
                let mut row = vec![false; w];
                for x in 0..w {
                    let idx = y * w + x;
                    if !valid[idx] {
                        continue;
                    }
                    let zc = mm[idx];
                    let mut agree: u32 = 0;
                    for dy in -1i64..=1 {
                        for dx in -1i64..=1 {
                            if dy == 0 && dx == 0 {
                                continue;
                            }
                            let ny = y as i64 + dy;
                            let nx = x as i64 + dx;
                            if ny < 0 || ny >= h as i64 || nx < 0 || nx >= w as i64 {
                                continue;
                            }
                            let ni = ny as usize * w + nx as usize;
                            if valid[ni] && mm[ni].is_finite() {
                                let d = (mm[ni] - zc).abs();
                                if d <= tol[idx] {
                                    agree += 1;
                                }
                            }
                        }
                    }
                    row[x] = agree < min_c;
                }
                row
            })
            .collect()
    });
    for (y, row) in rows.iter().enumerate() {
        out[y * w..(y + 1) * w].copy_from_slice(row);
    }
    out
}

pub(crate) fn extract_k_t(
    k: PyReadonlyArray2<'_, f64>,
    t: PyReadonlyArray2<'_, f64>,
) -> PyResult<(Vec<f64>, [f64; 16])> {
    let ka = k.as_array();
    if ka.shape() != [3, 3] {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "K must have shape (3, 3)",
        ));
    }
    let k_std = ka.as_standard_layout();
    let k_s: Vec<f64> = k_std.iter().copied().collect();
    if !k_s.iter().all(|v| v.is_finite()) || k_s[0].abs() <= 1e-12 || k_s[4].abs() <= 1e-12 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "K must be finite with non-zero fx/fy",
        ));
    }
    let ta = t.as_array();
    if ta.shape() != [4, 4] {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "T must have shape (4, 4)",
        ));
    }
    let t_std = ta.as_standard_layout();
    let t_s: Vec<f64> = t_std.iter().copied().collect();
    let t_s = t_s.as_slice();
    if !t_s.iter().all(|v| v.is_finite()) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "T must be finite",
        ));
    }
    let mut t4 = [0f64; 16];
    t4.copy_from_slice(&t_s[..16]);
    Ok((k_s, t4))
}

pub(crate) fn validate_bounds(b: (f64, f64), name: &str) -> PyResult<()> {
    if !b.0.is_finite() || !b.1.is_finite() || b.1 <= b.0 {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "{name} must be finite with lo < hi"
        )));
    }
    Ok(())
}

#[pyfunction]
#[pyo3(signature = (mm, valid, tol_mm=12.0, rel_tol=0.025, min_count=3))]
pub(crate) fn neighbor_support_filter(
    py: Python<'_>,
    mm: PyReadonlyArray2<'_, f32>,
    valid: PyReadonlyArray2<'_, bool>,
    tol_mm: f64,
    rel_tol: f64,
    min_count: i64,
) -> PyResult<Py<PyArray1<bool>>> {
    if !tol_mm.is_finite() || tol_mm < 0.0 || !rel_tol.is_finite() || rel_tol < 0.0 || min_count < 0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "tol_mm, rel_tol, and min_count must be finite and >= 0",
        ));
    }
    let (h, w) = {
        let s = mm.shape();
        (s[0], s[1])
    };
    let mm_a = mm.as_array();
    let mm_std = mm_a.as_standard_layout();
    let mm_v: Vec<f32> = mm_std.iter().copied().collect();
    let va = valid.as_array();
    let (vh, vw) = (va.shape()[0], va.shape()[1]);
    if vh != h || vw != w {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "valid shape must match mm",
        ));
    }
    let va_std = va.as_standard_layout();
    let valid_v: Vec<bool> = va_std.iter().copied().collect();
    let out = py.detach(|| {
        neighbor_support_filter_core(&mm_v, &valid_v, h, w, tol_mm, rel_tol, min_count)
    });
    Ok(PyArray1::from_vec(py, out).into())
}

// ---------------------------------------------------------------------------
// TemporalMedian — ring buffer of nan-filled f32 frames + per-pixel median
// ---------------------------------------------------------------------------

#[pyclass(name = "TemporalMedian")]
pub(crate) struct TemporalMedian {
    window: usize,
    cap: usize,
    min_mm: f64,
    max_mm: f64,
    h: usize,
    w: usize,
    buf: Vec<f32>,
    head: usize,
    count: usize,
}

#[pymethods]
impl TemporalMedian {
    #[new]
    #[pyo3(signature = (window, min_depth_m, max_depth_m))]
    fn new(window: usize, min_depth_m: f64, max_depth_m: f64) -> PyResult<Self> {
        if window == 0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "window must be >= 1",
            ));
        }
        if !min_depth_m.is_finite() || !max_depth_m.is_finite() || max_depth_m <= min_depth_m {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "min_depth_m < max_depth_m must be finite",
            ));
        }
        let cap = window.clamp(1, 15);
        Ok(TemporalMedian {
            window: cap,
            cap,
            min_mm: min_depth_m * 1000.0,
            max_mm: max_depth_m * 1000.0,
            h: 0,
            w: 0,
            buf: Vec::new(),
            head: 0,
            count: 0,
        })
    }

    fn reset(&mut self) {
        self.h = 0;
        self.w = 0;
        self.buf.clear();
        self.head = 0;
        self.count = 0;
    }

    #[getter]
    fn count(&self) -> usize {
        self.count
    }

    /// Push one raw f32 (h,w) depth frame (mm). Returns (med_mm f32 flat,
    /// valid_med bool flat) for the temporal branch of DepthTemporalDenoiser.
    fn push(&mut self, py: Python<'_>, mm: PyReadonlyArray2<'_, f32>)
        -> PyResult<(Py<PyArray1<f32>>, Py<PyArray1<bool>>)>
    {
        let s = mm.shape();
        let (h, w) = (s[0], s[1]);
        let mm_a = mm.as_array();
        let mm_std = mm_a.as_standard_layout();
        let src: Vec<f32> = mm_std.iter().copied().collect();
        if self.h == 0 {
            let total = self
                .cap
                .checked_mul(h)
                .and_then(|n| n.checked_mul(w))
                .ok_or_else(|| {
                    pyo3::exceptions::PyValueError::new_err("TemporalMedian buffer overflow")
                })?;
            self.h = h;
            self.w = w;
            self.buf = vec![f32::NAN; total];
        } else if self.h != h || self.w != w {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "TemporalMedian shape changed; call reset() first",
            ));
        }
        let cap = self.cap;
        let window = self.window;
        let min_mm = self.min_mm;
        let max_mm = self.max_mm;
        let head = &mut self.head;
        let count = &mut self.count;
        let buf = &mut self.buf;
        let (med, valid) = py.detach(|| {
            temporal_push_core(buf, head, count, cap, window, min_mm, max_mm, &src, h, w)
        });
        Ok((
            PyArray1::from_vec(py, med).into(),
            PyArray1::from_vec(py, valid).into(),
        ))
    }
}

fn temporal_push_core(
    buf: &mut [f32],
    head: &mut usize,
    count: &mut usize,
    cap: usize,
    _window: usize,
    min_mm: f64,
    max_mm: f64,
    mm: &[f32],
    h: usize,
    w: usize,
) -> (Vec<f32>, Vec<bool>) {
    let n = h * w;
    let lo = min_mm as f32;
    let hi = max_mm as f32;
    {
        let frame = &mut buf[*head * n..(*head + 1) * n];
        for i in 0..n {
            let v = mm[i];
            frame[i] = if v.is_finite() && v > lo && v < hi { v } else { f32::NAN };
        }
    }
    *head = (*head + 1) % cap;
    *count = (*count + 1).min(cap);
    let buf_len = *count;
    let mut med = vec![0f32; n];
    let mut valid_med = vec![false; n];

    if buf_len >= 2 {
        let need = ((buf_len + 1) / 2).max(1);
        let first = (*head + cap - buf_len) % cap;
        let res: Vec<(f32, bool)> = pool().install(|| {
            (0..n)
                .into_par_iter()
                .map(|pix| {
                    let mut vals = [0f32; 16];
                    let mut cnt = 0usize;
                    for f in 0..buf_len {
                        let pos = (first + f) % cap;
                        let v = buf[pos * n + pix];
                        if v.is_finite() {
                            vals[cnt] = v;
                            cnt += 1;
                        }
                    }
                    if cnt == 0 || cnt < need {
                        return (0f32, false);
                    }
                    vals[..cnt].sort_unstable_by(|a, b| {
                        a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
                    });
                    let safe_cnt = cnt;
                    let lo_i = (safe_cnt - 1) / 2;
                    let hi_i = safe_cnt / 2;
                    let mv = 0.5f32 * (vals[lo_i] + vals[hi_i]);
                    (mv, true)
                })
                .collect()
        });
        for i in 0..n {
            med[i] = res[i].0;
            valid_med[i] = res[i].1;
        }
        let _ = need;
    } else {
        for i in 0..n {
            let v = mm[i];
            let ok = v.is_finite() && v > lo && v < hi;
            valid_med[i] = ok;
            med[i] = if ok { v } else { 0.0 };
        }
    }
    (med, valid_med)
}

// ---------------------------------------------------------------------------
// backproject_pixels — (N,3) f64 base-frame points (flat out, 3N)
// ---------------------------------------------------------------------------

#[pyfunction]
pub(crate) fn backproject_pixels(
    py: Python<'_>,
    vs: PyReadonlyArray1<'_, f64>,
    us: PyReadonlyArray1<'_, f64>,
    z_m: PyReadonlyArray1<'_, f64>,
    k: PyReadonlyArray2<'_, f64>,
    t_cam2base: PyReadonlyArray2<'_, f64>,
) -> PyResult<Py<PyArray1<f64>>> {
    let vs_a = vs.as_array();
    let vs_std = vs_a.as_standard_layout();
    let vs_v: Vec<f64> = vs_std.iter().copied().collect();
    let us_a = us.as_array();
    let us_std = us_a.as_standard_layout();
    let us_v: Vec<f64> = us_std.iter().copied().collect();
    let z_a = z_m.as_array();
    let z_std = z_a.as_standard_layout();
    let z_v: Vec<f64> = z_std.iter().copied().collect();
    let n = vs_v.len();
    if us_v.len() != n || z_v.len() != n {
        return Err(pyo3::exceptions::PyValueError::new_err("length mismatch"));
    }
    let (k_s, t_s) = extract_k_t(k, t_cam2base)?;
    let fx = k_s[0];
    let fy = k_s[4];
    let cx = k_s[2];
    let cy = k_s[5];
    let r = [
        [t_s[0], t_s[1], t_s[2]],
        [t_s[4], t_s[5], t_s[6]],
        [t_s[8], t_s[9], t_s[10]],
    ];
    let tr = [t_s[3], t_s[7], t_s[11]];
    let out = py.detach(|| {
        let mut pts = vec![0f64; n * 3];
        for i in 0..n {
            let z = z_v[i];
            let px = (us_v[i] - cx) * z / fx;
            let py = (vs_v[i] - cy) * z / fy;
            pts[i * 3] = r[0][0] * px + r[0][1] * py + r[0][2] * z + tr[0];
            pts[i * 3 + 1] = r[1][0] * px + r[1][1] * py + r[1][2] * z + tr[1];
            pts[i * 3 + 2] = r[2][0] * px + r[2][1] * py + r[2][2] * z + tr[2];
        }
        pts
    });
    Ok(PyArray1::from_vec(py, out).into())
}

// ---------------------------------------------------------------------------
// build_voxel_esdf_core — voxel classify + 6cc prune + ray carve + exact EDT
// ---------------------------------------------------------------------------

fn edt_line(in_: &[f64], out: &mut [f64], v: &mut [i64], z: &mut [f64]) {
    // Felzenszwalb-Huttenlocher 1D squared EDT: out[q] = min_j (q-j)^2 + in_[j].
    let n = in_.len();
    let mut k = 0usize;
    v[0] = 0;
    z[0] = f64::NEG_INFINITY;
    z[1] = f64::INFINITY;
    for q in 1..n {
        // INF sites can never be the nearest obstacle — skipping them keeps
        // the parabola intersections finite (INF - INF = NaN would poison z[]).
        if in_[q].is_infinite() {
            continue;
        }
        let mut s = ((in_[q] + (q as f64) * (q as f64))
            - (in_[v[k] as usize] + (v[k] as f64) * (v[k] as f64)))
            / (2.0 * (q as f64 - v[k] as f64));
        // k > 0 guard: s can be -inf when v[k] is the INF sentinel site 0;
        // popping past k=0 would underflow. z[1] = -inf then correctly shadows it.
        while k > 0 && s <= z[k] {
            k -= 1;
            s = ((in_[q] + (q as f64) * (q as f64))
                - (in_[v[k] as usize] + (v[k] as f64) * (v[k] as f64)))
                / (2.0 * (q as f64 - v[k] as f64));
        }
        k += 1;
        v[k] = q as i64;
        z[k] = s;
        z[k + 1] = f64::INFINITY;
    }
    k = 0;
    for q in 0..n {
        while z[k + 1] < q as f64 {
            k += 1;
        }
        let dx = q as f64 - v[k] as f64;
        out[q] = dx * dx + in_[v[k] as usize];
    }
}

/// Exact squared 3D EDT to nearest `true` site, then sqrt (voxel units).
pub(crate) fn edt_3d(obstacle: &[bool], nx: usize, ny: usize, nz: usize) -> Vec<f64> {
    let total = nx * ny * nz;
    let mut d2 = vec![f64::INFINITY; total];
    let mut d3 = vec![f64::INFINITY; total];
    let mut dist = vec![f64::INFINITY; total];
    let maxl = nx.max(ny).max(nz);
    let mut f = vec![0f64; maxl];
    let mut d = vec![0f64; maxl];
    let mut v = vec![0i64; maxl + 1];
    let mut z = vec![0f64; maxl + 2];

    // PASS A along z (contiguous): in = obstacle?0:INF -> d2
    for x in 0..nx {
        for y in 0..ny {
            let base = (x * ny + y) * nz;
            for i in 0..nz {
                f[i] = if obstacle[base + i] { 0.0 } else { f64::INFINITY };
            }
            edt_line(&f[..nz], &mut d[..nz], &mut v, &mut z);
            for i in 0..nz {
                d2[base + i] = d[i];
            }
        }
    }
    // PASS B along y: in = d2 -> d3
    for x in 0..nx {
        for zi in 0..nz {
            for y in 0..ny {
                f[y] = d2[(x * ny + y) * nz + zi];
            }
            edt_line(&f[..ny], &mut d[..ny], &mut v, &mut z);
            for y in 0..ny {
                d3[(x * ny + y) * nz + zi] = d[y];
            }
        }
    }
    // PASS C along x: in = d3 -> dist
    for y in 0..ny {
        for zi in 0..nz {
            for x in 0..nx {
                f[x] = d3[(x * ny + y) * nz + zi];
            }
            edt_line(&f[..nx], &mut d[..nx], &mut v, &mut z);
            for x in 0..nx {
                dist[(x * ny + y) * nz + zi] = d[x];
            }
        }
    }
    for val in dist.iter_mut() {
        *val = val.sqrt();
    }
    dist
}

fn inv4x4(m: &[f64]) -> [f64; 16] {
    let mut a = [[0f64; 8]; 4];
    for i in 0..4 {
        for j in 0..4 {
            a[i][j] = m[i * 4 + j];
            a[i][j + 4] = if i == j { 1.0 } else { 0.0 };
        }
    }
    for col in 0..4 {
        let mut piv = col;
        for r in (col + 1)..4 {
            if a[r][col].abs() > a[piv][col].abs() {
                piv = r;
            }
        }
        if piv != col {
            a.swap(piv, col);
        }
        let d = a[col][col];
        for j in 0..8 {
            a[col][j] /= d;
        }
        for r in 0..4 {
            if r != col {
                let f = a[r][col];
                for j in 0..8 {
                    a[r][j] -= f * a[col][j];
                }
            }
        }
    }
    let mut out = [0f64; 16];
    for i in 0..4 {
        for j in 0..4 {
            out[i * 4 + j] = a[i][j + 4];
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (
    pts_fg_world, pts_fg_rgb, med_mm, k, t_corr,
    voxel_size_m, workspace_x_m, workspace_y_m, workspace_z_m,
    voxel_min_points, object_min_voxels, esdf_slice_z_m, eff_min_h, carve_rays
))]
pub(crate) fn build_voxel_esdf_core(
    py: Python<'_>,
    pts_fg_world: PyReadonlyArray2<'_, f64>,
    pts_fg_rgb: PyReadonlyArray2<'_, f32>,
    med_mm: PyReadonlyArray2<'_, f32>,
    k: PyReadonlyArray2<'_, f64>,
    t_corr: PyReadonlyArray2<'_, f64>,
    voxel_size_m: f64,
    workspace_x_m: (f64, f64),
    workspace_y_m: (f64, f64),
    workspace_z_m: (f64, f64),
    voxel_min_points: i64,
    object_min_voxels: i64,
    esdf_slice_z_m: f64,
    eff_min_h: f64,
    carve_rays: bool,
) -> PyResult<Py<PyDict>> {
    let pw = pts_fg_world.as_array();
    let pw_shape = pw.shape();
    if pw_shape.len() != 2 || pw_shape[1] != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "pts_fg_world must have shape (N, 3)",
        ));
    }
    let n_pts = pw_shape[0];
    let pw_std = pw.as_standard_layout();
    let pts_w: Vec<f64> = pw_std.iter().copied().collect();
    let pr = pts_fg_rgb.as_array();
    if pr.shape() != [n_pts, 3] {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "pts_fg_rgb must have shape (N, 3) matching pts_fg_world",
        ));
    }
    let pr_std = pr.as_standard_layout();
    let pts_rgb: Vec<f32> = pr_std.iter().copied().collect();
    let mm_a = med_mm.as_array();
    let (h_img, w_img) = (mm_a.shape()[0], mm_a.shape()[1]);
    let mm_std = mm_a.as_standard_layout();
    let med: Vec<f32> = mm_std.iter().copied().collect();
    let (k_s, t4) = extract_k_t(k, t_corr)?;

    if !voxel_size_m.is_finite() || voxel_size_m <= 0.0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "voxel_size_m must be finite and > 0",
        ));
    }
    validate_bounds(workspace_x_m, "workspace_x_m")?;
    validate_bounds(workspace_y_m, "workspace_y_m")?;
    validate_bounds(workspace_z_m, "workspace_z_m")?;
    if !esdf_slice_z_m.is_finite() || !eff_min_h.is_finite() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "esdf_slice_z_m and eff_min_h must be finite",
        ));
    }

    let vs = voxel_size_m;
    let nx_f = ((workspace_x_m.1 - workspace_x_m.0) / vs).ceil();
    let ny_f = ((workspace_y_m.1 - workspace_y_m.0) / vs).ceil();
    let nz_f = ((workspace_z_m.1 - workspace_z_m.0) / vs).ceil();
    if !nx_f.is_finite() || !ny_f.is_finite() || !nz_f.is_finite()
        || nx_f > 4096.0 || ny_f > 4096.0 || nz_f > 4096.0
    {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "voxel grid dimensions out of range",
        ));
    }
    let nx = (nx_f as i64).max(1) as usize;
    let ny = (ny_f as i64).max(1) as usize;
    let nz = (nz_f as i64).max(1) as usize;
    let _total = nx
        .checked_mul(ny)
        .and_then(|xy| xy.checked_mul(nz))
        .filter(|&tot| tot <= 64_000_000)
        .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("voxel grid exceeds max capacity"))?;

    let (grid, occ, unk, esdf, esdf_slice, slice_z, occ_xyzrgb, unk_xyz, fg_keep, ix, iy, iz) =
        py.detach(|| {
            voxel_esdf_core(
                &pts_w, &pts_rgb, &med, h_img, w_img, &k_s, &t4,
                vs, workspace_x_m, workspace_y_m, workspace_z_m,
                voxel_min_points, object_min_voxels, esdf_slice_z_m, eff_min_h,
                carve_rays, nx, ny, nz,
            )
        });

    let dict = PyDict::new(py);
    dict.set_item("grid", PyArray1::from_vec(py, grid))?;
    dict.set_item("occ", PyArray1::from_vec(py, occ))?;
    dict.set_item("unk", PyArray1::from_vec(py, unk))?;
    dict.set_item("esdf", PyArray1::from_vec(py, esdf))?;
    dict.set_item("esdf_slice", PyArray1::from_vec(py, esdf_slice))?;
    dict.set_item("esdf_slice_z_m", slice_z)?;
    dict.set_item("occ_xyzrgb", PyArray1::from_vec(py, occ_xyzrgb))?;
    dict.set_item("unk_xyz", PyArray1::from_vec(py, unk_xyz))?;
    dict.set_item("fg_keep", PyArray1::from_vec(py, fg_keep))?;
    dict.set_item("ix", PyArray1::from_vec(py, ix))?;
    dict.set_item("iy", PyArray1::from_vec(py, iy))?;
    dict.set_item("iz", PyArray1::from_vec(py, iz))?;
    Ok(dict.into())
}

#[allow(clippy::too_many_arguments)]
fn voxel_esdf_core(
    pts_w: &[f64],
    pts_rgb: &[f32],
    med: &[f32],
    h_img: usize,
    w_img: usize,
    k: &[f64],
    t_corr: &[f64; 16],
    vs: f64,
    wx: (f64, f64),
    wy: (f64, f64),
    wz: (f64, f64),
    voxel_min_points: i64,
    object_min_voxels: i64,
    esdf_slice_z_m: f64,
    eff_min_h: f64,
    carve_rays: bool,
    nx: usize,
    ny: usize,
    nz: usize,
) -> (
    Vec<u8>, Vec<bool>, Vec<bool>, Vec<f32>, Vec<f32>, f64,
    Vec<f32>, Vec<f32>, Vec<bool>, Vec<i32>, Vec<i32>, Vec<i32>,
) {
    let n_pts = pts_w.len() / 3;
    let total = nx * ny * nz;
    let (x0, y0, z0) = (wx.0, wy.0, wz.0);
    let min_pts = voxel_min_points.max(1);

    // 1. classify
    let mut ix = vec![0i32; n_pts];
    let mut iy = vec![0i32; n_pts];
    let mut iz = vec![0i32; n_pts];
    let mut fg_keep = vec![false; n_pts];
    let mut col_cnt = vec![0i64; total];
    let mut col_sum = vec![0f32; total * 3];
    for i in 0..n_pts {
        let vix = ((pts_w[i * 3] - x0) / vs).floor() as i32;
        let viy = ((pts_w[i * 3 + 1] - y0) / vs).floor() as i32;
        let viz = ((pts_w[i * 3 + 2] - z0) / vs).floor() as i32;
        ix[i] = vix;
        iy[i] = viy;
        iz[i] = viz;
        if vix >= 0 && (vix as usize) < nx && viy >= 0 && (viy as usize) < ny && viz >= 0 && (viz as usize) < nz {
            fg_keep[i] = true;
            let flat = ((vix as usize * ny + viy as usize) * nz + viz as usize) as usize;
            col_cnt[flat] += 1;
            col_sum[flat * 3] += pts_rgb[i * 3];
            col_sum[flat * 3 + 1] += pts_rgb[i * 3 + 1];
            col_sum[flat * 3 + 2] += pts_rgb[i * 3 + 2];
        }
    }
    let mut occ = vec![false; total];
    for i in 0..total {
        occ[i] = col_cnt[i] >= min_pts;
    }

    // 2. 6-connectivity cluster prune
    if occ.iter().any(|v| *v) {
        let mut parent: Vec<u32> = (0..total as u32).collect();
        fn find(parent: &mut [u32], mut x: u32) -> u32 {
            while parent[x as usize] != x {
                parent[x as usize] = parent[parent[x as usize] as usize];
                x = parent[x as usize];
            }
            x
        }
        for x in 0..nx {
            for y in 0..ny {
                for z in 0..nz {
                    let i = (x * ny + y) * nz + z;
                    if !occ[i] {
                        continue;
                    }
                    if x + 1 < nx {
                        let j = ((x + 1) * ny + y) * nz + z;
                        if occ[j] {
                            let (a, b) = (find(&mut parent, i as u32), find(&mut parent, j as u32));
                            if a != b {
                                parent[a as usize] = b;
                            }
                        }
                    }
                    if y + 1 < ny {
                        let j = (x * ny + y + 1) * nz + z;
                        if occ[j] {
                            let (a, b) = (find(&mut parent, i as u32), find(&mut parent, j as u32));
                            if a != b {
                                parent[a as usize] = b;
                            }
                        }
                    }
                    if z + 1 < nz {
                        let j = (x * ny + y) * nz + z + 1;
                        if occ[j] {
                            let (a, b) = (find(&mut parent, i as u32), find(&mut parent, j as u32));
                            if a != b {
                                parent[a as usize] = b;
                            }
                        }
                    }
                }
            }
        }
        let mut sizes: std::collections::HashMap<u32, i64> = std::collections::HashMap::new();
        for i in 0..total {
            if occ[i] {
                let r = find(&mut parent, i as u32);
                *sizes.entry(r).or_insert(0) += 1;
            }
        }
        for i in 0..total {
            if occ[i] {
                let r = find(&mut parent, i as u32);
                occ[i] = sizes.get(&r).copied().unwrap_or(0) >= object_min_voxels;
            }
        }
    }

    // 3. fg_keep against kept voxels
    if n_pts > 0 {
        for i in 0..n_pts {
            if fg_keep[i] {
                let flat = ((ix[i] as usize * ny + iy[i] as usize) * nz + iz[i] as usize) as usize;
                fg_keep[i] = occ[flat];
            }
        }
    }

    // 4. ray carving
    let mut grid = vec![0u8; total];
    let mut unk = vec![false; total];
    if carve_rays && med.len() > 0 {
        let t_bc = inv4x4(t_corr);
        let (r00, r01, r02, r10, r11, r12, r20, r21, r22) = (
            t_bc[0], t_bc[1], t_bc[2], t_bc[4], t_bc[5], t_bc[6], t_bc[8], t_bc[9], t_bc[10],
        );
        let (tx, ty, tz) = (t_bc[3], t_bc[7], t_bc[11]);
        let fx = k[0];
        let fy = k[4];
        let cxk = k[2];
        let cyk = k[5];
        let vs32 = vs as f32;
        let eff_z = eff_min_h.max(0.004);
        let mut cx_i = vec![0f64; nx];
        let mut cy_i = vec![0f64; ny];
        let mut cz_i = vec![0f64; nz];
        for i in 0..nx {
            cx_i[i] = x0 + (i as f64 + 0.5) * vs;
        }
        for i in 0..ny {
            cy_i[i] = y0 + (i as f64 + 0.5) * vs;
        }
        for i in 0..nz {
            cz_i[i] = z0 + (i as f64 + 0.5) * vs;
        }
        let free_mask: Vec<std::sync::atomic::AtomicU8> =
            (0..total).map(|_| std::sync::atomic::AtomicU8::new(0)).collect();
        let unk_mask: Vec<std::sync::atomic::AtomicU8> =
            (0..total).map(|_| std::sync::atomic::AtomicU8::new(0)).collect();
        pool().install(|| {
            (0..nx).into_par_iter().for_each(|x| {
                for y in 0..ny {
                    for z in 0..nz {
                        let i = (x * ny + y) * nz + z;
                        let px = r00 * cx_i[x] + r01 * cy_i[y] + r02 * cz_i[z] + tx;
                        let py = r10 * cx_i[x] + r11 * cy_i[y] + r12 * cz_i[z] + ty;
                        let pz = r20 * cx_i[x] + r21 * cy_i[y] + r22 * cz_i[z] + tz;
                        if pz <= 0.05 {
                            continue;
                        }
                        let sz = if pz > 0.0 { pz } else { 1.0 };
                        let u = (cxk + fx * (px / sz)).round_ties_even() as i64;
                        let v = (cyk + fy * (py / sz)).round_ties_even() as i64;
                        if u < 0 || u >= w_img as i64 || v < 0 || v >= h_img as i64 {
                            continue;
                        }
                        let d_obs = med[v as usize * w_img + u as usize] * 0.001f32;
                        if !(d_obs > 0.0) {
                            continue;
                        }
                        let thr_free = (d_obs - vs32) as f64;
                        let thr_unk = (d_obs + vs32) as f64;
                        if (pz as f64) < thr_free {
                            free_mask[i].store(1, std::sync::atomic::Ordering::Relaxed);
                        }
                        if (pz as f64) > thr_unk && cz_i[z] > eff_z {
                            unk_mask[i].store(1, std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                }
            });
        });
        for i in 0..total {
            if free_mask[i].load(std::sync::atomic::Ordering::Relaxed) != 0 {
                grid[i] = 1;
            }
        }
        for i in 0..total {
            unk[i] = unk_mask[i].load(std::sync::atomic::Ordering::Relaxed) != 0 && !occ[i];
            if unk[i] {
                grid[i] = 3;
            }
        }
    }
    for i in 0..total {
        if occ[i] {
            grid[i] = 2;
        }
    }

    // 5. exact EDT on occ|unk
    let mut obs_3d = vec![false; total];
    for i in 0..total {
        obs_3d[i] = occ[i] || unk[i];
    }
    let esdf: Vec<f32> = if obs_3d.iter().any(|v| *v) {
        let edt = edt_3d(&obs_3d, nx, ny, nz);
        let vs32 = vs as f32;
        edt.iter().map(|d| (*d as f32) * vs32).collect()
    } else {
        vec![1.0f32; total]
    };

    let iz_slice = (((esdf_slice_z_m - z0) / vs - 0.5).round_ties_even() as i64)
        .clamp(0, nz as i64 - 1) as usize;
    let slice_z_actual = z0 + (iz_slice as f64 + 0.5) * vs;
    let mut esdf_slice = vec![0f32; nx * ny];
    for x in 0..nx {
        for y in 0..ny {
            esdf_slice[x * ny + y] = esdf[(x * ny + y) * nz + iz_slice];
        }
    }

    // 6. pack occ_xyzrgb / unk_xyz
    let mut occ_xyzrgb: Vec<f32> = Vec::new();
    let mut any_occ = false;
    for i in 0..total {
        if occ[i] {
            any_occ = true;
            break;
        }
    }
    if any_occ {
        for i in 0..total {
            if !occ[i] {
                continue;
            }
            let z = i % nz;
            let y = (i / nz) % ny;
            let x = i / (nz * ny);
            let cnt = col_cnt[i].max(1) as f32;
            occ_xyzrgb.push((x0 + (x as f64 + 0.5) * vs) as f32);
            occ_xyzrgb.push((y0 + (y as f64 + 0.5) * vs) as f32);
            occ_xyzrgb.push((z0 + (z as f64 + 0.5) * vs) as f32);
            for c in 0..3 {
                occ_xyzrgb.push((col_sum[i * 3 + c] / cnt).clamp(0.0, 1.0));
            }
        }
    }
    let mut unk_idx: Vec<usize> = (0..total).filter(|&i| unk[i]).collect();
    let mut unk_xyz: Vec<f32> = Vec::new();
    if !unk_idx.is_empty() {
        if unk_idx.len() > 35000 {
            let step = (unk_idx.len() / 35000).max(1);
            unk_idx = unk_idx.into_iter().step_by(step).collect();
        }
        for &i in &unk_idx {
            let z = i % nz;
            let y = (i / nz) % ny;
            let x = i / (nz * ny);
            unk_xyz.push((x0 + (x as f64 + 0.5) * vs) as f32);
            unk_xyz.push((y0 + (y as f64 + 0.5) * vs) as f32);
            unk_xyz.push((z0 + (z as f64 + 0.5) * vs) as f32);
        }
    }

    (grid, occ, unk, esdf, esdf_slice, slice_z_actual, occ_xyzrgb, unk_xyz, fg_keep, ix, iy, iz)
}

// ---------------------------------------------------------------------------
// build_rgbd_surface_mesh_packed — real RGB-D mesh -> M3D1 packet + info dict
// ---------------------------------------------------------------------------

const MESH_HEIGHT_TOP_M: f32 = 0.18;

fn resample_bool_2d(
    mask: Option<&[bool]>,
    mask_hw: (usize, usize),
    in_hw: (usize, usize),
    out_hw: (usize, usize),
    ri: &[i64],
    ci: &[i64],
) -> Option<Vec<bool>> {
    // Mirrors _resample_bool: exact out_hw -> passthrough; 2D non-empty ->
    // gather m[ri[:,None], ci[None,:]]; otherwise zeros (None).
    let _ = in_hw;
    match mask {
        None => None,
        Some(m) => {
            if mask_hw == out_hw {
                Some(m.to_vec())
            } else if mask_hw.0 > 0 && mask_hw.1 > 0 {
                let (hm, wm) = out_hw;
                let mut out = vec![false; hm * wm];
                for i in 0..hm {
                    let r = ri[i] as usize;
                    for j in 0..wm {
                        out[i * wm + j] = m[r * mask_hw.1 + ci[j] as usize];
                    }
                }
                Some(out)
            } else {
                None
            }
        }
    }
}

fn mesh_index_maps(hi: usize, wi: usize, ds: usize, ms: usize) -> (Vec<i64>, Vec<i64>, usize, usize) {
    let h_full = hi * ds;
    let w_full = wi * ds;
    let hm = ((h_full as f64 / ms as f64).ceil() as usize).max(2);
    let wm = ((w_full as f64 / ms as f64).ceil() as usize).max(2);
    let mut ri = vec![0i64; hm];
    let mut ci = vec![0i64; wm];
    for k in 0..hm {
        let v = ((k as f64 * ms as f64 / ds as f64) + 0.5).floor() as i64;
        ri[k] = v.clamp(0, hi as i64 - 1);
    }
    for k in 0..wm {
        let v = ((k as f64 * ms as f64 / ds as f64) + 0.5).floor() as i64;
        ci[k] = v.clamp(0, wi as i64 - 1);
    }
    (ri, ci, hm, wm)
}

struct MeshOut {
    packet: Vec<u8>,
    n_verts: usize,
    n_tris: usize,
    n_idx: usize,
    hm: usize,
    wm: usize,
    hi: usize,
    wi: usize,
    ms: usize,
    ds: usize,
    build_ms: f64,
    empty_reason: bool,
}

#[allow(clippy::too_many_arguments)]
fn mesh_core(
    mm_in: &[f32],
    hi: usize,
    wi: usize,
    bgr: &[u8],
    bgr_ok: bool,
    k: &[f64],
    t_corr: &[f64; 16],
    ds_in: i64,
    ms_in: i64,
    min_depth_m: f64,
    max_depth_m: f64,
    mesh_tear_mm: f64,
    mesh_tear_rel: f64,
    wx: (f64, f64),
    wy: (f64, f64),
    wz: (f64, f64),
    self_mask: Option<&[bool]>,
    self_hw: (usize, usize),
    valid_mask: Option<&[bool]>,
    valid_hw: (usize, usize),
    edge_neighbor: bool,
    n_tol: f64,
    n_rel: f64,
    n_min: i64,
    eff_min_h: f64,
    seq: u32,
) -> MeshOut {
    let t_start = std::time::Instant::now();
    let ds = ds_in.max(1) as usize;
    let ms = ms_in.max(1) as usize;

    if hi == 0 || wi == 0 || mm_in.is_empty() {
        let mut pkt = Vec::with_capacity(24);
        pkt.extend_from_slice(b"M3D1");
        pkt.extend_from_slice(&seq.to_le_bytes());
        pkt.extend_from_slice(&0u32.to_le_bytes());
        pkt.extend_from_slice(&0u32.to_le_bytes());
        pkt.extend_from_slice(&(eff_min_h as f32).to_le_bytes());
        pkt.extend_from_slice(&MESH_HEIGHT_TOP_M.to_le_bytes());
        return MeshOut {
            packet: pkt,
            n_verts: 0,
            n_tris: 0,
            n_idx: 0,
            hm: 0,
            wm: 0,
            hi,
            wi,
            ms,
            ds,
            build_ms: 0.0,
            empty_reason: true,
        };
    }

    let (ri, ci, hm, wm) = mesh_index_maps(hi, wi, ds, ms);
    let mn = hm * wm;

    // gather mesh-resampled depth + color
    let mut mm_m = vec![0f32; mn];
    let mut bgr_m = vec![0u8; mn * 3];
    for i in 0..hm {
        let r = ri[i] as usize;
        for j in 0..wm {
            let idx = r * wi + ci[j] as usize;
            mm_m[i * wm + j] = mm_in[idx];
            if bgr_ok {
                let s = idx * 3;
                let d = (i * wm + j) * 3;
                bgr_m[d] = bgr[s];
                bgr_m[d + 1] = bgr[s + 1];
                bgr_m[d + 2] = bgr[s + 2];
            }
        }
    }

    let lo32 = (min_depth_m * 1000.0) as f32;
    let hi32 = (max_depth_m * 1000.0) as f32;
    let mut valid = vec![false; mn];
    for i in 0..mn {
        let v = mm_m[i];
        valid[i] = v.is_finite() && v > lo32 && v < hi32;
    }
    // self_mask: valid &= ~resample(self_mask); valid_mask: valid &= resample(valid_mask)
    if let Some(sm) = resample_bool_2d(self_mask, self_hw, (hi, wi), (hm, wm), &ri, &ci) {
        for i in 0..mn {
            valid[i] &= !sm[i];
        }
    } else if self_mask.is_some() {
        // zeros -> ~zeros = all true -> no-op
    }
    if let Some(vm) = resample_bool_2d(valid_mask, valid_hw, (hi, wi), (hm, wm), &ri, &ci) {
        for i in 0..mn {
            valid[i] &= vm[i];
        }
    } else if valid_mask.is_some() {
        // zeros -> valid all false
        for v in valid.iter_mut() {
            *v = false;
        }
    }
    // edge filter: neighbor_support -> valid &= ~drop
    if edge_neighbor {
        let drop_m = neighbor_support_filter_core(&mm_m, &valid, hm, wm, n_tol, n_rel, n_min);
        for i in 0..mn {
            valid[i] &= !drop_m[i];
        }
    }

    // intrinsics scaled to mesh res
    let k_scale = ds as f64 / ms as f64;
    let fx_m = k[0] * k_scale;
    let fy_m = k[4] * k_scale;
    let cx_m = k[2] * k_scale;
    let cy_m = k[5] * k_scale;

    // per-node camera->base points P (f64), nan where invalid propagates
    let mut p = vec![f64::NAN; mn * 3];
    let r = [
        [t_corr[0], t_corr[1], t_corr[2]],
        [t_corr[4], t_corr[5], t_corr[6]],
        [t_corr[8], t_corr[9], t_corr[10]],
    ];
    let tr = [t_corr[3], t_corr[7], t_corr[11]];
    // workspace crop bounds (same hardcoded margins as Python)
    let (x0w, x1w) = (wx.0 - 0.08, wx.1 + 0.15);
    let (y0w, y1w) = (wy.0 - 0.12, wy.1 + 0.12);
    let (z0w, z1w) = (-0.05, wz.1 + 0.15);
    for i in 0..hm {
        let vc = ri[i] as f64 * ds as f64 / ms as f64;
        for j in 0..wm {
            let idx = i * wm + j;
            let uc = ci[j] as f64 * ds as f64 / ms as f64;
            let z_m = if valid[idx] { mm_m[idx] as f64 * 0.001 } else { f64::NAN };
            let xc = (uc - cx_m) / fx_m * z_m;
            let yc = (vc - cy_m) / fy_m * z_m;
            // pts_cam @ R.T + t
            let mut comp = [0f64; 3];
            let pc = [xc, yc, z_m];
            for kk in 0..3 {
                comp[kk] = r[kk][0] * pc[0] + r[kk][1] * pc[1] + r[kk][2] * pc[2] + tr[kk];
            }
            // np.where(isfinite(P), P, nan) per component
            for kk in 0..3 {
                p[idx * 3 + kk] = if comp[kk].is_finite() { comp[kk] } else { f64::NAN };
            }
            // in_box & all finite -> valid
            let px = p[idx * 3];
            let py = p[idx * 3 + 1];
            let pz = p[idx * 3 + 2];
            let in_box = px >= x0w && px <= x1w && py >= y0w && py <= y1w && pz >= z0w && pz <= z1w;
            let all_fin = px.is_finite() && py.is_finite() && pz.is_finite();
            valid[idx] = valid[idx] && in_box && all_fin;
        }
    }

    // normals: du/dv neighbor diffs, cross(dv,du), face camera, bad -> -cam_fwd
    // cam_fwd = T[:3,2] (third column of rotation, flat idx 2/6/10)
    let cam_fwd_raw = [t_corr[2], t_corr[6], t_corr[10]];
    let n_fwd = (cam_fwd_raw[0] * cam_fwd_raw[0]
        + cam_fwd_raw[1] * cam_fwd_raw[1]
        + cam_fwd_raw[2] * cam_fwd_raw[2])
        .sqrt();
    let cam_fwd = if n_fwd > 1e-9 {
        [cam_fwd_raw[0] / n_fwd, cam_fwd_raw[1] / n_fwd, cam_fwd_raw[2] / n_fwd]
    } else {
        [0.0, 0.0, 1.0]
    };
    let mut nrm = vec![0f64; mn * 3];
    for i in 0..hm {
        for j in 0..wm {
            let idx = i * wm + j;
            // du (x-neighbor diff), dv (y-neighbor diff); nan if dim<=2
            let (du, dv) = if wm > 2 && hm > 2 {
                // du: central interior, forward at j=0, backward at j=wm-1
                let (jl, jr) = if j == 0 {
                    (j, j + 1)
                } else if j == wm - 1 {
                    (j - 1, j)
                } else {
                    (j - 1, j + 1)
                };
                // wait: Python du[:,0]=P[:,1]-P[:,0] (forward), du[:,-1]=P[:,-1]-P[:,-2] (backward),
                // interior P[:,j+1]-P[:,j-1]. The pair (jl,jr) with sign:
                // j==0 -> P[1]-P[0]; j==wm-1 -> P[wm-1]-P[wm-2]; else P[j+1]-P[j-1]
                let (a, b, sgn) = if j == 0 {
                    (idx + wm, idx, 1.0f64) // placeholder, fixed below
                } else {
                    (0usize, 0usize, 0.0)
                };
                let _ = (a, b, sgn);
                let du_v = if j == 0 {
                    [
                        p[(i * wm + 1) * 3] - p[idx * 3],
                        p[(i * wm + 1) * 3 + 1] - p[idx * 3 + 1],
                        p[(i * wm + 1) * 3 + 2] - p[idx * 3 + 2],
                    ]
                } else if j == wm - 1 {
                    [
                        p[idx * 3] - p[(i * wm + wm - 2) * 3],
                        p[idx * 3 + 1] - p[(i * wm + wm - 2) * 3 + 1],
                        p[idx * 3 + 2] - p[(i * wm + wm - 2) * 3 + 2],
                    ]
                } else {
                    [
                        p[(i * wm + j + 1) * 3] - p[(i * wm + j - 1) * 3],
                        p[(i * wm + j + 1) * 3 + 1] - p[(i * wm + j - 1) * 3 + 1],
                        p[(i * wm + j + 1) * 3 + 2] - p[(i * wm + j - 1) * 3 + 2],
                    ]
                };
                let _ = jl;
                let _ = jr;
                let dv_v = if i == 0 {
                    [
                        p[((i + 1) * wm + j) * 3] - p[idx * 3],
                        p[((i + 1) * wm + j) * 3 + 1] - p[idx * 3 + 1],
                        p[((i + 1) * wm + j) * 3 + 2] - p[idx * 3 + 2],
                    ]
                } else if i == hm - 1 {
                    [
                        p[idx * 3] - p[((i - 1) * wm + j) * 3],
                        p[idx * 3 + 1] - p[((i - 1) * wm + j) * 3 + 1],
                        p[idx * 3 + 2] - p[((i - 1) * wm + j) * 3 + 2],
                    ]
                } else {
                    [
                        p[((i + 1) * wm + j) * 3] - p[((i - 1) * wm + j) * 3],
                        p[((i + 1) * wm + j) * 3 + 1] - p[((i - 1) * wm + j) * 3 + 1],
                        p[((i + 1) * wm + j) * 3 + 2] - p[((i - 1) * wm + j) * 3 + 2],
                    ]
                };
                (du_v, dv_v)
            } else {
                ([f64::NAN; 3], [f64::NAN; 3])
            };
            let _ = du;
            // cross(dv, du)
            let n0 = dv[1] * du[2] - dv[2] * du[1];
            let n1 = dv[2] * du[0] - dv[0] * du[2];
            let n2 = dv[0] * du[1] - dv[1] * du[0];
            let nlen = (n0 * n0 + n1 * n1 + n2 * n2).sqrt();
            let denom = if nlen.is_nan() { f64::NAN } else { nlen.max(1e-12) };
            let mut nr = [n0 / denom, n1 / denom, n2 / denom];
            let dot = nr[0] * cam_fwd[0] + nr[1] * cam_fwd[1] + nr[2] * cam_fwd[2];
            if dot > 0.0 {
                nr = [-nr[0], -nr[1], -nr[2]];
            }
            let bad = !(nr[0].is_finite() && nr[1].is_finite() && nr[2].is_finite())
                || nlen < 1e-9;
            if bad {
                nr = [-cam_fwd[0], -cam_fwd[1], -cam_fwd[2]];
            }
            nrm[idx * 3] = nr[0];
            nrm[idx * 3 + 1] = nr[1];
            nrm[idx * 3 + 2] = nr[2];
        }
    }

    // tear test -> tris_raw (all tri_a row-major, then all tri_b)
    let tear_mm32 = mesh_tear_mm as f32;
    let tear_rel32 = mesh_tear_rel as f32;
    let mut tris_a: Vec<[u32; 3]> = Vec::new();
    let mut tris_b: Vec<[u32; 3]> = Vec::new();
    for i in 0..hm - 1 {
        for j in 0..wm - 1 {
            let i00 = i * wm + j;
            let i01 = i * wm + j + 1;
            let i10 = (i + 1) * wm + j;
            let i11 = (i + 1) * wm + j + 1;
            let v4 = valid[i00] && valid[i01] && valid[i10] && valid[i11];
            if !v4 {
                continue;
            }
            let d00 = mm_m[i00];
            let d01 = mm_m[i01];
            let d10 = mm_m[i10];
            let d11 = mm_m[i11];
            let thr = tear_mm32.max(tear_rel32 * d00);
            let e = |a: f32, b: f32| (a - b).abs() <= thr;
            if e(d00, d01) && e(d01, d11) && e(d11, d00) {
                tris_a.push([i00 as u32, i01 as u32, i11 as u32]);
            }
            if e(d00, d11) && e(d11, d10) && e(d10, d00) {
                tris_b.push([i00 as u32, i11 as u32, i10 as u32]);
            }
        }
    }
    let n_tris_raw = tris_a.len() + tris_b.len();

    let mut packet: Vec<u8> = Vec::new();
    let mut n_verts = 0usize;
    let mut n_idx = 0usize;

    if n_tris_raw == 0 {
        // header only
        packet.extend_from_slice(b"M3D1");
        packet.extend_from_slice(&seq.to_le_bytes());
        packet.extend_from_slice(&0u32.to_le_bytes());
        packet.extend_from_slice(&0u32.to_le_bytes());
        packet.extend_from_slice(&(eff_min_h as f32).to_le_bytes());
        packet.extend_from_slice(&MESH_HEIGHT_TOP_M.to_le_bytes());
    } else {
        // compact
        let mut used = vec![false; mn];
        for t in tris_a.iter().chain(tris_b.iter()) {
            for &v in t.iter() {
                used[v as usize] = true;
            }
        }
        let mut remap = vec![u32::MAX; mn];
        let mut n_used = 0u32;
        for i in 0..mn {
            if used[i] {
                remap[i] = n_used;
                n_used += 1;
            }
        }
        n_verts = n_used as usize;
        n_idx = n_tris_raw * 3;

        // header placeholder, fill counts now (known)
        packet.extend_from_slice(b"M3D1");
        packet.extend_from_slice(&seq.to_le_bytes());
        packet.extend_from_slice(&(n_verts as u32).to_le_bytes());
        packet.extend_from_slice(&(n_idx as u32).to_le_bytes());
        packet.extend_from_slice(&(eff_min_h as f32).to_le_bytes());
        packet.extend_from_slice(&MESH_HEIGHT_TOP_M.to_le_bytes());

        // vertices in ascending flat_used order
        for flat_idx in 0..mn {
            if !used[flat_idx] {
                continue;
            }
            let _vv = flat_idx / wm;
            let _uu = flat_idx % wm;
            let pidx = flat_idx * 3;
            for c in 0..3 {
                packet.extend_from_slice(&(p[pidx + c] as f32).to_le_bytes());
            }
            for c in 0..3 {
                let q = (nrm[pidx + c] * 127.0).round_ties_even();
                let q = q.clamp(-127.0, 127.0) as i8;
                packet.push(q as u8);
            }
            packet.push(0u8); // nrm w pad
            let bidx = flat_idx * 3;
            packet.push(bgr_m[bidx + 2]); // R
            packet.push(bgr_m[bidx + 1]); // G
            packet.push(bgr_m[bidx]);     // B
            packet.push(255u8);           // A
        }
        // indices u32 LE, tri_a block then tri_b block
        for t in tris_a.iter().chain(tris_b.iter()) {
            for &v in t.iter() {
                packet.extend_from_slice(&remap[v as usize].to_le_bytes());
            }
        }
    }

    let build_ms = (t_start.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;
    MeshOut {
        packet,
        n_verts,
        n_tris: n_tris_raw,
        n_idx,
        hm,
        wm,
        hi,
        wi,
        ms,
        ds,
        build_ms,
        empty_reason: false,
    }
}

#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (
    color_bgr, depth_mm, k, t_corr,
    depth_stride, mesh_stride, min_depth_m, max_depth_m,
    mesh_tear_mm, mesh_tear_rel,
    workspace_x_m, workspace_y_m, workspace_z_m,
    self_mask, valid_mask,
    edge_neighbor, neighbor_tol_mm, neighbor_rel_tol, neighbor_min_count,
    eff_min_h_m, seq
))]
pub(crate) fn build_mesh_packed(
    py: Python<'_>,
    color_bgr: PyReadonlyArray3<'_, u8>,
    depth_mm: PyReadonlyArray2<'_, f32>,
    k: PyReadonlyArray2<'_, f64>,
    t_corr: PyReadonlyArray2<'_, f64>,
    depth_stride: i64,
    mesh_stride: i64,
    min_depth_m: f64,
    max_depth_m: f64,
    mesh_tear_mm: f64,
    mesh_tear_rel: f64,
    workspace_x_m: (f64, f64),
    workspace_y_m: (f64, f64),
    workspace_z_m: (f64, f64),
    self_mask: Option<PyReadonlyArray2<'_, bool>>,
    valid_mask: Option<PyReadonlyArray2<'_, bool>>,
    edge_neighbor: bool,
    neighbor_tol_mm: f64,
    neighbor_rel_tol: f64,
    neighbor_min_count: i64,
    eff_min_h_m: f64,
    seq: u32,
) -> PyResult<(Py<PyBytes>, Py<PyDict>)> {
    if depth_stride < 1 || mesh_stride < 1 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "depth_stride and mesh_stride must be >= 1",
        ));
    }
    if !min_depth_m.is_finite() || !max_depth_m.is_finite() || max_depth_m <= min_depth_m {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "min_depth_m < max_depth_m must be finite",
        ));
    }
    if !mesh_tear_mm.is_finite()
        || mesh_tear_mm < 0.0
        || !mesh_tear_rel.is_finite()
        || mesh_tear_rel < 0.0
        || !neighbor_tol_mm.is_finite()
        || neighbor_tol_mm < 0.0
        || !neighbor_rel_tol.is_finite()
        || neighbor_rel_tol < 0.0
        || neighbor_min_count < 0
        || !eff_min_h_m.is_finite()
    {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "mesh tolerances, neighbor_min_count, and eff_min_h_m must be finite non-negative",
        ));
    }
    validate_bounds(workspace_x_m, "workspace_x_m")?;
    validate_bounds(workspace_y_m, "workspace_y_m")?;
    validate_bounds(workspace_z_m, "workspace_z_m")?;

    let mm_a = depth_mm.as_array();
    let (hi, wi) = (mm_a.shape()[0], mm_a.shape()[1]);
    let mm_std = mm_a.as_standard_layout();
    let mm_in: Vec<f32> = mm_std
        .as_slice()
        .map(|s| s.to_vec())
        .unwrap_or_else(|| mm_std.iter().copied().collect());
    let col_a = color_bgr.as_array();
    let (ch, cw, cc) = (col_a.shape()[0], col_a.shape()[1], col_a.shape()[2]);
    let bgr_ok = ch == hi && cw == wi && cc == 3;
    let bgr: Vec<u8> = if bgr_ok {
        let col_std = col_a.as_standard_layout();
        col_std
            .as_slice()
            .map(|s| s.to_vec())
            .unwrap_or_else(|| col_std.iter().copied().collect())
    } else {
        Vec::new()
    };
    let (k_s, t4) = extract_k_t(k, t_corr)?;
    let sm: Option<(Vec<bool>, (usize, usize))> = match &self_mask {
        Some(a) => {
            let s = a.as_array();
            let sh = (s.shape()[0], s.shape()[1]);
            let s_std = s.as_standard_layout();
            let v: Vec<bool> = s_std
                .as_slice()
                .map(|sl| sl.to_vec())
                .unwrap_or_else(|| s_std.iter().copied().collect());
            Some((v, sh))
        }
        None => None,
    };
    let vm: Option<(Vec<bool>, (usize, usize))> = match &valid_mask {
        Some(a) => {
            let s = a.as_array();
            let sh = (s.shape()[0], s.shape()[1]);
            let s_std = s.as_standard_layout();
            let v: Vec<bool> = s_std
                .as_slice()
                .map(|sl| sl.to_vec())
                .unwrap_or_else(|| s_std.iter().copied().collect());
            Some((v, sh))
        }
        None => None,
    };

    let sm_shape = sm.as_ref().map(|(_, h)| *h).unwrap_or((0, 0));
    let vm_shape = vm.as_ref().map(|(_, h)| *h).unwrap_or((0, 0));
    let out = py.detach(|| {
        mesh_core(
            &mm_in, hi, wi, &bgr, bgr_ok, &k_s, &t4,
            depth_stride, mesh_stride, min_depth_m, max_depth_m,
            mesh_tear_mm, mesh_tear_rel,
            workspace_x_m, workspace_y_m, workspace_z_m,
            sm.as_ref().map(|(v, _)| v.as_slice()), sm_shape,
            vm.as_ref().map(|(v, _)| v.as_slice()), vm_shape,
            edge_neighbor, neighbor_tol_mm, neighbor_rel_tol, neighbor_min_count,
            eff_min_h_m, seq,
        )
    });

    let dict = PyDict::new(py);
    if out.empty_reason {
        dict.set_item("n_verts", 0)?;
        dict.set_item("n_tris", 0)?;
        dict.set_item("build_ms", 0.0)?;
        dict.set_item("reason", "empty depth")?;
    } else {
        dict.set_item("n_verts", out.n_verts)?;
        dict.set_item("n_tris", out.n_tris)?;
        dict.set_item("n_indices", out.n_idx)?;
        dict.set_item("mesh_hw", vec![out.hm, out.wm])?;
        dict.set_item("input_hw", vec![out.hi, out.wi])?;
        dict.set_item("mesh_stride", out.ms)?;
        dict.set_item("depth_stride", out.ds)?;
        dict.set_item("eff_min_h_m", eff_min_h_m)?;
        dict.set_item("height_top_m", 0.18f64)?;
        dict.set_item("build_ms", out.build_ms)?;
    }
    Ok((PyBytes::new(py, &out.packet).into(), dict.into()))
}

// ---------------------------------------------------------------------------
// trimmed_icp_rigid — unified bounded-NN trimmed ICP (20261130-03 T4)
// ---------------------------------------------------------------------------
//
// Exact L2 nearest neighbour within a distance gate via a flat, leaf-bucketed
// balanced 3D KD-tree (`KdTree3`). Mirrors both
// scene_3d_nbv_core._estimate_trimmed_shift_mm (forward, per-axis median step,
// distance-percentile trim) and refine_second_view (bidirectional, symmetric
// 75% trimmed-mean step, abort on underlap). Parity: f64 < 1e-9, masks exact.

const KD_LEAF_SIZE: usize = 16;

enum KdNode {
    Internal {
        axis: u8,
        split_val: f64,
        left: u32,
        right: u32,
    },
    Leaf {
        start: u32,
        len: u32,
    },
}

pub(crate) struct KdTree3 {
    pts: Vec<[f64; 3]>,
    orig_idx: Vec<usize>,
    nodes: Vec<KdNode>,
}

impl KdTree3 {
    pub(crate) fn build(pts_flat: &[f64]) -> Self {
        let n = pts_flat.len() / 3;
        if n == 0 {
            return KdTree3 {
                pts: Vec::new(),
                orig_idx: Vec::new(),
                nodes: Vec::new(),
            };
        }
        let mut items: Vec<(usize, [f64; 3])> = (0..n)
            .map(|i| (i, [pts_flat[i * 3], pts_flat[i * 3 + 1], pts_flat[i * 3 + 2]]))
            .collect();
        let mut nodes = Vec::with_capacity((2 * n / KD_LEAF_SIZE).max(4));
        Self::build_node(&mut items, 0, &mut nodes);
        let mut pts = Vec::with_capacity(n);
        let mut orig_idx = Vec::with_capacity(n);
        for (idx, p) in items {
            orig_idx.push(idx);
            pts.push(p);
        }
        KdTree3 { pts, orig_idx, nodes }
    }

    fn build_node(items: &mut [(usize, [f64; 3])], offset: usize, nodes: &mut Vec<KdNode>) -> u32 {
        let count = items.len();
        if count <= KD_LEAF_SIZE {
            let id = nodes.len() as u32;
            nodes.push(KdNode::Leaf {
                start: offset as u32,
                len: count as u32,
            });
            return id;
        }
        let mut mn = [f64::INFINITY; 3];
        let mut mx = [f64::NEG_INFINITY; 3];
        for &(_, p) in items.iter() {
            for d in 0..3 {
                if p[d] < mn[d] {
                    mn[d] = p[d];
                }
                if p[d] > mx[d] {
                    mx[d] = p[d];
                }
            }
        }
        let mut axis = 0usize;
        let mut best_span = mx[0] - mn[0];
        for d in 1..3 {
            let span = mx[d] - mn[d];
            if span > best_span {
                best_span = span;
                axis = d;
            }
        }
        let mid = count / 2;
        items.select_nth_unstable_by(mid, |a, b| {
            a.1[axis]
                .partial_cmp(&b.1[axis])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        let split_val = items[mid].1[axis];
        let node_id = nodes.len() as u32;
        nodes.push(KdNode::Leaf { start: 0, len: 0 });
        let (left_slice, right_slice) = items.split_at_mut(mid);
        let left = Self::build_node(left_slice, offset, nodes);
        let right = Self::build_node(right_slice, offset + mid, nodes);
        nodes[node_id as usize] = KdNode::Internal {
            axis: axis as u8,
            split_val,
            left,
            right,
        };
        node_id
    }

    /// Exact nearest neighbour within `gate`. Returns (dist, idx) or (INF, MAX).
    pub(crate) fn query(&self, q: [f64; 3], gate: f64) -> (f64, usize) {
        if self.nodes.is_empty() {
            return (f64::INFINITY, usize::MAX);
        }
        let mut best_d2 = gate * gate;
        let mut best_i = usize::MAX;
        self.query_node(0, &q, &mut best_d2, &mut best_i);
        if best_i != usize::MAX {
            (best_d2.sqrt(), best_i)
        } else {
            (f64::INFINITY, usize::MAX)
        }
    }

    fn query_node(&self, node_idx: u32, q: &[f64; 3], best_d2: &mut f64, best_i: &mut usize) {
        match self.nodes[node_idx as usize] {
            KdNode::Leaf { start, len } => {
                let s = start as usize;
                let e = s + len as usize;
                for pos in s..e {
                    let p = self.pts[pos];
                    let dx = p[0] - q[0];
                    let dy = p[1] - q[1];
                    let dz = p[2] - q[2];
                    let d2 = dx * dx + dy * dy + dz * dz;
                    let idx = self.orig_idx[pos];
                    if d2 < *best_d2 || (d2 == *best_d2 && idx < *best_i) {
                        *best_d2 = d2;
                        *best_i = idx;
                    }
                }
            }
            KdNode::Internal {
                axis,
                split_val,
                left,
                right,
            } => {
                let diff = q[axis as usize] - split_val;
                let (first, second) = if diff <= 0.0 {
                    (left, right)
                } else {
                    (right, left)
                };
                self.query_node(first, q, best_d2, best_i);
                if diff * diff <= *best_d2 {
                    self.query_node(second, q, best_d2, best_i);
                }
            }
        }
    }
}

fn nn_batch(tree: &KdTree3, qs: &[f64], gate: f64) -> (Vec<f64>, Vec<usize>) {
    let n = qs.len() / 3;
    let mut d = Vec::with_capacity(n);
    let mut idx = Vec::with_capacity(n);
    if n >= 256 {
        let pairs: Vec<(f64, usize)> = pool().install(|| {
            (0..n)
                .into_par_iter()
                .map(|i| tree.query([qs[i * 3], qs[i * 3 + 1], qs[i * 3 + 2]], gate))
                .collect()
        });
        for (di, ii) in pairs {
            d.push(di);
            idx.push(ii);
        }
    } else {
        for i in 0..n {
            let (di, ii) = tree.query([qs[i * 3], qs[i * 3 + 1], qs[i * 3 + 2]], gate);
            d.push(di);
            idx.push(ii);
        }
    }
    (d, idx)
}

fn median_1d(col: &[f64]) -> f64 {
    let n = col.len();
    if n == 0 {
        return f64::NAN;
    }
    let mut s = col.to_vec();
    s.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    if n % 2 == 1 {
        s[n / 2]
    } else {
        0.5 * (s[n / 2 - 1] + s[n / 2])
    }
}

fn median_axis(diffs: &[f64]) -> [f64; 3] {
    // np.median on an (N,3) array along axis=0; N==0 -> NaN (numpy semantics).
    let n = diffs.len() / 3;
    let mut out = [f64::NAN; 3];
    for a in 0..3 {
        let col: Vec<f64> = (0..n).map(|i| diffs[i * 3 + a]).collect();
        out[a] = median_1d(&col);
    }
    out
}

fn quantile_axis(col: &[f64], q: f64) -> f64 {
    // np.quantile linear interpolation on a sorted copy.
    if col.is_empty() {
        return f64::NAN;
    }
    let mut s = col.to_vec();
    s.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    let n = s.len();
    let vi = q * (n as f64 - 1.0);
    let lo = (vi.floor() as usize).min(n - 1);
    let hi = (lo + 1).min(n - 1);
    let g = vi - lo as f64;
    s[lo] + (s[hi] - s[lo]) * g
}

fn trimmed_mean_75(diffs: &[f64]) -> [f64; 3] {
    // _trimmed_mean_75: per-axis symmetric 75% trimmed mean (12.5%/87.5% clip);
    // <8 rows -> plain mean; empty selection -> median.
    let n = diffs.len() / 3;
    let mut out = [0.0f64; 3];
    if n == 0 {
        return out;
    }
    if n < 8 {
        for a in 0..3 {
            let mut s = 0.0;
            for i in 0..n {
                s += diffs[i * 3 + a];
            }
            out[a] = s / n as f64;
        }
        return out;
    }
    for a in 0..3 {
        let col: Vec<f64> = (0..n).map(|i| diffs[i * 3 + a]).collect();
        let lo_q = quantile_axis(&col, 0.125);
        let hi_q = quantile_axis(&col, 0.875);
        let sel: Vec<f64> = col.iter().copied().filter(|&v| v >= lo_q && v <= hi_q).collect();
        out[a] = if sel.is_empty() {
            median_1d(&col)
        } else {
            sel.iter().sum::<f64>() / sel.len() as f64
        };
    }
    out
}

fn percentile_dist(dists: &[f64], q: f64) -> f64 {
    quantile_axis(dists, q / 100.0)
}

/// Jacobi eigendecomposition of a symmetric 4x4 (Horn quaternion matrix).
/// Returns eigenvector of the LARGEST eigenvalue as [w, x, y, z].
fn jacobi_largest_eigenvec4(m: &[[f64; 4]; 4]) -> [f64; 4] {
    let mut a = *m;
    let mut v = [[0.0f64; 4]; 4];
    for i in 0..4 {
        v[i][i] = 1.0;
    }
    for _ in 0..100 {
        // largest off-diagonal
        let (mut p, mut q, mut mx) = (0usize, 1usize, 0.0f64);
        for i in 0..4 {
            for j in (i + 1)..4 {
                if a[i][j].abs() > mx {
                    mx = a[i][j].abs();
                    p = i;
                    q = j;
                }
            }
        }
        if mx < 1e-15 {
            break;
        }
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        let theta = 0.5 * (aqq - app) / apq;
        let t = if theta >= 0.0 {
            1.0 / (theta + (1.0 + theta * theta).sqrt())
        } else {
            1.0 / (theta - (1.0 + theta * theta).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        for i in 0..4 {
            let aip = a[i][p];
            let aiq = a[i][q];
            a[i][p] = c * aip - s * aiq;
            a[i][q] = s * aip + c * aiq;
        }
        for j in 0..4 {
            let apj = a[p][j];
            let aqj = a[q][j];
            a[p][j] = c * apj - s * aqj;
            a[q][j] = s * apj + c * aqj;
        }
        for i in 0..4 {
            let vip = v[i][p];
            let viq = v[i][q];
            v[i][p] = c * vip - s * viq;
            v[i][q] = s * vip + c * viq;
        }
    }
    let (mut bi, mut bv) = (0usize, a[0][0]);
    for i in 1..4 {
        if a[i][i] > bv {
            bv = a[i][i];
            bi = i;
        }
    }
    let mut q4 = [v[0][bi], v[1][bi], v[2][bi], v[3][bi]];
    let n = (q4[0] * q4[0] + q4[1] * q4[1] + q4[2] * q4[2] + q4[3] * q4[3]).sqrt();
    if n > 0.0 {
        for x in q4.iter_mut() {
            *x /= n;
        }
    }
    q4
}

/// Horn absolute orientation: best rotation mapping b -> a on centred pairs.
/// Returns 3x3 row-major rotation (identity on degenerate input).
fn horn_rotation(a_flat: &[f64], b_flat: &[f64]) -> [f64; 9] {
    let n = a_flat.len() / 3;
    if n == 0 || b_flat.len() / 3 != n {
        return [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    }
    let mut ca = [0.0f64; 3];
    let mut cb = [0.0f64; 3];
    for i in 0..n {
        for d in 0..3 {
            ca[d] += a_flat[i * 3 + d];
            cb[d] += b_flat[i * 3 + d];
        }
    }
    for d in 0..3 {
        ca[d] /= n as f64;
        cb[d] /= n as f64;
    }
    // M = Σ a' b'^T  (row-major 3x3)
    let mut m = [[0.0f64; 3]; 3];
    for i in 0..n {
        let av = [a_flat[i * 3] - ca[0], a_flat[i * 3 + 1] - ca[1], a_flat[i * 3 + 2] - ca[2]];
        let bv = [b_flat[i * 3] - cb[0], b_flat[i * 3 + 1] - cb[1], b_flat[i * 3 + 2] - cb[2]];
        for r in 0..3 {
            for c in 0..3 {
                m[r][c] += av[r] * bv[c];
            }
        }
    }
    let (sxx, sxy, sxz) = (m[0][0], m[0][1], m[0][2]);
    let (syx, syy, syz) = (m[1][0], m[1][1], m[1][2]);
    let (szx, szy, szz) = (m[2][0], m[2][1], m[2][2]);
    let tr = sxx + syy + szz;
    let nm = [
        [tr, syz - szy, szx - sxz, sxy - syx],
        [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
        [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
        [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
    ];
    let q = jacobi_largest_eigenvec4(&nm);
    let (w, x, y, z) = (q[0], q[1], q[2], q[3]);
    // rotation mapping b -> a (Horn): quaternion (w, x, y, z)
    [
        1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y),
        2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x),
        2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y),
    ]
}

pub(crate) struct IcpResult {
    pub shift: [f64; 3],
    pub rot: [f64; 9],
    pub iters: usize,
    pub converged: bool,
    pub aborted: bool,
    pub aborted_gate: usize,
    pub n_pairs: usize,
    pub post_median_m: Option<f64>,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn trimmed_icp_core(
    p1: &[f64],
    p2: &[f64],
    gates: &[f64],
    max_iters: usize,
    bidirectional: bool,
    step_mode: &str,
    trim_pct: f64,
    trim_floor_m: f64,
    min_pairs: usize,
    eps: f64,
    translation_only: bool,
) -> IcpResult {
    let n2 = p2.len() / 3;
    let tree1 = KdTree3::build(p1);
    let mut t = [0.0f64; 3];
    let mut r_acc = [1.0f64, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let mut iters = 0usize;
    let mut converged = false;
    let mut aborted = false;
    let mut aborted_gate = 0usize;
    let mut n_pairs = 0usize;
    let last_gate = *gates.last().unwrap_or(&1e-6);

    'outer: for (gi, &gate) in gates.iter().enumerate() {
        for _ in 0..max_iters {
            iters += 1;
            // q2 = R_acc * p2 + t
            let mut q2 = vec![0.0f64; n2 * 3];
            for i in 0..n2 {
                let bx = p2[i * 3];
                let by = p2[i * 3 + 1];
                let bz = p2[i * 3 + 2];
                q2[i * 3] = r_acc[0] * bx + r_acc[1] * by + r_acc[2] * bz + t[0];
                q2[i * 3 + 1] = r_acc[3] * bx + r_acc[4] * by + r_acc[5] * bz + t[1];
                q2[i * 3 + 2] = r_acc[6] * bx + r_acc[7] * by + r_acc[8] * bz + t[2];
            }
            let (d12, idx12) = nn_batch(&tree1, &q2, gate);
            let m12: Vec<usize> = (0..n2).filter(|&i| idx12[i] != usize::MAX).collect();
            if bidirectional {
                let tree_q = KdTree3::build(&q2);
                let (_d21, idx21) = nn_batch(&tree_q, p1, gate);
                let m21: Vec<usize> = (0..p1.len() / 3).filter(|&i| idx21[i] != usize::MAX).collect();
                n_pairs = m12.len().min(m21.len());
                if m12.len() < min_pairs || m21.len() < min_pairs {
                    aborted = true;
                    aborted_gate = gi;
                    break 'outer;
                }
                let mut diffs12 = Vec::with_capacity(m12.len() * 3);
                for &i in &m12 {
                    let j = idx12[i];
                    for d in 0..3 {
                        diffs12.push(p1[j * 3 + d] - q2[i * 3 + d]);
                    }
                }
                let mut diffs21 = Vec::with_capacity(m21.len() * 3);
                for &i in &m21 {
                    let j = idx21[i];
                    for d in 0..3 {
                        diffs21.push(p1[i * 3 + d] - q2[j * 3 + d]);
                    }
                }
                let (s1, s2) = if step_mode == "median" {
                    (median_axis(&diffs12), median_axis(&diffs21))
                } else {
                    (trimmed_mean_75(&diffs12), trimmed_mean_75(&diffs21))
                };
                let step = [0.5 * (s1[0] + s2[0]), 0.5 * (s1[1] + s2[1]), 0.5 * (s1[2] + s2[2])];
                t[0] += step[0];
                t[1] += step[1];
                t[2] += step[2];
                let sn = (step[0] * step[0] + step[1] * step[1] + step[2] * step[2]).sqrt();
                if sn < eps {
                    converged = true;
                    break;
                }
            } else {
                n_pairs = m12.len();
                if m12.len() < min_pairs {
                    break 'outer;
                }
                let keep_thr = percentile_dist(
                    &m12.iter().map(|&i| d12[i]).collect::<Vec<f64>>(),
                    trim_pct,
                )
                .max(trim_floor_m);
                let mut diffs = Vec::with_capacity(m12.len() * 3);
                let mut a_pts = Vec::new();
                let mut b_pts = Vec::new();
                for &i in &m12 {
                    if d12[i] <= keep_thr {
                        let j = idx12[i];
                        for d in 0..3 {
                            diffs.push(p1[j * 3 + d] - q2[i * 3 + d]);
                            a_pts.push(p1[j * 3 + d]);
                            b_pts.push(q2[i * 3 + d]);
                        }
                    }
                }
                if translation_only {
                    let step = if step_mode == "trimmed_mean_75" {
                        trimmed_mean_75(&diffs)
                    } else {
                        median_axis(&diffs)
                    };
                    t[0] += step[0];
                    t[1] += step[1];
                    t[2] += step[2];
                    let sn = (step[0] * step[0] + step[1] * step[1] + step[2] * step[2]).sqrt();
                    if sn < eps {
                        converged = true;
                        break;
                    }
                } else {
                    // Kabsch increment on kept pairs: q2 -> p1
                    let np = a_pts.len() / 3;
                    if np < 3 {
                        break 'outer;
                    }
                    let dr = horn_rotation(&a_pts, &b_pts);
                    // centroids of kept a/b
                    let mut ca = [0.0f64; 3];
                    let mut cb = [0.0f64; 3];
                    for i in 0..np {
                        for d in 0..3 {
                            ca[d] += a_pts[i * 3 + d];
                            cb[d] += b_pts[i * 3 + d];
                        }
                    }
                    for d in 0..3 {
                        ca[d] /= np as f64;
                        cb[d] /= np as f64;
                    }
                    // incremental transform on current q2: p' = dr*(p - cb) + ca
                    let dt = [
                        ca[0] - (dr[0] * cb[0] + dr[1] * cb[1] + dr[2] * cb[2]),
                        ca[1] - (dr[3] * cb[0] + dr[4] * cb[1] + dr[5] * cb[2]),
                        ca[2] - (dr[6] * cb[0] + dr[7] * cb[1] + dr[8] * cb[2]),
                    ];
                    // compose: T_new(p) = dr*(T(p) - cb) + ca = dr*R p + dr*(t - cb) + ca
                    let mut r_new = [0.0f64; 9];
                    for rr in 0..3 {
                        for cc in 0..3 {
                            r_new[rr * 3 + cc] = dr[rr * 3] * r_acc[cc]
                                + dr[rr * 3 + 1] * r_acc[3 + cc]
                                + dr[rr * 3 + 2] * r_acc[6 + cc];
                        }
                    }
                    let t_new = [
                        dr[0] * (t[0] - cb[0]) + dr[1] * (t[1] - cb[1]) + dr[2] * (t[2] - cb[2]) + ca[0],
                        dr[3] * (t[0] - cb[0]) + dr[4] * (t[1] - cb[1]) + dr[5] * (t[2] - cb[2]) + ca[1],
                        dr[6] * (t[0] - cb[0]) + dr[7] * (t[1] - cb[1]) + dr[8] * (t[2] - cb[2]) + ca[2],
                    ];
                    let dtn = (dt[0] * dt[0] + dt[1] * dt[1] + dt[2] * dt[2]).sqrt();
                    r_acc = r_new;
                    t = t_new;
                    if dtn < eps {
                        converged = true;
                        break;
                    }
                }
            }
        }
    }

    // final residual: median NN distance of moving cloud at final transform
    let mut q2 = vec![0.0f64; n2 * 3];
    for i in 0..n2 {
        let bx = p2[i * 3];
        let by = p2[i * 3 + 1];
        let bz = p2[i * 3 + 2];
        q2[i * 3] = r_acc[0] * bx + r_acc[1] * by + r_acc[2] * bz + t[0];
        q2[i * 3 + 1] = r_acc[3] * bx + r_acc[4] * by + r_acc[5] * bz + t[1];
        q2[i * 3 + 2] = r_acc[6] * bx + r_acc[7] * by + r_acc[8] * bz + t[2];
    }
    let (d_post, idx_post) = nn_batch(&tree1, &q2, last_gate);
    let post: Vec<f64> = (0..n2)
        .filter(|&i| idx_post[i] != usize::MAX)
        .map(|i| d_post[i])
        .collect();
    let post_median_m = if post.is_empty() {
        None
    } else {
        Some(median_1d(&post))
    };

    IcpResult {
        shift: t,
        rot: r_acc,
        iters,
        converged,
        aborted,
        aborted_gate,
        n_pairs,
        post_median_m,
    }
}

#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (
    p1, p2, gates_m, max_iters=15, bidirectional=false, step_mode="median",
    trim_pct=80.0, trim_floor_m=1e-4, min_pairs=30, eps_m=1e-5,
    translation_only=true
))]
pub(crate) fn trimmed_icp_rigid(
    py: Python<'_>,
    p1: PyReadonlyArray2<'_, f64>,
    p2: PyReadonlyArray2<'_, f64>,
    gates_m: Vec<f64>,
    max_iters: usize,
    bidirectional: bool,
    step_mode: &str,
    trim_pct: f64,
    trim_floor_m: f64,
    min_pairs: usize,
    eps_m: f64,
    translation_only: bool,
) -> PyResult<Py<PyDict>> {
    let a1 = p1.as_array();
    let a2 = p2.as_array();
    if a1.shape().len() != 2 || a1.shape()[1] != 3 || a2.shape().len() != 2 || a2.shape()[1] != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "p1/p2 must be (N, 3) arrays",
        ));
    }
    if gates_m.is_empty() || gates_m.iter().any(|g| !g.is_finite() || *g <= 0.0) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "gates_m must be non-empty finite positive values",
        ));
    }
    if step_mode != "median" && step_mode != "trimmed_mean_75" {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "step_mode must be 'median' or 'trimmed_mean_75'",
        ));
    }
    if !(trim_pct > 0.0 && trim_pct <= 100.0) || !trim_floor_m.is_finite() || trim_floor_m < 0.0
        || !eps_m.is_finite() || eps_m <= 0.0
    {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "trim_pct/trim_floor_m/eps_m out of range",
        ));
    }
    let s1 = a1.as_standard_layout();
    let p1v: Vec<f64> = s1.iter().copied().collect();
    let s2 = a2.as_standard_layout();
    let p2v: Vec<f64> = s2.iter().copied().collect();
    if !p1v.iter().all(|v| v.is_finite()) || !p2v.iter().all(|v| v.is_finite()) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "p1/p2 must be finite",
        ));
    }

    let res = py.detach(|| {
        trimmed_icp_core(
            &p1v, &p2v, &gates_m, max_iters, bidirectional, step_mode,
            trim_pct, trim_floor_m, min_pairs, eps_m, translation_only,
        )
    });

    let out = PyDict::new(py);
    out.set_item("shift_xyz_m", PyArray1::from_vec(py, res.shift.to_vec()))?;
    out.set_item("rot", PyArray1::from_vec(py, res.rot.to_vec()))?;
    out.set_item("iters", res.iters)?;
    out.set_item("converged", res.converged)?;
    out.set_item("aborted", res.aborted)?;
    out.set_item("aborted_gate", res.aborted_gate)?;
    out.set_item("n_pairs", res.n_pairs)?;
    out.set_item("post_median_3d_m", res.post_median_m)?;
    Ok(out.into())
}

// ---------------------------------------------------------------------------
// nbv_visibility_gain_batch — _hint_rays batched over candidate poses (T4)
// ---------------------------------------------------------------------------
//
// For each candidate camera pose: project shadow voxels to camera frame,
// keep framed pixels, ray-march each ray's samples (256-row chunking and
// per-chunk sample count exactly like the Python reference), mark a bin seen
// iff no sampled voxel is OCC. Returns per-candidate unique-bin counts.

#[allow(clippy::too_many_arguments)]
pub(crate) fn hint_rays_count(
    grid: &[u8],
    shape: [usize; 3],
    grid_origin: [f64; 3],
    vs: f64,
    bounds: &[[f64; 2]; 3],
    shadow: &[f64],
    k: &[f64; 9],
    t_cand: &[f64; 16],
    img_w: usize,
    img_h: usize,
    margin_px: i64,
    min_d: f64,
    max_d: f64,
    bin_factor: i64,
    occ_state: u8,
) -> i64 {
    let (fx, fy, cx, cy) = (k[0], k[4], k[2], k[5]);
    let r = [
        [t_cand[0], t_cand[1], t_cand[2]],
        [t_cand[4], t_cand[5], t_cand[6]],
        [t_cand[8], t_cand[9], t_cand[10]],
    ];
    let origin = [t_cand[3], t_cand[7], t_cand[11]];
    let n_pts = shadow.len() / 3;
    let step = 0.5 * vs;
    let mut seen: std::collections::HashSet<(i64, i64)> = std::collections::HashSet::new();

    // per Python: valid -> framed filter, then delta in base frame
    let mut uv_ok: Vec<(f64, f64)> = Vec::new();
    let mut delta_ok: Vec<[f64; 3]> = Vec::new();
    for i in 0..n_pts {
        let dx = shadow[i * 3] - origin[0];
        let dy = shadow[i * 3 + 1] - origin[1];
        let dz = shadow[i * 3 + 2] - origin[2];
        let pxc = dx * r[0][0] + dy * r[1][0] + dz * r[2][0];
        let pyc = dx * r[0][1] + dy * r[1][1] + dz * r[2][1];
        let pzc = dx * r[0][2] + dy * r[1][2] + dz * r[2][2];
        if !(pzc >= min_d && pzc <= max_d) {
            continue;
        }
        let u = pxc * fx / pzc + cx;
        let v = pyc * fy / pzc + cy;
        if !(u >= margin_px as f64
            && v >= margin_px as f64
            && u < (img_w as i64 - margin_px) as f64
            && v < (img_h as i64 - margin_px) as f64)
        {
            continue;
        }
        uv_ok.push((u, v));
        delta_ok.push([dx, dy, dz]);
    }
    let step_bin = bin_factor.max(1) as f64;
    for start in (0..delta_ok.len()).step_by(256) {
        let end = (start + 256).min(delta_ok.len());
        let chunk = &delta_ok[start..end];
        let mut max_norm = 0.0f64;
        for d in chunk {
            let nn = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            if nn > max_norm {
                max_norm = nn;
            }
        }
        let n_samp = ((max_norm / step).ceil() as usize).max(1);
        for (j, d) in chunk.iter().enumerate() {
            let (u, v) = uv_ok[start + j];
            let bu = (u / step_bin).floor() as i64;
            let bv = (v / step_bin).floor() as i64;
            let mut blocked = false;
            for s in 0..n_samp {
                let frac = s as f64 / n_samp as f64;
                let px = origin[0] + d[0] * frac;
                let py = origin[1] + d[1] * frac;
                let pz = origin[2] + d[2] * frac;
                let ix = ((px - grid_origin[0]) / vs).floor() as i64;
                let iy = ((py - grid_origin[1]) / vs).floor() as i64;
                let iz = ((pz - grid_origin[2]) / vs).floor() as i64;
                let idx_ok = ix >= 0
                    && (ix as usize) < shape[0]
                    && iy >= 0
                    && (iy as usize) < shape[1]
                    && iz >= 0
                    && (iz as usize) < shape[2];
                let in_bounds = idx_ok
                    && px >= bounds[0][0]
                    && px <= bounds[0][1]
                    && py >= bounds[1][0]
                    && py <= bounds[1][1]
                    && pz >= bounds[2][0]
                    && pz <= bounds[2][1];
                if in_bounds
                    && grid[(ix as usize * shape[1] + iy as usize) * shape[2] + iz as usize] == occ_state
                {
                    blocked = true;
                    break;
                }
            }
            if !blocked {
                seen.insert((bu, bv));
            }
        }
    }
    seen.len() as i64
}

#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (
    grid, bounds_m, voxel_size_m, shadow_pts, k, t_cands,
    img_hw, margin_px, min_depth_m, max_depth_m, distance_m, occ_state
))]
pub(crate) fn nbv_visibility_gain_batch(
    py: Python<'_>,
    grid: PyReadonlyArray3<'_, u8>,
    bounds_m: PyReadonlyArray2<'_, f64>,
    voxel_size_m: f64,
    shadow_pts: PyReadonlyArray2<'_, f64>,
    k: PyReadonlyArray2<'_, f64>,
    t_cands: PyReadonlyArray3<'_, f64>,
    img_hw: (usize, usize),
    margin_px: i64,
    min_depth_m: f64,
    max_depth_m: f64,
    distance_m: f64,
    occ_state: u8,
) -> PyResult<Py<PyArray1<i64>>> {
    let ga = grid.as_array();
    let shape = [ga.shape()[0], ga.shape()[1], ga.shape()[2]];
    if shape.iter().any(|&s| s == 0) {
        return Err(pyo3::exceptions::PyValueError::new_err("grid must be non-empty"));
    }
    let ba = bounds_m.as_array();
    if ba.shape() != [3, 2] {
        return Err(pyo3::exceptions::PyValueError::new_err("bounds_m must be (3, 2)"));
    }
    let b_s = ba.as_standard_layout();
    let b_v: Vec<f64> = b_s.iter().copied().collect();
    let bounds = [[b_v[0], b_v[1]], [b_v[2], b_v[3]], [b_v[4], b_v[5]]];
    if !voxel_size_m.is_finite() || voxel_size_m <= 0.0 {
        return Err(pyo3::exceptions::PyValueError::new_err("voxel_size_m must be > 0"));
    }
    let sa = shadow_pts.as_array();
    if sa.shape().len() != 2 || sa.shape()[1] != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err("shadow_pts must be (N, 3)"));
    }
    let ka = k.as_array();
    if ka.shape() != [3, 3] {
        return Err(pyo3::exceptions::PyValueError::new_err("K must have shape (3, 3)"));
    }
    let k_std = ka.as_standard_layout();
    let k_v: Vec<f64> = k_std.iter().copied().collect();
    if !k_v.iter().all(|v| v.is_finite()) || k_v[0].abs() <= 1e-12 || k_v[4].abs() <= 1e-12 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "K must be finite with non-zero fx/fy",
        ));
    }
    let g_s = ga.as_standard_layout();
    let g_v: Vec<u8> = g_s.iter().copied().collect();
    let sh_s = sa.as_standard_layout();
    let sh_v: Vec<f64> = sh_s.iter().copied().collect();
    let ta = t_cands.as_array();
    let n_cand = ta.shape()[0];
    if ta.shape()[1] != 4 || ta.shape()[2] != 4 {
        return Err(pyo3::exceptions::PyValueError::new_err("t_cands must be (C, 4, 4)"));
    }
    let t_s = ta.as_standard_layout();
    let t_v: Vec<f64> = t_s.iter().copied().collect();
    if !min_depth_m.is_finite() || !max_depth_m.is_finite() || !(min_depth_m > 0.0 && max_depth_m > min_depth_m) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "min_depth_m/max_depth_m must satisfy 0 < min < max",
        ));
    }
    if !distance_m.is_finite() || distance_m <= 0.0 {
        return Err(pyo3::exceptions::PyValueError::new_err("distance_m must be > 0"));
    }
    let (fx, fy) = (k_v[0], k_v[4]);
    let bin_factor = ((fx.min(fy) * voxel_size_m / distance_m) as i64).max(1);
    let origin = [bounds[0][0], bounds[1][0], bounds[2][0]];

    let counts: Vec<i64> = py.detach(|| {
        pool().install(|| {
            (0..n_cand)
                .into_par_iter()
                .map(|c| {
                    let mut t16 = [0f64; 16];
                    t16.copy_from_slice(&t_v[c * 16..(c + 1) * 16]);
                    let mut k9 = [0f64; 9];
                    k9.copy_from_slice(&k_v[..9]);
                    hint_rays_count(
                        &g_v, shape, origin, voxel_size_m, &bounds, &sh_v, &k9, &t16,
                        img_hw.1, img_hw.0, margin_px, min_depth_m, max_depth_m,
                        bin_factor, occ_state,
                    )
                })
                .collect()
        })
    });
    Ok(PyArray1::from_vec(py, counts).into())
}

// ---------------------------------------------------------------------------
// N8: symmetric_nn_stats_core — parallel KD-tree mutual NN 3D/XY/Z residuals
// ---------------------------------------------------------------------------

fn uniform_downsample_pts3(pts: &[f64], max_n: usize) -> Vec<f64> {
    let n = pts.len() / 3;
    if max_n == 0 || n <= max_n {
        return pts.to_vec();
    }
    let mut out = Vec::with_capacity(max_n * 3);
    if max_n == 1 {
        out.extend_from_slice(&pts[0..3]);
        return out;
    }
    let step = ((n - 1) as f64) / ((max_n - 1) as f64);
    for i in 0..max_n {
        let idx = if i + 1 == max_n {
            n - 1
        } else {
            ((i as f64) * step).floor() as usize
        };
        out.extend_from_slice(&pts[idx * 3..idx * 3 + 3]);
    }
    out
}

#[pyfunction]
#[pyo3(signature = (pts1, pts2, max_pts=8000, max_dist_m=0.050))]
pub(crate) fn symmetric_nn_stats_core(
    py: Python<'_>,
    pts1: PyReadonlyArray2<'_, f64>,
    pts2: PyReadonlyArray2<'_, f64>,
    max_pts: usize,
    max_dist_m: f64,
) -> PyResult<Py<PyDict>> {
    let a1 = pts1.as_array();
    let a2 = pts2.as_array();
    if a1.ndim() != 2 || a1.shape()[1] != 3 || a2.ndim() != 2 || a2.shape()[1] != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "pts1 and pts2 must have shape (N, 3)",
        ));
    }
    if !max_dist_m.is_finite() || max_dist_m <= 0.0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "max_dist_m must be finite and > 0",
        ));
    }
    let s1 = a1.as_standard_layout();
    let s2 = a2.as_standard_layout();
    let v1: Vec<f64> = s1.iter().copied().collect();
    let v2: Vec<f64> = s2.iter().copied().collect();
    if v1.iter().any(|x| !x.is_finite()) || v2.iter().any(|x| !x.is_finite()) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "pts1 and pts2 must contain finite coordinates",
        ));
    }

    let stats = py.detach(|| -> Option<(usize, [f64; 7])> {
        let p1 = uniform_downsample_pts3(&v1, max_pts);
        let p2 = uniform_downsample_pts3(&v2, max_pts);
        let n1 = p1.len() / 3;
        let n2 = p2.len() / 3;
        if n1 < 20 || n2 < 20 {
            return Some((0, [0.0; 7]));
        }
        let (t1, t2) = pool().install(|| rayon::join(|| KdTree3::build(&p1), || KdTree3::build(&p2)));
        let ((d12, i12), (d21, i21)) = pool().install(|| {
            rayon::join(
                || nn_batch(&t2, &p1, max_dist_m),
                || nn_batch(&t1, &p2, max_dist_m),
            )
        });
        let c12 = d12.iter().zip(i12.iter()).filter(|(&d, &i)| d.is_finite() && i < n2).count();
        let c21 = d21.iter().zip(i21.iter()).filter(|(&d, &i)| d.is_finite() && i < n1).count();
        let n_ov = c12.min(c21);
        if c12 < 20 || c21 < 20 {
            return Some((n_ov, [f64::NAN; 7]));
        }
        let tot = c12 + c21;
        let mut d3 = Vec::with_capacity(tot);
        let mut dxy = Vec::with_capacity(tot);
        let mut dz = Vec::with_capacity(tot);
        let mut sq_sum = 0.0f64;
        for j in 0..n1 {
            if d12[j].is_finite() && i12[j] < n2 {
                let k = i12[j];
                let vx = (p2[k * 3] - p1[j * 3]) * 1000.0;
                let vy = (p2[k * 3 + 1] - p1[j * 3 + 1]) * 1000.0;
                let vz = (p2[k * 3 + 2] - p1[j * 3 + 2]) * 1000.0;
                let norm2 = vx * vx + vy * vy + vz * vz;
                d3.push(norm2.sqrt());
                dxy.push(vx.hypot(vy));
                dz.push(vz.abs());
                sq_sum += norm2;
            }
        }
        for j in 0..n2 {
            if d21[j].is_finite() && i21[j] < n1 {
                let k = i21[j];
                let vx = (p1[k * 3] - p2[j * 3]) * 1000.0;
                let vy = (p1[k * 3 + 1] - p2[j * 3 + 1]) * 1000.0;
                let vz = (p1[k * 3 + 2] - p2[j * 3 + 2]) * 1000.0;
                let norm2 = vx * vx + vy * vy + vz * vz;
                d3.push(norm2.sqrt());
                dxy.push(vx.hypot(vy));
                dz.push(vz.abs());
                sq_sum += norm2;
            }
        }
        let med3 = median_1d(&d3);
        let p90_3 = percentile_dist(&d3, 90.0);
        let rms3 = (sq_sum / (tot as f64)).sqrt();
        let med_xy = median_1d(&dxy);
        let p90_xy = percentile_dist(&dxy, 90.0);
        let med_z = median_1d(&dz);
        let p90_z = percentile_dist(&dz, 90.0);
        Some((n_ov, [med3, p90_3, rms3, med_xy, p90_xy, med_z, p90_z]))
    });

    let out = PyDict::new(py);
    let (n_ov, vals) = stats.unwrap_or((0, [f64::NAN; 7]));
    out.set_item("n_overlap", n_ov)?;
    if n_ov >= 20 && vals[0].is_finite() {
        out.set_item("median_3d_mm", vals[0])?;
        out.set_item("p90_3d_mm", vals[1])?;
        out.set_item("rms_3d_mm", vals[2])?;
        out.set_item("median_xy_mm", vals[3])?;
        out.set_item("p90_xy_mm", vals[4])?;
        out.set_item("median_z_mm", vals[5])?;
        out.set_item("p90_z_mm", vals[6])?;
    }
    Ok(out.into())
}

// ---------------------------------------------------------------------------
// N9 helper: occ_connected_components_stats_core — 8-CC + per-blob voxel counts
// ---------------------------------------------------------------------------

#[pyfunction]
#[pyo3(signature = (occ, min_voxels))]
pub(crate) fn occ_connected_components_stats_core(
    py: Python<'_>,
    occ: PyReadonlyArray3<'_, bool>,
    min_voxels: usize,
) -> PyResult<Py<PyDict>> {
    let oa = occ.as_array();
    let (nx, ny, nz) = (oa.shape()[0], oa.shape()[1], oa.shape()[2]);
    if nx == 0 || ny == 0 || nz == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err("occ must be non-empty"));
    }
    let o_std = oa.as_standard_layout();
    let o_slice = o_std.as_slice().unwrap();

    let (labels, blob_vox, blob_bounds) = py.detach(|| {
        let nxy = nx * ny;
        let mut fg_xy = vec![false; nxy];
        let mut col_cnt = vec![0usize; nxy];
        let mut col_zmin = vec![nz; nxy];
        let mut col_zmax = vec![0usize; nxy];
        for ix in 0..nx {
            for iy in 0..ny {
                let xy = ix * ny + iy;
                let base = xy * nz;
                let mut cnt = 0usize;
                let mut zmin = nz;
                let mut zmax = 0usize;
                for iz in 0..nz {
                    if o_slice[base + iz] {
                        cnt += 1;
                        if iz < zmin {
                            zmin = iz;
                        }
                        if iz > zmax {
                            zmax = iz;
                        }
                    }
                }
                if cnt > 0 {
                    fg_xy[xy] = true;
                    col_cnt[xy] = cnt;
                    col_zmin[xy] = zmin;
                    col_zmax[xy] = zmax;
                }
            }
        }

        // Two-pass 8-connected components on fg_xy (nx, ny)
        let mut raw_lab = vec![0u32; nxy];
        let mut parent: Vec<u32> = vec![0];
        let find = |par: &mut Vec<u32>, mut x: u32| -> u32 {
            while par[x as usize] != x {
                let p = par[x as usize];
                par[x as usize] = par[p as usize];
                x = par[x as usize];
            }
            x
        };
        let unite = |par: &mut Vec<u32>, a: u32, b: u32| {
            let ra = find(par, a);
            let rb = find(par, b);
            if ra < rb {
                par[rb as usize] = ra;
            } else if rb < ra {
                par[ra as usize] = rb;
            }
        };

        let mut next_id = 1u32;
        for ix in 0..nx {
            for iy in 0..ny {
                let xy = ix * ny + iy;
                if !fg_xy[xy] {
                    continue;
                }
                let mut nbrs = [0u32; 4];
                let mut nn = 0usize;
                if ix > 0 && iy > 0 {
                    let l = raw_lab[(ix - 1) * ny + (iy - 1)];
                    if l > 0 {
                        nbrs[nn] = l;
                        nn += 1;
                    }
                }
                if ix > 0 {
                    let l = raw_lab[(ix - 1) * ny + iy];
                    if l > 0 {
                        nbrs[nn] = l;
                        nn += 1;
                    }
                }
                if ix > 0 && iy + 1 < ny {
                    let l = raw_lab[(ix - 1) * ny + (iy + 1)];
                    if l > 0 {
                        nbrs[nn] = l;
                        nn += 1;
                    }
                }
                if iy > 0 {
                    let l = raw_lab[ix * ny + (iy - 1)];
                    if l > 0 {
                        nbrs[nn] = l;
                        nn += 1;
                    }
                }
                if nn == 0 {
                    let id = next_id;
                    next_id += 1;
                    parent.push(id);
                    raw_lab[xy] = id;
                } else {
                    let mut root = find(&mut parent, nbrs[0]);
                    for &k in &nbrs[1..nn] {
                        unite(&mut parent, root, k);
                        root = find(&mut parent, root);
                    }
                    raw_lab[xy] = root;
                }
            }
        }

        let num_raw = next_id as usize;
        let mut root_vox = vec![0usize; num_raw];
        let mut root_bounds = vec![[nx, ny, nz, 0usize, 0usize, 0usize]; num_raw];
        for ix in 0..nx {
            for iy in 0..ny {
                let xy = ix * ny + iy;
                if raw_lab[xy] == 0 {
                    continue;
                }
                let r = find(&mut parent, raw_lab[xy]) as usize;
                raw_lab[xy] = r as u32;
                root_vox[r] += col_cnt[xy];
                let b = &mut root_bounds[r];
                b[0] = b[0].min(ix);
                b[1] = b[1].min(iy);
                b[2] = b[2].min(col_zmin[xy]);
                b[3] = b[3].max(ix);
                b[4] = b[4].max(iy);
                b[5] = b[5].max(col_zmax[xy]);
            }
        }

        let mut remap = vec![0i32; num_raw];
        let mut kept_vox = Vec::new();
        let mut kept_bounds: Vec<[usize; 6]> = Vec::new();
        for r in 1..num_raw {
            if root_vox[r] >= min_voxels {
                kept_vox.push(root_vox[r] as i64);
                kept_bounds.push(root_bounds[r]);
                remap[r] = kept_vox.len() as i32;
            }
        }
        let mut out_lab = vec![0i32; nxy];
        for i in 0..nxy {
            let r = raw_lab[i] as usize;
            if r > 0 {
                out_lab[i] = remap[r];
            }
        }
        (out_lab, kept_vox, kept_bounds)
    });

    let out = PyDict::new(py);
    let lab_arr = Array2::from_shape_vec((nx, ny), labels)
        .map_err(|_| pyo3::exceptions::PyValueError::new_err("label reshape failed"))?;
    let nb = blob_bounds.len();
    let bounds_flat: Vec<i64> = blob_bounds
        .into_iter()
        .flat_map(|b| b.into_iter().map(|x| x as i64))
        .collect();
    let bounds_arr = Array2::from_shape_vec((nb, 6), bounds_flat)
        .map_err(|_| pyo3::exceptions::PyValueError::new_err("bounds reshape failed"))?;
    out.set_item("labels", PyArray2::from_owned_array(py, lab_arr))?;
    out.set_item("n_voxels", PyArray1::from_vec(py, blob_vox))?;
    out.set_item("bounds_ixyz", PyArray2::from_owned_array(py, bounds_arr))?;
    Ok(out.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edt_line_skips_inf_sites_cleanly() {
        let input = [f64::INFINITY, f64::INFINITY, 0.0, f64::INFINITY, 0.0];
        let mut out = [0f64; 5];
        let mut v = vec![0i64; 6];
        let mut z = vec![0f64; 7];
        edt_line(&input, &mut out, &mut v, &mut z);
        assert_eq!(out, [4.0, 1.0, 0.0, 1.0, 0.0]);
    }

    #[test]
    fn edt_3d_exact_euclidean() {
        let mut obs = vec![false; 3 * 3 * 3];
        obs[0] = true; // (0,0,0)
        let d = edt_3d(&obs, 3, 3, 3);
        assert!((d[0] - 0.0).abs() < 1e-12);
        // (2,2,2) -> sqrt(12)
        assert!((d[26] - 12.0f64.sqrt()).abs() < 1e-12);
    }

    #[test]
    fn neighbor_support_filter_drops_isolated_spike() {
        let mut mm = vec![500.0f32; 25];
        mm[12] = 900.0; // isolated center spike in 5x5 grid
        let valid = vec![true; 25];
        let drop = neighbor_support_filter_core(&mm, &valid, 5, 5, 12.0, 0.025, 3);
        assert!(drop[12]);
        assert!(!drop[0]);
        assert!(!drop[6]);
    }

    #[test]
    fn temporal_median_reset_clears_shape_and_buffer() {
        let mut tm = TemporalMedian {
            window: 3,
            cap: 3,
            min_mm: 140.0,
            max_mm: 950.0,
            h: 4,
            w: 5,
            buf: vec![400.0; 3 * 4 * 5],
            head: 2,
            count: 3,
        };
        tm.reset();
        assert_eq!(tm.h, 0);
        assert_eq!(tm.w, 0);
        assert_eq!(tm.head, 0);
        assert_eq!(tm.count, 0);
        assert!(tm.buf.is_empty());
    }

    #[test]
    fn kdtree3_matches_bruteforce_and_handles_outliers() {
        let mut pts = Vec::new();
        for i in 0..80 {
            let fi = i as f64;
            pts.push((fi * 0.37).sin() * 0.25);
            pts.push((fi * 0.73).cos() * 0.20);
            pts.push(0.05 + (fi * 0.19).sin() * 0.10);
        }
        // Extreme 100m outlier must not inflate memory or panic with tiny gate.
        pts.extend_from_slice(&[100.0, -100.0, 50.0]);
        let n = pts.len() / 3;
        let tree = KdTree3::build(&pts);
        let gate = 0.01;
        let mut queries = vec![[100.0, -100.0, 50.0], [0.0, 0.0, 0.05], [0.1, -0.1, 0.12]];
        for j in 0..30 {
            let fj = j as f64;
            queries.push([
                (fj * 0.51).sin() * 0.22,
                (fj * 0.89).cos() * 0.18,
                0.05 + (fj * 0.23).sin() * 0.09,
            ]);
        }
        for q in queries {
            let (d_kd, idx_kd) = tree.query(q, gate);
            let mut best_d2 = gate * gate;
            let mut best_i = usize::MAX;
            for i in 0..n {
                let dx = pts[i * 3] - q[0];
                let dy = pts[i * 3 + 1] - q[1];
                let dz = pts[i * 3 + 2] - q[2];
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 < best_d2 || (d2 == best_d2 && i < best_i) {
                    best_d2 = d2;
                    best_i = i;
                }
            }
            assert_eq!(idx_kd, best_i);
            if best_i == usize::MAX {
                assert!(d_kd.is_infinite());
            } else {
                assert!((d_kd - best_d2.sqrt()).abs() < 1e-12);
            }
        }
        // Empty tree returns (INF, MAX)
        let empty = KdTree3::build(&[]);
        let (de, ie) = empty.query([0.0, 0.0, 0.0], 0.05);
        assert!(de.is_infinite() && ie == usize::MAX);
    }

    #[test]
    fn median_1d_and_trimmed_mean_75_all_axes() {
        assert!((median_1d(&[5.0, 1.0, 3.0]) - 3.0).abs() < 1e-12);
        assert!((median_1d(&[10.0, 2.0, 6.0, 4.0]) - 5.0).abs() < 1e-12);
        // 10 rows per axis; verify y and z axes are independently trimmed and never collapsed to 0
        let mut diffs = Vec::new();
        for i in 0..10 {
            let v = i as f64;
            diffs.extend_from_slice(&[1.0 + v * 0.1, -5.0 + v * 0.2, 20.0 + v * 0.3]);
        }
        let tm = trimmed_mean_75(&diffs);
        assert!((tm[0] - 1.45).abs() < 1e-12);
        assert!((tm[1] - (-4.1)).abs() < 1e-12);
        assert!((tm[2] - 21.35).abs() < 1e-12);
    }
}
