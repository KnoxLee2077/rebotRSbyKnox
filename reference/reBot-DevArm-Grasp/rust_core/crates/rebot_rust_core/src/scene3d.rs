//! scene3d.rs — Rust kernels mirroring utils/scene_3d.py hot paths (task 20261129-03 T1).
//!
//! Parity contract: exact where Python is integer/bool logic; f64 within 1e-9,
//! f32 bit-exact or <=1 ULP. libm calls (cos/sin/hypot/sqrt) match CPython's
//! math module; np.rint -> f64::round_ties_even.

use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use rayon::prelude::*;
use std::sync::OnceLock;

pub const ABI_VERSION: u32 = 1;
pub const API_VERSION: &str = "rebot_rust_core/0.1.0";

fn pool() -> &'static rayon::ThreadPool {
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
    let k_s = ka
        .as_slice()
        .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("K not contiguous"))?
        .to_vec();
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
    let t_s = ta
        .as_slice()
        .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("T not contiguous"))?;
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
    let mm_v = mm.as_array().as_slice().ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err("mm must be C-contiguous")
    })?.to_vec();
    let va = valid.as_array();
    let (vh, vw) = (va.shape()[0], va.shape()[1]);
    if vh != h || vw != w {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "valid shape must match mm",
        ));
    }
    let valid_v = va.as_slice().ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err("valid must be C-contiguous")
    })?.to_vec();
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
        let src = mm.as_array().as_slice().ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err("mm must be C-contiguous")
        })?.to_vec();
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
    let vs_v = vs.as_array().as_slice().ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err("vs not contiguous")
    })?.to_vec();
    let us_v = us.as_array().as_slice().ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err("us not contiguous")
    })?.to_vec();
    let z_v = z_m.as_array().as_slice().ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err("z_m not contiguous")
    })?.to_vec();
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
fn edt_3d(obstacle: &[bool], nx: usize, ny: usize, nz: usize) -> Vec<f64> {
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
    let pts_w = pw.as_slice().ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err("pts_fg_world not contiguous")
    })?.to_vec();
    let pr = pts_fg_rgb.as_array();
    if pr.shape() != [n_pts, 3] {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "pts_fg_rgb must have shape (N, 3) matching pts_fg_world",
        ));
    }
    let pts_rgb = pr.as_slice().ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err("pts_fg_rgb not contiguous")
    })?.to_vec();
    let mm_a = med_mm.as_array();
    let (h_img, w_img) = (mm_a.shape()[0], mm_a.shape()[1]);
    let med = mm_a.as_slice().ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err("med_mm not contiguous")
    })?.to_vec();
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
}
