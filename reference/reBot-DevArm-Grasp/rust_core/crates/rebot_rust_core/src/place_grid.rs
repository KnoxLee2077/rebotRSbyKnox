//! place_grid.rs — Rust kernels for utils/place_plan.py `_prepare_place_surface_cloud`
//! numeric core (task 20261129-03 T2).
//!
//! Split contract: `place_grid_build` covers pixel->base cloud, ROI/self
//! filters, cell bucketing/quantile and the inside mask; `place_grid_finish`
//! covers residual/obstacle/median/mask emission. Plane fitting, hole filling
//! (cv2.boxFilter), percentile/median of known heights and all decision logic
//! stay in Python. Parity: f64 within 1e-9, bool/index exact.

use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rayon::prelude::*;

/// np.percentile(method='linear') on a mutable copy: sort ascending (NaN last,
/// mirroring np.sort), virtual index vi = q*(n-1)/100, lerp a+(b-a)*g.
fn percentile_linear(vals: &[f64], q: f64) -> f64 {
    if vals.is_empty() {
        return f64::NAN;
    }
    let mut s = vals.to_vec();
    s.sort_by(|a, b| {
        match (a.is_nan(), b.is_nan()) {
            (true, true) => std::cmp::Ordering::Equal,
            (true, false) => std::cmp::Ordering::Greater,
            (false, true) => std::cmp::Ordering::Less,
            _ => a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal),
        }
    });
    let n = s.len();
    let vi = q * (n as f64 - 1.0) / 100.0;
    let i = vi.floor();
    let idx_lo = if i < 0.0 { 0usize } else { (i as usize).min(n - 1) };
    let idx_hi = (idx_lo + 1).min(n - 1);
    let g = vi - idx_lo as f64;
    let a = s[idx_lo];
    let b = s[idx_hi];
    a + (b - a) * g
}

/// _zone_contains_xy with margin_m = 0 on a point offset (dx, dy).
/// `cy`/`sy` are cos/sin(zone.yaw_rad) precomputed by the caller.
/// half_xy -> rotated rect test, else radial test.
#[inline]
fn zone_contains_offset(
    dx: f64,
    dy: f64,
    cy: f64,
    sy: f64,
    half_xy: Option<(f64, f64)>,
    radius_m: f64,
) -> bool {
    if let Some((hx, hy)) = half_xy {
        let lx = cy * dx + sy * dy;
        let ly = -sy * dx + cy * dy;
        lx.abs() <= hx && ly.abs() <= hy
    } else {
        dx.hypot(dy) <= radius_m
    }
}

#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (
    us, vs, z_m, k, t_cb,
    center_xy, zone_yaw_rad, zone_half_xy, zone_radius_m, roi_radius_m,
    len_0, open_0, nu, nv, res, rx, ry,
    cell_height_quantile, z0_quantile, self_occlusion_depth_m
))]
pub(crate) fn place_grid_build(
    py: Python<'_>,
    us: PyReadonlyArray1<'_, i64>,
    vs: PyReadonlyArray1<'_, i64>,
    z_m: PyReadonlyArray1<'_, f64>,
    k: PyReadonlyArray2<'_, f64>,
    t_cb: PyReadonlyArray2<'_, f64>,
    center_xy: (f64, f64),
    zone_yaw_rad: f64,
    zone_half_xy: Option<(f64, f64)>,
    zone_radius_m: f64,
    roi_radius_m: f64,
    len_0: (f64, f64),
    open_0: (f64, f64),
    nu: usize,
    nv: usize,
    res: f64,
    rx: f64,
    ry: f64,
    cell_height_quantile: f64,
    z0_quantile: f64,
    self_occlusion_depth_m: f64,
) -> PyResult<Py<PyDict>> {
    let us_a = us.as_array();
    let us_s = us_a.as_standard_layout();
    let us_v: Vec<i64> = us_s.iter().copied().collect();
    let vs_a = vs.as_array();
    let vs_s = vs_a.as_standard_layout();
    let vs_v: Vec<i64> = vs_s.iter().copied().collect();
    let z_a = z_m.as_array();
    let z_s = z_a.as_standard_layout();
    let z_v: Vec<f64> = z_s.iter().copied().collect();
    let n = us_v.len();
    if vs_v.len() != n || z_v.len() != n {
        return Err(pyo3::exceptions::PyValueError::new_err("length mismatch"));
    }
    let (k_s, t4) = crate::scene3d::extract_k_t(k, t_cb)?;
    if nu == 0 || nv == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "nu and nv must be >= 1",
        ));
    }
    let _ncell = nu
        .checked_mul(nv)
        .filter(|&c| c <= 10_000_000)
        .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("grid size overflow"))?;
    if !res.is_finite() || res <= 0.0 || !rx.is_finite() || rx <= 0.0 || !ry.is_finite() || ry <= 0.0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "res, rx, and ry must be finite and > 0",
        ));
    }
    if !roi_radius_m.is_finite()
        || roi_radius_m <= 0.0
        || !zone_radius_m.is_finite()
        || !zone_yaw_rad.is_finite()
        || !self_occlusion_depth_m.is_finite()
        || !center_xy.0.is_finite()
        || !center_xy.1.is_finite()
        || !len_0.0.is_finite()
        || !len_0.1.is_finite()
        || !open_0.0.is_finite()
        || !open_0.1.is_finite()
    {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "place_grid_build geometric parameters must be finite",
        ));
    }
    if let Some((hx, hy)) = zone_half_xy {
        if !hx.is_finite() || hx <= 0.0 || !hy.is_finite() || hy <= 0.0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "zone_half_xy must be finite and > 0",
            ));
        }
    }
    if !cell_height_quantile.is_finite() || !(0.0..=1.0).contains(&cell_height_quantile) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "cell_height_quantile must be finite and in [0, 1]",
        ));
    }
    if !z0_quantile.is_finite() || !(0.0..=1.0).contains(&z0_quantile) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "z0_quantile must be finite and in [0, 1]",
        ));
    }

    let out = py.detach(|| {
        grid_build_core(
            &us_v, &vs_v, &z_v, &k_s, &t4,
            center_xy, zone_yaw_rad, zone_half_xy, zone_radius_m, roi_radius_m,
            len_0, open_0, nu, nv, res, rx, ry,
            cell_height_quantile, z0_quantile, self_occlusion_depth_m,
        )
    });

    let dict = PyDict::new(py);
    dict.set_item("H", PyArray1::from_vec(py, out.h))?;
    dict.set_item("counts", PyArray1::from_vec(py, out.counts))?;
    dict.set_item("inside", PyArray1::from_vec(py, out.inside))?;
    dict.set_item("known_raw", PyArray1::from_vec(py, out.known_raw))?;
    dict.set_item("XY", PyArray1::from_vec(py, out.xy))?;
    dict.set_item("uu", PyArray1::from_vec(py, out.uu))?;
    dict.set_item("vv", PyArray1::from_vec(py, out.vv))?;
    dict.set_item("nu", nu)?;
    dict.set_item("nv", nv)?;
    dict.set_item("roi_count", out.roi_count)?;
    dict.set_item("pts_base_count", out.pts_base_count)?;
    dict.set_item("inside_idx_count", out.inside_idx_count)?;
    dict.set_item("denom", out.denom)?;
    dict.set_item("coverage", out.coverage)?;
    Ok(dict.into())
}

struct GridBuildOut {
    h: Vec<f64>,
    counts: Vec<i32>,
    inside: Vec<bool>,
    known_raw: Vec<bool>,
    xy: Vec<f64>,
    uu: Vec<f64>,
    vv: Vec<f64>,
    roi_count: usize,
    pts_base_count: usize,
    inside_idx_count: usize,
    denom: usize,
    coverage: f64,
}

#[allow(clippy::too_many_arguments)]
fn grid_build_core(
    us: &[i64],
    vs: &[i64],
    z_m: &[f64],
    k: &[f64],
    t_cb: &[f64; 16],
    center_xy: (f64, f64),
    zone_yaw_rad: f64,
    zone_half_xy: Option<(f64, f64)>,
    zone_radius_m: f64,
    roi_radius_m: f64,
    len_0: (f64, f64),
    open_0: (f64, f64),
    nu: usize,
    nv: usize,
    res: f64,
    rx: f64,
    ry: f64,
    cell_height_quantile: f64,
    z0_quantile: f64,
    self_occlusion_depth_m: f64,
) -> GridBuildOut {
    let n = us.len();
    let ncell = nu * nv;
    let empty_out = |roi_count: usize, pts_base_count: usize, inside_idx_count: usize,
                     denom: usize, coverage: f64| GridBuildOut {
        h: vec![f64::NEG_INFINITY; ncell],
        counts: vec![0i32; ncell],
        inside: vec![false; ncell],
        known_raw: vec![false; ncell],
        xy: vec![0f64; ncell * 2],
        uu: vec![0f64; nu],
        vv: vec![0f64; nv],
        roi_count,
        pts_base_count,
        inside_idx_count,
        denom,
        coverage,
    };

    // backproject + transform -> pts_base (N,3) f64
    let fx = k[0];
    let fy = k[4];
    let cxk = k[2];
    let cyk = k[5];
    let mut bx = vec![0f64; n];
    let mut by = vec![0f64; n];
    let mut bz = vec![0f64; n];
    for i in 0..n {
        let z = z_m[i];
        let px = (us[i] as f64 - cxk) * z / fx;
        let py = (vs[i] as f64 - cyk) * z / fy;
        bx[i] = t_cb[0] * px + t_cb[1] * py + t_cb[2] * z + t_cb[3];
        by[i] = t_cb[4] * px + t_cb[5] * py + t_cb[6] * z + t_cb[7];
        bz[i] = t_cb[8] * px + t_cb[9] * py + t_cb[10] * z + t_cb[11];
    }

    // ROI mask (points)
    let cy = zone_yaw_rad.cos();
    let sy = zone_yaw_rad.sin();
    let r_roi = if zone_half_xy.is_some() {
        f64::INFINITY // unused
    } else {
        zone_radius_m.min(roi_radius_m)
    };
    let mut roi = vec![false; n];
    let mut roi_count = 0usize;
    for i in 0..n {
        let dx = bx[i] - center_xy.0;
        let dy = by[i] - center_xy.1;
        let keep = zone_contains_offset(dx, dy, cy, sy, zone_half_xy, r_roi);
        roi[i] = keep;
        if keep {
            roi_count += 1;
        }
    }
    if roi_count == 0 {
        return empty_out(0, 0, 0, 0, 0.0);
    }

    // z0 = percentile(roi pts z, z0_quantile * 100) — matches np.percentile(..., cl.surface_percentile * 100)
    let mut z_roi: Vec<f64> = Vec::with_capacity(roi_count);
    for i in 0..n {
        if roi[i] {
            z_roi.push(bz[i]);
        }
    }
    let z0 = percentile_linear(&z_roi, z0_quantile * 100.0);

    // near_high_self filter: (depth_roi < self_occ) & (pts_z > z0 + 0.080)
    let mut keep_idx: Vec<usize> = Vec::with_capacity(roi_count);
    for i in 0..n {
        if !roi[i] {
            continue;
        }
        let d = z_m[i];
        let near_high_self = (d < self_occlusion_depth_m) && (bz[i] > z0 + 0.080);
        if !near_high_self {
            keep_idx.push(i);
        }
    }
    let pts_base_count = keep_idx.len();
    if pts_base_count == 0 {
        return empty_out(roi_count, 0, 0, 0, 0.0);
    }

    // grid axes uu/vv + XY (needed downstream regardless)
    let mut uu = vec![0f64; nu];
    let mut vv = vec![0f64; nv];
    for j in 0..nu {
        uu[j] = (j as f64 + 0.5) * res - rx;
    }
    for i in 0..nv {
        vv[i] = (i as f64 + 0.5) * res - ry;
    }
    let mut xy = vec![0f64; ncell * 2];
    // inside mask per cell: offset = uu[iu]*len_0 + vv[iv]*open_0
    let mut inside = vec![false; ncell];
    let mut denom = 0usize;
    for iv in 0..nv {
        for iu in 0..nu {
            let cidx = iv * nu + iu;
            let ox = uu[iu] * len_0.0 + vv[iv] * open_0.0;
            let oy = uu[iu] * len_0.1 + vv[iv] * open_0.1;
            xy[cidx * 2] = center_xy.0 + ox;
            xy[cidx * 2 + 1] = center_xy.1 + oy;
            // _zone_contains_xy(zone, xy): dx = xy - center = (ox, oy)
            let keep = zone_contains_offset(ox, oy, cy, sy, zone_half_xy, zone_radius_m);
            inside[cidx] = keep;
            if keep {
                denom += 1;
            }
        }
    }

    // bucketing: iu/iv per kept point
    let mut iu_v = vec![0i64; pts_base_count];
    let mut iv_v = vec![0i64; pts_base_count];
    let mut z_v = vec![0f64; pts_base_count];
    let mut inside_idx_count = 0usize;
    let mut m = 0usize;
    for &i in &keep_idx {
        let rx0 = bx[i] - center_xy.0;
        let ry0 = by[i] - center_xy.1;
        let pu = rx0 * len_0.0 + ry0 * len_0.1;
        let pv = rx0 * open_0.0 + ry0 * open_0.1;
        let iu = ((pu + rx) / res).floor() as i64;
        let iv = ((pv + ry) / res).floor() as i64;
        if iu >= 0 && (iu as usize) < nu && iv >= 0 && (iv as usize) < nv {
            iu_v[m] = iu;
            iv_v[m] = iv;
            z_v[m] = bz[i];
            m += 1;
            inside_idx_count += 1;
        }
    }
    iu_v.truncate(m);
    iv_v.truncate(m);
    z_v.truncate(m);

    // sort by (lin, z) — np.lexsort((zvals, lin)): primary lin, secondary z
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| {
        let la = iv_v[a] as i64 * nu as i64 + iu_v[a];
        let lb = iv_v[b] as i64 * nu as i64 + iu_v[b];
        la.cmp(&lb).then_with(|| {
            z_v[a].partial_cmp(&z_v[b]).unwrap_or(std::cmp::Ordering::Equal)
        })
    });

    let mut h = vec![f64::NEG_INFINITY; ncell];
    let mut counts = vec![0i32; ncell];
    // group consecutive equal lin
    let mut gi = 0usize;
    while gi < m {
        let lin0 = iv_v[order[gi]] as i64 * nu as i64 + iu_v[order[gi]];
        let mut gj = gi + 1;
        while gj < m {
            let lin1 = iv_v[order[gj]] as i64 * nu as i64 + iu_v[order[gj]];
            if lin1 != lin0 {
                break;
            }
            gj += 1;
        }
        let cnt = gj - gi;
        // rank = clip(floor(q*max(cnt-1,0)), 0, max(cnt-1,0))
        let mc = (cnt as i64 - 1).max(0);
        let rank = ((cell_height_quantile * mc as f64).floor() as i64).clamp(0, mc) as usize;
        let picked = order[gi + rank];
        let cell = lin0 as usize;
        h[cell] = z_v[picked];
        counts[cell] = cnt as i32;
        gi = gj;
    }

    let mut known_raw = vec![false; ncell];
    let mut cov_num = 0usize;
    for c in 0..ncell {
        known_raw[c] = h[c].is_finite() && counts[c] > 0;
        if inside[c] && known_raw[c] {
            cov_num += 1;
        }
    }
    let coverage = if denom > 0 { cov_num as f64 / denom as f64 } else { 0.0 };

    GridBuildOut {
        h,
        counts,
        inside,
        known_raw,
        xy,
        uu,
        vv,
        roi_count,
        pts_base_count,
        inside_idx_count,
        denom,
        coverage,
    }
}

// ---------------------------------------------------------------------------
// place_grid_finish — residual/obstacle/median/masks tail of _prepare
// ---------------------------------------------------------------------------

#[pyfunction]
#[pyo3(signature = (h, known, inside, z_plane, nu, nv, obstacle_height_m))]
pub(crate) fn place_grid_finish(
    py: Python<'_>,
    h: PyReadonlyArray1<'_, f64>,
    known: PyReadonlyArray1<'_, bool>,
    inside: PyReadonlyArray1<'_, bool>,
    z_plane: PyReadonlyArray1<'_, f64>,
    nu: usize,
    nv: usize,
    obstacle_height_m: f64,
) -> PyResult<Py<PyDict>> {
    if nu == 0 || nv == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "nu and nv must be >= 1",
        ));
    }
    if !obstacle_height_m.is_finite() || obstacle_height_m < 0.0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "obstacle_height_m must be finite and >= 0",
        ));
    }
    let ncell = nu
        .checked_mul(nv)
        .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("grid size overflow"))?;
    let h_a = h.as_array();
    let h_s = h_a.as_standard_layout();
    let h_v: Vec<f64> = h_s.iter().copied().collect();
    let k_a = known.as_array();
    let k_s = k_a.as_standard_layout();
    let k_v: Vec<bool> = k_s.iter().copied().collect();
    let i_a = inside.as_array();
    let i_s = i_a.as_standard_layout();
    let i_v: Vec<bool> = i_s.iter().copied().collect();
    let z_a = z_plane.as_array();
    let z_s = z_a.as_standard_layout();
    let z_v: Vec<f64> = z_s.iter().copied().collect();
    if h_v.len() != ncell || k_v.len() != ncell || i_v.len() != ncell || z_v.len() != ncell {
        return Err(pyo3::exceptions::PyValueError::new_err("grid size mismatch"));
    }
    let denom: usize = i_v.iter().filter(|&&v| v).count();
    let out = py.detach(|| {
        grid_finish_core(&h_v, &k_v, &i_v, &z_v, nu, nv, obstacle_height_m, denom)
    });
    let dict = PyDict::new(py);
    dict.set_item("h_res_smooth", PyArray1::from_vec(py, out.h_res_smooth))?;
    dict.set_item("obstacle", PyArray1::from_vec(py, out.obstacle))?;
    dict.set_item("blocked_strict", PyArray1::from_vec(py, out.blocked_strict))?;
    dict.set_item("obstacle_only", PyArray1::from_vec(py, out.obstacle_only))?;
    dict.set_item("occupied_frac", out.occupied_frac)?;
    Ok(dict.into())
}

struct GridFinishOut {
    h_res_smooth: Vec<f32>,
    obstacle: Vec<bool>,
    blocked_strict: Vec<f32>,
    obstacle_only: Vec<f32>,
    occupied_frac: f64,
}

fn grid_finish_core(
    h: &[f64],
    known: &[bool],
    inside: &[bool],
    z_plane: &[f64],
    nu: usize,
    nv: usize,
    obstacle_height_m: f64,
    denom: usize,
) -> GridFinishOut {
    let ncell = nu * nv;
    // H_res = where(known, H - Z_plane, 0.0)
    let mut h_res = vec![0f64; ncell];
    for i in 0..ncell {
        if known[i] {
            h_res[i] = h[i] - z_plane[i];
        }
    }
    // obs_raw = known & (H_res > obstacle_height)
    let mut obs_raw = vec![false; ncell];
    for i in 0..ncell {
        obs_raw[i] = known[i] && h_res[i] > obstacle_height_m;
    }
    // obs_nb = cv2.boxFilter(obs_raw f32, 3x3, sum, BORDER_CONSTANT)
    // values are 0/1 -> sums are exact small integers in f32 regardless of order
    let mut obs_nb = vec![0f32; ncell];
    for r in 0..nv {
        for c in 0..nu {
            let idx = r * nu + c;
            let mut s = 0f32;
            for dr in -1i64..=1 {
                for dc in -1i64..=1 {
                    let nr = r as i64 + dr;
                    let nc = c as i64 + dc;
                    if nr < 0 || nr >= nv as i64 || nc < 0 || nc >= nu as i64 {
                        continue;
                    }
                    if obs_raw[nr as usize * nu + nc as usize] {
                        s += 1.0;
                    }
                }
            }
            obs_nb[idx] = s;
        }
    }
    // obstacle = obs_raw & ((obs_nb >= 2) | (H_res > 2*obs_h))
    let mut obstacle = vec![false; ncell];
    let mut occ_num = 0usize;
    for i in 0..ncell {
        let o = obs_raw[i] && (obs_nb[i] >= 2.0 || h_res[i] > 2.0 * obstacle_height_m);
        obstacle[i] = o;
        if inside[i] && o {
            occ_num += 1;
        }
    }
    let occupied_frac = if denom > 0 { occ_num as f64 / denom as f64 } else { 0.0 };

    // _median_known_3x3(H_res, known) -> f32
    let h_res_smooth = median_known_3x3(&h_res, known, nu, nv);

    // blocked_strict / obstacle_only
    let mut blocked_strict = vec![0f32; ncell];
    let mut obstacle_only = vec![0f32; ncell];
    for i in 0..ncell {
        let unknown_or_obstacle = !known[i] || obstacle[i];
        let mut b = if inside[i] && unknown_or_obstacle { 1.0f32 } else { 0.0f32 };
        if !inside[i] {
            b = 1.0;
        }
        blocked_strict[i] = b;
        obstacle_only[i] = if obstacle[i] { 1.0 } else { 0.0 };
    }

    GridFinishOut {
        h_res_smooth,
        obstacle,
        blocked_strict,
        obstacle_only,
        occupied_frac,
    }
}

/// Port of _median_known_3x3: 3x3 window over `where(known, H_res, nan)`,
/// require >=3 finite neighbours, nanmedian, fall back to src, mask !known -> 0.
fn median_known_3x3(h_res: &[f64], known: &[bool], nu: usize, nv: usize) -> Vec<f32> {
    let ncell = nu * nv;
    let mut src = vec![f64::NAN; ncell];
    for i in 0..ncell {
        if known[i] {
            src[i] = h_res[i];
        }
    }
    let mut out = vec![0f32; ncell];
    let mut vals_buf = [0f64; 9];
    for r in 0..nv {
        for c in 0..nu {
            let idx = r * nu + c;
            if !known[idx] {
                continue;
            }
            let mut cnt = 0usize;
            for dr in -1i64..=1 {
                for dc in -1i64..=1 {
                    let nr = r as i64 + dr;
                    let nc = c as i64 + dc;
                    if nr < 0 || nr >= nv as i64 || nc < 0 || nc >= nu as i64 {
                        continue;
                    }
                    let v = src[nr as usize * nu + nc as usize];
                    if v.is_finite() {
                        vals_buf[cnt] = v;
                        cnt += 1;
                    }
                }
            }
            if cnt >= 3 {
                let mut s = vals_buf[..cnt].to_vec();
                s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                let med = if cnt % 2 == 1 {
                    s[cnt / 2]
                } else {
                    0.5 * (s[cnt / 2 - 1] + s[cnt / 2])
                };
                out[idx] = med as f32;
            } else {
                // med stays src; isfinite(src)=true for known -> src value
                out[idx] = src[idx] as f32;
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// place_evaluate_yaws_batch — _evaluate_surface_yaw numeric core (20261130-03 T4)
// ---------------------------------------------------------------------------
//
// Per yaw mask pair this reproduces cv2.filter2D correlation on constant-padded
// f32 maps (BORDER_CONSTANT), cv2.dilate/erode with the strict-kernel bounding
// box anchor on a replicate-padded f64 height map, the 5%/95% patch range trim
// (f64 -> f32 -> f64 cast preserved) and the row-major per-cell score sort —
// bitwise identical to the Python reference.

pub(crate) struct YawCands {
    pub rows: Vec<i32>,
    pub cols: Vec<i32>,
    pub scores: Vec<f64>,
    pub roughs: Vec<f64>,
    pub z_locals: Vec<f64>,
    pub vis: Vec<f64>,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_yaw_core(
    inside: &[bool],
    blocked_strict: &[f32],
    obstacle_only: &[f32],
    h_res_smooth: &[f64],
    xy: &[f64], // (nv, nu, 2)
    nu: usize,
    nv: usize,
    strict_mask: &[f32], // (k, k)
    soft_mask: &[f32],   // (k, k)
    flat_thr: f64,
    pref_xy: (f64, f64),
    center_xy: (f64, f64),
    plane_n: [f64; 3],
    plane_d: f64,
) -> YawCands {
    let k = (strict_mask.len() as f64).sqrt() as usize;
    let r_box = (k - 1) / 2;
    let pw = nu + 2 * r_box;

    // Sparse non-zero entries of strict_mask / soft_mask + (>0.5) footprint
    let mut strict_nz: Vec<(usize, usize, f32)> = Vec::new();
    let mut soft_nz: Vec<(usize, usize, f32)> = Vec::new();
    let mut nz: Vec<(usize, usize)> = Vec::new();
    for i in 0..k {
        for j in 0..k {
            let ws = strict_mask[i * k + j];
            if ws != 0.0 {
                strict_nz.push((i, j, ws));
                if ws > 0.5 {
                    nz.push((i, j));
                }
            }
            let wf = soft_mask[i * k + j];
            if wf != 0.0 {
                soft_nz.push((i, j, wf));
            }
        }
    }
    // strict_mask[r_box, r_box] == 1.0 fixup is done by the caller.

    // strict_pad: constant 1.0 border; soft_pad: constant 0.0 border
    let mut strict_pad = vec![1.0f32; (nv + 2 * r_box) * pw];
    let mut soft_pad = vec![0.0f32; (nv + 2 * r_box) * pw];
    for r in 0..nv {
        for c in 0..nu {
            strict_pad[(r + r_box) * pw + (c + r_box)] = blocked_strict[r * nu + c];
            soft_pad[(r + r_box) * pw + (c + r_box)] = obstacle_only[r * nu + c];
        }
    }
    // h_pad: replicate border (f64)
    let mut h_pad = vec![0.0f64; (nv + 2 * r_box) * pw];
    for r in 0..(nv + 2 * r_box) {
        let rs = r.saturating_sub(r_box).min(nv - 1);
        for c in 0..pw {
            let cs = c.saturating_sub(r_box).min(nu - 1);
            h_pad[r * pw + c] = h_res_smooth[rs * nu + cs];
        }
    }

    // Sparse correlation sums + early-skipped morphological range on inside cells
    let mut geom_ok = vec![false; nv * nu];
    let mut local_range = vec![f64::INFINITY; nv * nu];
    for r in 0..nv {
        for c in 0..nu {
            let idx = r * nu + c;
            if !inside[idx] {
                continue;
            }
            let mut ss = 0.0f32;
            for &(ki, kj, w) in &strict_nz {
                ss += w * strict_pad[(r + ki) * pw + (c + kj)];
            }
            if !(ss < 0.5) {
                continue;
            }
            let mut sf = 0.0f32;
            for &(ki, kj, w) in &soft_nz {
                sf += w * soft_pad[(r + ki) * pw + (c + kj)];
            }
            if !(sf < 0.5) {
                continue;
            }
            let mut mx = f64::NEG_INFINITY;
            let mut mn = f64::INFINITY;
            for &(ki, kj) in &nz {
                let v = h_pad[(r + ki) * pw + (c + kj)];
                if v > mx {
                    mx = v;
                }
                if v < mn {
                    mn = v;
                }
            }
            geom_ok[idx] = true;
            local_range[idx] = mx - mn;
        }
    }

    // need_trim -> 5%/95% patch range (f64 -> f32 -> f64)
    let need_trim: Vec<usize> = (0..nv * nu)
        .filter(|&i| geom_ok[i] && local_range[i] > flat_thr)
        .collect();
    if !need_trim.is_empty() && nz.len() >= 4 {
        let mut vals = vec![0.0f64; nz.len()];
        for &i in &need_trim {
            let (r, c) = (i / nu, i % nu);
            for (t, &(ki, kj)) in nz.iter().enumerate() {
                vals[t] = h_pad[(r + ki) * pw + (c + kj)];
            }
            let q_lo = percentile_linear(&vals, 5.0);
            let q_hi = percentile_linear(&vals, 95.0);
            local_range[i] = ((q_hi - q_lo) as f32) as f64;
        }
    }

    let (px, py) = pref_xy;
    let (cx0, cy0) = center_xy;
    let den = if plane_n[2] > 1e-9 { plane_n[2] } else { 1e-9 };
    let mut cand_rows: Vec<i32> = Vec::new();
    let mut cand_cols: Vec<i32> = Vec::new();
    let mut cand_scores: Vec<f64> = Vec::new();
    let mut cand_roughs: Vec<f64> = Vec::new();
    let mut cand_zs: Vec<f64> = Vec::new();
    let mut cand_vis: Vec<f64> = Vec::new();
    for r in 0..nv {
        for c in 0..nu {
            let i = r * nu + c;
            if !(geom_ok[i] && local_range[i] <= flat_thr) {
                continue;
            }
            let wx = xy[i * 2];
            let wy = xy[i * 2 + 1];
            let dpref = (wx - px).hypot(wy - py);
            let dcen = (wx - cx0).hypot(wy - cy0);
            let rough = local_range[i];
            let cost = 2.0 * dpref + 0.45 * dcen + 12.0 * rough;
            cand_rows.push(r as i32);
            cand_cols.push(c as i32);
            cand_scores.push(cost);
            cand_roughs.push(rough);
            cand_zs.push(-(plane_n[0] * wx + plane_n[1] * wy + plane_d) / den);
            cand_vis.push(1.0 / (1.0 + 3.0 * cost));
        }
    }
    // stable sort by score (matches Python list.sort on equal keys)
    let mut ord: Vec<usize> = (0..cand_scores.len()).collect();
    ord.sort_by(|&a, &b| {
        cand_scores[a]
            .partial_cmp(&cand_scores[b])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    YawCands {
        rows: ord.iter().map(|&i| cand_rows[i]).collect(),
        cols: ord.iter().map(|&i| cand_cols[i]).collect(),
        scores: ord.iter().map(|&i| cand_scores[i]).collect(),
        roughs: ord.iter().map(|&i| cand_roughs[i]).collect(),
        z_locals: ord.iter().map(|&i| cand_zs[i]).collect(),
        vis: ord.iter().map(|&i| cand_vis[i]).collect(),
    }
}

#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (
    inside, blocked_strict, obstacle_only, h_res_smooth, xy,
    strict_masks, soft_masks, flat_thr, pref_xy, center_xy, plane_n, plane_d
))]
pub(crate) fn place_evaluate_yaws_batch(
    py: Python<'_>,
    inside: PyReadonlyArray2<'_, bool>,
    blocked_strict: PyReadonlyArray2<'_, f32>,
    obstacle_only: PyReadonlyArray2<'_, f32>,
    h_res_smooth: PyReadonlyArray2<'_, f64>,
    xy: PyReadonlyArray3<'_, f64>,
    strict_masks: PyReadonlyArray3<'_, f32>,
    soft_masks: PyReadonlyArray3<'_, f32>,
    flat_thr: f64,
    pref_xy: (f64, f64),
    center_xy: (f64, f64),
    plane_n: (f64, f64, f64),
    plane_d: f64,
) -> PyResult<Py<PyAny>> {
    let ia = inside.as_array();
    let (nv, nu) = (ia.shape()[0], ia.shape()[1]);
    if nv == 0 || nu == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "inside must be non-empty",
        ));
    }
    for (name, arr) in [
        ("blocked_strict", blocked_strict.as_array().shape().to_vec()),
        ("obstacle_only", obstacle_only.as_array().shape().to_vec()),
        ("h_res_smooth", h_res_smooth.as_array().shape().to_vec()),
    ] {
        if arr != [nv, nu] {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "{name} shape must match inside ({nv}, {nu})"
            )));
        }
    }
    if xy.as_array().shape() != [nv, nu, 2] {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "xy must have shape (nv, nu, 2)",
        ));
    }
    let sma = strict_masks.as_array();
    let soa = soft_masks.as_array();
    let n_yaw = sma.shape()[0];
    if n_yaw == 0 || sma.shape() != soa.shape() || sma.shape()[1] != sma.shape()[2] || sma.shape()[1] % 2 == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "strict_masks/soft_masks must share shape (n_yaw, k, k) with odd k",
        ));
    }
    let ksz = sma.shape()[1];
    if !flat_thr.is_finite() || flat_thr < 0.0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "flat_thr must be finite and >= 0",
        ));
    }
    for v in [pref_xy.0, pref_xy.1, center_xy.0, center_xy.1, plane_n.0, plane_n.1, plane_n.2, plane_d] {
        if !v.is_finite() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "pref_xy/center_xy/plane params must be finite",
            ));
        }
    }

    let ia_s = ia.as_standard_layout();
    let inside_v: Vec<bool> = ia_s.iter().copied().collect();
    let bs_a = blocked_strict.as_array();
    let bs_s = bs_a.as_standard_layout();
    let bs_v: Vec<f32> = bs_s.iter().copied().collect();
    let ob_a = obstacle_only.as_array();
    let ob_s = ob_a.as_standard_layout();
    let ob_v: Vec<f32> = ob_s.iter().copied().collect();
    let hs_a = h_res_smooth.as_array();
    let hs_s = hs_a.as_standard_layout();
    let hs_v: Vec<f64> = hs_s.iter().copied().collect();
    let xy_a = xy.as_array();
    let xy_s = xy_a.as_standard_layout();
    let xy_v: Vec<f64> = xy_s.iter().copied().collect();
    let sm_s = sma.as_standard_layout();
    let sm_v: Vec<f32> = sm_s.iter().copied().collect();
    let so_s = soa.as_standard_layout();
    let so_v: Vec<f32> = so_s.iter().copied().collect();

    let results: Vec<YawCands> = py.detach(|| {
        crate::scene3d::pool().install(|| {
            (0..n_yaw)
                .into_par_iter()
                .map(|j| {
                    let off = j * ksz * ksz;
                    eval_yaw_core(
                        &inside_v,
                        &bs_v,
                        &ob_v,
                        &hs_v,
                        &xy_v,
                        nu,
                        nv,
                        &sm_v[off..off + ksz * ksz],
                        &so_v[off..off + ksz * ksz],
                        flat_thr,
                        pref_xy,
                        center_xy,
                        [plane_n.0, plane_n.1, plane_n.2],
                        plane_d,
                    )
                })
                .collect()
        })
    });

    let out = PyList::empty(py);
    for c in results {
        let d = PyDict::new(py);
        d.set_item("rows", PyArray1::from_vec(py, c.rows))?;
        d.set_item("cols", PyArray1::from_vec(py, c.cols))?;
        d.set_item("scores", PyArray1::from_vec(py, c.scores))?;
        d.set_item("roughs", PyArray1::from_vec(py, c.roughs))?;
        d.set_item("z_locals", PyArray1::from_vec(py, c.z_locals))?;
        d.set_item("vis", PyArray1::from_vec(py, c.vis))?;
        out.append(d)?;
    }
    Ok(out.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentile_linear_matches_numpy_linear() {
        let vals = [10.0, 20.0, 30.0, 40.0, 50.0];
        assert!((percentile_linear(&vals, 0.0) - 10.0).abs() < 1e-12);
        assert!((percentile_linear(&vals, 20.0) - 18.0).abs() < 1e-12);
        assert!((percentile_linear(&vals, 25.0) - 20.0).abs() < 1e-12);
        assert!((percentile_linear(&vals, 50.0) - 30.0).abs() < 1e-12);
        assert!((percentile_linear(&vals, 100.0) - 50.0).abs() < 1e-12);
    }

    #[test]
    fn grid_build_core_uses_unit_z0_quantile_for_near_high_self() {
        // K with fx=fy=600, cx=320, cy=240; T shifts camera +0.38m in Z looking straight down (-Z_base)
        let k = [600.0, 0.0, 320.0, 0.0, 600.0, 240.0, 0.0, 0.0, 1.0];
        let t_cb = [
            1.0, 0.0, 0.0, 0.45,
            0.0, -1.0, 0.0, 0.00,
            0.0, 0.0, -1.0, 0.38,
            0.0, 0.0, 0.0, 1.0,
        ];
        // 2 low points at z_base=-0.22 (z_m=0.60), 40 tabletop points at z_base=-0.02 (z_m=0.40),
        // 10 near valid points at z_base=+0.03 (z_m=0.35 < 0.36 self_occ),
        // 4 near high wrist points at z_base=+0.10 (z_m=0.28 < 0.36 self_occ).
        // 20th percentile of ROI z is ~ -0.02 -> z0 + 0.080 = +0.060:
        // keeps +0.03 points, culls ONLY +0.10 points (total kept = 52).
        // A 100x bug (0.20th percentile -> z0 ~ -0.22 -> thr -0.14) would wrongly cull -0.02 and +0.03!
        let mut us = Vec::new();
        let mut vs = Vec::new();
        let mut zm = Vec::new();
        for _ in 0..2 {
            us.push(320);
            vs.push(240);
            zm.push(0.60);
        }
        for _ in 0..40 {
            us.push(320);
            vs.push(240);
            zm.push(0.40);
        }
        for _ in 0..10 {
            us.push(320);
            vs.push(240);
            zm.push(0.35);
        }
        for _ in 0..4 {
            us.push(320);
            vs.push(240);
            zm.push(0.28);
        }
        let out = grid_build_core(
            &us,
            &vs,
            &zm,
            &k,
            &t_cb,
            (0.45, 0.0),
            0.0,
            None,
            0.12,
            0.12,
            (1.0, 0.0),
            (0.0, 1.0),
            9,
            9,
            0.025,
            0.12,
            0.12,
            0.75,
            0.20,
            0.36,
        );
        assert_eq!(out.roi_count, 56);
        assert_eq!(out.pts_base_count, 52);
    }
}
