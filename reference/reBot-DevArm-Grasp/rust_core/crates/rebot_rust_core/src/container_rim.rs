//! container_rim.rs — L1 Rust perception & circle-fit kernels for N7
//! (`utils/container_place.py`: inspect_in_hand_object, fit_cylinder_rim,
//! fit_rim_locked_radius). Zero GIL inside heavy loops; parity < 1e-9 vs Python.

use crate::scene3d::{extract_k_t, pool};
use numpy::{ndarray::Array2, PyArray2, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;

const RIM_TOP_BAND_M: f64 = 0.022;
const RIM_TOP_PAD_M: f64 = 0.008;
const LOCKED_Z_BAND_M: f64 = 0.025;
const LOCKED_ANNULUS_HALF_WIDTH_M: f64 = 0.022;
const HUBER_DELTA_M: f64 = 0.004;

#[inline]
fn median_mut(vals: &mut [f64]) -> f64 {
    let n = vals.len();
    if n == 0 {
        return f64::NAN;
    }
    if n == 1 {
        return vals[0];
    }
    let mid = n / 2;
    vals.select_nth_unstable_by(mid, f64::total_cmp);
    let hi = vals[mid];
    if n % 2 == 1 {
        return hi;
    }
    let lo = vals[..mid].iter().copied().fold(f64::NEG_INFINITY, f64::max);
    0.5 * (lo + hi)
}

#[inline]
fn percentile_mut(vals: &mut [f64], q: f64) -> f64 {
    let n = vals.len();
    if n == 0 {
        return f64::NAN;
    }
    if n == 1 {
        return vals[0];
    }
    let pos = (q / 100.0) * ((n - 1) as f64);
    let lo = (pos.floor() as isize).clamp(0, (n - 1) as isize) as usize;
    let hi = (pos.ceil() as isize).clamp(0, (n - 1) as isize) as usize;
    let frac = pos - (lo as f64);
    vals.select_nth_unstable_by(lo, f64::total_cmp);
    let a_lo = vals[lo];
    if hi <= lo {
        return a_lo;
    }
    let a_hi = vals[lo + 1..].iter().copied().fold(f64::INFINITY, f64::min);
    a_lo + frac * (a_hi - a_lo)
}

#[inline]
fn mad_slice(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return f64::NAN;
    }
    let mut tmp = vals.to_vec();
    let med = median_mut(&mut tmp);
    let mut dev: Vec<f64> = vals.iter().map(|&v| (v - med).abs()).collect();
    median_mut(&mut dev)
}

/// 3x3 symmetric Jacobi eigendecomposition + pseudoinverse least squares
/// for centered Kasa circle fit: (dx^2 + dy^2) ~ c0*dx + c1*dy + c2.
fn kasa_circle_xy(pts: &[[f64; 2]]) -> Result<([f64; 2], f64), &'static str> {
    let n = pts.len();
    if n < 3 {
        return Err("Kasa circle fit needs at least three (x, y) points");
    }
    let inv_n = 1.0 / (n as f64);
    let mut mx = 0.0f64;
    let mut my = 0.0f64;
    for p in pts {
        mx += p[0];
        my += p[1];
    }
    mx *= inv_n;
    my *= inv_n;

    let mut m = [[0.0f64; 3]; 3];
    let mut rhs = [0.0f64; 3];
    for p in pts {
        let dx = p[0] - mx;
        let dy = p[1] - my;
        let b = dx * dx + dy * dy;
        let a = [dx, dy, 1.0];
        for r in 0..3 {
            rhs[r] += a[r] * b;
            for c in r..3 {
                m[r][c] += a[r] * a[c];
            }
        }
    }
    m[1][0] = m[0][1];
    m[2][0] = m[0][2];
    m[2][1] = m[1][2];

    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..20 {
        let mut p = 0usize;
        let mut q = 1usize;
        let mut best = m[0][1].abs();
        if m[0][2].abs() > best {
            best = m[0][2].abs();
            p = 0;
            q = 2;
        }
        if m[1][2].abs() > best {
            best = m[1][2].abs();
            p = 1;
            q = 2;
        }
        if best <= 1e-18 {
            break;
        }
        let app = m[p][p];
        let aqq = m[q][q];
        let apq = m[p][q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        m[p][p] = app - t * apq;
        m[q][q] = aqq + t * apq;
        m[p][q] = 0.0;
        m[q][p] = 0.0;
        for r in 0..3 {
            if r != p && r != q {
                let mrp = m[r][p];
                let mrq = m[r][q];
                m[r][p] = c * mrp - s * mrq;
                m[p][r] = m[r][p];
                m[r][q] = s * mrp + c * mrq;
                m[q][r] = m[r][q];
            }
            let vrp = v[r][p];
            let vrq = v[r][q];
            v[r][p] = c * vrp - s * vrq;
            v[r][q] = s * vrp + c * vrq;
        }
    }

    let lam = [m[0][0], m[1][1], m[2][2]];
    let lam_max = lam[0].abs().max(lam[1].abs()).max(lam[2].abs());
    let rcond_sq = ((n.max(3) as f64) * f64::EPSILON).powi(2) * lam_max.max(1e-30);
    let mut sol = [0.0f64; 3];
    for k in 0..3 {
        if lam[k] > rcond_sq {
            let coeff = (v[0][k] * rhs[0] + v[1][k] * rhs[1] + v[2][k] * rhs[2]) / lam[k];
            sol[0] += coeff * v[0][k];
            sol[1] += coeff * v[1][k];
            sol[2] += coeff * v[2][k];
        }
    }
    let cx_loc = 0.5 * sol[0];
    let cy_loc = 0.5 * sol[1];
    let cx = mx + cx_loc;
    let cy = my + cy_loc;
    let rad2 = sol[2] + cx_loc * cx_loc + cy_loc * cy_loc;
    if !cx.is_finite() || !cy.is_finite() || !rad2.is_finite() || rad2 <= 0.0 {
        return Err("degenerate circle fit");
    }
    Ok(([cx, cy], rad2.sqrt()))
}

fn arc_span_deg(q_in: &[[f64; 3]], center: [f64; 2]) -> f64 {
    let n = q_in.len();
    if n < 2 {
        return 0.0;
    }
    const NBIN: usize = 72;
    let mut counts = [0usize; NBIN];
    let mut angs = Vec::with_capacity(n);
    let mut bins = Vec::with_capacity(n);
    for p in q_in {
        let a = (p[1] - center[1]).atan2(p[0] - center[0]).to_degrees().rem_euclid(360.0);
        let idx = ((a / 5.0).floor() as isize).rem_euclid(NBIN as isize) as usize;
        counts[idx] += 1;
        angs.push(a);
        bins.push(idx);
    }
    let min_count = if n < 40 { 1 } else { 2 };
    let mut dense: Vec<f64> = Vec::with_capacity(n);
    for i in 0..n {
        if counts[bins[i]] >= min_count {
            dense.push(angs[i]);
        }
    }
    if dense.len() < 2 {
        return 0.0;
    }
    dense.sort_by(f64::total_cmp);
    let mut max_gap = 0.0f64;
    for i in 0..dense.len() - 1 {
        let g = dense[i + 1] - dense[i];
        if g > max_gap {
            max_gap = g;
        }
    }
    let wrap_gap = dense[0] + 360.0 - dense[dense.len() - 1];
    if wrap_gap > max_gap {
        max_gap = wrap_gap;
    }
    (360.0 - max_gap).max(0.0)
}

fn cavity_fill_stats(
    pts: &[[f64; 3]],
    center: [f64; 2],
    radius_m: f64,
    z_rim_m: f64,
    table_z_m: Option<f64>,
    warn_high_frac: f64,
    warn_below_rim_m: f64,
) -> (f64, bool) {
    let zlo = match table_z_m {
        Some(tz) => tz + 0.005,
        None => f64::NEG_INFINITY,
    };
    let zhi = z_rim_m + 0.030;
    let z_high_thr = z_rim_m - warn_below_rim_m;
    let r_lim = 0.60 * radius_m;
    let mut den = 0usize;
    let mut high = 0usize;
    for p in pts {
        let r = (p[0] - center[0]).hypot(p[1] - center[1]);
        let z = p[2];
        if r < r_lim && z >= zlo && z <= zhi {
            den += 1;
            if z > z_high_thr {
                high += 1;
            }
        }
    }
    if den == 0 {
        return (0.0, false);
    }
    let frac = (high as f64) / (den as f64);
    (frac, frac > warn_high_frac)
}

struct RimOutcome {
    ok: bool,
    reason: String,
    center: [f64; 2],
    radius: f64,
    z_rim: f64,
    inlier_count: usize,
    arc_span: f64,
    residual_mad: f64,
    cavity_high_frac: f64,
    cavity_fill_warn: bool,
}

impl RimOutcome {
    fn fail(reason: &str) -> Self {
        Self {
            ok: false,
            reason: reason.to_string(),
            center: [f64::NAN, f64::NAN],
            radius: f64::NAN,
            z_rim: f64::NAN,
            inlier_count: 0,
            arc_span: 0.0,
            residual_mad: f64::NAN,
            cavity_high_frac: 0.0,
            cavity_fill_warn: false,
        }
    }

    fn into_py_dict(self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let d = PyDict::new(py);
        d.set_item("ok", self.ok)?;
        d.set_item("reason", self.reason)?;
        d.set_item("center_xy_m", (self.center[0], self.center[1]))?;
        d.set_item("radius_m", self.radius)?;
        d.set_item("z_rim_m", self.z_rim)?;
        d.set_item("inlier_count", self.inlier_count)?;
        d.set_item("arc_span_deg", self.arc_span)?;
        d.set_item("residual_mad_m", self.residual_mad)?;
        d.set_item("cavity_high_frac", self.cavity_high_frac)?;
        d.set_item("cavity_fill_warn", self.cavity_fill_warn)?;
        Ok(d.into())
    }
}

#[allow(clippy::too_many_arguments)]
fn validate_rim_outcome(
    pts: &[[f64; 3]],
    q_in: &[[f64; 3]],
    center: [f64; 2],
    radius: f64,
    z_rim: f64,
    residual_mad: f64,
    table_z_m: Option<f64>,
    min_rim_inliers: usize,
    min_arc_span_deg: f64,
    max_residual_mad_m: f64,
    cavity_warn_high_frac: f64,
    cavity_warn_below_rim_m: f64,
) -> RimOutcome {
    let arc = arc_span_deg(q_in, center);
    let n_in = q_in.len();
    let (c_frac, c_warn) = cavity_fill_stats(
        pts,
        center,
        radius,
        z_rim,
        table_z_m,
        cavity_warn_high_frac,
        cavity_warn_below_rim_m,
    );
    let reason = if !(0.015..=0.120).contains(&radius) {
        "radius_out_of_bounds"
    } else if n_in < min_rim_inliers {
        "insufficient_rim_inliers"
    } else if arc < min_arc_span_deg {
        "arc_span_too_small"
    } else if !residual_mad.is_finite() || residual_mad > max_residual_mad_m {
        "residual_mad_too_large"
    } else {
        "ok"
    };
    RimOutcome {
        ok: reason == "ok",
        reason: reason.to_string(),
        center,
        radius,
        z_rim,
        inlier_count: n_in,
        arc_span: arc,
        residual_mad,
        cavity_high_frac: c_frac,
        cavity_fill_warn: c_warn,
    }
}

fn filter_finite_points3(arr: PyReadonlyArray2<'_, f64>, name: &str) -> PyResult<Vec<[f64; 3]>> {
    let a = arr.as_array();
    if a.ndim() != 2 || a.shape()[1] != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "{name} must be an (N, 3) point array, got shape={:?}",
            a.shape()
        )));
    }
    let n = a.shape()[0];
    let mut pts = Vec::with_capacity(n);
    if let Some(sl) = a.as_slice() {
        for ch in sl.chunks_exact(3) {
            if ch[0].is_finite() && ch[1].is_finite() && ch[2].is_finite() {
                pts.push([ch[0], ch[1], ch[2]]);
            }
        }
    } else {
        for r in 0..n {
            let x = a[[r, 0]];
            let y = a[[r, 1]];
            let z = a[[r, 2]];
            if x.is_finite() && y.is_finite() && z.is_finite() {
                pts.push([x, y, z]);
            }
        }
    }
    Ok(pts)
}

#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (
    depth_mm, k, t_cam2tcp, jaw_gap_m, in_hand_depth_range_m,
    finger_box_x_range_m, finger_pad_thickness_m, finger_z_half_m,
    palm_housing_back_x_m, max_in_hand_tcp_x_m,
    min_in_hand_pts, min_radial_clearance_m,
    r_inner_m=None, max_object_points=2048
))]
pub(crate) fn inspect_in_hand_object_core(
    py: Python<'_>,
    depth_mm: PyReadonlyArray2<'_, f32>,
    k: PyReadonlyArray2<'_, f64>,
    t_cam2tcp: PyReadonlyArray2<'_, f64>,
    jaw_gap_m: f64,
    in_hand_depth_range_m: (f64, f64),
    finger_box_x_range_m: (f64, f64),
    finger_pad_thickness_m: f64,
    finger_z_half_m: f64,
    palm_housing_back_x_m: f64,
    max_in_hand_tcp_x_m: f64,
    min_in_hand_pts: usize,
    min_radial_clearance_m: f64,
    r_inner_m: Option<f64>,
    max_object_points: usize,
) -> PyResult<Py<PyDict>> {
    let d_arr = depth_mm.as_array();
    let (h, w) = (d_arr.shape()[0], d_arr.shape()[1]);
    if h == 0 || w == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "depth_mm must be a non-empty 2D array",
        ));
    }
    let (k_arr, t_arr) = extract_k_t(k, t_cam2tcp)?;
    if !jaw_gap_m.is_finite() || jaw_gap_m < 0.0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "jaw_gap_m must be a finite non-negative number",
        ));
    }
    if let Some(ri) = r_inner_m {
        if !ri.is_finite() || ri <= 0.0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "R_inner_m must be positive and finite when provided",
            ));
        }
    }
    let d_std = d_arr.as_standard_layout();
    let d_slice = d_std.as_slice().unwrap();

    let (present, reason, n_pts, pts_out_flat, center_tcp, protrusion, horiz_radius, clearance, center_cam) =
        py.detach(|| {
            let lo = in_hand_depth_range_m.0;
            let hi = in_hand_depth_range_m.1;
            let fx = k_arr[0];
            let fy = k_arr[4];
            let cx = k_arr[2];
            let cy = k_arr[5];
            let (r00, r01, r02, tx) = (t_arr[0], t_arr[1], t_arr[2], t_arr[3]);
            let (r10, r11, r12, ty) = (t_arr[4], t_arr[5], t_arr[6], t_arr[7]);
            let (r20, r21, r22, tz) = (t_arr[8], t_arr[9], t_arr[10], t_arr[11]);

            let half_gap = (0.5 * jaw_gap_m).max(0.0);
            let xlo = finger_box_x_range_m.0;
            let xhi = finger_box_x_range_m.1;
            let y_inner = (half_gap - 0.002).max(0.0);
            let y_outer = half_gap + finger_pad_thickness_m;

            let row_pairs: Vec<Vec<([f64; 3], [f64; 3])>> = pool().install(|| {
                (0..h)
                    .into_par_iter()
                    .map(|v| {
                        let row = &d_slice[v * w..(v + 1) * w];
                        let vf = v as f64;
                        let dy = (vf - cy) / fy;
                        let mut local = Vec::new();
                        for u in 0..w {
                            let z = (row[u] as f64) * 0.001;
                            if !z.is_finite() || z < lo || z > hi {
                                continue;
                            }
                            let xc = ((u as f64) - cx) * z / fx;
                            let yc = dy * z;
                            let xt = r00 * xc + r01 * yc + r02 * z + tx;
                            if xt < -palm_housing_back_x_m || xt > max_in_hand_tcp_x_m {
                                continue;
                            }
                            let yt = r10 * xc + r11 * yc + r12 * z + ty;
                            let zt = r20 * xc + r21 * yc + r22 * z + tz;
                            let abs_y = yt.abs();
                            let finger = xt >= xlo
                                && xt <= xhi
                                && abs_y >= y_inner
                                && abs_y <= y_outer
                                && zt.abs() <= finger_z_half_m;
                            if !finger {
                                local.push(([xt, yt, zt], [xc, yc, z]));
                            }
                        }
                        local
                    })
                    .collect()
            });

            let total_kept: usize = row_pairs.iter().map(|v| v.len()).sum();
            if total_kept < min_in_hand_pts {
                return (
                    false,
                    "object_missing_or_slipped",
                    0usize,
                    Vec::new(),
                    [f64::NAN; 3],
                    0.0,
                    0.0,
                    f64::INFINITY,
                    [f64::NAN; 3],
                );
            }
            let mut obj_tcp = Vec::with_capacity(total_kept);
            let mut obj_cam = Vec::with_capacity(total_kept);
            for chunk in row_pairs {
                for (pt, pc) in chunk {
                    obj_tcp.push(pt);
                    obj_cam.push(pc);
                }
            }

            // MAD compactness trim
            let n0 = obj_tcp.len();
            let mut med0 = [0.0f64; 3];
            let mut tol = [0.0f64; 3];
            let mut col = vec![0.0f64; n0];
            for axis in 0..3 {
                for i in 0..n0 {
                    col[i] = obj_tcp[i][axis];
                }
                let m = median_mut(&mut col);
                med0[axis] = m;
                for i in 0..n0 {
                    col[i] = (obj_tcp[i][axis] - m).abs();
                }
                let mad = median_mut(&mut col);
                tol[axis] = (3.5 * mad).max(0.008);
            }
            let mut compact_cnt = 0usize;
            for p in &obj_tcp {
                if (p[0] - med0[0]).abs() <= tol[0]
                    && (p[1] - med0[1]).abs() <= tol[1]
                    && (p[2] - med0[2]).abs() <= tol[2]
                {
                    compact_cnt += 1;
                }
            }
            let min_compact = 3usize.max(((0.5 * (min_in_hand_pts as f64)).ceil()) as usize);
            if compact_cnt >= min_compact {
                let mut w_idx = 0usize;
                for i in 0..n0 {
                    let p = obj_tcp[i];
                    if (p[0] - med0[0]).abs() <= tol[0]
                        && (p[1] - med0[1]).abs() <= tol[1]
                        && (p[2] - med0[2]).abs() <= tol[2]
                    {
                        obj_tcp[w_idx] = p;
                        obj_cam[w_idx] = obj_cam[i];
                        w_idx += 1;
                    }
                }
                obj_tcp.truncate(w_idx);
                obj_cam.truncate(w_idx);
            }

            let n = obj_tcp.len();
            if n < min_in_hand_pts {
                return (
                    false,
                    "object_missing_or_slipped",
                    0usize,
                    Vec::new(),
                    [f64::NAN; 3],
                    0.0,
                    0.0,
                    f64::INFINITY,
                    [f64::NAN; 3],
                );
            }

            let mut center_tcp = [0.0f64; 3];
            let mut center_cam = [0.0f64; 3];
            let mut buf = vec![0.0f64; n];
            for axis in 0..3 {
                for i in 0..n {
                    buf[i] = obj_tcp[i][axis];
                }
                center_tcp[axis] = median_mut(&mut buf);
                for i in 0..n {
                    buf[i] = obj_cam[i][axis];
                }
                center_cam[axis] = median_mut(&mut buf);
            }
            for i in 0..n {
                buf[i] = obj_tcp[i][0];
            }
            let protrusion = percentile_mut(&mut buf, 95.0).max(0.0);
            for i in 0..n {
                buf[i] = (obj_tcp[i][1] - center_tcp[1]).hypot(obj_tcp[i][2] - center_tcp[2]);
            }
            let horiz_radius = percentile_mut(&mut buf, 95.0);
            let clearance = match r_inner_m {
                None => f64::INFINITY,
                Some(ri) => ri - horiz_radius,
            };
            let reason = if r_inner_m.is_some() && clearance < min_radial_clearance_m {
                "object_too_wide"
            } else {
                "ok"
            };
            let stride = ((n as f64) / (max_object_points.max(1) as f64)).ceil().max(1.0) as usize;
            let n_out = (n + stride - 1) / stride;
            let mut flat = Vec::with_capacity(n_out * 3);
            for i in (0..n).step_by(stride) {
                flat.push(obj_tcp[i][0] as f32);
                flat.push(obj_tcp[i][1] as f32);
                flat.push(obj_tcp[i][2] as f32);
            }
            (
                true,
                reason,
                n,
                flat,
                center_tcp,
                protrusion,
                horiz_radius,
                clearance,
                center_cam,
            )
        });

    let out = PyDict::new(py);
    out.set_item("present", present)?;
    out.set_item("reason", reason)?;
    out.set_item("n_pts", n_pts)?;
    let n_rows = pts_out_flat.len() / 3;
    let pts_arr = Array2::from_shape_vec((n_rows, 3), pts_out_flat)
        .map_err(|_| pyo3::exceptions::PyValueError::new_err("points_tcp_m reshape failed"))?;
    out.set_item("points_tcp_m", PyArray2::from_owned_array(py, pts_arr))?;
    out.set_item("center_tcp_m", center_tcp.to_vec())?;
    out.set_item("protrusion_below_tcp_m", protrusion)?;
    out.set_item("horiz_radius_m", horiz_radius)?;
    out.set_item("clearance_m", clearance)?;
    out.set_item("center_cam_m", center_cam.to_vec())?;
    Ok(out.into())
}

#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (
    points_base, rough_xy_m, table_z_m,
    min_rim_inliers=120, min_arc_span_deg=90.0, max_residual_mad_m=0.005,
    cavity_warn_high_frac=0.25, cavity_warn_below_rim_m=0.030,
    prior_radius_m=None, prior_height_m=None
))]
pub(crate) fn fit_cylinder_rim_core(
    py: Python<'_>,
    points_base: PyReadonlyArray2<'_, f64>,
    rough_xy_m: (f64, f64),
    table_z_m: f64,
    min_rim_inliers: usize,
    min_arc_span_deg: f64,
    max_residual_mad_m: f64,
    cavity_warn_high_frac: f64,
    cavity_warn_below_rim_m: f64,
    prior_radius_m: Option<f64>,
    prior_height_m: Option<f64>,
) -> PyResult<Py<PyDict>> {
    let pts = filter_finite_points3(points_base, "points_base")?;
    if !rough_xy_m.0.is_finite() || !rough_xy_m.1.is_finite() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "rough_xy_m must be a finite (x, y) pair",
        ));
    }
    if !table_z_m.is_finite() {
        return Err(pyo3::exceptions::PyValueError::new_err("table_z_m must be finite"));
    }
    if let Some(pr) = prior_radius_m {
        if !pr.is_finite() || pr <= 0.0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "prior_radius_m must be positive and finite when provided",
            ));
        }
    }
    if let Some(ph) = prior_height_m {
        if !ph.is_finite() || ph <= 0.0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "prior_height_m must be positive and finite when provided",
            ));
        }
    }

    let outcome = py.detach(|| {
        let radial_window = match prior_radius_m {
            Some(pr) => pr + 0.040,
            None => 0.085,
        };
        let z_top = match prior_height_m {
            Some(ph) => table_z_m + ph,
            None => {
                let mut seed_z = Vec::new();
                for p in &pts {
                    let r0 = (p[0] - rough_xy_m.0).hypot(p[1] - rough_xy_m.1);
                    if r0 < radial_window && p[2] > table_z_m + 0.02 && p[2] < table_z_m + 0.25 {
                        seed_z.push(p[2]);
                    }
                }
                if seed_z.len() < 3 {
                    return RimOutcome::fail("no_rim_band_points");
                }
                percentile_mut(&mut seed_z, 90.0)
            }
        };

        let zlo = z_top - RIM_TOP_BAND_M;
        let zhi = z_top + RIM_TOP_PAD_M;
        let mut band: Vec<[f64; 3]> = Vec::new();
        for p in &pts {
            let rr = (p[0] - rough_xy_m.0).hypot(p[1] - rough_xy_m.1);
            if rr < radial_window && p[2] >= zlo && p[2] <= zhi {
                band.push(*p);
            }
        }
        if band.len() < 3 {
            return RimOutcome::fail("no_rim_band_points");
        }

        let nb = band.len();
        let mut inliers = vec![true; nb];
        let mut center: [f64; 2];
        let mut radius: f64;
        let mut xy_buf: Vec<[f64; 2]> = Vec::with_capacity(nb);
        let mut residual = vec![0.0f64; nb];

        for _ in 0..3 {
            xy_buf.clear();
            for (i, p) in band.iter().enumerate() {
                if inliers[i] {
                    xy_buf.push([p[0], p[1]]);
                }
            }
            match kasa_circle_xy(&xy_buf) {
                Ok((c, r)) => {
                    center = c;
                    radius = r;
                }
                Err(_) => return RimOutcome::fail("rim_fit_failed"),
            }
            let mut active = Vec::with_capacity(xy_buf.len());
            for (i, p) in band.iter().enumerate() {
                let res = (p[0] - center[0]).hypot(p[1] - center[1]) - radius;
                residual[i] = res;
                if inliers[i] {
                    active.push(res);
                }
            }
            let med = median_mut(&mut active);
            let mut dev: Vec<f64> = active.iter().map(|&v| (v - med).abs()).collect();
            let mad = median_mut(&mut dev);
            let tol = (3.0 * mad).max(0.004);
            let mut new_inliers = vec![false; nb];
            let mut cnt_new = 0usize;
            for i in 0..nb {
                if (residual[i] - med).abs() <= tol {
                    new_inliers[i] = true;
                    cnt_new += 1;
                }
            }
            if cnt_new < 3 {
                break;
            }
            if new_inliers == inliers {
                inliers = new_inliers;
                break;
            }
            inliers = new_inliers;
        }
        xy_buf.clear();
        for (i, p) in band.iter().enumerate() {
            if inliers[i] {
                xy_buf.push([p[0], p[1]]);
            }
        }
        match kasa_circle_xy(&xy_buf) {
            Ok((c, r)) => {
                center = c;
                radius = r;
            }
            Err(_) => return RimOutcome::fail("rim_fit_failed"),
        }

        let mut q_in: Vec<[f64; 3]> = Vec::with_capacity(xy_buf.len());
        for (i, p) in band.iter().enumerate() {
            if inliers[i] {
                q_in.push(*p);
            }
        }
        if q_in.len() < 3 {
            let mut out = RimOutcome::fail("insufficient_rim_inliers");
            out.center = center;
            out.radius = radius;
            return out;
        }
        let res_in: Vec<f64> = q_in
            .iter()
            .map(|p| (p[0] - center[0]).hypot(p[1] - center[1]) - radius)
            .collect();
        let residual_mad = mad_slice(&res_in);
        let mut z_vals: Vec<f64> = q_in.iter().map(|p| p[2]).collect();
        let z_rim = percentile_mut(&mut z_vals, 90.0);
        validate_rim_outcome(
            &pts,
            &q_in,
            center,
            radius,
            z_rim,
            residual_mad,
            Some(table_z_m),
            min_rim_inliers,
            min_arc_span_deg,
            max_residual_mad_m,
            cavity_warn_high_frac,
            cavity_warn_below_rim_m,
        )
    });

    outcome.into_py_dict(py)
}

#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (
    points_base, init_xy_m, fixed_radius_m, z_rim_hint_m,
    min_rim_inliers=120, min_arc_span_deg=90.0, max_residual_mad_m=0.005,
    cavity_warn_high_frac=0.25, cavity_warn_below_rim_m=0.030
))]
pub(crate) fn fit_rim_locked_radius_core(
    py: Python<'_>,
    points_base: PyReadonlyArray2<'_, f64>,
    init_xy_m: (f64, f64),
    fixed_radius_m: f64,
    z_rim_hint_m: f64,
    min_rim_inliers: usize,
    min_arc_span_deg: f64,
    max_residual_mad_m: f64,
    cavity_warn_high_frac: f64,
    cavity_warn_below_rim_m: f64,
) -> PyResult<Py<PyDict>> {
    let pts = filter_finite_points3(points_base, "points_base")?;
    if !init_xy_m.0.is_finite() || !init_xy_m.1.is_finite() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "init_xy_m must be a finite (x, y) pair",
        ));
    }
    if !fixed_radius_m.is_finite() || !(0.015..=0.120).contains(&fixed_radius_m) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "fixed_radius_m must be finite and inside [0.015, 0.120] m",
        ));
    }
    if !z_rim_hint_m.is_finite() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "z_rim_hint_m must be finite",
        ));
    }

    let outcome = py.detach(|| {
        let radius = fixed_radius_m;
        if pts.is_empty() {
            let mut out = RimOutcome::fail("no_rim_band_points");
            out.center = [init_xy_m.0, init_xy_m.1];
            out.radius = radius;
            out.z_rim = z_rim_hint_m;
            return out;
        }
        let d0_cap = (radius + 0.045).max(0.085);
        let mut q: Vec<[f64; 3]> = Vec::new();
        for p in &pts {
            let d0 = (p[0] - init_xy_m.0).hypot(p[1] - init_xy_m.1);
            if d0 < d0_cap
                && (p[2] - z_rim_hint_m).abs() <= LOCKED_Z_BAND_M
                && (d0 - radius).abs() <= LOCKED_ANNULUS_HALF_WIDTH_M
            {
                q.push(*p);
            }
        }
        if q.len() < 3 {
            let mut out = RimOutcome::fail("no_rim_band_points");
            out.center = [init_xy_m.0, init_xy_m.1];
            out.radius = radius;
            out.z_rim = z_rim_hint_m;
            out.inlier_count = q.len();
            return out;
        }

        let mut center = [init_xy_m.0, init_xy_m.1];
        let mut converged = false;
        for _ in 0..25 {
            let mut h00 = 1e-9f64;
            let mut h01 = 0.0f64;
            let mut h11 = 1e-9f64;
            let mut g0 = 0.0f64;
            let mut g1 = 0.0f64;
            for p in &q {
                let dx = center[0] - p[0];
                let dy = center[1] - p[1];
                let r = dx.hypot(dy).max(1e-9);
                let res = r - radius;
                let abs_r = res.abs();
                let huber_w = if abs_r > HUBER_DELTA_M {
                    HUBER_DELTA_M / abs_r
                } else {
                    1.0
                };
                let zfrac = (p[2] - z_rim_hint_m).abs() / LOCKED_Z_BAND_M;
                let zweight = 0.35 + 0.65 * (1.0 - zfrac).clamp(0.0, 1.0);
                let w = huber_w * zweight;
                let j0 = dx / r;
                let j1 = dy / r;
                h00 += w * j0 * j0;
                h01 += w * j0 * j1;
                h11 += w * j1 * j1;
                g0 += w * j0 * res;
                g1 += w * j1 * res;
            }
            let det = h00 * h11 - h01 * h01;
            if !det.is_finite() || det.abs() <= 1e-18 {
                let mut out = RimOutcome::fail("locked_fit_not_converged");
                out.center = [init_xy_m.0, init_xy_m.1];
                out.radius = radius;
                out.z_rim = z_rim_hint_m;
                out.inlier_count = q.len();
                return out;
            }
            let mut step0 = -(h11 * g0 - h01 * g1) / det;
            let mut step1 = -(-h01 * g0 + h00 * g1) / det;
            let mut step_norm = step0.hypot(step1);
            if step_norm > 0.020 {
                let scale = 0.020 / step_norm;
                step0 *= scale;
                step1 *= scale;
                step_norm = 0.020;
            }
            center[0] += step0;
            center[1] += step1;
            if !center[0].is_finite() || !center[1].is_finite() {
                let mut out = RimOutcome::fail("locked_fit_not_converged");
                out.center = [init_xy_m.0, init_xy_m.1];
                out.radius = radius;
                out.z_rim = z_rim_hint_m;
                out.inlier_count = q.len();
                return out;
            }
            if step_norm < 1e-7 {
                converged = true;
                break;
            }
        }
        if !converged {
            let mut out = RimOutcome::fail("locked_fit_not_converged");
            out.center = center;
            out.radius = radius;
            out.z_rim = z_rim_hint_m;
            out.inlier_count = q.len();
            return out;
        }

        let res_all: Vec<f64> = q
            .iter()
            .map(|p| (p[0] - center[0]).hypot(p[1] - center[1]) - radius)
            .collect();
        let mut res_tmp = res_all.clone();
        let med = median_mut(&mut res_tmp);
        let mut dev: Vec<f64> = res_all.iter().map(|&v| (v - med).abs()).collect();
        let mad = median_mut(&mut dev);
        let tol = (3.0 * mad).max(0.006);
        let mut q_in = Vec::with_capacity(q.len());
        let mut res_in = Vec::with_capacity(q.len());
        for (i, p) in q.iter().enumerate() {
            if (res_all[i] - med).abs() <= tol {
                q_in.push(*p);
                res_in.push(res_all[i]);
            }
        }
        if q_in.len() < 3 {
            let mut out = RimOutcome::fail("insufficient_rim_inliers");
            out.center = center;
            out.radius = radius;
            out.z_rim = z_rim_hint_m;
            out.inlier_count = q_in.len();
            return out;
        }
        let residual_mad = mad_slice(&res_in);
        let mut z_vals: Vec<f64> = q_in.iter().map(|p| p[2]).collect();
        let z_rim = percentile_mut(&mut z_vals, 90.0);
        let z_for_stats = if z_rim.is_finite() { z_rim } else { z_rim_hint_m };
        validate_rim_outcome(
            &pts,
            &q_in,
            center,
            radius,
            z_for_stats,
            residual_mad,
            None,
            min_rim_inliers,
            min_arc_span_deg,
            max_residual_mad_m,
            cavity_warn_high_frac,
            cavity_warn_below_rim_m,
        )
    });

    outcome.into_py_dict(py)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kasa_recovers_exact_circle() {
        let mut pts = Vec::new();
        for i in 0..36 {
            let ang = (i as f64) * 10.0f64.to_radians();
            pts.push([0.36 + 0.0425 * ang.cos(), -0.045 + 0.0425 * ang.sin()]);
        }
        let (c, r) = kasa_circle_xy(&pts).unwrap();
        assert!((c[0] - 0.36).abs() < 1e-12);
        assert!((c[1] + 0.045).abs() < 1e-12);
        assert!((r - 0.0425).abs() < 1e-12);
    }
}
