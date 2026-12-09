// [领域: perception] L1 3D 放置栅格评估、容器口沿拟合、KdTree3+ICP 与 NBV 射线增益核心实现。
// rebot cpp_core — L1 3D geometry kernels (task book 20261208-03a T3).
// Bit-exact ports of the retired rust_core kernels (place_grid.rs /
// container_rim.rs / scene3d.rs KdTree3+ICP+NBV). Rust
// `f64::round_ties_even` == std::nearbyint; `.floor() as isize` ==
// (int64_t)std::floor(v).
#include "perception/geometry_3d_core.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <tuple>
#include <unordered_set>
#include <utility>

#include "common/thread_pool.hpp"

namespace rebot {

namespace {
constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kNan = std::numeric_limits<double>::quiet_NaN();

// np.percentile(method='linear'): NaN sorts last, vi = q*(n-1)/100, lerp.
double percentileLinear(const std::vector<double>& vals, double q) {
  if (vals.empty()) return kNan;
  std::vector<double> s(vals);
  std::sort(s.begin(), s.end(), [](double a, double b) {
    const bool an = std::isnan(a), bn = std::isnan(b);
    if (an && bn) return false;
    if (an) return false;  // a (NaN) goes after b
    if (bn) return true;
    return a < b;
  });
  const int64_t n = static_cast<int64_t>(s.size());
  const double vi = q * (n - 1.0) / 100.0;
  const double i_f = std::floor(vi);
  const int64_t idx_lo =
      i_f < 0.0 ? 0 : std::min<int64_t>(static_cast<int64_t>(i_f), n - 1);
  const int64_t idx_hi = std::min<int64_t>(idx_lo + 1, n - 1);
  const double g = vi - static_cast<double>(idx_lo);
  return s[idx_lo] + (s[idx_hi] - s[idx_lo]) * g;
}

// select_nth-based median exactly mirroring container_rim.rs median_mut.
double medianMut(std::vector<double>& vals) {
  const int64_t n = static_cast<int64_t>(vals.size());
  if (n == 0) return kNan;
  if (n == 1) return vals[0];
  const int64_t mid = n / 2;
  std::nth_element(vals.begin(), vals.begin() + mid, vals.end());
  const double hi = vals[mid];
  if (n % 2 == 1) return hi;
  const double lo = *std::max_element(vals.begin(), vals.begin() + mid);
  return 0.5 * (lo + hi);
}

double percentileMut(std::vector<double>& vals, double q) {
  const int64_t n = static_cast<int64_t>(vals.size());
  if (n == 0) return kNan;
  if (n == 1) return vals[0];
  const double pos = (q / 100.0) * static_cast<double>(n - 1);
  const int64_t lo = std::clamp<int64_t>(static_cast<int64_t>(std::floor(pos)),
                                         0, n - 1);
  const int64_t hi = std::clamp<int64_t>(static_cast<int64_t>(std::ceil(pos)),
                                         0, n - 1);
  const double frac = pos - static_cast<double>(lo);
  std::nth_element(vals.begin(), vals.begin() + lo, vals.end());
  const double a_lo = vals[lo];
  if (hi <= lo) return a_lo;
  const double a_hi = *std::min_element(vals.begin() + lo + 1, vals.end());
  return a_lo + frac * (a_hi - a_lo);
}

double madSlice(const std::vector<double>& vals) {
  if (vals.empty()) return kNan;
  std::vector<double> tmp(vals);
  const double med = medianMut(tmp);
  std::vector<double> dev(vals.size());
  for (size_t i = 0; i < vals.size(); ++i) dev[i] = std::abs(vals[i] - med);
  return medianMut(dev);
}

inline bool zoneContainsOffset(double dx, double dy, double cy, double sy,
                               bool has_half_xy, double hx, double hy,
                               double radius_m) {
  if (has_half_xy) {
    const double lx = cy * dx + sy * dy;
    const double ly = -sy * dx + cy * dy;
    return std::abs(lx) <= hx && std::abs(ly) <= hy;
  }
  return std::hypot(dx, dy) <= radius_m;
}

}  // namespace

// ---------- place_grid_build ----------
PlaceGridBuildOut placeGridBuild(
    const int64_t* us, const int64_t* vs_px, const double* z_m, int64_t n,
    const std::array<double, 9>& k, const std::array<double, 16>& t_cb,
    double center_x, double center_y, double zone_yaw_rad,
    bool has_zone_half_xy, double zone_half_x, double zone_half_y,
    double zone_radius_m, double roi_radius_m,
    double len_0x, double len_0y, double open_0x, double open_0y,
    int64_t nu, int64_t nv, double res, double rx, double ry,
    double cell_height_quantile, double z0_quantile,
    double self_occlusion_depth_m) {
  const int64_t ncell = nu * nv;
  auto empty_out = [&](int64_t roi_count, int64_t pts_base_count,
                       int64_t inside_idx_count, int64_t denom,
                       double coverage) {
    PlaceGridBuildOut o;
    o.h.assign(static_cast<size_t>(ncell), -kInf);
    o.counts.assign(static_cast<size_t>(ncell), 0);
    o.inside.assign(static_cast<size_t>(ncell), 0);
    o.known_raw.assign(static_cast<size_t>(ncell), 0);
    o.xy.assign(static_cast<size_t>(ncell) * 2, 0.0);
    o.uu.assign(static_cast<size_t>(nu), 0.0);
    o.vv.assign(static_cast<size_t>(nv), 0.0);
    o.roi_count = roi_count;
    o.pts_base_count = pts_base_count;
    o.inside_idx_count = inside_idx_count;
    o.denom = denom;
    o.coverage = coverage;
    return o;
  };

  const double fx = k[0], fy = k[4], cxk = k[2], cyk = k[5];
  std::vector<double> bx(n), by(n), bz(n);
  for (int64_t i = 0; i < n; ++i) {
    const double z = z_m[i];
    const double px = (static_cast<double>(us[i]) - cxk) * z / fx;
    const double py = (static_cast<double>(vs_px[i]) - cyk) * z / fy;
    bx[i] = t_cb[0] * px + t_cb[1] * py + t_cb[2] * z + t_cb[3];
    by[i] = t_cb[4] * px + t_cb[5] * py + t_cb[6] * z + t_cb[7];
    bz[i] = t_cb[8] * px + t_cb[9] * py + t_cb[10] * z + t_cb[11];
  }

  const double cy = std::cos(zone_yaw_rad), sy = std::sin(zone_yaw_rad);
  const double r_roi =
      has_zone_half_xy ? kInf : std::min(zone_radius_m, roi_radius_m);
  std::vector<uint8_t> roi(n, 0);
  int64_t roi_count = 0;
  for (int64_t i = 0; i < n; ++i) {
    const double dx = bx[i] - center_x, dy = by[i] - center_y;
    const bool keep = zoneContainsOffset(dx, dy, cy, sy, has_zone_half_xy,
                                         zone_half_x, zone_half_y, r_roi);
    roi[i] = keep ? 1 : 0;
    if (keep) ++roi_count;
  }
  if (roi_count == 0) return empty_out(0, 0, 0, 0, 0.0);

  std::vector<double> z_roi;
  z_roi.reserve(roi_count);
  for (int64_t i = 0; i < n; ++i)
    if (roi[i]) z_roi.push_back(bz[i]);
  const double z0 = percentileLinear(z_roi, z0_quantile * 100.0);

  std::vector<int64_t> keep_idx;
  keep_idx.reserve(roi_count);
  for (int64_t i = 0; i < n; ++i) {
    if (!roi[i]) continue;
    const double d = z_m[i];
    const bool near_high_self = (d < self_occlusion_depth_m) &&
                                (bz[i] > z0 + 0.080);
    if (!near_high_self) keep_idx.push_back(i);
  }
  const int64_t pts_base_count = static_cast<int64_t>(keep_idx.size());
  if (pts_base_count == 0) return empty_out(roi_count, 0, 0, 0, 0.0);

  PlaceGridBuildOut o;
  o.uu.assign(static_cast<size_t>(nu), 0.0);
  o.vv.assign(static_cast<size_t>(nv), 0.0);
  for (int64_t j = 0; j < nu; ++j) o.uu[j] = (j + 0.5) * res - rx;
  for (int64_t i = 0; i < nv; ++i) o.vv[i] = (i + 0.5) * res - ry;
  o.xy.assign(static_cast<size_t>(ncell) * 2, 0.0);
  o.inside.assign(static_cast<size_t>(ncell), 0);
  int64_t denom = 0;
  for (int64_t iv = 0; iv < nv; ++iv)
    for (int64_t iu = 0; iu < nu; ++iu) {
      const int64_t cidx = iv * nu + iu;
      const double ox = o.uu[iu] * len_0x + o.vv[iv] * open_0x;
      const double oy = o.uu[iu] * len_0y + o.vv[iv] * open_0y;
      o.xy[cidx * 2] = center_x + ox;
      o.xy[cidx * 2 + 1] = center_y + oy;
      const bool keep = zoneContainsOffset(ox, oy, cy, sy, has_zone_half_xy,
                                           zone_half_x, zone_half_y,
                                           zone_radius_m);
      o.inside[cidx] = keep ? 1 : 0;
      if (keep) ++denom;
    }

  std::vector<int64_t> iu_v(pts_base_count), iv_v(pts_base_count);
  std::vector<double> z_v(pts_base_count);
  int64_t inside_idx_count = 0;
  int64_t m = 0;
  for (const int64_t i : keep_idx) {
    const double rx0 = bx[i] - center_x, ry0 = by[i] - center_y;
    const double pu = rx0 * len_0x + ry0 * len_0y;
    const double pv = rx0 * open_0x + ry0 * open_0y;
    const int64_t iu = static_cast<int64_t>(std::floor((pu + rx) / res));
    const int64_t iv = static_cast<int64_t>(std::floor((pv + ry) / res));
    if (iu >= 0 && iu < nu && iv >= 0 && iv < nv) {
      iu_v[m] = iu;
      iv_v[m] = iv;
      z_v[m] = bz[i];
      ++m;
      ++inside_idx_count;
    }
  }
  iu_v.resize(m);
  iv_v.resize(m);
  z_v.resize(m);

  // np.lexsort((zvals, lin)): primary lin, secondary z (stable)
  std::vector<int64_t> order(m);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
    const int64_t la = iv_v[a] * nu + iu_v[a];
    const int64_t lb = iv_v[b] * nu + iu_v[b];
    if (la != lb) return la < lb;
    return z_v[a] < z_v[b];
  });

  o.h.assign(static_cast<size_t>(ncell), -kInf);
  o.counts.assign(static_cast<size_t>(ncell), 0);
  int64_t gi = 0;
  while (gi < m) {
    const int64_t lin0 = iv_v[order[gi]] * nu + iu_v[order[gi]];
    int64_t gj = gi + 1;
    while (gj < m) {
      const int64_t lin1 = iv_v[order[gj]] * nu + iu_v[order[gj]];
      if (lin1 != lin0) break;
      ++gj;
    }
    const int64_t cnt = gj - gi;
    const int64_t mc = std::max<int64_t>(cnt - 1, 0);
    const int64_t rank = std::clamp<int64_t>(
        static_cast<int64_t>(std::floor(cell_height_quantile * mc)), 0, mc);
    const int64_t picked = order[gi + rank];
    o.h[lin0] = z_v[picked];
    o.counts[lin0] = static_cast<int32_t>(cnt);
    gi = gj;
  }

  o.known_raw.assign(static_cast<size_t>(ncell), 0);
  int64_t cov_num = 0;
  for (int64_t c = 0; c < ncell; ++c) {
    o.known_raw[c] = (std::isfinite(o.h[c]) && o.counts[c] > 0) ? 1 : 0;
    if (o.inside[c] && o.known_raw[c]) ++cov_num;
  }
  o.roi_count = roi_count;
  o.pts_base_count = pts_base_count;
  o.inside_idx_count = inside_idx_count;
  o.denom = denom;
  o.coverage = denom > 0 ? static_cast<double>(cov_num) / denom : 0.0;
  return o;
}

// ---------- place_grid_finish ----------
namespace {
std::vector<float> medianKnown3x3(const std::vector<double>& h_res,
                                  const bool* known, int64_t nu, int64_t nv) {
  const int64_t ncell = nu * nv;
  std::vector<double> src(static_cast<size_t>(ncell), kNan);
  for (int64_t i = 0; i < ncell; ++i)
    if (known[i]) src[i] = h_res[i];
  std::vector<float> out(static_cast<size_t>(ncell), 0.0f);
  double vals_buf[9];
  for (int64_t r = 0; r < nv; ++r)
    for (int64_t c = 0; c < nu; ++c) {
      const int64_t idx = r * nu + c;
      if (!known[idx]) continue;
      int64_t cnt = 0;
      for (int64_t dr = -1; dr <= 1; ++dr)
        for (int64_t dc = -1; dc <= 1; ++dc) {
          const int64_t nr = r + dr, nc = c + dc;
          if (nr < 0 || nr >= nv || nc < 0 || nc >= nu) continue;
          const double v = src[nr * nu + nc];
          if (std::isfinite(v)) vals_buf[cnt++] = v;
        }
      if (cnt >= 3) {
        std::vector<double> s(vals_buf, vals_buf + cnt);
        std::sort(s.begin(), s.end());
        const double med =
            (cnt % 2 == 1) ? s[cnt / 2] : 0.5 * (s[cnt / 2 - 1] + s[cnt / 2]);
        out[idx] = static_cast<float>(med);
      } else {
        out[idx] = static_cast<float>(src[idx]);
      }
    }
  return out;
}
}  // namespace

PlaceGridFinishOut placeGridFinish(
    const double* h, const bool* known, const bool* inside,
    const double* z_plane, int64_t nu, int64_t nv, double obstacle_height_m) {
  const int64_t ncell = nu * nv;
  std::vector<double> h_res(static_cast<size_t>(ncell), 0.0);
  for (int64_t i = 0; i < ncell; ++i)
    if (known[i]) h_res[i] = h[i] - z_plane[i];
  std::vector<uint8_t> obs_raw(static_cast<size_t>(ncell), 0);
  for (int64_t i = 0; i < ncell; ++i)
    obs_raw[i] = (known[i] && h_res[i] > obstacle_height_m) ? 1 : 0;
  // cv2.boxFilter 3x3 sum BORDER_CONSTANT on 0/1 -> exact small integers
  std::vector<float> obs_nb(static_cast<size_t>(ncell), 0.0f);
  for (int64_t r = 0; r < nv; ++r)
    for (int64_t c = 0; c < nu; ++c) {
      const int64_t idx = r * nu + c;
      float s = 0.0f;
      for (int64_t dr = -1; dr <= 1; ++dr)
        for (int64_t dc = -1; dc <= 1; ++dc) {
          const int64_t nr = r + dr, nc = c + dc;
          if (nr < 0 || nr >= nv || nc < 0 || nc >= nu) continue;
          if (obs_raw[nr * nu + nc]) s += 1.0f;
        }
      obs_nb[idx] = s;
    }
  int64_t denom = 0;
  for (int64_t i = 0; i < ncell; ++i)
    if (inside[i]) ++denom;
  PlaceGridFinishOut o;
  o.obstacle.assign(static_cast<size_t>(ncell), 0);
  int64_t occ_num = 0;
  for (int64_t i = 0; i < ncell; ++i) {
    const bool ob =
        obs_raw[i] && (obs_nb[i] >= 2.0f || h_res[i] > 2.0 * obstacle_height_m);
    o.obstacle[i] = ob ? 1 : 0;
    if (inside[i] && ob) ++occ_num;
  }
  o.occupied_frac = denom > 0 ? static_cast<double>(occ_num) / denom : 0.0;
  o.h_res_smooth = medianKnown3x3(h_res, known, nu, nv);
  o.blocked_strict.assign(static_cast<size_t>(ncell), 0.0f);
  o.obstacle_only.assign(static_cast<size_t>(ncell), 0.0f);
  for (int64_t i = 0; i < ncell; ++i) {
    const bool unknown_or_obstacle = !known[i] || o.obstacle[i];
    float b = (inside[i] && unknown_or_obstacle) ? 1.0f : 0.0f;
    if (!inside[i]) b = 1.0f;
    o.blocked_strict[i] = b;
    o.obstacle_only[i] = o.obstacle[i] ? 1.0f : 0.0f;
  }
  return o;
}

// ---------- place_evaluate_yaws_batch (single yaw core) ----------
YawCands placeEvaluateYawCore(
    const uint8_t* inside, const float* blocked_strict,
    const float* obstacle_only, const double* h_res_smooth,
    const double* xy, int64_t nu, int64_t nv,
    const float* strict_mask, const float* soft_mask, int64_t ksz,
    double flat_thr, double pref_x, double pref_y,
    double center_x, double center_y,
    const double plane_n[3], double plane_d) {
  const int64_t kk = ksz;
  const int64_t r_box = (kk - 1) / 2;
  const int64_t pw = nu + 2 * r_box;

  std::vector<std::tuple<int64_t, int64_t, float>> strict_nz, soft_nz;
  std::vector<std::pair<int64_t, int64_t>> nz;
  for (int64_t i = 0; i < kk; ++i)
    for (int64_t j = 0; j < kk; ++j) {
      const float ws = strict_mask[i * kk + j];
      if (ws != 0.0f) {
        strict_nz.emplace_back(i, j, ws);
        if (ws > 0.5f) nz.emplace_back(i, j);
      }
      const float wf = soft_mask[i * kk + j];
      if (wf != 0.0f) soft_nz.emplace_back(i, j, wf);
    }

  const int64_t ph = nv + 2 * r_box;
  std::vector<float> strict_pad(static_cast<size_t>(ph * pw), 1.0f);
  std::vector<float> soft_pad(static_cast<size_t>(ph * pw), 0.0f);
  for (int64_t r = 0; r < nv; ++r)
    for (int64_t c = 0; c < nu; ++c) {
      strict_pad[(r + r_box) * pw + (c + r_box)] = blocked_strict[r * nu + c];
      soft_pad[(r + r_box) * pw + (c + r_box)] = obstacle_only[r * nu + c];
    }
  std::vector<double> h_pad(static_cast<size_t>(ph * pw), 0.0);
  for (int64_t r = 0; r < ph; ++r) {
    const int64_t rs = std::min<int64_t>(std::max<int64_t>(r - r_box, 0), nv - 1);
    for (int64_t c = 0; c < pw; ++c) {
      const int64_t cs =
          std::min<int64_t>(std::max<int64_t>(c - r_box, 0), nu - 1);
      h_pad[r * pw + c] = h_res_smooth[rs * nu + cs];
    }
  }

  std::vector<uint8_t> geom_ok(static_cast<size_t>(nv * nu), 0);
  std::vector<double> local_range(static_cast<size_t>(nv * nu), kInf);
  for (int64_t r = 0; r < nv; ++r)
    for (int64_t c = 0; c < nu; ++c) {
      const int64_t idx = r * nu + c;
      if (!inside[idx]) continue;
      float ss = 0.0f;
      for (const auto& [ki, kj, w] : strict_nz)
        ss += w * strict_pad[(r + ki) * pw + (c + kj)];
      if (!(ss < 0.5f)) continue;
      float sf = 0.0f;
      for (const auto& [ki, kj, w] : soft_nz)
        sf += w * soft_pad[(r + ki) * pw + (c + kj)];
      if (!(sf < 0.5f)) continue;
      double mx = -kInf, mn = kInf;
      for (const auto& [ki, kj] : nz) {
        const double v = h_pad[(r + ki) * pw + (c + kj)];
        mx = std::max(mx, v);
        mn = std::min(mn, v);
      }
      geom_ok[idx] = 1;
      local_range[idx] =
          static_cast<double>(static_cast<float>(mx) - static_cast<float>(mn));
    }

  std::vector<int64_t> need_trim;
  for (int64_t i = 0; i < nv * nu; ++i)
    if (geom_ok[i] && local_range[i] > flat_thr) need_trim.push_back(i);
  if (!need_trim.empty() && nz.size() >= 4) {
    std::vector<double> vals(nz.size());
    for (const int64_t i : need_trim) {
      const int64_t r = i / nu, c = i % nu;
      for (size_t t = 0; t < nz.size(); ++t)
        vals[t] = h_pad[(r + nz[t].first) * pw + (c + nz[t].second)];
      const double q_lo = percentileLinear(vals, 5.0);
      const double q_hi = percentileLinear(vals, 95.0);
      local_range[i] = static_cast<double>(static_cast<float>(q_hi - q_lo));
    }
  }

  const double den = plane_n[2] > 1e-9 ? plane_n[2] : 1e-9;
  YawCands out;
  std::vector<double> cand_scores;
  for (int64_t r = 0; r < nv; ++r)
    for (int64_t c = 0; c < nu; ++c) {
      const int64_t i = r * nu + c;
      if (!(geom_ok[i] && local_range[i] <= flat_thr)) continue;
      const double wx = xy[i * 2], wy = xy[i * 2 + 1];
      const double dpref = std::hypot(wx - pref_x, wy - pref_y);
      const double dcen = std::hypot(wx - center_x, wy - center_y);
      const double rough = local_range[i];
      const double cost = 2.0 * dpref + 0.45 * dcen + 12.0 * rough;
      out.rows.push_back(static_cast<int32_t>(r));
      out.cols.push_back(static_cast<int32_t>(c));
      cand_scores.push_back(cost);
      out.roughs.push_back(rough);
      out.z_locals.push_back(
          -(plane_n[0] * wx + plane_n[1] * wy + plane_d) / den);
      out.vis.push_back(1.0 / (1.0 + 3.0 * cost));
    }
  // stable sort by score
  std::vector<int64_t> ord(cand_scores.size());
  std::iota(ord.begin(), ord.end(), 0);
  std::stable_sort(ord.begin(), ord.end(),
                   [&](int64_t a, int64_t b) {
                     return cand_scores[a] < cand_scores[b];
                   });
  YawCands sorted;
  for (const int64_t i : ord) {
    sorted.rows.push_back(out.rows[i]);
    sorted.cols.push_back(out.cols[i]);
    sorted.scores.push_back(cand_scores[i]);
    sorted.roughs.push_back(out.roughs[i]);
    sorted.z_locals.push_back(out.z_locals[i]);
    sorted.vis.push_back(out.vis[i]);
  }
  return sorted;
}

// ---------- container rim helpers ----------
namespace {

constexpr double kRimTopBandM = 0.022;
constexpr double kRimTopPadM = 0.008;
constexpr double kLockedZBandM = 0.025;
constexpr double kLockedAnnulusHalfWidthM = 0.022;
constexpr double kHuberDeltaM = 0.004;

RimOutcome rimFail(const char* reason) {
  RimOutcome o;
  o.ok = false;
  o.reason = reason;
  o.center_x = kNan;
  o.center_y = kNan;
  o.radius = kNan;
  o.z_rim = kNan;
  o.inlier_count = 0;
  o.arc_span_deg = 0.0;
  o.residual_mad = kNan;
  o.cavity_high_frac = 0.0;
  o.cavity_fill_warn = false;
  return o;
}

// 3x3 symmetric Jacobi eigen + pseudoinverse least squares Kasa circle fit.
// Returns false on degenerate input.
bool kasaCircleXy(const std::vector<std::array<double, 2>>& pts,
                  double out_c[2], double& out_r) {
  const int64_t n = static_cast<int64_t>(pts.size());
  if (n < 3) return false;
  const double inv_n = 1.0 / n;
  double mx = 0.0, my = 0.0;
  for (const auto& p : pts) {
    mx += p[0];
    my += p[1];
  }
  mx *= inv_n;
  my *= inv_n;

  double m[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
  double rhs[3] = {0, 0, 0};
  for (const auto& p : pts) {
    const double dx = p[0] - mx, dy = p[1] - my;
    const double b = dx * dx + dy * dy;
    const double a[3] = {dx, dy, 1.0};
    for (int r = 0; r < 3; ++r) {
      rhs[r] += a[r] * b;
      for (int c = r; c < 3; ++c) m[r][c] += a[r] * a[c];
    }
  }
  m[1][0] = m[0][1];
  m[2][0] = m[0][2];
  m[2][1] = m[1][2];

  double v[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  for (int iter = 0; iter < 20; ++iter) {
    int p = 0, q = 1;
    double best = std::abs(m[0][1]);
    if (std::abs(m[0][2]) > best) {
      best = std::abs(m[0][2]);
      p = 0;
      q = 2;
    }
    if (std::abs(m[1][2]) > best) {
      best = std::abs(m[1][2]);
      p = 1;
      q = 2;
    }
    if (best <= 1e-18) break;
    const double app = m[p][p], aqq = m[q][q], apq = m[p][q];
    const double tau = (aqq - app) / (2.0 * apq);
    const double t = tau >= 0.0
                         ? 1.0 / (tau + std::sqrt(1.0 + tau * tau))
                         : -1.0 / (-tau + std::sqrt(1.0 + tau * tau));
    const double c = 1.0 / std::sqrt(1.0 + t * t);
    const double s = t * c;
    m[p][p] = app - t * apq;
    m[q][q] = aqq + t * apq;
    m[p][q] = 0.0;
    m[q][p] = 0.0;
    for (int r = 0; r < 3; ++r) {
      if (r != p && r != q) {
        const double mrp = m[r][p], mrq = m[r][q];
        m[r][p] = c * mrp - s * mrq;
        m[p][r] = m[r][p];
        m[r][q] = s * mrp + c * mrq;
        m[q][r] = m[r][q];
      }
      const double vrp = v[r][p], vrq = v[r][q];
      v[r][p] = c * vrp - s * vrq;
      v[r][q] = s * vrp + c * vrq;
    }
  }

  const double lam[3] = {m[0][0], m[1][1], m[2][2]};
  const double lam_max =
      std::max({std::abs(lam[0]), std::abs(lam[1]), std::abs(lam[2])});
  const double rcond_sq =
      std::pow(static_cast<double>(std::max<int64_t>(n, 3)) *
                   std::numeric_limits<double>::epsilon(),
               2) *
      std::max(lam_max, 1e-30);
  double sol[3] = {0, 0, 0};
  for (int kk = 0; kk < 3; ++kk) {
    if (lam[kk] > rcond_sq) {
      const double coeff =
          (v[0][kk] * rhs[0] + v[1][kk] * rhs[1] + v[2][kk] * rhs[2]) / lam[kk];
      sol[0] += coeff * v[0][kk];
      sol[1] += coeff * v[1][kk];
      sol[2] += coeff * v[2][kk];
    }
  }
  const double cx_loc = 0.5 * sol[0], cy_loc = 0.5 * sol[1];
  const double cx = mx + cx_loc, cy = my + cy_loc;
  const double rad2 = sol[2] + cx_loc * cx_loc + cy_loc * cy_loc;
  if (!std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(rad2) ||
      rad2 <= 0.0)
    return false;
  out_c[0] = cx;
  out_c[1] = cy;
  out_r = std::sqrt(rad2);
  return true;
}

double arcSpanDeg(const std::vector<std::array<double, 3>>& q_in,
                  const double center[2]) {
  const int64_t n = static_cast<int64_t>(q_in.size());
  if (n < 2) return 0.0;
  constexpr int NBIN = 72;
  std::vector<int64_t> counts(NBIN, 0);
  std::vector<double> angs;
  std::vector<int64_t> bins;
  angs.reserve(n);
  bins.reserve(n);
  for (const auto& p : q_in) {
    double a = std::atan2(p[1] - center[1], p[0] - center[0]) * 180.0 /
               M_PI;
    a = a - 360.0 * std::floor(a / 360.0);  // rem_euclid(360)
    int64_t idx = static_cast<int64_t>(std::floor(a / 5.0)) % NBIN;
    if (idx < 0) idx += NBIN;
    counts[idx] += 1;
    angs.push_back(a);
    bins.push_back(idx);
  }
  const int64_t min_count = n < 40 ? 1 : 2;
  std::vector<double> dense;
  dense.reserve(n);
  for (int64_t i = 0; i < n; ++i)
    if (counts[bins[i]] >= min_count) dense.push_back(angs[i]);
  if (dense.size() < 2) return 0.0;
  std::sort(dense.begin(), dense.end());
  double max_gap = 0.0;
  for (size_t i = 0; i + 1 < dense.size(); ++i)
    max_gap = std::max(max_gap, dense[i + 1] - dense[i]);
  const double wrap_gap = dense.front() + 360.0 - dense.back();
  max_gap = std::max(max_gap, wrap_gap);
  return std::max(360.0 - max_gap, 0.0);
}

std::pair<double, bool> cavityFillStats(
    const std::vector<std::array<double, 3>>& pts, const double center[2],
    double radius_m, double z_rim_m, bool has_table_z, double table_z_m,
    double warn_high_frac, double warn_below_rim_m) {
  const double zlo = has_table_z ? table_z_m + 0.005 : -kInf;
  const double zhi = z_rim_m + 0.030;
  const double z_high_thr = z_rim_m - warn_below_rim_m;
  const double r_lim = 0.60 * radius_m;
  int64_t den = 0, high = 0;
  for (const auto& p : pts) {
    const double r = std::hypot(p[0] - center[0], p[1] - center[1]);
    const double z = p[2];
    if (r < r_lim && z >= zlo && z <= zhi) {
      ++den;
      if (z > z_high_thr) ++high;
    }
  }
  if (den == 0) return {0.0, false};
  const double frac = static_cast<double>(high) / den;
  return {frac, frac > warn_high_frac};
}

RimOutcome validateRimOutcome(
    const std::vector<std::array<double, 3>>& pts,
    const std::vector<std::array<double, 3>>& q_in, const double center[2],
    double radius, double z_rim, double residual_mad, bool has_table_z,
    double table_z_m, int64_t min_rim_inliers, double min_arc_span_deg,
    double max_residual_mad_m, double cavity_warn_high_frac,
    double cavity_warn_below_rim_m) {
  const double arc = arcSpanDeg(q_in, center);
  const int64_t n_in = static_cast<int64_t>(q_in.size());
  const auto [c_frac, c_warn] =
      cavityFillStats(pts, center, radius, z_rim, has_table_z, table_z_m,
                      cavity_warn_high_frac, cavity_warn_below_rim_m);
  const char* reason;
  if (!(radius >= 0.015 && radius <= 0.120)) reason = "radius_out_of_bounds";
  else if (n_in < min_rim_inliers) reason = "insufficient_rim_inliers";
  else if (arc < min_arc_span_deg) reason = "arc_span_too_small";
  else if (!std::isfinite(residual_mad) || residual_mad > max_residual_mad_m)
    reason = "residual_mad_too_large";
  else reason = "ok";
  RimOutcome o;
  o.ok = std::string(reason) == "ok";
  o.reason = reason;
  o.center_x = center[0];
  o.center_y = center[1];
  o.radius = radius;
  o.z_rim = z_rim;
  o.inlier_count = n_in;
  o.arc_span_deg = arc;
  o.residual_mad = residual_mad;
  o.cavity_high_frac = c_frac;
  o.cavity_fill_warn = c_warn;
  return o;
}

}  // namespace

// ---------- fit_cylinder_rim ----------
RimOutcome fitCylinderRimCore(
    const double* pts_flat, int64_t n_pts,
    double rough_x, double rough_y, double table_z_m,
    int64_t min_rim_inliers, double min_arc_span_deg, double max_residual_mad_m,
    double cavity_warn_high_frac, double cavity_warn_below_rim_m,
    bool has_prior_radius, double prior_radius_m,
    bool has_prior_height, double prior_height_m) {
  std::vector<std::array<double, 3>> pts;
  pts.reserve(n_pts);
  for (int64_t i = 0; i < n_pts; ++i) {
    const double x = pts_flat[i * 3], y = pts_flat[i * 3 + 1],
                 z = pts_flat[i * 3 + 2];
    if (std::isfinite(x) && std::isfinite(y) && std::isfinite(z))
      pts.push_back({x, y, z});
  }

  const double radial_window = has_prior_radius ? prior_radius_m + 0.040 : 0.085;
  double z_top;
  if (has_prior_height) {
    z_top = table_z_m + prior_height_m;
  } else {
    std::vector<double> seed_z;
    for (const auto& p : pts) {
      const double r0 = std::hypot(p[0] - rough_x, p[1] - rough_y);
      if (r0 < radial_window && p[2] > table_z_m + 0.02 &&
          p[2] < table_z_m + 0.25)
        seed_z.push_back(p[2]);
    }
    if (seed_z.size() < 3) return rimFail("no_rim_band_points");
    z_top = percentileMut(seed_z, 90.0);
  }

  const double zlo = z_top - kRimTopBandM;
  const double zhi = z_top + kRimTopPadM;
  std::vector<std::array<double, 3>> band;
  for (const auto& p : pts) {
    const double rr = std::hypot(p[0] - rough_x, p[1] - rough_y);
    if (rr < radial_window && p[2] >= zlo && p[2] <= zhi) band.push_back(p);
  }
  if (band.size() < 3) return rimFail("no_rim_band_points");

  const int64_t nb = static_cast<int64_t>(band.size());
  std::vector<uint8_t> inliers(nb, 1);
  double center[2] = {0, 0};
  double radius = 0.0;
  std::vector<double> residual(nb, 0.0);

  for (int round = 0; round < 3; ++round) {
    std::vector<std::array<double, 2>> xy_buf;
    for (int64_t i = 0; i < nb; ++i)
      if (inliers[i]) xy_buf.push_back({band[i][0], band[i][1]});
    if (!kasaCircleXy(xy_buf, center, radius))
      return rimFail("rim_fit_failed");
    std::vector<double> active;
    for (int64_t i = 0; i < nb; ++i) {
      const double res =
          std::hypot(band[i][0] - center[0], band[i][1] - center[1]) - radius;
      residual[i] = res;
      if (inliers[i]) active.push_back(res);
    }
    const double med = medianMut(active);
    std::vector<double> dev(active.size());
    for (size_t i = 0; i < active.size(); ++i) dev[i] = std::abs(active[i] - med);
    const double mad = medianMut(dev);
    const double tol = std::max(3.0 * mad, 0.004);
    std::vector<uint8_t> new_inliers(nb, 0);
    int64_t cnt_new = 0;
    for (int64_t i = 0; i < nb; ++i) {
      if (std::abs(residual[i] - med) <= tol) {
        new_inliers[i] = 1;
        ++cnt_new;
      }
    }
    if (cnt_new < 3) break;
    if (new_inliers == inliers) {
      inliers = new_inliers;
      break;
    }
    inliers = new_inliers;
  }
  {
    std::vector<std::array<double, 2>> xy_buf;
    for (int64_t i = 0; i < nb; ++i)
      if (inliers[i]) xy_buf.push_back({band[i][0], band[i][1]});
    if (!kasaCircleXy(xy_buf, center, radius))
      return rimFail("rim_fit_failed");
  }

  std::vector<std::array<double, 3>> q_in;
  for (int64_t i = 0; i < nb; ++i)
    if (inliers[i]) q_in.push_back(band[i]);
  if (q_in.size() < 3) {
    RimOutcome o = rimFail("insufficient_rim_inliers");
    o.center_x = center[0];
    o.center_y = center[1];
    o.radius = radius;
    return o;
  }
  std::vector<double> res_in(q_in.size());
  for (size_t i = 0; i < q_in.size(); ++i)
    res_in[i] =
        std::hypot(q_in[i][0] - center[0], q_in[i][1] - center[1]) - radius;
  const double residual_mad = madSlice(res_in);
  std::vector<double> z_vals(q_in.size());
  for (size_t i = 0; i < q_in.size(); ++i) z_vals[i] = q_in[i][2];
  const double z_rim = percentileMut(z_vals, 90.0);
  return validateRimOutcome(pts, q_in, center, radius, z_rim, residual_mad,
                            true, table_z_m, min_rim_inliers, min_arc_span_deg,
                            max_residual_mad_m, cavity_warn_high_frac,
                            cavity_warn_below_rim_m);
}

// ---------- fit_rim_locked_radius ----------
RimOutcome fitRimLockedRadiusCore(
    const double* pts_flat, int64_t n_pts,
    double init_x, double init_y, double fixed_radius_m, double z_rim_hint_m,
    int64_t min_rim_inliers, double min_arc_span_deg, double max_residual_mad_m,
    double cavity_warn_high_frac, double cavity_warn_below_rim_m) {
  std::vector<std::array<double, 3>> pts;
  pts.reserve(n_pts);
  for (int64_t i = 0; i < n_pts; ++i) {
    const double x = pts_flat[i * 3], y = pts_flat[i * 3 + 1],
                 z = pts_flat[i * 3 + 2];
    if (std::isfinite(x) && std::isfinite(y) && std::isfinite(z))
      pts.push_back({x, y, z});
  }

  const double radius = fixed_radius_m;
  auto fail_with_seed = [&](const char* reason, int64_t inliers) {
    RimOutcome o = rimFail(reason);
    o.center_x = init_x;
    o.center_y = init_y;
    o.radius = radius;
    o.z_rim = z_rim_hint_m;
    o.inlier_count = inliers;
    return o;
  };
  if (pts.empty()) return fail_with_seed("no_rim_band_points", 0);
  const double d0_cap = std::max(radius + 0.045, 0.085);
  std::vector<std::array<double, 3>> q;
  for (const auto& p : pts) {
    const double d0 = std::hypot(p[0] - init_x, p[1] - init_y);
    if (d0 < d0_cap && std::abs(p[2] - z_rim_hint_m) <= kLockedZBandM &&
        std::abs(d0 - radius) <= kLockedAnnulusHalfWidthM)
      q.push_back(p);
  }
  if (q.size() < 3)
    return fail_with_seed("no_rim_band_points", static_cast<int64_t>(q.size()));

  double center[2] = {init_x, init_y};
  bool converged = false;
  for (int iter = 0; iter < 25; ++iter) {
    double h00 = 1e-9, h01 = 0.0, h11 = 1e-9, g0 = 0.0, g1 = 0.0;
    for (const auto& p : q) {
      const double dx = center[0] - p[0], dy = center[1] - p[1];
      const double r = std::max(std::hypot(dx, dy), 1e-9);
      const double res = r - radius;
      const double abs_r = std::abs(res);
      const double huber_w =
          abs_r > kHuberDeltaM ? kHuberDeltaM / abs_r : 1.0;
      const double zfrac = std::abs(p[2] - z_rim_hint_m) / kLockedZBandM;
      const double zweight = 0.35 + 0.65 * std::clamp(1.0 - zfrac, 0.0, 1.0);
      const double w = huber_w * zweight;
      const double j0 = dx / r, j1 = dy / r;
      h00 += w * j0 * j0;
      h01 += w * j0 * j1;
      h11 += w * j1 * j1;
      g0 += w * j0 * res;
      g1 += w * j1 * res;
    }
    const double det = h00 * h11 - h01 * h01;
    if (!std::isfinite(det) || std::abs(det) <= 1e-18)
      return fail_with_seed("locked_fit_not_converged",
                            static_cast<int64_t>(q.size()));
    double step0 = -(h11 * g0 - h01 * g1) / det;
    double step1 = -(-h01 * g0 + h00 * g1) / det;
    double step_norm = std::hypot(step0, step1);
    if (step_norm > 0.020) {
      const double scale = 0.020 / step_norm;
      step0 *= scale;
      step1 *= scale;
      step_norm = 0.020;
    }
    center[0] += step0;
    center[1] += step1;
    if (!std::isfinite(center[0]) || !std::isfinite(center[1]))
      return fail_with_seed("locked_fit_not_converged",
                            static_cast<int64_t>(q.size()));
    if (step_norm < 1e-7) {
      converged = true;
      break;
    }
  }
  if (!converged) {
    RimOutcome o = rimFail("locked_fit_not_converged");
    o.center_x = center[0];
    o.center_y = center[1];
    o.radius = radius;
    o.z_rim = z_rim_hint_m;
    o.inlier_count = static_cast<int64_t>(q.size());
    return o;
  }

  std::vector<double> res_all(q.size());
  for (size_t i = 0; i < q.size(); ++i)
    res_all[i] = std::hypot(q[i][0] - center[0], q[i][1] - center[1]) - radius;
  std::vector<double> res_tmp(res_all);
  const double med = medianMut(res_tmp);
  std::vector<double> dev(res_all.size());
  for (size_t i = 0; i < res_all.size(); ++i) dev[i] = std::abs(res_all[i] - med);
  const double mad = medianMut(dev);
  const double tol = std::max(3.0 * mad, 0.006);
  std::vector<std::array<double, 3>> q_in;
  std::vector<double> res_in;
  for (size_t i = 0; i < q.size(); ++i) {
    if (std::abs(res_all[i] - med) <= tol) {
      q_in.push_back(q[i]);
      res_in.push_back(res_all[i]);
    }
  }
  if (q_in.size() < 3) {
    RimOutcome o = rimFail("insufficient_rim_inliers");
    o.center_x = center[0];
    o.center_y = center[1];
    o.radius = radius;
    o.z_rim = z_rim_hint_m;
    o.inlier_count = static_cast<int64_t>(q_in.size());
    return o;
  }
  const double residual_mad = madSlice(res_in);
  std::vector<double> z_vals(q_in.size());
  for (size_t i = 0; i < q_in.size(); ++i) z_vals[i] = q_in[i][2];
  const double z_rim = percentileMut(z_vals, 90.0);
  const double z_for_stats = std::isfinite(z_rim) ? z_rim : z_rim_hint_m;
  return validateRimOutcome(pts, q_in, center, radius, z_for_stats,
                            residual_mad, false, 0.0, min_rim_inliers,
                            min_arc_span_deg, max_residual_mad_m,
                            cavity_warn_high_frac, cavity_warn_below_rim_m);
}

// ---------- inspect_in_hand_object ----------
InspectInHandOut inspectInHandObjectCore(
    const float* depth_mm, int64_t h, int64_t w,
    const std::array<double, 9>& k, const std::array<double, 16>& t,
    double jaw_gap_m, double in_hand_lo, double in_hand_hi,
    double finger_x_lo, double finger_x_hi, double finger_pad_thickness_m,
    double finger_z_half_m, double palm_housing_back_x_m,
    double max_in_hand_tcp_x_m, int64_t min_in_hand_pts,
    double min_radial_clearance_m, bool has_r_inner, double r_inner_m,
    int64_t max_object_points) {
  const double fx = k[0], fy = k[4], cx = k[2], cy = k[5];
  const double r00 = t[0], r01 = t[1], r02 = t[2], tx = t[3];
  const double r10 = t[4], r11 = t[5], r12 = t[6], ty = t[7];
  const double r20 = t[8], r21 = t[9], r22 = t[10], tz = t[11];

  const double half_gap = std::max(0.5 * jaw_gap_m, 0.0);
  const double xlo = finger_x_lo, xhi = finger_x_hi;
  const double y_inner = std::max(half_gap - 0.002, 0.0);
  const double y_outer = half_gap + finger_pad_thickness_m;

  auto missing = [&]() {
    InspectInHandOut o;
    o.present = false;
    o.reason = "object_missing_or_slipped";
    o.n_pts = 0;
    o.center_tcp[0] = kNan;
    o.center_tcp[1] = kNan;
    o.center_tcp[2] = kNan;
    o.protrusion = 0.0;
    o.horiz_radius = 0.0;
    o.clearance = kInf;
    o.center_cam[0] = kNan;
    o.center_cam[1] = kNan;
    o.center_cam[2] = kNan;
    return o;
  };

  using PtPair = std::pair<std::array<double, 3>, std::array<double, 3>>;
  std::vector<std::vector<PtPair>> row_pairs(static_cast<size_t>(h));
  parallel_for(h, 4, [&](int64_t v) {
    const float* row = depth_mm + v * w;
    const double vf = static_cast<double>(v);
    const double dy = (vf - cy) / fy;
    auto& local = row_pairs[v];
    for (int64_t u = 0; u < w; ++u) {
      const double z = static_cast<double>(row[u]) * 0.001;
      if (!std::isfinite(z) || z < in_hand_lo || z > in_hand_hi) continue;
      const double xc = (static_cast<double>(u) - cx) * z / fx;
      const double yc = dy * z;
      const double xt = r00 * xc + r01 * yc + r02 * z + tx;
      if (xt < -palm_housing_back_x_m || xt > max_in_hand_tcp_x_m) continue;
      const double yt = r10 * xc + r11 * yc + r12 * z + ty;
      const double zt = r20 * xc + r21 * yc + r22 * z + tz;
      const double abs_y = std::abs(yt);
      const bool finger = xt >= xlo && xt <= xhi && abs_y >= y_inner &&
                          abs_y <= y_outer &&
                          std::abs(zt) <= finger_z_half_m;
      if (!finger) local.push_back({{xt, yt, zt}, {xc, yc, z}});
    }
  });

  int64_t total_kept = 0;
  for (const auto& v : row_pairs) total_kept += static_cast<int64_t>(v.size());
  if (total_kept < min_in_hand_pts) return missing();

  std::vector<std::array<double, 3>> obj_tcp, obj_cam;
  obj_tcp.reserve(total_kept);
  obj_cam.reserve(total_kept);
  for (const auto& chunk : row_pairs)
    for (const auto& pr : chunk) {
      obj_tcp.push_back(pr.first);
      obj_cam.push_back(pr.second);
    }

  // MAD compactness trim
  const int64_t n0 = static_cast<int64_t>(obj_tcp.size());
  double med0[3], tol3[3];
  std::vector<double> col(static_cast<size_t>(n0));
  for (int axis = 0; axis < 3; ++axis) {
    for (int64_t i = 0; i < n0; ++i) col[i] = obj_tcp[i][axis];
    const double m = medianMut(col);
    med0[axis] = m;
    for (int64_t i = 0; i < n0; ++i) col[i] = std::abs(obj_tcp[i][axis] - m);
    const double mad = medianMut(col);
    tol3[axis] = std::max(3.5 * mad, 0.008);
  }
  int64_t compact_cnt = 0;
  for (const auto& p : obj_tcp) {
    if (std::abs(p[0] - med0[0]) <= tol3[0] &&
        std::abs(p[1] - med0[1]) <= tol3[1] &&
        std::abs(p[2] - med0[2]) <= tol3[2])
      ++compact_cnt;
  }
  const int64_t min_compact = std::max<int64_t>(
      3, static_cast<int64_t>(std::ceil(0.5 * min_in_hand_pts)));
  if (compact_cnt >= min_compact) {
    int64_t w_idx = 0;
    for (int64_t i = 0; i < n0; ++i) {
      const auto p = obj_tcp[i];
      if (std::abs(p[0] - med0[0]) <= tol3[0] &&
          std::abs(p[1] - med0[1]) <= tol3[1] &&
          std::abs(p[2] - med0[2]) <= tol3[2]) {
        obj_tcp[w_idx] = p;
        obj_cam[w_idx] = obj_cam[i];
        ++w_idx;
      }
    }
    obj_tcp.resize(w_idx);
    obj_cam.resize(w_idx);
  }

  const int64_t n = static_cast<int64_t>(obj_tcp.size());
  if (n < min_in_hand_pts) return missing();

  InspectInHandOut o;
  std::vector<double> buf(static_cast<size_t>(n));
  for (int axis = 0; axis < 3; ++axis) {
    for (int64_t i = 0; i < n; ++i) buf[i] = obj_tcp[i][axis];
    o.center_tcp[axis] = medianMut(buf);
    for (int64_t i = 0; i < n; ++i) buf[i] = obj_cam[i][axis];
    o.center_cam[axis] = medianMut(buf);
  }
  for (int64_t i = 0; i < n; ++i) buf[i] = obj_tcp[i][0];
  o.protrusion = std::max(percentileMut(buf, 95.0), 0.0);
  for (int64_t i = 0; i < n; ++i)
    buf[i] = std::hypot(obj_tcp[i][1] - o.center_tcp[1],
                        obj_tcp[i][2] - o.center_tcp[2]);
  o.horiz_radius = percentileMut(buf, 95.0);
  o.clearance = has_r_inner ? r_inner_m - o.horiz_radius : kInf;
  o.reason =
      (has_r_inner && o.clearance < min_radial_clearance_m) ? "object_too_wide"
                                                            : "ok";
  const int64_t stride = static_cast<int64_t>(
      std::max(std::ceil(static_cast<double>(n) /
                         static_cast<double>(std::max<int64_t>(
                             max_object_points, 1))),
               1.0));
  for (int64_t i = 0; i < n; i += stride) {
    o.points_tcp_flat.push_back(static_cast<float>(obj_tcp[i][0]));
    o.points_tcp_flat.push_back(static_cast<float>(obj_tcp[i][1]));
    o.points_tcp_flat.push_back(static_cast<float>(obj_tcp[i][2]));
  }
  o.present = true;
  o.n_pts = n;
  return o;
}

// ---------- KdTree3 ----------
namespace {
constexpr int64_t kKdLeafSize = 16;
constexpr int64_t kKdMiss = std::numeric_limits<int64_t>::max();
}

void KdTree3::build(const double* pts_flat, int64_t n) {
  pts_.clear();
  orig_idx_.clear();
  nodes_.clear();
  items_.clear();
  if (n <= 0) return;
  items_.reserve(n);
  for (int64_t i = 0; i < n; ++i)
    items_.push_back(
        {i, {pts_flat[i * 3], pts_flat[i * 3 + 1], pts_flat[i * 3 + 2]}});
  nodes_.reserve(std::max<int64_t>(2 * n / kKdLeafSize, 4));
  buildNode(0, n);
  pts_.reserve(n);
  orig_idx_.reserve(n);
  for (const auto& it : items_) {
    orig_idx_.push_back(it.first);
    pts_.push_back(it.second);
  }
  items_.clear();
}

int32_t KdTree3::buildNode(int64_t offset, int64_t count) {
  if (count <= kKdLeafSize) {
    const int32_t id = static_cast<int32_t>(nodes_.size());
    Node nd;
    nd.axis = -1;
    nd.start = static_cast<int32_t>(offset);
    nd.len = static_cast<int32_t>(count);
    nodes_.push_back(nd);
    return id;
  }
  double mn[3] = {kInf, kInf, kInf}, mx[3] = {-kInf, -kInf, -kInf};
  for (int64_t i = offset; i < offset + count; ++i)
    for (int d = 0; d < 3; ++d) {
      mn[d] = std::min(mn[d], items_[i].second[d]);
      mx[d] = std::max(mx[d], items_[i].second[d]);
    }
  int axis = 0;
  double best_span = mx[0] - mn[0];
  for (int d = 1; d < 3; ++d) {
    const double span = mx[d] - mn[d];
    if (span > best_span) {
      best_span = span;
      axis = d;
    }
  }
  const int64_t mid = count / 2;
  std::nth_element(items_.begin() + offset, items_.begin() + offset + mid,
                   items_.begin() + offset + count,
                   [&](const auto& a, const auto& b) {
                     if (a.second[axis] != b.second[axis])
                       return a.second[axis] < b.second[axis];
                     return a.first < b.first;
                   });
  const double split_val = items_[offset + mid].second[axis];
  const int32_t node_id = static_cast<int32_t>(nodes_.size());
  nodes_.push_back(Node{});  // placeholder, overwritten below
  const int32_t left = buildNode(offset, mid);
  const int32_t right = buildNode(offset + mid, count - mid);
  Node nd;
  nd.axis = static_cast<int8_t>(axis);
  nd.split_val = split_val;
  nd.left = left;
  nd.right = right;
  nodes_[node_id] = nd;
  return node_id;
}

void KdTree3::queryNode(int32_t ni, const double q[3], double& best_d2,
                        int64_t& best_i) const {
  const Node& nd = nodes_[ni];
  if (nd.axis < 0) {
    const int64_t s = nd.start, e = nd.start + nd.len;
    for (int64_t pos = s; pos < e; ++pos) {
      const auto& p = pts_[pos];
      const double dx = p[0] - q[0], dy = p[1] - q[1], dz = p[2] - q[2];
      const double d2 = dx * dx + dy * dy + dz * dz;
      const int64_t idx = orig_idx_[pos];
      if (d2 < best_d2 || (d2 == best_d2 && idx < best_i)) {
        best_d2 = d2;
        best_i = idx;
      }
    }
    return;
  }
  const double diff = q[nd.axis] - nd.split_val;
  const int32_t first = diff <= 0.0 ? nd.left : nd.right;
  const int32_t second = diff <= 0.0 ? nd.right : nd.left;
  queryNode(first, q, best_d2, best_i);
  if (diff * diff <= best_d2) queryNode(second, q, best_d2, best_i);
}

std::pair<double, int64_t> KdTree3::query(const double q[3],
                                          double gate) const {
  if (nodes_.empty()) return {kInf, kKdMiss};
  double best_d2 = gate * gate;
  int64_t best_i = kKdMiss;
  queryNode(0, q, best_d2, best_i);
  if (best_i != kKdMiss) return {std::sqrt(best_d2), best_i};
  return {kInf, kKdMiss};
}

void nnBatch(const KdTree3& tree, const double* qs, int64_t n, double gate,
             std::vector<double>& d_out, std::vector<int64_t>& idx_out) {
  d_out.resize(static_cast<size_t>(n));
  idx_out.resize(static_cast<size_t>(n));
  if (n >= 256) {
    parallel_for(n, 8, [&](int64_t i) {
      const double q[3] = {qs[i * 3], qs[i * 3 + 1], qs[i * 3 + 2]};
      const auto [di, ii] = tree.query(q, gate);
      d_out[i] = di;
      idx_out[i] = ii;
    });
  } else {
    for (int64_t i = 0; i < n; ++i) {
      const double q[3] = {qs[i * 3], qs[i * 3 + 1], qs[i * 3 + 2]};
      const auto [di, ii] = tree.query(q, gate);
      d_out[i] = di;
      idx_out[i] = ii;
    }
  }
}

// ---------- trimmed ICP ----------
namespace {

double median1dGeom(std::vector<double> col) {
  const size_t n = col.size();
  if (n == 0) return kNan;
  std::sort(col.begin(), col.end());
  return (n % 2) ? col[n / 2] : 0.5 * (col[n / 2 - 1] + col[n / 2]);
}

std::array<double, 3> medianAxis(const std::vector<double>& diffs) {
  const int64_t n = static_cast<int64_t>(diffs.size()) / 3;
  std::array<double, 3> out{kNan, kNan, kNan};
  for (int a = 0; a < 3; ++a) {
    std::vector<double> col(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) col[i] = diffs[i * 3 + a];
    out[a] = median1dGeom(std::move(col));
  }
  return out;
}

double quantileAxisGeom(std::vector<double> col, double q) {
  if (col.empty()) return kNan;
  std::sort(col.begin(), col.end());
  const int64_t n = static_cast<int64_t>(col.size());
  const double vi = q * (n - 1.0);
  const int64_t lo = std::min<int64_t>(
      static_cast<int64_t>(std::floor(vi)), n - 1);
  const int64_t hi = std::min<int64_t>(lo + 1, n - 1);
  const double g = vi - static_cast<double>(lo);
  return col[lo] + (col[hi] - col[lo]) * g;
}

// per-axis symmetric 75% trimmed mean (12.5%/87.5% clip); <8 rows -> mean;
// empty selection -> median.
std::array<double, 3> trimmedMean75(const std::vector<double>& diffs) {
  const int64_t n = static_cast<int64_t>(diffs.size()) / 3;
  std::array<double, 3> out{0.0, 0.0, 0.0};
  if (n == 0) return out;
  if (n < 8) {
    for (int a = 0; a < 3; ++a) {
      double s = 0.0;
      for (int64_t i = 0; i < n; ++i) s += diffs[i * 3 + a];
      out[a] = s / n;
    }
    return out;
  }
  for (int a = 0; a < 3; ++a) {
    std::vector<double> col(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) col[i] = diffs[i * 3 + a];
    const double lo_q = quantileAxisGeom(col, 0.125);
    const double hi_q = quantileAxisGeom(col, 0.875);
    std::vector<double> sel;
    for (const double v : col)
      if (v >= lo_q && v <= hi_q) sel.push_back(v);
    if (sel.empty()) {
      out[a] = median1dGeom(std::move(col));
    } else {
      double s = 0.0;
      for (const double v : sel) s += v;
      out[a] = s / sel.size();
    }
  }
  return out;
}

double percentileDist(const std::vector<double>& dists, double q) {
  return quantileAxisGeom(dists, q / 100.0);
}

// Jacobi eigendecomposition of a symmetric 4x4 (Horn quaternion matrix);
// eigenvector of the LARGEST eigenvalue as [w, x, y, z].
std::array<double, 4> jacobiLargestEigenvec4(const double m_in[4][4]) {
  double a[4][4];
  double v[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j) a[i][j] = m_in[i][j];
    v[i][i] = 1.0;
  }
  for (int iter = 0; iter < 100; ++iter) {
    int p = 0, q = 1;
    double mx = 0.0;
    for (int i = 0; i < 4; ++i)
      for (int j = i + 1; j < 4; ++j)
        if (std::abs(a[i][j]) > mx) {
          mx = std::abs(a[i][j]);
          p = i;
          q = j;
        }
    if (mx < 1e-15) break;
    const double app = a[p][p], aqq = a[q][q], apq = a[p][q];
    const double theta = 0.5 * (aqq - app) / apq;
    const double t = theta >= 0.0
                         ? 1.0 / (theta + std::sqrt(1.0 + theta * theta))
                         : 1.0 / (theta - std::sqrt(1.0 + theta * theta));
    const double c = 1.0 / std::sqrt(1.0 + t * t);
    const double s = t * c;
    for (int i = 0; i < 4; ++i) {
      const double aip = a[i][p], aiq = a[i][q];
      a[i][p] = c * aip - s * aiq;
      a[i][q] = s * aip + c * aiq;
    }
    for (int j = 0; j < 4; ++j) {
      const double apj = a[p][j], aqj = a[q][j];
      a[p][j] = c * apj - s * aqj;
      a[q][j] = s * apj + c * aqj;
    }
    for (int i = 0; i < 4; ++i) {
      const double vip = v[i][p], viq = v[i][q];
      v[i][p] = c * vip - s * viq;
      v[i][q] = s * vip + c * viq;
    }
  }
  int bi = 0;
  double bv = a[0][0];
  for (int i = 1; i < 4; ++i)
    if (a[i][i] > bv) {
      bv = a[i][i];
      bi = i;
    }
  std::array<double, 4> q4{v[0][bi], v[1][bi], v[2][bi], v[3][bi]};
  const double nrm =
      std::sqrt(q4[0] * q4[0] + q4[1] * q4[1] + q4[2] * q4[2] + q4[3] * q4[3]);
  if (nrm > 0.0)
    for (auto& x : q4) x /= nrm;
  return q4;
}

// Horn absolute orientation: best rotation mapping b -> a on centred pairs.
std::array<double, 9> hornRotation(const std::vector<double>& a_flat,
                                   const std::vector<double>& b_flat) {
  const int64_t n = static_cast<int64_t>(a_flat.size()) / 3;
  std::array<double, 9> ident{1, 0, 0, 0, 1, 0, 0, 0, 1};
  if (n == 0 || static_cast<int64_t>(b_flat.size()) / 3 != n) return ident;
  double ca[3] = {0, 0, 0}, cb[3] = {0, 0, 0};
  for (int64_t i = 0; i < n; ++i)
    for (int d = 0; d < 3; ++d) {
      ca[d] += a_flat[i * 3 + d];
      cb[d] += b_flat[i * 3 + d];
    }
  for (int d = 0; d < 3; ++d) {
    ca[d] /= n;
    cb[d] /= n;
  }
  double m[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
  for (int64_t i = 0; i < n; ++i) {
    const double av[3] = {a_flat[i * 3] - ca[0], a_flat[i * 3 + 1] - ca[1],
                          a_flat[i * 3 + 2] - ca[2]};
    const double bv[3] = {b_flat[i * 3] - cb[0], b_flat[i * 3 + 1] - cb[1],
                          b_flat[i * 3 + 2] - cb[2]};
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < 3; ++c) m[r][c] += av[r] * bv[c];
  }
  const double sxx = m[0][0], sxy = m[0][1], sxz = m[0][2];
  const double syx = m[1][0], syy = m[1][1], syz = m[1][2];
  const double szx = m[2][0], szy = m[2][1], szz = m[2][2];
  const double tr = sxx + syy + szz;
  const double nm[4][4] = {
      {tr, syz - szy, szx - sxz, sxy - syx},
      {syz - szy, sxx - syy - szz, sxy + syx, szx + sxz},
      {szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy},
      {sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz},
  };
  const auto q = jacobiLargestEigenvec4(nm);
  const double w = q[0], x = q[1], y = q[2], z = q[3];
  return {1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z),
          2.0 * (x * z + w * y),       2.0 * (x * y + w * z),
          1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x),
          2.0 * (x * z - w * y),       2.0 * (y * z + w * x),
          1.0 - 2.0 * (x * x + y * y)};
}

}  // namespace

IcpResult trimmedIcpCore(
    const double* p1, int64_t n1, const double* p2, int64_t n2,
    const double* gates, int64_t n_gates, int64_t max_iters,
    bool bidirectional, const std::string& step_mode,
    double trim_pct, double trim_floor_m, int64_t min_pairs,
    double eps, bool translation_only) {
  KdTree3 tree1;
  tree1.build(p1, n1);
  double t[3] = {0, 0, 0};
  double r_acc[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  IcpResult res;
  const double last_gate = n_gates > 0 ? gates[n_gates - 1] : 1e-6;

  bool outer_done = false;
  for (int64_t gi = 0; gi < n_gates && !outer_done; ++gi) {
    const double gate = gates[gi];
    for (int64_t it = 0; it < max_iters; ++it) {
      ++res.iters;
      std::vector<double> q2(static_cast<size_t>(n2) * 3);
      for (int64_t i = 0; i < n2; ++i) {
        const double bx = p2[i * 3], by = p2[i * 3 + 1], bz = p2[i * 3 + 2];
        q2[i * 3] = r_acc[0] * bx + r_acc[1] * by + r_acc[2] * bz + t[0];
        q2[i * 3 + 1] = r_acc[3] * bx + r_acc[4] * by + r_acc[5] * bz + t[1];
        q2[i * 3 + 2] = r_acc[6] * bx + r_acc[7] * by + r_acc[8] * bz + t[2];
      }
      std::vector<double> d12;
      std::vector<int64_t> idx12;
      nnBatch(tree1, q2.data(), n2, gate, d12, idx12);
      std::vector<int64_t> m12;
      for (int64_t i = 0; i < n2; ++i)
        if (idx12[i] != kKdMiss) m12.push_back(i);
      if (bidirectional) {
        KdTree3 tree_q;
        tree_q.build(q2.data(), n2);
        std::vector<double> d21;
        std::vector<int64_t> idx21;
        nnBatch(tree_q, p1, n1, gate, d21, idx21);
        std::vector<int64_t> m21;
        for (int64_t i = 0; i < n1; ++i)
          if (idx21[i] != kKdMiss) m21.push_back(i);
        res.n_pairs = std::min<int64_t>(m12.size(), m21.size());
        if (static_cast<int64_t>(m12.size()) < min_pairs ||
            static_cast<int64_t>(m21.size()) < min_pairs) {
          res.aborted = true;
          res.aborted_gate = gi;
          outer_done = true;
          break;
        }
        std::vector<double> diffs12, diffs21;
        for (const int64_t i : m12) {
          const int64_t j = idx12[i];
          for (int d = 0; d < 3; ++d)
            diffs12.push_back(p1[j * 3 + d] - q2[i * 3 + d]);
        }
        for (const int64_t i : m21) {
          const int64_t j = idx21[i];
          for (int d = 0; d < 3; ++d)
            diffs21.push_back(p1[i * 3 + d] - q2[j * 3 + d]);
        }
        const auto s1 = step_mode == "median" ? medianAxis(diffs12)
                                              : trimmedMean75(diffs12);
        const auto s2 = step_mode == "median" ? medianAxis(diffs21)
                                              : trimmedMean75(diffs21);
        const double step[3] = {0.5 * (s1[0] + s2[0]), 0.5 * (s1[1] + s2[1]),
                                0.5 * (s1[2] + s2[2])};
        t[0] += step[0];
        t[1] += step[1];
        t[2] += step[2];
        const double sn = std::sqrt(step[0] * step[0] + step[1] * step[1] +
                                    step[2] * step[2]);
        if (sn < eps) {
          res.converged = true;
          break;
        }
      } else {
        res.n_pairs = static_cast<int64_t>(m12.size());
        if (static_cast<int64_t>(m12.size()) < min_pairs) {
          outer_done = true;
          break;
        }
        std::vector<double> dists_m12(m12.size());
        for (size_t i = 0; i < m12.size(); ++i) dists_m12[i] = d12[m12[i]];
        const double keep_thr =
            std::max(percentileDist(dists_m12, trim_pct), trim_floor_m);
        std::vector<double> diffs, a_pts, b_pts;
        for (const int64_t i : m12) {
          if (d12[i] <= keep_thr) {
            const int64_t j = idx12[i];
            for (int d = 0; d < 3; ++d) {
              diffs.push_back(p1[j * 3 + d] - q2[i * 3 + d]);
              a_pts.push_back(p1[j * 3 + d]);
              b_pts.push_back(q2[i * 3 + d]);
            }
          }
        }
        if (translation_only) {
          const auto step = step_mode == "trimmed_mean_75"
                                ? trimmedMean75(diffs)
                                : medianAxis(diffs);
          t[0] += step[0];
          t[1] += step[1];
          t[2] += step[2];
          const double sn = std::sqrt(step[0] * step[0] + step[1] * step[1] +
                                      step[2] * step[2]);
          if (sn < eps) {
            res.converged = true;
            break;
          }
        } else {
          // Kabsch increment on kept pairs: q2 -> p1
          const int64_t np = static_cast<int64_t>(a_pts.size()) / 3;
          if (np < 3) {
            outer_done = true;
            break;
          }
          const auto dr = hornRotation(a_pts, b_pts);
          double ca[3] = {0, 0, 0}, cb[3] = {0, 0, 0};
          for (int64_t i = 0; i < np; ++i)
            for (int d = 0; d < 3; ++d) {
              ca[d] += a_pts[i * 3 + d];
              cb[d] += b_pts[i * 3 + d];
            }
          for (int d = 0; d < 3; ++d) {
            ca[d] /= np;
            cb[d] /= np;
          }
          const double dt[3] = {
              ca[0] - (dr[0] * cb[0] + dr[1] * cb[1] + dr[2] * cb[2]),
              ca[1] - (dr[3] * cb[0] + dr[4] * cb[1] + dr[5] * cb[2]),
              ca[2] - (dr[6] * cb[0] + dr[7] * cb[1] + dr[8] * cb[2])};
          double r_new[9];
          for (int rr = 0; rr < 3; ++rr)
            for (int cc = 0; cc < 3; ++cc)
              r_new[rr * 3 + cc] = dr[rr * 3] * r_acc[cc] +
                                   dr[rr * 3 + 1] * r_acc[3 + cc] +
                                   dr[rr * 3 + 2] * r_acc[6 + cc];
          const double t_new[3] = {
              dr[0] * (t[0] - cb[0]) + dr[1] * (t[1] - cb[1]) +
                  dr[2] * (t[2] - cb[2]) + ca[0],
              dr[3] * (t[0] - cb[0]) + dr[4] * (t[1] - cb[1]) +
                  dr[5] * (t[2] - cb[2]) + ca[1],
              dr[6] * (t[0] - cb[0]) + dr[7] * (t[1] - cb[1]) +
                  dr[8] * (t[2] - cb[2]) + ca[2]};
          const double dtn =
              std::sqrt(dt[0] * dt[0] + dt[1] * dt[1] + dt[2] * dt[2]);
          for (int d = 0; d < 9; ++d) r_acc[d] = r_new[d];
          for (int d = 0; d < 3; ++d) t[d] = t_new[d];
          if (dtn < eps) {
            res.converged = true;
            break;
          }
        }
      }
    }
  }

  // final residual: median NN distance of moving cloud at final transform
  std::vector<double> q2(static_cast<size_t>(n2) * 3);
  for (int64_t i = 0; i < n2; ++i) {
    const double bx = p2[i * 3], by = p2[i * 3 + 1], bz = p2[i * 3 + 2];
    q2[i * 3] = r_acc[0] * bx + r_acc[1] * by + r_acc[2] * bz + t[0];
    q2[i * 3 + 1] = r_acc[3] * bx + r_acc[4] * by + r_acc[5] * bz + t[1];
    q2[i * 3 + 2] = r_acc[6] * bx + r_acc[7] * by + r_acc[8] * bz + t[2];
  }
  std::vector<double> d_post;
  std::vector<int64_t> idx_post;
  nnBatch(tree1, q2.data(), n2, last_gate, d_post, idx_post);
  std::vector<double> post;
  for (int64_t i = 0; i < n2; ++i)
    if (idx_post[i] != kKdMiss) post.push_back(d_post[i]);
  res.has_post_median = !post.empty();
  res.post_median_m =
      res.has_post_median ? median1dGeom(std::move(post)) : 0.0;
  for (int d = 0; d < 3; ++d) res.shift[d] = t[d];
  for (int d = 0; d < 9; ++d) res.rot[d] = r_acc[d];
  return res;
}

// ---------- NBV visibility gain ----------
int64_t hintRaysCount(
    const uint8_t* grid, const int64_t shape[3], const double grid_origin[3],
    double vs, const double bounds[3][2],
    const double* shadow, int64_t n_shadow,
    const double k[9], const double t_cand[16],
    int64_t img_w, int64_t img_h, int64_t margin_px,
    double min_d, double max_d, int64_t bin_factor, uint8_t occ_state) {
  const double fx = k[0], fy = k[4], cx = k[2], cy = k[5];
  const double r[3][3] = {{t_cand[0], t_cand[1], t_cand[2]},
                          {t_cand[4], t_cand[5], t_cand[6]},
                          {t_cand[8], t_cand[9], t_cand[10]}};
  const double origin[3] = {t_cand[3], t_cand[7], t_cand[11]};
  const double step = 0.5 * vs;
  std::unordered_set<int64_t> seen;

  std::vector<std::pair<double, double>> uv_ok;
  std::vector<std::array<double, 3>> delta_ok;
  for (int64_t i = 0; i < n_shadow; ++i) {
    const double dx = shadow[i * 3] - origin[0];
    const double dy = shadow[i * 3 + 1] - origin[1];
    const double dz = shadow[i * 3 + 2] - origin[2];
    const double pxc = dx * r[0][0] + dy * r[1][0] + dz * r[2][0];
    const double pyc = dx * r[0][1] + dy * r[1][1] + dz * r[2][1];
    const double pzc = dx * r[0][2] + dy * r[1][2] + dz * r[2][2];
    if (!(pzc >= min_d && pzc <= max_d)) continue;
    const double u = pxc * fx / pzc + cx;
    const double v = pyc * fy / pzc + cy;
    if (!(u >= static_cast<double>(margin_px) &&
          v >= static_cast<double>(margin_px) &&
          u < static_cast<double>(img_w - margin_px) &&
          v < static_cast<double>(img_h - margin_px)))
      continue;
    uv_ok.emplace_back(u, v);
    delta_ok.push_back({dx, dy, dz});
  }
  const double step_bin = static_cast<double>(std::max<int64_t>(bin_factor, 1));
  const int64_t n_ok = static_cast<int64_t>(delta_ok.size());
  for (int64_t start = 0; start < n_ok; start += 256) {
    const int64_t end = std::min<int64_t>(start + 256, n_ok);
    double max_norm = 0.0;
    for (int64_t j = start; j < end; ++j) {
      const auto& d = delta_ok[j];
      const double nn = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
      max_norm = std::max(max_norm, nn);
    }
    const int64_t n_samp =
        std::max<int64_t>(static_cast<int64_t>(std::ceil(max_norm / step)), 1);
    for (int64_t j = start; j < end; ++j) {
      const auto& d = delta_ok[j];
      const auto& [u, v] = uv_ok[j];
      const int64_t bu = static_cast<int64_t>(std::floor(u / step_bin));
      const int64_t bv = static_cast<int64_t>(std::floor(v / step_bin));
      bool blocked = false;
      for (int64_t s = 0; s < n_samp; ++s) {
        const double frac = static_cast<double>(s) / n_samp;
        const double px = origin[0] + d[0] * frac;
        const double py = origin[1] + d[1] * frac;
        const double pz = origin[2] + d[2] * frac;
        const int64_t ix =
            static_cast<int64_t>(std::floor((px - grid_origin[0]) / vs));
        const int64_t iy =
            static_cast<int64_t>(std::floor((py - grid_origin[1]) / vs));
        const int64_t iz =
            static_cast<int64_t>(std::floor((pz - grid_origin[2]) / vs));
        const bool idx_ok = ix >= 0 && ix < shape[0] && iy >= 0 &&
                            iy < shape[1] && iz >= 0 && iz < shape[2];
        const bool in_bounds = idx_ok && px >= bounds[0][0] &&
                               px <= bounds[0][1] && py >= bounds[1][0] &&
                               py <= bounds[1][1] && pz >= bounds[2][0] &&
                               pz <= bounds[2][1];
        if (in_bounds &&
            grid[(ix * shape[1] + iy) * shape[2] + iz] == occ_state) {
          blocked = true;
          break;
        }
      }
      if (!blocked) {
        // pair hash matching Rust HashSet<(i64, i64)> semantics (exact set)
        const int64_t key = (bu << 32) ^ (bv & 0xffffffffLL);
        seen.insert(key);
      }
    }
  }
  return static_cast<int64_t>(seen.size());
}

// ---------- symmetric NN stats ----------
namespace {
std::vector<double> uniformDownsamplePts3(const std::vector<double>& pts,
                                          int64_t max_n) {
  const int64_t n = static_cast<int64_t>(pts.size()) / 3;
  if (max_n == 0 || n <= max_n) return pts;
  std::vector<double> out;
  out.reserve(static_cast<size_t>(max_n) * 3);
  if (max_n == 1) {
    out.insert(out.end(), pts.begin(), pts.begin() + 3);
    return out;
  }
  const double step = static_cast<double>(n - 1) / (max_n - 1);
  for (int64_t i = 0; i < max_n; ++i) {
    const int64_t idx =
        (i + 1 == max_n)
            ? n - 1
            : static_cast<int64_t>(std::floor(static_cast<double>(i) * step));
    out.insert(out.end(), pts.begin() + idx * 3, pts.begin() + idx * 3 + 3);
  }
  return out;
}
}  // namespace

void symmetricNnStatsCore(
    const double* pts1, int64_t n1, const double* pts2, int64_t n2,
    int64_t max_pts, double max_dist_m,
    int64_t& n_overlap_out, double vals_out[7]) {
  std::vector<double> v1(pts1, pts1 + n1 * 3);
  std::vector<double> v2(pts2, pts2 + n2 * 3);
  const auto p1 = uniformDownsamplePts3(v1, max_pts);
  const auto p2 = uniformDownsamplePts3(v2, max_pts);
  const int64_t m1 = static_cast<int64_t>(p1.size()) / 3;
  const int64_t m2 = static_cast<int64_t>(p2.size()) / 3;
  if (m1 < 20 || m2 < 20) {
    n_overlap_out = 0;
    for (int i = 0; i < 7; ++i) vals_out[i] = 0.0;
    return;
  }
  KdTree3 t1, t2;
  t1.build(p1.data(), m1);
  t2.build(p2.data(), m2);
  std::vector<double> d12, d21;
  std::vector<int64_t> i12, i21;
  nnBatch(t2, p1.data(), m1, max_dist_m, d12, i12);
  nnBatch(t1, p2.data(), m2, max_dist_m, d21, i21);
  int64_t c12 = 0, c21 = 0;
  for (int64_t j = 0; j < m1; ++j)
    if (std::isfinite(d12[j]) && i12[j] < m2) ++c12;
  for (int64_t j = 0; j < m2; ++j)
    if (std::isfinite(d21[j]) && i21[j] < m1) ++c21;
  const int64_t n_ov = std::min(c12, c21);
  n_overlap_out = n_ov;
  if (c12 < 20 || c21 < 20) {
    for (int i = 0; i < 7; ++i) vals_out[i] = kNan;
    return;
  }
  const int64_t tot = c12 + c21;
  std::vector<double> d3, dxy, dz;
  d3.reserve(tot);
  dxy.reserve(tot);
  dz.reserve(tot);
  double sq_sum = 0.0;
  for (int64_t j = 0; j < m1; ++j) {
    if (std::isfinite(d12[j]) && i12[j] < m2) {
      const int64_t kk = i12[j];
      const double vx = (p2[kk * 3] - p1[j * 3]) * 1000.0;
      const double vy = (p2[kk * 3 + 1] - p1[j * 3 + 1]) * 1000.0;
      const double vz = (p2[kk * 3 + 2] - p1[j * 3 + 2]) * 1000.0;
      const double norm2 = vx * vx + vy * vy + vz * vz;
      d3.push_back(std::sqrt(norm2));
      dxy.push_back(std::hypot(vx, vy));
      dz.push_back(std::abs(vz));
      sq_sum += norm2;
    }
  }
  for (int64_t j = 0; j < m2; ++j) {
    if (std::isfinite(d21[j]) && i21[j] < m1) {
      const int64_t kk = i21[j];
      const double vx = (p1[kk * 3] - p2[j * 3]) * 1000.0;
      const double vy = (p1[kk * 3 + 1] - p2[j * 3 + 1]) * 1000.0;
      const double vz = (p1[kk * 3 + 2] - p2[j * 3 + 2]) * 1000.0;
      const double norm2 = vx * vx + vy * vy + vz * vz;
      d3.push_back(std::sqrt(norm2));
      dxy.push_back(std::hypot(vx, vy));
      dz.push_back(std::abs(vz));
      sq_sum += norm2;
    }
  }
  vals_out[0] = median1dGeom(d3);
  vals_out[1] = percentileDist(d3, 90.0);
  vals_out[2] = std::sqrt(sq_sum / tot);
  vals_out[3] = median1dGeom(dxy);
  vals_out[4] = percentileDist(dxy, 90.0);
  vals_out[5] = median1dGeom(dz);
  vals_out[6] = percentileDist(dz, 90.0);
}

}  // namespace rebot
