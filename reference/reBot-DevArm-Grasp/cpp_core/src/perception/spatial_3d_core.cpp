// [领域: perception] L1 3D 体素 ESDF、M3D1 网格、三态栅格与持久世界地图核心实现（与 Python 基准逐位对齐）。
// rebot cpp_core — L1 3D spatial kernels (task book 20261208-03 T1/T2).
// Bit-exact ports of the retired rust_core kernels (scene3d.rs /
// tristate_voxel.rs). Rust `f64::round_ties_even` == std::nearbyint /
// std::rint under the default rounding mode; `.floor() as isize` ==
// (int64_t)std::floor(v).
#include "perception/spatial_3d_core.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

#include "common/thread_pool.hpp"

namespace rebot {

namespace {
constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kNan = std::numeric_limits<double>::quiet_NaN();

inline double now_ms(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - t0)
      .count();
}

// np.rint / round_ties_even
inline double rte(double v) { return std::nearbyint(v); }

struct Uf {
  std::vector<uint32_t> p;
  explicit Uf(uint32_t n) : p(n) { std::iota(p.begin(), p.end(), 0u); }
  uint32_t find(uint32_t x) {
    while (p[x] != x) {
      p[x] = p[p[x]];
      x = p[x];
    }
    return x;
  }
  void unite(uint32_t a, uint32_t b) {
    a = find(a);
    b = find(b);
    if (a != b) p[a] = b;
  }
};
}  // namespace

// ---------- helpers ----------
std::array<double, 16> inv4x4(const std::array<double, 16>& m) {
  double a[4][8];
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j) {
      a[i][j] = m[i * 4 + j];
      a[i][j + 4] = (i == j) ? 1.0 : 0.0;
    }
  for (int col = 0; col < 4; ++col) {
    int piv = col;
    for (int r = col + 1; r < 4; ++r)
      if (std::abs(a[r][col]) > std::abs(a[piv][col])) piv = r;
    if (piv != col)
      for (int j = 0; j < 8; ++j) std::swap(a[piv][j], a[col][j]);
    const double d = a[col][col];
    for (int j = 0; j < 8; ++j) a[col][j] /= d;
    for (int r = 0; r < 4; ++r)
      if (r != col) {
        const double f = a[r][col];
        for (int j = 0; j < 8; ++j) a[r][j] -= f * a[col][j];
      }
  }
  std::array<double, 16> out;
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j) out[i * 4 + j] = a[i][j + 4];
  return out;
}

double median1d(std::vector<double> col) {
  const size_t n = col.size();
  if (n == 0) return kNan;
  std::sort(col.begin(), col.end());
  return (n % 2) ? col[n / 2] : 0.5 * (col[n / 2 - 1] + col[n / 2]);
}

double quantileAxis(std::vector<double> col, double q) {
  if (col.empty()) return kNan;
  std::sort(col.begin(), col.end());
  const size_t n = col.size();
  const double vi = q * (static_cast<double>(n) - 1.0);
  const size_t lo = std::min<size_t>(static_cast<size_t>(std::floor(vi)), n - 1);
  const size_t hi = std::min(lo + 1, n - 1);
  const double g = vi - static_cast<double>(lo);
  return col[lo] + (col[hi] - col[lo]) * g;
}

// ---------- neighbor support filter ----------
std::vector<bool> neighborSupportFilterCore(
    const float* mm, const bool* valid, int64_t h, int64_t w,
    double tol_mm, double rel_tol, int64_t min_count) {
  const int64_t n = h * w;
  std::vector<bool> out(n, false);
  if (n == 0) return out;
  const float tol_mm32 = static_cast<float>(tol_mm);
  const float rel32 = static_cast<float>(rel_tol);
  std::vector<float> tol(n);
  bool any_valid = false;
  for (int64_t i = 0; i < n; ++i) {
    const float z = (valid[i] && std::isfinite(mm[i])) ? mm[i] : 0.0f;
    tol[i] = std::max(tol_mm32, rel32 * z);
    if (valid[i]) any_valid = true;
  }
  if (!any_valid) return out;
  const uint32_t min_c = static_cast<uint32_t>(min_count);
  // Bit-packed vector<bool> must never be written from multiple threads
  // (adjacent bits share a machine word) — accumulate per-byte first.
  std::vector<uint8_t> out8(static_cast<size_t>(n), 0);
  parallel_for(h, 8, [&](int64_t y) {
    for (int64_t x = 0; x < w; ++x) {
      const int64_t idx = y * w + x;
      if (!valid[idx]) continue;
      const float zc = mm[idx];
      uint32_t agree = 0;
      for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx) {
          if (dy == 0 && dx == 0) continue;
          const int64_t ny = y + dy, nx2 = x + dx;
          if (ny < 0 || ny >= h || nx2 < 0 || nx2 >= w) continue;
          const int64_t ni = ny * w + nx2;
          if (valid[ni] && std::isfinite(mm[ni]) &&
              std::abs(mm[ni] - zc) <= tol[idx])
            ++agree;
        }
      out8[static_cast<size_t>(idx)] = agree < min_c ? 1 : 0;
    }
  });
  for (int64_t i = 0; i < n; ++i) out[i] = out8[static_cast<size_t>(i)] != 0;
  return out;
}

// ---------- TemporalMedian ----------
TemporalMedianCore::TemporalMedianCore(int64_t window, double min_depth_m,
                                       double max_depth_m) {
  if (window < 1) throw std::invalid_argument("window must be >= 1");
  if (!std::isfinite(min_depth_m) || !std::isfinite(max_depth_m) ||
      max_depth_m <= min_depth_m)
    throw std::invalid_argument("min_depth_m < max_depth_m must be finite");
  cap_ = std::clamp<int64_t>(window, 1, 15);
  window_ = cap_;
  min_mm_ = min_depth_m * 1000.0;
  max_mm_ = max_depth_m * 1000.0;
}

void TemporalMedianCore::reset() {
  h_ = w_ = head_ = count_ = 0;
  buf_.clear();
}

std::pair<std::vector<float>, std::vector<bool>> TemporalMedianCore::push(
    const float* mm, int64_t h, int64_t w) {
  const int64_t n = h * w;
  if (h_ == 0) {
    buf_.assign(static_cast<size_t>(cap_) * n, kNan);
    h_ = h;
    w_ = w;
  } else if (h_ != h || w_ != w) {
    throw std::invalid_argument(
        "TemporalMedian shape changed; call reset() first");
  }
  const float lo = static_cast<float>(min_mm_);
  const float hi = static_cast<float>(max_mm_);
  float* frame = buf_.data() + static_cast<size_t>(head_) * n;
  for (int64_t i = 0; i < n; ++i) {
    const float v = mm[i];
    frame[i] = (std::isfinite(v) && v > lo && v < hi) ? v
                                                    : std::numeric_limits<float>::quiet_NaN();
  }
  head_ = (head_ + 1) % cap_;
  count_ = std::min(count_ + 1, cap_);
  const int64_t buf_len = count_;

  std::vector<float> med(n, 0.0f);
  // Bit-packed vector<bool> must never be written from multiple threads —
  // accumulate per-byte and convert on the single-threaded return path.
  std::vector<uint8_t> valid_med8(static_cast<size_t>(n), 0);
  if (buf_len >= 2) {
    const int64_t need = std::max<int64_t>((buf_len + 1) / 2, 1);
    const int64_t first = (head_ + cap_ - buf_len) % cap_;
    parallel_for(n, 2048, [&](int64_t pix) {
      float vals[16];
      int64_t cnt = 0;
      for (int64_t f = 0; f < buf_len; ++f) {
        const int64_t pos = (first + f) % cap_;
        const float v = buf_[static_cast<size_t>(pos) * n + pix];
        if (std::isfinite(v)) vals[cnt++] = v;
      }
      if (cnt == 0 || cnt < need) return;
      std::sort(vals, vals + cnt);
      const float mv =
          0.5f * (vals[(cnt - 1) / 2] + vals[cnt / 2]);
      med[pix] = mv;
      valid_med8[static_cast<size_t>(pix)] = 1;
    });
  } else {
    for (int64_t i = 0; i < n; ++i) {
      const float v = mm[i];
      const bool ok = std::isfinite(v) && v > lo && v < hi;
      valid_med8[static_cast<size_t>(i)] = ok ? 1 : 0;
      med[i] = ok ? v : 0.0f;
    }
  }
  std::vector<bool> valid_med(static_cast<size_t>(n), false);
  for (int64_t i = 0; i < n; ++i) valid_med[i] = valid_med8[static_cast<size_t>(i)] != 0;
  return {std::move(med), std::move(valid_med)};
}

// ---------- backproject ----------
std::vector<double> backprojectPixelsCore(
    const double* vs, const double* us, const double* z_m, int64_t n,
    const std::array<double, 9>& k, const std::array<double, 16>& t) {
  const double fx = k[0], fy = k[4], cx = k[2], cy = k[5];
  std::vector<double> out(static_cast<size_t>(n) * 3);
  for (int64_t i = 0; i < n; ++i) {
    const double z = z_m[i];
    const double px = (us[i] - cx) * z / fx;
    const double py = (vs[i] - cy) * z / fy;
    out[i * 3] = t[0] * px + t[1] * py + t[2] * z + t[3];
    out[i * 3 + 1] = t[4] * px + t[5] * py + t[6] * z + t[7];
    out[i * 3 + 2] = t[8] * px + t[9] * py + t[10] * z + t[11];
  }
  return out;
}

// ---------- EDT ----------
namespace {
void edtLine(const double* in, double* out, int64_t n,
             std::vector<int64_t>& v, std::vector<double>& z) {
  int64_t k = 0;
  v[0] = 0;
  z[0] = -kInf;
  z[1] = kInf;
  for (int64_t q = 1; q < n; ++q) {
    if (std::isinf(in[q])) continue;
    double s = ((in[q] + static_cast<double>(q * q)) -
                (in[v[k]] + static_cast<double>(v[k] * v[k]))) /
               (2.0 * static_cast<double>(q - v[k]));
    while (k > 0 && s <= z[k]) {
      --k;
      s = ((in[q] + static_cast<double>(q * q)) -
           (in[v[k]] + static_cast<double>(v[k] * v[k]))) /
          (2.0 * static_cast<double>(q - v[k]));
    }
    ++k;
    v[k] = q;
    z[k] = s;
    z[k + 1] = kInf;
  }
  k = 0;
  for (int64_t q = 0; q < n; ++q) {
    while (z[k + 1] < static_cast<double>(q)) ++k;
    const double dx = static_cast<double>(q - v[k]);
    out[q] = dx * dx + in[v[k]];
  }
}
}  // namespace

std::vector<double> edt3d(const std::vector<bool>& obstacle, int64_t nx,
                          int64_t ny, int64_t nz) {
  std::vector<uint8_t> buf(obstacle.size());
  for (size_t i = 0; i < obstacle.size(); ++i) buf[i] = obstacle[i] ? 1 : 0;
  const bool* as_bool = reinterpret_cast<const bool*>(buf.data());
  std::vector<double> edt3d(const bool*, int64_t, int64_t, int64_t);
  return edt3d(as_bool, nx, ny, nz);
}

std::vector<double> edt3d(const bool* obstacle, int64_t nx, int64_t ny,
                          int64_t nz) {
  const int64_t total = nx * ny * nz;
  std::vector<double> d2(total, kInf), d3(total, kInf), dist(total, kInf);
  const int64_t maxl = std::max({nx, ny, nz});
  std::vector<double> f(maxl), d(maxl);
  std::vector<int64_t> v(maxl + 1);
  std::vector<double> z(maxl + 2);
  // Pass A along z
  for (int64_t x = 0; x < nx; ++x)
    for (int64_t y = 0; y < ny; ++y) {
      const int64_t base = (x * ny + y) * nz;
      for (int64_t i = 0; i < nz; ++i) f[i] = obstacle[base + i] ? 0.0 : kInf;
      edtLine(f.data(), d.data(), nz, v, z);
      for (int64_t i = 0; i < nz; ++i) d2[base + i] = d[i];
    }
  // Pass B along y
  for (int64_t x = 0; x < nx; ++x)
    for (int64_t zi = 0; zi < nz; ++zi) {
      for (int64_t y = 0; y < ny; ++y) f[y] = d2[(x * ny + y) * nz + zi];
      edtLine(f.data(), d.data(), ny, v, z);
      for (int64_t y = 0; y < ny; ++y) d3[(x * ny + y) * nz + zi] = d[y];
    }
  // Pass C along x
  for (int64_t y = 0; y < ny; ++y)
    for (int64_t zi = 0; zi < nz; ++zi) {
      for (int64_t x = 0; x < nx; ++x) f[x] = d3[(x * ny + y) * nz + zi];
      edtLine(f.data(), d.data(), nx, v, z);
      for (int64_t x = 0; x < nx; ++x) dist[(x * ny + y) * nz + zi] = d[x];
    }
  for (auto& val : dist) val = std::sqrt(val);
  return dist;
}

// ---------- build_voxel_esdf ----------
VoxelEsdfOut voxelEsdfCore(
    const double* pts_w, const float* pts_rgb, int64_t n_pts,
    const float* med, int64_t h_img, int64_t w_img,
    const std::array<double, 9>& k, const std::array<double, 16>& t_corr,
    double vs,
    double wx0, double wx1, double wy0, double wy1, double wz0, double wz1,
    int64_t voxel_min_points, int64_t object_min_voxels,
    double esdf_slice_z_m, double eff_min_h, bool carve_rays) {
  const int64_t nx =
      std::max<int64_t>(static_cast<int64_t>(std::ceil((wx1 - wx0) / vs)), 1);
  const int64_t ny =
      std::max<int64_t>(static_cast<int64_t>(std::ceil((wy1 - wy0) / vs)), 1);
  const int64_t nz =
      std::max<int64_t>(static_cast<int64_t>(std::ceil((wz1 - wz0) / vs)), 1);
  const int64_t total = nx * ny * nz;
  const int64_t min_pts = std::max<int64_t>(voxel_min_points, 1);

  VoxelEsdfOut o;
  o.ix.assign(n_pts, 0);
  o.iy.assign(n_pts, 0);
  o.iz.assign(n_pts, 0);
  o.fg_keep.assign(n_pts, false);
  std::vector<int64_t> col_cnt(total, 0);
  std::vector<float> col_sum(static_cast<size_t>(total) * 3, 0.0f);
  for (int64_t i = 0; i < n_pts; ++i) {
    const int64_t vix = static_cast<int64_t>(std::floor((pts_w[i * 3] - wx0) / vs));
    const int64_t viy = static_cast<int64_t>(std::floor((pts_w[i * 3 + 1] - wy0) / vs));
    const int64_t viz = static_cast<int64_t>(std::floor((pts_w[i * 3 + 2] - wz0) / vs));
    o.ix[i] = static_cast<int32_t>(vix);
    o.iy[i] = static_cast<int32_t>(viy);
    o.iz[i] = static_cast<int32_t>(viz);
    if (vix >= 0 && vix < nx && viy >= 0 && viy < ny && viz >= 0 && viz < nz) {
      o.fg_keep[i] = true;
      const int64_t flat = (vix * ny + viy) * nz + viz;
      ++col_cnt[flat];
      col_sum[flat * 3] += pts_rgb[i * 3];
      col_sum[flat * 3 + 1] += pts_rgb[i * 3 + 1];
      col_sum[flat * 3 + 2] += pts_rgb[i * 3 + 2];
    }
  }
  o.occ.assign(total, false);
  for (int64_t i = 0; i < total; ++i) o.occ[i] = col_cnt[i] >= min_pts;

  // 6-connectivity prune
  bool any_occ = false;
  for (int64_t i = 0; i < total; ++i)
    if (o.occ[i]) {
      any_occ = true;
      break;
    }
  if (any_occ) {
    Uf uf(static_cast<uint32_t>(total));
    for (int64_t x = 0; x < nx; ++x)
      for (int64_t y = 0; y < ny; ++y)
        for (int64_t z = 0; z < nz; ++z) {
          const int64_t i = (x * ny + y) * nz + z;
          if (!o.occ[i]) continue;
          if (x + 1 < nx && o.occ[((x + 1) * ny + y) * nz + z])
            uf.unite(static_cast<uint32_t>(i),
                     static_cast<uint32_t>(((x + 1) * ny + y) * nz + z));
          if (y + 1 < ny && o.occ[(x * ny + y + 1) * nz + z])
            uf.unite(static_cast<uint32_t>(i),
                     static_cast<uint32_t>((x * ny + y + 1) * nz + z));
          if (z + 1 < nz && o.occ[(x * ny + y) * nz + z + 1])
            uf.unite(static_cast<uint32_t>(i),
                     static_cast<uint32_t>((x * ny + y) * nz + z + 1));
        }
    std::unordered_map<uint32_t, int64_t> sizes;
    for (int64_t i = 0; i < total; ++i)
      if (o.occ[i]) ++sizes[uf.find(static_cast<uint32_t>(i))];
    for (int64_t i = 0; i < total; ++i)
      if (o.occ[i])
        o.occ[i] = sizes[uf.find(static_cast<uint32_t>(i))] >= object_min_voxels;
  }
  for (int64_t i = 0; i < n_pts; ++i)
    if (o.fg_keep[i]) {
      const int64_t flat =
          (static_cast<int64_t>(o.ix[i]) * ny + o.iy[i]) * nz + o.iz[i];
      o.fg_keep[i] = o.occ[flat];
    }

  o.grid.assign(total, 0);
  o.unk.assign(total, false);
  if (carve_rays && med != nullptr && h_img > 0 && w_img > 0) {
    const auto t_bc = inv4x4(t_corr);
    const double r00 = t_bc[0], r01 = t_bc[1], r02 = t_bc[2];
    const double r10 = t_bc[4], r11 = t_bc[5], r12 = t_bc[6];
    const double r20 = t_bc[8], r21 = t_bc[9], r22 = t_bc[10];
    const double tx = t_bc[3], ty = t_bc[7], tz = t_bc[11];
    const double fx = k[0], fy = k[4], cxk = k[2], cyk = k[5];
    const float vs32 = static_cast<float>(vs);
    const double eff_z = std::max(eff_min_h, 0.004);
    std::vector<double> cx_i(nx), cy_i(ny), cz_i(nz);
    for (int64_t i = 0; i < nx; ++i) cx_i[i] = wx0 + (i + 0.5) * vs;
    for (int64_t i = 0; i < ny; ++i) cy_i[i] = wy0 + (i + 0.5) * vs;
    for (int64_t i = 0; i < nz; ++i) cz_i[i] = wz0 + (i + 0.5) * vs;
    std::vector<std::atomic<uint8_t>> free_mask(total), unk_mask(total);
    parallel_for(nx, 1, [&](int64_t x) {
      for (int64_t y = 0; y < ny; ++y)
        for (int64_t z2 = 0; z2 < nz; ++z2) {
          const int64_t i = (x * ny + y) * nz + z2;
          const double px = r00 * cx_i[x] + r01 * cy_i[y] + r02 * cz_i[z2] + tx;
          const double py = r10 * cx_i[x] + r11 * cy_i[y] + r12 * cz_i[z2] + ty;
          const double pz = r20 * cx_i[x] + r21 * cy_i[y] + r22 * cz_i[z2] + tz;
          if (pz <= 0.05) continue;
          const double sz = pz > 0.0 ? pz : 1.0;
          const int64_t u =
              static_cast<int64_t>(rte(cxk + fx * (px / sz)));
          const int64_t vv =
              static_cast<int64_t>(rte(cyk + fy * (py / sz)));
          if (u < 0 || u >= w_img || vv < 0 || vv >= h_img) continue;
          const float d_obs =
              med[static_cast<size_t>(vv) * w_img + u] * 0.001f;
          if (!(d_obs > 0.0f)) continue;
          const double thr_free = static_cast<double>(d_obs - vs32);
          const double thr_unk = static_cast<double>(d_obs + vs32);
          if (pz < thr_free)
            free_mask[i].store(1, std::memory_order_relaxed);
          if (pz > thr_unk && cz_i[z2] > eff_z)
            unk_mask[i].store(1, std::memory_order_relaxed);
        }
    });
    for (int64_t i = 0; i < total; ++i)
      if (free_mask[i].load(std::memory_order_relaxed) != 0) o.grid[i] = 1;
    for (int64_t i = 0; i < total; ++i) {
      o.unk[i] = unk_mask[i].load(std::memory_order_relaxed) != 0 && !o.occ[i];
      if (o.unk[i]) o.grid[i] = 3;
    }
  }
  for (int64_t i = 0; i < total; ++i)
    if (o.occ[i]) o.grid[i] = 2;

  std::vector<bool> obs3d(total);
  bool any_obs = false;
  for (int64_t i = 0; i < total; ++i) {
    obs3d[i] = o.occ[i] || o.unk[i];
    if (obs3d[i]) any_obs = true;
  }
  o.esdf.assign(total, 1.0f);
  if (any_obs) {
    const auto edt = edt3d(obs3d, nx, ny, nz);
    const float vs32 = static_cast<float>(vs);
    for (int64_t i = 0; i < total; ++i)
      o.esdf[i] = static_cast<float>(edt[i]) * vs32;
  }

  const int64_t iz_slice = std::clamp<int64_t>(
      static_cast<int64_t>(rte((esdf_slice_z_m - wz0) / vs - 0.5)), 0, nz - 1);
  o.esdf_slice_z_m = wz0 + (iz_slice + 0.5) * vs;
  o.esdf_slice.assign(nx * ny, 0.0f);
  for (int64_t x = 0; x < nx; ++x)
    for (int64_t y = 0; y < ny; ++y)
      o.esdf_slice[x * ny + y] = o.esdf[(x * ny + y) * nz + iz_slice];

  for (int64_t i = 0; i < total; ++i) {
    if (!o.occ[i]) continue;
    const int64_t z = i % nz, y = (i / nz) % ny, x = i / (nz * ny);
    const float cnt = static_cast<float>(std::max<int64_t>(col_cnt[i], 1));
    o.occ_xyzrgb.push_back(static_cast<float>(wx0 + (x + 0.5) * vs));
    o.occ_xyzrgb.push_back(static_cast<float>(wy0 + (y + 0.5) * vs));
    o.occ_xyzrgb.push_back(static_cast<float>(wz0 + (z + 0.5) * vs));
    for (int c = 0; c < 3; ++c)
      o.occ_xyzrgb.push_back(
          std::clamp(col_sum[i * 3 + c] / cnt, 0.0f, 1.0f));
  }
  std::vector<int64_t> unk_idx;
  for (int64_t i = 0; i < total; ++i)
    if (o.unk[i]) unk_idx.push_back(i);
  if (unk_idx.size() > 35000) {
    const int64_t step = std::max<int64_t>(unk_idx.size() / 35000, 1);
    std::vector<int64_t> sub;
    for (int64_t i = 0; i < static_cast<int64_t>(unk_idx.size()); i += step)
      sub.push_back(unk_idx[i]);
    unk_idx = std::move(sub);
  }
  for (const int64_t i : unk_idx) {
    const int64_t z = i % nz, y = (i / nz) % ny, x = i / (nz * ny);
    o.unk_xyz.push_back(static_cast<float>(wx0 + (x + 0.5) * vs));
    o.unk_xyz.push_back(static_cast<float>(wy0 + (y + 0.5) * vs));
    o.unk_xyz.push_back(static_cast<float>(wz0 + (z + 0.5) * vs));
  }
  return o;
}

// ---------- M3D1 mesh packet ----------
namespace {

constexpr float kMeshHeightTop = 0.18f;

// Mirrors scene3d.rs mesh_index_maps / _resample_bool gather semantics.
void meshIndexMaps(int64_t hi, int64_t wi, int64_t ds, int64_t ms,
                   std::vector<int64_t>& ri, std::vector<int64_t>& ci,
                   int64_t& hm, int64_t& wm) {
  const double h_full = static_cast<double>(hi * ds);
  const double w_full = static_cast<double>(wi * ds);
  hm = std::max<int64_t>(static_cast<int64_t>(std::ceil(h_full / ms)), 2);
  wm = std::max<int64_t>(static_cast<int64_t>(std::ceil(w_full / ms)), 2);
  ri.assign(hm, 0);
  ci.assign(wm, 0);
  for (int64_t k = 0; k < hm; ++k) {
    const int64_t v = static_cast<int64_t>(
        std::floor(static_cast<double>(k * ms) / ds + 0.5));
    ri[k] = std::clamp<int64_t>(v, 0, hi - 1);
  }
  for (int64_t k = 0; k < wm; ++k) {
    const int64_t v = static_cast<int64_t>(
        std::floor(static_cast<double>(k * ms) / ds + 0.5));
    ci[k] = std::clamp<int64_t>(v, 0, wi - 1);
  }
}

// Exact out_hw -> passthrough; non-empty 2D -> gather; otherwise nullptr.
std::vector<uint8_t> resampleBool2d(const bool* mask, int64_t mh, int64_t mw,
                                    int64_t hm, int64_t wm,
                                    const std::vector<int64_t>& ri,
                                    const std::vector<int64_t>& ci,
                                    bool& ok) {
  ok = false;
  if (mask == nullptr) return {};
  if (mh == hm && mw == wm) {
    ok = true;
    std::vector<uint8_t> out(static_cast<size_t>(hm * wm));
    for (int64_t i = 0; i < hm * wm; ++i) out[i] = mask[i] ? 1 : 0;
    return out;
  }
  if (mh > 0 && mw > 0) {
    ok = true;
    std::vector<uint8_t> out(static_cast<size_t>(hm * wm), 0);
    for (int64_t i = 0; i < hm; ++i) {
      const int64_t r = ri[i];
      for (int64_t j = 0; j < wm; ++j)
        out[static_cast<size_t>(i * wm + j)] =
            mask[r * mw + ci[j]] ? 1 : 0;
    }
    return out;
  }
  return {};
}

inline void pushLe32(std::vector<uint8_t>& pkt, uint32_t v) {
  for (int b = 0; b < 4; ++b) pkt.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xff));
}
inline void pushLeF32(std::vector<uint8_t>& pkt, float v) {
  uint32_t u;
  std::memcpy(&u, &v, 4);
  pushLe32(pkt, u);
}

}  // namespace

MeshOut meshCore(
    const float* mm_in, int64_t hi, int64_t wi,
    const uint8_t* bgr, bool bgr_ok,
    const std::array<double, 9>& k, const std::array<double, 16>& t_corr,
    int64_t ds_in, int64_t ms_in,
    double min_depth_m, double max_depth_m,
    double mesh_tear_mm, double mesh_tear_rel,
    double wx0, double wx1, double wy0, double wy1, double wz0, double wz1,
    const bool* self_mask, int64_t self_h, int64_t self_w,
    const bool* valid_mask, int64_t valid_h, int64_t valid_w,
    bool edge_neighbor, double n_tol, double n_rel, int64_t n_min,
    double eff_min_h, uint32_t seq) {
  const auto t_start = std::chrono::steady_clock::now();
  const int64_t ds = std::max<int64_t>(ds_in, 1);
  const int64_t ms = std::max<int64_t>(ms_in, 1);

  MeshOut out;
  out.hi = hi;
  out.wi = wi;
  out.ms = ms;
  out.ds = ds;

  auto header_only = [&](bool empty_reason) {
    out.packet.clear();
    out.packet.insert(out.packet.end(), {'M', '3', 'D', '1'});
    pushLe32(out.packet, seq);
    pushLe32(out.packet, 0u);
    pushLe32(out.packet, 0u);
    pushLeF32(out.packet, static_cast<float>(eff_min_h));
    pushLeF32(out.packet, kMeshHeightTop);
    out.n_verts = 0;
    out.n_tris = 0;
    out.n_idx = 0;
    out.build_ms = 0.0;
    out.empty_reason = empty_reason;
    return out;
  };

  if (hi == 0 || wi == 0 || mm_in == nullptr) return header_only(true);

  std::vector<int64_t> ri, ci;
  int64_t hm = 0, wm = 0;
  meshIndexMaps(hi, wi, ds, ms, ri, ci, hm, wm);
  out.hm = hm;
  out.wm = wm;
  const int64_t mn = hm * wm;

  std::vector<float> mm_m(static_cast<size_t>(mn), 0.0f);
  std::vector<uint8_t> bgr_m(static_cast<size_t>(mn) * 3, 0);
  for (int64_t i = 0; i < hm; ++i) {
    const int64_t r = ri[i];
    for (int64_t j = 0; j < wm; ++j) {
      const int64_t idx = r * wi + ci[j];
      mm_m[i * wm + j] = mm_in[idx];
      if (bgr_ok) {
        const int64_t s = idx * 3, d = (i * wm + j) * 3;
        bgr_m[d] = bgr[s];
        bgr_m[d + 1] = bgr[s + 1];
        bgr_m[d + 2] = bgr[s + 2];
      }
    }
  }

  const float lo32 = static_cast<float>(min_depth_m * 1000.0);
  const float hi32 = static_cast<float>(max_depth_m * 1000.0);
  std::vector<uint8_t> valid(static_cast<size_t>(mn), 0);
  for (int64_t i = 0; i < mn; ++i) {
    const float v = mm_m[i];
    valid[i] = (std::isfinite(v) && v > lo32 && v < hi32) ? 1 : 0;
  }
  {
    bool ok = false;
    auto sm = resampleBool2d(self_mask, self_h, self_w, hm, wm, ri, ci, ok);
    if (ok) {
      for (int64_t i = 0; i < mn; ++i) valid[i] &= static_cast<uint8_t>(!sm[i]);
    } else if (self_mask != nullptr) {
      // zeros -> ~zeros = all true -> no-op
    }
  }
  {
    bool ok = false;
    auto vm = resampleBool2d(valid_mask, valid_h, valid_w, hm, wm, ri, ci, ok);
    if (ok) {
      for (int64_t i = 0; i < mn; ++i) valid[i] &= vm[i];
    } else if (valid_mask != nullptr) {
      for (int64_t i = 0; i < mn; ++i) valid[i] = 0;
    }
  }
  if (edge_neighbor) {
    std::vector<uint8_t> valid_b(static_cast<size_t>(mn), 0);
    for (int64_t i = 0; i < mn; ++i) valid_b[i] = valid[i] != 0 ? 1 : 0;
    const auto drop = neighborSupportFilterCore(mm_m.data(), reinterpret_cast<const bool*>(valid_b.data()),
                                                hm, wm, n_tol, n_rel, n_min);
    for (int64_t i = 0; i < mn; ++i)
      valid[i] &= static_cast<uint8_t>(!drop[i]);
  }

  const double k_scale = static_cast<double>(ds) / static_cast<double>(ms);
  const double fx_m = k[0] * k_scale;
  const double fy_m = k[4] * k_scale;
  const double cx_m = k[2] * k_scale;
  const double cy_m = k[5] * k_scale;

  std::vector<double> p(static_cast<size_t>(mn) * 3, kNan);
  const double r[3][3] = {{t_corr[0], t_corr[1], t_corr[2]},
                          {t_corr[4], t_corr[5], t_corr[6]},
                          {t_corr[8], t_corr[9], t_corr[10]}};
  const double tr[3] = {t_corr[3], t_corr[7], t_corr[11]};
  const double x0w = wx0 - 0.08, x1w = wx1 + 0.15;
  const double y0w = wy0 - 0.12, y1w = wy1 + 0.12;
  const double z0w = -0.05, z1w = wz1 + 0.15;
  for (int64_t i = 0; i < hm; ++i) {
    const double vc = static_cast<double>(ri[i]) * ds / ms;
    for (int64_t j = 0; j < wm; ++j) {
      const int64_t idx = i * wm + j;
      const double uc = static_cast<double>(ci[j]) * ds / ms;
      const double z_m = valid[idx] ? static_cast<double>(mm_m[idx]) * 0.001 : kNan;
      const double xc = (uc - cx_m) / fx_m * z_m;
      const double yc = (vc - cy_m) / fy_m * z_m;
      const double pc[3] = {xc, yc, z_m};
      for (int kk = 0; kk < 3; ++kk) {
        const double comp =
            r[kk][0] * pc[0] + r[kk][1] * pc[1] + r[kk][2] * pc[2] + tr[kk];
        p[idx * 3 + kk] = std::isfinite(comp) ? comp : kNan;
      }
      const double px = p[idx * 3], py = p[idx * 3 + 1], pz = p[idx * 3 + 2];
      const bool in_box = px >= x0w && px <= x1w && py >= y0w && py <= y1w &&
                          pz >= z0w && pz <= z1w;
      const bool all_fin =
          std::isfinite(px) && std::isfinite(py) && std::isfinite(pz);
      valid[idx] = (valid[idx] && in_box && all_fin) ? 1 : 0;
    }
  }

  const double cam_fwd_raw[3] = {t_corr[2], t_corr[6], t_corr[10]};
  const double n_fwd = std::sqrt(cam_fwd_raw[0] * cam_fwd_raw[0] +
                                 cam_fwd_raw[1] * cam_fwd_raw[1] +
                                 cam_fwd_raw[2] * cam_fwd_raw[2]);
  double cam_fwd[3];
  if (n_fwd > 1e-9) {
    for (int c = 0; c < 3; ++c) cam_fwd[c] = cam_fwd_raw[c] / n_fwd;
  } else {
    cam_fwd[0] = 0.0;
    cam_fwd[1] = 0.0;
    cam_fwd[2] = 1.0;
  }
  std::vector<double> nrm(static_cast<size_t>(mn) * 3, 0.0);
  for (int64_t i = 0; i < hm; ++i) {
    for (int64_t j = 0; j < wm; ++j) {
      const int64_t idx = i * wm + j;
      double du[3], dv[3];
      if (wm > 2 && hm > 2) {
        // forward at j=0 (P[1]-P[0]), backward at wm-1, central interior
        const int64_t ja = (j == 0) ? j + 1 : (j == wm - 1 ? j : j + 1);
        const int64_t jb = (j == 0) ? j : (j == wm - 1 ? j - 2 : j - 1);
        for (int c = 0; c < 3; ++c)
          du[c] = p[(i * wm + ja) * 3 + c] - p[(i * wm + jb) * 3 + c];
        const int64_t ia = (i == 0) ? i + 1 : (i == hm - 1 ? i : i + 1);
        const int64_t ib = (i == 0) ? i : (i == hm - 1 ? i - 2 : i - 1);
        for (int c = 0; c < 3; ++c)
          dv[c] = p[(ia * wm + j) * 3 + c] - p[(ib * wm + j) * 3 + c];
      } else {
        for (int c = 0; c < 3; ++c) {
          du[c] = kNan;
          dv[c] = kNan;
        }
      }
      const double n0 = dv[1] * du[2] - dv[2] * du[1];
      const double n1 = dv[2] * du[0] - dv[0] * du[2];
      const double n2 = dv[0] * du[1] - dv[1] * du[0];
      const double nlen = std::sqrt(n0 * n0 + n1 * n1 + n2 * n2);
      const double denom = std::isnan(nlen) ? kNan : std::max(nlen, 1e-12);
      double nr[3] = {n0 / denom, n1 / denom, n2 / denom};
      const double dot =
          nr[0] * cam_fwd[0] + nr[1] * cam_fwd[1] + nr[2] * cam_fwd[2];
      if (dot > 0.0) {
        nr[0] = -nr[0];
        nr[1] = -nr[1];
        nr[2] = -nr[2];
      }
      const bool bad = !(std::isfinite(nr[0]) && std::isfinite(nr[1]) &&
                         std::isfinite(nr[2])) ||
                       nlen < 1e-9;
      if (bad) {
        nr[0] = -cam_fwd[0];
        nr[1] = -cam_fwd[1];
        nr[2] = -cam_fwd[2];
      }
      nrm[idx * 3] = nr[0];
      nrm[idx * 3 + 1] = nr[1];
      nrm[idx * 3 + 2] = nr[2];
    }
  }

  const float tear_mm32 = static_cast<float>(mesh_tear_mm);
  const float tear_rel32 = static_cast<float>(mesh_tear_rel);
  std::vector<std::array<uint32_t, 3>> tris_a, tris_b;
  for (int64_t i = 0; i + 1 < hm; ++i) {
    for (int64_t j = 0; j + 1 < wm; ++j) {
      const int64_t i00 = i * wm + j, i01 = i * wm + j + 1;
      const int64_t i10 = (i + 1) * wm + j, i11 = (i + 1) * wm + j + 1;
      if (!(valid[i00] && valid[i01] && valid[i10] && valid[i11])) continue;
      const float d00 = mm_m[i00], d01 = mm_m[i01];
      const float d10 = mm_m[i10], d11 = mm_m[i11];
      const float thr = std::max(tear_mm32, tear_rel32 * d00);
      auto e = [&](float a, float b) { return std::abs(a - b) <= thr; };
      if (e(d00, d01) && e(d01, d11) && e(d11, d00))
        tris_a.push_back({static_cast<uint32_t>(i00), static_cast<uint32_t>(i01),
                          static_cast<uint32_t>(i11)});
      if (e(d00, d11) && e(d11, d10) && e(d10, d00))
        tris_b.push_back({static_cast<uint32_t>(i00), static_cast<uint32_t>(i11),
                          static_cast<uint32_t>(i10)});
    }
  }
  const int64_t n_tris_raw =
      static_cast<int64_t>(tris_a.size() + tris_b.size());

  if (n_tris_raw == 0) return header_only(false);

  std::vector<uint8_t> used(static_cast<size_t>(mn), 0);
  for (const auto& t : tris_a)
    for (uint32_t v : t) used[v] = 1;
  for (const auto& t : tris_b)
    for (uint32_t v : t) used[v] = 1;
  std::vector<uint32_t> remap(static_cast<size_t>(mn), 0xffffffffu);
  uint32_t n_used = 0;
  for (int64_t i = 0; i < mn; ++i)
    if (used[i]) remap[i] = n_used++;
  out.n_verts = n_used;
  out.n_idx = n_tris_raw * 3;
  out.n_tris = n_tris_raw;

  out.packet.clear();
  out.packet.push_back(static_cast<uint8_t>('M'));
  out.packet.push_back(static_cast<uint8_t>('3'));
  out.packet.push_back(static_cast<uint8_t>('D'));
  out.packet.push_back(static_cast<uint8_t>('1'));
  pushLe32(out.packet, seq);
  pushLe32(out.packet, n_used);
  pushLe32(out.packet, static_cast<uint32_t>(out.n_idx));
  pushLeF32(out.packet, static_cast<float>(eff_min_h));
  pushLeF32(out.packet, kMeshHeightTop);

  for (int64_t flat_idx = 0; flat_idx < mn; ++flat_idx) {
    if (!used[flat_idx]) continue;
    const int64_t pidx = flat_idx * 3;
    for (int c = 0; c < 3; ++c)
      pushLeF32(out.packet, static_cast<float>(p[pidx + c]));
    for (int c = 0; c < 3; ++c) {
      const double q = std::clamp(std::nearbyint(nrm[pidx + c] * 127.0),
                                  -127.0, 127.0);
      out.packet.push_back(static_cast<uint8_t>(static_cast<int8_t>(q)));
    }
    out.packet.push_back(0u);
    const int64_t bidx = flat_idx * 3;
    out.packet.push_back(bgr_m[bidx + 2]);
    out.packet.push_back(bgr_m[bidx + 1]);
    out.packet.push_back(bgr_m[bidx]);
    out.packet.push_back(255u);
  }
  for (const auto& t : tris_a)
    for (uint32_t v : t) pushLe32(out.packet, remap[v]);
  for (const auto& t : tris_b)
    for (uint32_t v : t) pushLe32(out.packet, remap[v]);

  const double ms_elapsed = now_ms(t_start);
  out.build_ms = std::round(ms_elapsed * 100.0) / 100.0;
  out.empty_reason = false;
  return out;
}

// ---------- planning tri-state grid ----------
TriStateBuildOut buildTriStateCore(
    const double* dm_m, int64_t h, int64_t w,
    const std::array<double, 9>& k, const std::array<double, 16>& t_cb,
    double wx0, double wx1, double wy0, double wy1, double wz0, double wz1,
    double vs, double inflation_m, double lo_d, double hi_d,
    const bool* self_mask) {
  const int64_t nx =
      std::max<int64_t>(static_cast<int64_t>(std::ceil((wx1 - wx0) / vs)), 1);
  const int64_t ny =
      std::max<int64_t>(static_cast<int64_t>(std::ceil((wy1 - wy0) / vs)), 1);
  const int64_t nz =
      std::max<int64_t>(static_cast<int64_t>(std::ceil((wz1 - wz0) / vs)), 1);
  const int64_t total = nx * ny * nz;
  const double x0 = wx0, y0 = wy0, z0 = wz0;

  const int64_t n_px = h * w;
  std::vector<uint8_t> valid_depth_img(static_cast<size_t>(n_px), 0);
  int64_t valid_depth_px = 0, self_mask_px = 0;
  for (int64_t i = 0; i < n_px; ++i) {
    const bool sm_i = self_mask != nullptr ? self_mask[i] : false;
    if (sm_i) ++self_mask_px;
    const double d = dm_m[i];
    const bool v = std::isfinite(d) && d >= lo_d && d <= hi_d && !sm_i;
    valid_depth_img[i] = v ? 1 : 0;
    if (v) ++valid_depth_px;
  }

  const double r00 = t_cb[0], r01 = t_cb[1], r02 = t_cb[2];
  const double r10 = t_cb[4], r11 = t_cb[5], r12 = t_cb[6];
  const double r20 = t_cb[8], r21 = t_cb[9], r22 = t_cb[10];
  const double tx = t_cb[3], ty = t_cb[7], tz = t_cb[11];
  const double fx = k[0], fy = k[4], cx = k[2], cy = k[5];
  const double tau = 0.5 * vs;

  TriStateBuildOut o;
  o.nx = nx;
  o.ny = ny;
  o.nz = nz;
  o.origin[0] = x0;
  o.origin[1] = y0;
  o.origin[2] = z0;
  o.state.assign(static_cast<size_t>(total), kTriUnseen);
  // Disjoint per-x slabs; uint8_t keeps writes race-free even at chunk edges.
  std::vector<uint8_t> occ_raw8(static_cast<size_t>(total), 0);
  parallel_for(nx, 1, [&](int64_t ix) {
    const double wx = x0 + (ix + 0.5) * vs - tx;
    for (int64_t iy = 0; iy < ny; ++iy) {
      const double wy = y0 + (iy + 0.5) * vs - ty;
      for (int64_t iz = 0; iz < nz; ++iz) {
        const double wz = z0 + (iz + 0.5) * vs - tz;
        const double pcx = r00 * wx + r10 * wy + r20 * wz;
        const double pcy = r01 * wx + r11 * wy + r21 * wz;
        const double zc = r02 * wx + r12 * wy + r22 * wz;
        if (!std::isfinite(zc) || zc <= 1e-9) continue;
        const double uf = fx * pcx / zc + cx;
        const double vf = fy * pcy / zc + cy;
        if (!std::isfinite(uf) || !std::isfinite(vf)) continue;
        const int64_t ui = static_cast<int64_t>(std::floor(uf + 0.5));
        const int64_t vi = static_cast<int64_t>(std::floor(vf + 0.5));
        if (ui < 0 || ui >= w || vi < 0 || vi >= h) continue;
        const int64_t pix = vi * w + ui;
        if (!valid_depth_img[pix]) continue;
        const double dz = zc - dm_m[pix];
        const int64_t loc = (ix * ny + iy) * nz + iz;
        if (std::abs(dz) <= tau) {
          o.state[loc] = kTriOcc;
          occ_raw8[loc] = 1;
        } else if (dz < -tau) {
          o.state[loc] = kTriFree;
        } else {
          o.state[loc] = kTriShadow;
        }
      }
    }
  });

  // Hit point forward-splat into occ_raw (single-threaded, deterministic).
  for (int64_t v = 0; v < h; ++v) {
    const double vf = static_cast<double>(v);
    for (int64_t u = 0; u < w; ++u) {
      const int64_t pix = v * w + u;
      if (!valid_depth_img[pix]) continue;
      const double zhit = dm_m[pix];
      const double xc = (static_cast<double>(u) - cx) * zhit / fx;
      const double yc = (vf - cy) * zhit / fy;
      const double bx = r00 * xc + r01 * yc + r02 * zhit + tx;
      const double by = r10 * xc + r11 * yc + r12 * zhit + ty;
      const double bz = r20 * xc + r21 * yc + r22 * zhit + tz;
      const int64_t ix = static_cast<int64_t>(std::floor((bx - x0) / vs));
      const int64_t iy = static_cast<int64_t>(std::floor((by - y0) / vs));
      const int64_t iz = static_cast<int64_t>(std::floor((bz - z0) / vs));
      if (ix >= 0 && ix < nx && iy >= 0 && iy < ny && iz >= 0 && iz < nz)
        occ_raw8[(ix * ny + iy) * nz + iz] = 1;
    }
  }
  o.occ_raw.assign(static_cast<size_t>(total), false);
  bool any_occ_raw = false;
  for (int64_t i = 0; i < total; ++i) {
    o.occ_raw[i] = occ_raw8[i] != 0;
    if (occ_raw8[i]) any_occ_raw = true;
  }

  if (inflation_m > 0.0 && any_occ_raw) {
    const auto dist = edt3d(o.occ_raw, nx, ny, nz);
    const double thr = inflation_m + 1e-12;
    for (int64_t i = 0; i < total; ++i)
      if (dist[i] * vs <= thr) o.state[i] = kTriOcc;
  } else if (any_occ_raw) {
    for (int64_t i = 0; i < total; ++i)
      if (o.occ_raw[i]) o.state[i] = kTriOcc;
  }

  int64_t cnt_unseen = 0, cnt_free = 0, cnt_occ = 0, cnt_shadow = 0,
          cnt_occ_raw = 0;
  for (int64_t i = 0; i < total; ++i) {
    if (o.occ_raw[i]) ++cnt_occ_raw;
    switch (o.state[i]) {
      case kTriUnseen: ++cnt_unseen; break;
      case kTriFree: ++cnt_free; break;
      case kTriOcc: ++cnt_occ; break;
      case kTriShadow: ++cnt_shadow; break;
      default: break;
    }
  }
  o.counts[0] = total;
  o.counts[1] = cnt_unseen;
  o.counts[2] = cnt_free;
  o.counts[3] = cnt_occ;
  o.counts[4] = cnt_occ_raw;
  o.counts[5] = cnt_shadow;
  o.counts[6] = valid_depth_px;
  o.counts[7] = self_mask_px;
  o.counts[8] = valid_depth_px == 0 ? 1 : 0;
  return o;
}

// ---------- OBB voxel counts ----------
// Columns: [free, occ, shadow, unseen, out, intersecting]
std::array<int64_t, 6> obbSingleCounts(
    const uint8_t* grid, int64_t nx, int64_t ny, int64_t nz,
    const double origin[3], double vs,
    const double r[9], const double center[3], const double size_m[3]) {
  const double tol[3] = {size_m[0] * 0.5 + 0.5 * vs,
                         size_m[1] * 0.5 + 0.5 * vs,
                         size_m[2] * 0.5 + 0.5 * vs};
  int64_t lo[3], hi[3];
  for (int d = 0; d < 3; ++d) {
    const double wh = std::abs(r[d * 3]) * tol[0] +
                      std::abs(r[d * 3 + 1]) * tol[1] +
                      std::abs(r[d * 3 + 2]) * tol[2];
    const double lo_f = (center[d] - wh - origin[d]) / vs - 0.5;
    const double hi_f = (center[d] + wh - origin[d]) / vs - 0.5;
    lo[d] = static_cast<int64_t>(std::ceil(lo_f - 1e-9));
    hi[d] = static_cast<int64_t>(std::floor(hi_f + 1e-9));
    if (hi[d] < lo[d]) return {0, 0, 0, 0, 1, 0};
  }

  std::array<int64_t, 6> out{0, 0, 0, 0, 0, 0};
  for (int64_t ii = lo[0]; ii <= hi[0]; ++ii) {
    const double dx = origin[0] + (ii + 0.5) * vs - center[0];
    for (int64_t jj = lo[1]; jj <= hi[1]; ++jj) {
      const double dy = origin[1] + (jj + 0.5) * vs - center[1];
      for (int64_t kk = lo[2]; kk <= hi[2]; ++kk) {
        const double dz = origin[2] + (kk + 0.5) * vs - center[2];
        // local = (c - center) @ R
        const double lx = dx * r[0] + dy * r[3] + dz * r[6];
        const double ly = dx * r[1] + dy * r[4] + dz * r[7];
        const double lz = dx * r[2] + dy * r[5] + dz * r[8];
        if (std::abs(lx) <= tol[0] + 1e-12 && std::abs(ly) <= tol[1] + 1e-12 &&
            std::abs(lz) <= tol[2] + 1e-12) {
          ++out[5];  // intersecting
          if (ii >= 0 && ii < nx && jj >= 0 && jj < ny && kk >= 0 && kk < nz) {
            const int64_t idx = (ii * ny + jj) * nz + kk;
            switch (grid[idx]) {
              case kTriFree: ++out[0]; break;
              case kTriOcc: ++out[1]; break;
              case kTriShadow: ++out[2]; break;
              default: ++out[3]; break;
            }
          } else {
            ++out[4];  // out
          }
        }
      }
    }
  }
  if (out[5] == 0) return {0, 0, 0, 0, 1, 0};
  return out;
}

// ---------- occ XY connected components ----------
OccCcOut occConnectedComponentsStatsCore(
    const bool* occ, int64_t nx, int64_t ny, int64_t nz, int64_t min_voxels) {
  const int64_t nxy = nx * ny;
  std::vector<uint8_t> fg_xy(static_cast<size_t>(nxy), 0);
  std::vector<int64_t> col_cnt(static_cast<size_t>(nxy), 0);
  std::vector<int64_t> col_zmin(static_cast<size_t>(nxy), nz);
  std::vector<int64_t> col_zmax(static_cast<size_t>(nxy), 0);
  for (int64_t ix = 0; ix < nx; ++ix)
    for (int64_t iy = 0; iy < ny; ++iy) {
      const int64_t xy = ix * ny + iy;
      const int64_t base = xy * nz;
      int64_t cnt = 0, zmin = nz, zmax = 0;
      for (int64_t iz = 0; iz < nz; ++iz) {
        if (occ[base + iz]) {
          ++cnt;
          zmin = std::min(zmin, iz);
          zmax = std::max(zmax, iz);
        }
      }
      if (cnt > 0) {
        fg_xy[xy] = 1;
        col_cnt[xy] = cnt;
        col_zmin[xy] = zmin;
        col_zmax[xy] = zmax;
      }
    }

  // Two-pass 8-connected components on fg_xy
  std::vector<uint32_t> raw_lab(static_cast<size_t>(nxy), 0);
  std::vector<uint32_t> parent{0};
  auto find = [&](uint32_t x) {
    while (parent[x] != x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
    }
    return x;
  };
  auto unite = [&](uint32_t a, uint32_t b) {
    const uint32_t ra = find(a), rb = find(b);
    if (ra < rb) parent[rb] = ra;
    else if (rb < ra) parent[ra] = rb;
  };
  uint32_t next_id = 1;
  for (int64_t ix = 0; ix < nx; ++ix)
    for (int64_t iy = 0; iy < ny; ++iy) {
      const int64_t xy = ix * ny + iy;
      if (!fg_xy[xy]) continue;
      uint32_t nbrs[4];
      int nn = 0;
      if (ix > 0 && iy > 0) {
        const uint32_t l = raw_lab[(ix - 1) * ny + (iy - 1)];
        if (l > 0) nbrs[nn++] = l;
      }
      if (ix > 0) {
        const uint32_t l = raw_lab[(ix - 1) * ny + iy];
        if (l > 0) nbrs[nn++] = l;
      }
      if (ix > 0 && iy + 1 < ny) {
        const uint32_t l = raw_lab[(ix - 1) * ny + (iy + 1)];
        if (l > 0) nbrs[nn++] = l;
      }
      if (iy > 0) {
        const uint32_t l = raw_lab[ix * ny + (iy - 1)];
        if (l > 0) nbrs[nn++] = l;
      }
      if (nn == 0) {
        const uint32_t id = next_id++;
        parent.push_back(id);
        raw_lab[xy] = id;
      } else {
        uint32_t root = find(nbrs[0]);
        for (int t = 1; t < nn; ++t) {
          unite(root, nbrs[t]);
          root = find(root);
        }
        raw_lab[xy] = root;
      }
    }

  const int64_t num_raw = static_cast<int64_t>(next_id);
  std::vector<int64_t> root_vox(static_cast<size_t>(num_raw), 0);
  std::vector<std::array<int64_t, 6>> root_bounds(static_cast<size_t>(num_raw));
  for (auto& b : root_bounds) b = {nx, ny, nz, 0, 0, 0};
  for (int64_t ix = 0; ix < nx; ++ix)
    for (int64_t iy = 0; iy < ny; ++iy) {
      const int64_t xy = ix * ny + iy;
      if (raw_lab[xy] == 0) continue;
      const uint32_t r = find(raw_lab[xy]);
      raw_lab[xy] = r;
      root_vox[r] += col_cnt[xy];
      auto& b = root_bounds[r];
      b[0] = std::min(b[0], ix);
      b[1] = std::min(b[1], iy);
      b[2] = std::min(b[2], col_zmin[xy]);
      b[3] = std::max(b[3], ix);
      b[4] = std::max(b[4], iy);
      b[5] = std::max(b[5], col_zmax[xy]);
    }

  std::vector<int32_t> remap(static_cast<size_t>(num_raw), 0);
  OccCcOut o;
  o.nx = nx;
  o.ny = ny;
  for (int64_t r = 1; r < num_raw; ++r) {
    if (root_vox[r] >= min_voxels) {
      o.n_voxels.push_back(root_vox[r]);
      for (int c = 0; c < 6; ++c) o.bounds_ixyz.push_back(root_bounds[r][c]);
      remap[r] = static_cast<int32_t>(o.n_voxels.size());
    }
  }
  o.labels.assign(static_cast<size_t>(nxy), 0);
  for (int64_t i = 0; i < nxy; ++i) {
    const uint32_t r = raw_lab[i];
    if (r > 0) o.labels[i] = remap[r];
  }
  return o;
}

// ---------- persistent world map ----------
PersistentWorldMapCore::PersistentWorldMapCore(
    double wx0, double wx1, double wy0, double wy1, double wz0, double wz1,
    double voxel_size_m, double min_depth_m, double max_depth_m,
    int64_t l_occ, int64_t l_free, int64_t l_min, int64_t l_max,
    int64_t occ_thresh, int64_t free_thresh,
    double no_carve_band_m, double still_qd_rad_s, double skip_qd_rad_s,
    double moving_weight_scale, double inflation_m, double memory_tint_scale,
    int64_t max_render_voxels) {
  if (!std::isfinite(wx0) || !std::isfinite(wx1) || wx1 <= wx0 ||
      !std::isfinite(wy0) || !std::isfinite(wy1) || wy1 <= wy0 ||
      !std::isfinite(wz0) || !std::isfinite(wz1) || wz1 <= wz0)
    throw std::invalid_argument("workspace bounds must be finite with lo < hi");
  if (!std::isfinite(voxel_size_m) || voxel_size_m <= 0.0)
    throw std::invalid_argument("voxel_size_m must be finite and > 0");
  if (!std::isfinite(min_depth_m) || !std::isfinite(max_depth_m) ||
      !(min_depth_m > 0.0 && max_depth_m > min_depth_m))
    throw std::invalid_argument("min_depth_m/max_depth_m invalid");
  if (!std::isfinite(no_carve_band_m) || no_carve_band_m < 0.0)
    throw std::invalid_argument("no_carve_band_m invalid");
  if (!std::isfinite(inflation_m) || inflation_m < 0.0)
    throw std::invalid_argument("inflation_m invalid");
  if (!(l_min >= -127 && l_min < 0) || !(l_max >= 1 && l_max <= 127) ||
      l_occ <= 0 || l_free <= 0)
    throw std::invalid_argument("log-odds params out of i8 bounds");
  vs_ = voxel_size_m;
  nx_ = std::max<int64_t>(static_cast<int64_t>(std::ceil((wx1 - wx0) / vs_)), 1);
  ny_ = std::max<int64_t>(static_cast<int64_t>(std::ceil((wy1 - wy0) / vs_)), 1);
  nz_ = std::max<int64_t>(static_cast<int64_t>(std::ceil((wz1 - wz0) / vs_)), 1);
  total_ = nx_ * ny_ * nz_;
  origin_[0] = wx0;
  origin_[1] = wy0;
  origin_[2] = wz0;
  min_depth_m_ = min_depth_m;
  max_depth_m_ = max_depth_m;
  l_occ_ = l_occ;
  l_free_ = l_free;
  l_min_ = l_min;
  l_max_ = l_max;
  occ_thresh_ = occ_thresh;
  free_thresh_ = free_thresh;
  no_carve_band_m_ = no_carve_band_m;
  still_qd_rad_s_ = still_qd_rad_s;
  skip_qd_rad_s_ = skip_qd_rad_s;
  moving_weight_scale_ = moving_weight_scale;
  inflation_m_ = inflation_m;
  memory_tint_scale_ = memory_tint_scale;
  max_render_voxels_ = std::max<int64_t>(max_render_voxels, 100);
  log_odds_.assign(static_cast<size_t>(total_), 0);
  state_.assign(static_cast<size_t>(total_), kTriUnseen);
  rgb_.assign(static_cast<size_t>(total_) * 3, 0);
  last_seen_seq_.assign(static_cast<size_t>(total_), 0u);
  occ_inflated_.assign(static_cast<size_t>(total_), false);
  esdf_m_.assign(static_cast<size_t>(total_), 1.0f);
}

std::pair<int64_t, int64_t> PersistentWorldMapCore::countOccFree() const {
  int64_t o = 0, f = 0;
  for (uint8_t s : state_) {
    if (s == kTriOcc) ++o;
    else if (s == kTriFree) ++f;
  }
  return {o, f};
}

void PersistentWorldMapCore::stateCounts(int64_t& unseen, int64_t& free,
                                         int64_t& occ, int64_t& shadow,
                                         int64_t& stale) const {
  unseen = free = occ = shadow = stale = 0;
  for (uint8_t s : state_) {
    switch (s) {
      case kTriUnseen: ++unseen; break;
      case kTriFree: ++free; break;
      case kTriOcc: ++occ; break;
      case kTriShadow: ++shadow; break;
      case kTriStale: ++stale; break;
      default: break;
    }
  }
}

PersistentWorldMapCore::IntegrateOut PersistentWorldMapCore::integrateFrame(
    const double* dm_m, const uint8_t* bgr, int64_t h, int64_t w,
    const std::array<double, 9>& k, const std::array<double, 16>& t_cb,
    const bool* self_mask, double max_qd_rad_s) {
  const auto t0 = std::chrono::steady_clock::now();
  IntegrateOut out;
  if (std::isfinite(max_qd_rad_s) && max_qd_rad_s > skip_qd_rad_s_) {
    ++n_skipped_fast_;
    const auto [nc_occ, nc_free] = countOccFree();
    out.mode = "skipped";
    out.weight = 0.0;
    out.seq = seq_;
    out.n_occ = nc_occ;
    out.n_free = nc_free;
    out.n_skipped_fast = n_skipped_fast_;
    out.integrate_ms = now_ms(t0);
    return out;
  }
  const bool moving = std::isfinite(max_qd_rad_s) && max_qd_rad_s > still_qd_rad_s_;
  const double weight = moving ? moving_weight_scale_ : 1.0;
  out.mode = moving ? "moving" : "still";
  out.weight = weight;
  const int64_t d_occ =
      static_cast<int64_t>(std::nearbyint(static_cast<double>(l_occ_) * weight));
  const int64_t d_free =
      static_cast<int64_t>(std::nearbyint(static_cast<double>(l_free_) * weight));
  seq_ = seq_ + 1u;  // saturating in practice (u32 wrap is unreachable)
  const uint32_t cur_seq = seq_;

  const int64_t n_px = h * w;
  std::vector<uint8_t> valid_img(static_cast<size_t>(n_px), 0);
  for (int64_t i = 0; i < n_px; ++i) {
    const bool sm_i = self_mask != nullptr ? self_mask[i] : false;
    const double d = dm_m[i];
    valid_img[i] =
        (std::isfinite(d) && d >= min_depth_m_ && d <= max_depth_m_ && !sm_i)
            ? 1
            : 0;
  }

  const double r00 = t_cb[0], r01 = t_cb[1], r02 = t_cb[2];
  const double r10 = t_cb[4], r11 = t_cb[5], r12 = t_cb[6];
  const double r20 = t_cb[8], r21 = t_cb[9], r22 = t_cb[10];
  const double tx = t_cb[3], ty = t_cb[7], tz = t_cb[11];
  const double fx = k[0], fy = k[4], cx = k[2], cy = k[5];
  const double tau = 0.5 * vs_;
  const double no_carve = no_carve_band_m_;
  const int64_t nx = nx_, ny = ny_, nz = nz_;
  const double vs = vs_;
  const double x0 = origin_[0], y0 = origin_[1], z0 = origin_[2];
  const int64_t l_min = l_min_, l_max = l_max_;

  std::vector<uint8_t> hit_this_frame(static_cast<size_t>(total_), 0);
  std::vector<uint8_t> shadow_this_frame(static_cast<size_t>(total_), 0);

  parallel_for(nx, 1, [&](int64_t ix) {
    const double wx = x0 + (ix + 0.5) * vs - tx;
    for (int64_t iy = 0; iy < ny; ++iy) {
      const double wy = y0 + (iy + 0.5) * vs - ty;
      for (int64_t iz = 0; iz < nz; ++iz) {
        const double wz = z0 + (iz + 0.5) * vs - tz;
        const double pcx = r00 * wx + r10 * wy + r20 * wz;
        const double pcy = r01 * wx + r11 * wy + r21 * wz;
        const double zc = r02 * wx + r12 * wy + r22 * wz;
        if (!std::isfinite(zc) || zc <= 1e-9) continue;
        const double uf = fx * pcx / zc + cx;
        const double vf = fy * pcy / zc + cy;
        if (!std::isfinite(uf) || !std::isfinite(vf)) continue;
        const int64_t ui = static_cast<int64_t>(std::floor(uf + 0.5));
        const int64_t vi = static_cast<int64_t>(std::floor(vf + 0.5));
        if (ui < 0 || ui >= w || vi < 0 || vi >= h) continue;
        const int64_t pix = vi * w + ui;
        if (!valid_img[pix]) continue;
        const double dz = zc - dm_m[pix];
        const int64_t loc = (ix * ny + iy) * nz + iz;
        if (std::abs(dz) <= tau) {
          hit_this_frame[loc] = 1;
          const int64_t nl = std::clamp<int64_t>(
              static_cast<int64_t>(log_odds_[loc]) + d_occ, l_min, l_max);
          log_odds_[loc] = static_cast<int8_t>(nl);
          last_seen_seq_[loc] = cur_seq;
          if (bgr != nullptr) {
            const int64_t p3 = pix * 3;
            rgb_[loc * 3] = bgr[p3 + 2];
            rgb_[loc * 3 + 1] = bgr[p3 + 1];
            rgb_[loc * 3 + 2] = bgr[p3];
          }
        } else if (dz < -no_carve) {
          const int64_t nl = std::clamp<int64_t>(
              static_cast<int64_t>(log_odds_[loc]) - d_free, l_min, l_max);
          log_odds_[loc] = static_cast<int8_t>(nl);
          last_seen_seq_[loc] = cur_seq;
        } else if (dz > tau) {
          shadow_this_frame[loc] = 1;
        }
      }
    }
  });

  // Deterministic forward-splat for oblique hit pixels not yet hit this frame
  for (int64_t v = 0; v < h; ++v) {
    const double vf = static_cast<double>(v);
    for (int64_t u = 0; u < w; ++u) {
      const int64_t pix = v * w + u;
      if (!valid_img[pix]) continue;
      const double zhit = dm_m[pix];
      const double xc = (static_cast<double>(u) - cx) * zhit / fx;
      const double yc = (vf - cy) * zhit / fy;
      const double bx = r00 * xc + r01 * yc + r02 * zhit + tx;
      const double by = r10 * xc + r11 * yc + r12 * zhit + ty;
      const double bz = r20 * xc + r21 * yc + r22 * zhit + tz;
      const int64_t ix = static_cast<int64_t>(std::floor((bx - x0) / vs));
      const int64_t iy = static_cast<int64_t>(std::floor((by - y0) / vs));
      const int64_t iz = static_cast<int64_t>(std::floor((bz - z0) / vs));
      if (ix >= 0 && ix < nx && iy >= 0 && iy < ny && iz >= 0 && iz < nz) {
        const int64_t idx = (ix * ny + iy) * nz + iz;
        if (!hit_this_frame[idx]) {
          hit_this_frame[idx] = 1;
          const int64_t nl = std::clamp<int64_t>(
              static_cast<int64_t>(log_odds_[idx]) + d_occ, l_min, l_max);
          log_odds_[idx] = static_cast<int8_t>(nl);
          last_seen_seq_[idx] = cur_seq;
          if (bgr != nullptr) {
            const int64_t p3 = pix * 3;
            rgb_[idx * 3] = bgr[p3 + 2];
            rgb_[idx * 3 + 1] = bgr[p3 + 1];
            rgb_[idx * 3 + 2] = bgr[p3];
          }
        }
      }
    }
  }

  bool occ_changed = false;
  int64_t nc_occ = 0, nc_free = 0;
  for (int64_t i = 0; i < total_; ++i) {
    const bool was_occ = state_[i] == kTriOcc;
    const int64_t lo = static_cast<int64_t>(log_odds_[i]);
    uint8_t ns;
    if (lo >= occ_thresh_) ns = kTriOcc;
    else if (lo <= free_thresh_) ns = kTriFree;
    else if (state_[i] == kTriUnseen && shadow_this_frame[i]) ns = kTriShadow;
    else ns = state_[i];
    state_[i] = ns;
    const bool is_occ = ns == kTriOcc;
    if (is_occ != was_occ) occ_changed = true;
    if (is_occ) ++nc_occ;
    else if (ns == kTriFree) ++nc_free;
  }
  if (occ_changed) dirty_edt_ = true;
  const double ms = now_ms(t0);
  last_integrate_ms_ = ms;
  out.seq = seq_;
  out.n_occ = nc_occ;
  out.n_free = nc_free;
  out.n_skipped_fast = n_skipped_fast_;
  out.integrate_ms = ms;
  return out;
}

void PersistentWorldMapCore::ensureEdt() {
  if (!dirty_edt_) return;
  const auto t0 = std::chrono::steady_clock::now();
  std::vector<bool> occ_bool(static_cast<size_t>(total_), false);
  bool any = false;
  for (int64_t i = 0; i < total_; ++i) {
    occ_bool[i] = state_[i] == kTriOcc;
    if (occ_bool[i]) any = true;
  }
  if (any) {
    const auto edt = edt3d(occ_bool, nx_, ny_, nz_);
    const double inf_thr = inflation_m_ + 1e-12;
    for (int64_t i = 0; i < total_; ++i) {
      const double d_m = edt[i] * vs_;
      esdf_m_[i] = static_cast<float>(d_m);
      occ_inflated_[i] = d_m <= inf_thr;
    }
  } else {
    std::fill(esdf_m_.begin(), esdf_m_.end(), 1.0f);
    std::fill(occ_inflated_.begin(), occ_inflated_.end(), false);
  }
  dirty_edt_ = false;
  last_edt_ms_ = now_ms(t0);
}

void PersistentWorldMapCore::applyObb(const double r[9], const double center[3],
                                      const double size_m[3], bool stamp,
                                      uint8_t rgb_fill[3]) {
  const double tol[3] = {size_m[0] * 0.5 + 0.5 * vs_,
                         size_m[1] * 0.5 + 0.5 * vs_,
                         size_m[2] * 0.5 + 0.5 * vs_};
  int64_t lo[3], hi[3];
  const int64_t dims[3] = {nx_, ny_, nz_};
  for (int d = 0; d < 3; ++d) {
    const double wh = std::abs(r[d * 3]) * tol[0] +
                      std::abs(r[d * 3 + 1]) * tol[1] +
                      std::abs(r[d * 3 + 2]) * tol[2];
    const double lo_f = (center[d] - wh - origin_[d]) / vs_ - 0.5;
    const double hi_f = (center[d] + wh - origin_[d]) / vs_ - 0.5;
    lo[d] = std::max<int64_t>(static_cast<int64_t>(std::ceil(lo_f - 1e-9)), 0);
    hi[d] = std::min<int64_t>(static_cast<int64_t>(std::floor(hi_f + 1e-9)),
                              dims[d] - 1);
    if (hi[d] < lo[d]) return;
  }
  bool changed = false;
  for (int64_t ii = lo[0]; ii <= hi[0]; ++ii) {
    const double dx = origin_[0] + (ii + 0.5) * vs_ - center[0];
    for (int64_t jj = lo[1]; jj <= hi[1]; ++jj) {
      const double dy = origin_[1] + (jj + 0.5) * vs_ - center[1];
      for (int64_t kk = lo[2]; kk <= hi[2]; ++kk) {
        const double dz = origin_[2] + (kk + 0.5) * vs_ - center[2];
        const double lx = dx * r[0] + dy * r[3] + dz * r[6];
        const double ly = dx * r[1] + dy * r[4] + dz * r[7];
        const double lz = dx * r[2] + dy * r[5] + dz * r[8];
        if (std::abs(lx) <= tol[0] + 1e-12 && std::abs(ly) <= tol[1] + 1e-12 &&
            std::abs(lz) <= tol[2] + 1e-12) {
          const int64_t idx = (ii * ny_ + jj) * nz_ + kk;
          if (stamp) {
            log_odds_[idx] = static_cast<int8_t>(l_max_);
            state_[idx] = kTriOcc;
            rgb_[idx * 3] = rgb_fill[0];
            rgb_[idx * 3 + 1] = rgb_fill[1];
            rgb_[idx * 3 + 2] = rgb_fill[2];
            last_seen_seq_[idx] = seq_;
          } else {
            log_odds_[idx] = static_cast<int8_t>(l_min_);
            state_[idx] = kTriFree;
            last_seen_seq_[idx] = seq_;
          }
          changed = true;
        }
      }
    }
  }
  if (changed) dirty_edt_ = true;
}

void PersistentWorldMapCore::carveObb(const double r[9], const double center[3],
                                      const double size[3]) {
  uint8_t zero[3] = {0, 0, 0};
  applyObb(r, center, size, false, zero);
}

void PersistentWorldMapCore::stampObb(const double r[9], const double center[3],
                                      const double size[3], uint8_t rgb0,
                                      uint8_t rgb1, uint8_t rgb2) {
  uint8_t rgb_fill[3] = {rgb0, rgb1, rgb2};
  applyObb(r, center, size, true, rgb_fill);
}

int64_t PersistentWorldMapCore::markStaleBox(const double lo[3],
                                             const double hi[3]) {
  int64_t marked = 0;
  bool occ_changed = false;
  for (int64_t ix = 0; ix < nx_; ++ix) {
    const double wx = origin_[0] + (ix + 0.5) * vs_;
    if (wx < lo[0] || wx > hi[0]) continue;
    for (int64_t iy = 0; iy < ny_; ++iy) {
      const double wy = origin_[1] + (iy + 0.5) * vs_;
      if (wy < lo[1] || wy > hi[1]) continue;
      for (int64_t iz = 0; iz < nz_; ++iz) {
        const double wz = origin_[2] + (iz + 0.5) * vs_;
        if (wz < lo[2] || wz > hi[2]) continue;
        const int64_t idx = (ix * ny_ + iy) * nz_ + iz;
        if (state_[idx] == kTriOcc || state_[idx] == kTriFree) {
          if (state_[idx] == kTriOcc) occ_changed = true;
          state_[idx] = kTriStale;
          log_odds_[idx] = 0;
          ++marked;
        }
      }
    }
  }
  if (occ_changed) dirty_edt_ = true;
  return marked;
}

std::vector<int64_t> PersistentWorldMapCore::queryObbBatch(
    const double* r_mats, const double* centers, const double* sizes,
    int64_t n, bool use_inflated) {
  ensureEdt();
  std::vector<uint8_t> q_grid(static_cast<size_t>(total_));
  for (int64_t i = 0; i < total_; ++i)
    q_grid[i] = (use_inflated && occ_inflated_[i]) ? kTriOcc : state_[i];
  std::vector<int64_t> rows(static_cast<size_t>(n) * 6, 0);
  parallel_for(n, 1, [&](int64_t i) {
    double rm[9];
    std::memcpy(rm, r_mats + i * 9, sizeof(double) * 9);
    const double ctr[3] = {centers[i * 3], centers[i * 3 + 1],
                           centers[i * 3 + 2]};
    const double sz[3] = {sizes[i * 3], sizes[i * 3 + 1], sizes[i * 3 + 2]};
    const auto c =
        obbSingleCounts(q_grid.data(), nx_, ny_, nz_, origin_, vs_, rm, ctr, sz);
    for (int col = 0; col < 6; ++col) rows[i * 6 + col] = c[col];
  });
  return rows;
}

PersistentWorldMapCore::DisplayOut PersistentWorldMapCore::exportDisplay(
    double esdf_slice_z_m, const double* t_level, double min_height_m) {
  ensureEdt();
  const double x0 = origin_[0], y0 = origin_[1], z0 = origin_[2];
  const double vs = vs_;
  const int64_t nx = nx_, ny = ny_, nz = nz_;
  const uint32_t cur_seq = seq_;
  const float tint = static_cast<float>(memory_tint_scale_);

  std::vector<int64_t> occ_idx, unk_idx;
  for (int64_t i = 0; i < total_; ++i) {
    const int64_t iz = i % nz;
    const double wz = z0 + (iz + 0.5) * vs;
    if (state_[i] == kTriOcc && wz >= min_height_m) occ_idx.push_back(i);
    else if (state_[i] == kTriShadow) unk_idx.push_back(i);
  }
  if (static_cast<int64_t>(occ_idx.size()) > max_render_voxels_) {
    const int64_t step = std::max<int64_t>(
        static_cast<int64_t>(occ_idx.size()) / max_render_voxels_, 1);
    std::vector<int64_t> sub;
    for (int64_t i = 0; i < static_cast<int64_t>(occ_idx.size()); i += step)
      sub.push_back(occ_idx[i]);
    occ_idx = std::move(sub);
  }
  if (unk_idx.size() > 35000) {
    const int64_t step =
        std::max<int64_t>(static_cast<int64_t>(unk_idx.size()) / 35000, 1);
    std::vector<int64_t> sub;
    for (int64_t i = 0; i < static_cast<int64_t>(unk_idx.size()); i += step)
      sub.push_back(unk_idx[i]);
    unk_idx = std::move(sub);
  }

  auto tx_pt = [&](double wx, double wy, double wz) -> std::array<float, 3> {
    if (t_level != nullptr) {
      return {static_cast<float>(t_level[0] * wx + t_level[1] * wy +
                                 t_level[2] * wz + t_level[3]),
              static_cast<float>(t_level[4] * wx + t_level[5] * wy +
                                 t_level[6] * wz + t_level[7]),
              static_cast<float>(t_level[8] * wx + t_level[9] * wy +
                                 t_level[10] * wz + t_level[11])};
    }
    return {static_cast<float>(wx), static_cast<float>(wy),
            static_cast<float>(wz)};
  };

  DisplayOut o;
  o.occ_xyzrgb.reserve(occ_idx.size() * 6);
  for (const int64_t i : occ_idx) {
    const int64_t iz = i % nz;
    const int64_t iy = (i / nz) % ny;
    const int64_t ix = i / (ny * nz);
    const auto p = tx_pt(x0 + (ix + 0.5) * vs, y0 + (iy + 0.5) * vs,
                         z0 + (iz + 0.5) * vs);
    float rr = static_cast<float>(rgb_[i * 3]) * (1.0f / 255.0f);
    float gg = static_cast<float>(rgb_[i * 3 + 1]) * (1.0f / 255.0f);
    float bb = static_cast<float>(rgb_[i * 3 + 2]) * (1.0f / 255.0f);
    if (last_seen_seq_[i] < cur_seq) {
      rr = std::clamp(rr * tint * 0.85f, 0.0f, 1.0f);
      gg = std::clamp(gg * tint * 0.95f, 0.0f, 1.0f);
      bb = std::clamp(bb * tint + 0.14f, 0.0f, 1.0f);
    }
    o.occ_xyzrgb.insert(o.occ_xyzrgb.end(), {p[0], p[1], p[2], rr, gg, bb});
  }
  o.unk_xyz.reserve(unk_idx.size() * 3);
  for (const int64_t i : unk_idx) {
    const int64_t iz = i % nz;
    const int64_t iy = (i / nz) % ny;
    const int64_t ix = i / (ny * nz);
    const auto p = tx_pt(x0 + (ix + 0.5) * vs, y0 + (iy + 0.5) * vs,
                         z0 + (iz + 0.5) * vs);
    o.unk_xyz.insert(o.unk_xyz.end(), {p[0], p[1], p[2]});
  }

  const int64_t iz_slice = std::clamp<int64_t>(
      static_cast<int64_t>(std::nearbyint((esdf_slice_z_m - z0) / vs - 0.5)),
      0, nz - 1);
  o.slice_z_m = z0 + (iz_slice + 0.5) * vs;
  o.esdf_slice.assign(static_cast<size_t>(nx * ny), 0.0f);
  for (int64_t x = 0; x < nx; ++x)
    for (int64_t y = 0; y < ny; ++y)
      o.esdf_slice[x * ny + y] = esdf_m_[(x * ny + y) * nz + iz_slice];
  return o;
}

void PersistentWorldMapCore::reset() {
  std::fill(log_odds_.begin(), log_odds_.end(), 0);
  std::fill(state_.begin(), state_.end(), kTriUnseen);
  std::fill(rgb_.begin(), rgb_.end(), 0);
  std::fill(last_seen_seq_.begin(), last_seen_seq_.end(), 0u);
  std::fill(occ_inflated_.begin(), occ_inflated_.end(), false);
  std::fill(esdf_m_.begin(), esdf_m_.end(), 1.0f);
  dirty_edt_ = false;
  seq_ = 0;
  n_skipped_fast_ = 0;
}
}  // namespace rebot
