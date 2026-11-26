// Vision cloud and rotation cleanup kernels (task book 20261125-02).
// Pure C++20 + Eigen; no OpenCV dependency. The morphology and depth-range
// semantics mirror the Python reference in utils/base_frame_grasp.py.
#include "vision_cloud_core.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace rebot::vision {

namespace {

inline size_t pix_idx(int v, int u, int W) {
  return static_cast<size_t>(v) * static_cast<size_t>(W) +
         static_cast<size_t>(u);
}

std::vector<std::pair<int, int>> ellipse_offsets(int r) {
  if (r < 0) throw std::invalid_argument("ellipse radius must be >= 0");
  std::vector<std::pair<int, int>> out;
  if (r == 0) {
    out.emplace_back(0, 0);
    return out;
  }
  const double rr = static_cast<double>(r);
  for (int dy = -r; dy <= r; ++dy) {
    const double q = 1.0 - double(dy * dy) / (rr * rr);
    const int dx = static_cast<int>(
        std::lround(rr * std::sqrt(std::max(0.0, q))));
    for (int x = -dx; x <= dx; ++x) out.emplace_back(dy, x);
  }
  return out;
}

bool erode_at(const uint8_t* mask, int H, int W, int v, int u,
              const std::vector<std::pair<int, int>>& ker) {
  if (!mask[pix_idx(v, u, W)]) return false;  // the kernel always covers centre
  for (const auto& [dv, du] : ker) {
    const int vv = v + dv, uu = u + du;
    if (vv < 0 || vv >= H || uu < 0 || uu >= W) continue;
    if (!mask[pix_idx(vv, uu, W)]) return false;
  }
  return true;
}

bool dilate_at(const uint8_t* mask, int H, int W, int v, int u,
               const std::vector<std::pair<int, int>>& ker) {
  for (const auto& [dv, du] : ker) {
    const int vv = v + dv, uu = u + du;
    if (vv < 0 || vv >= H || uu < 0 || uu >= W) continue;
    if (mask[pix_idx(vv, uu, W)]) return true;
  }
  return false;
}

inline bool depth_usable(const float* depth_mm, const uint8_t* valid,
                         size_t idx) {
  return valid[idx] != 0 && std::isfinite(depth_mm[idx]);
}

inline void append_base_point(const float* depth_mm, int v, int u, int W,
                              const Eigen::Matrix3d& K,
                              const Eigen::Matrix4d& T,
                              std::vector<double>& x,
                              std::vector<double>& y,
                              std::vector<double>& z) {
  const double zz = static_cast<double>(depth_mm[pix_idx(v, u, W)]) * 1e-3;
  const double xc = (static_cast<double>(u) - K(0, 2)) * zz / K(0, 0);
  const double yc = (static_cast<double>(v) - K(1, 2)) * zz / K(1, 1);
  const Eigen::Vector3d pc(xc, yc, zz);
  const Eigen::Vector3d pb = T.block<3, 3>(0, 0) * pc + T.block<3, 1>(0, 3);
  x.push_back(pb[0]);
  y.push_back(pb[1]);
  z.push_back(pb[2]);
}

double median_copy(std::vector<double> values) {
  const size_t n = values.size();
  if (n == 0) return std::numeric_limits<double>::quiet_NaN();
  const size_t mid = n / 2;
  std::nth_element(values.begin(), values.begin() + static_cast<long>(mid),
                   values.end());
  const double upper = values[mid];
  if ((n & 1u) != 0) return upper;
  const double lower =
      *std::max_element(values.begin(), values.begin() + static_cast<long>(mid));
  return (lower + upper) * 0.5;
}

Eigen::Vector3d euler_zyx_rotation_only(const Eigen::Matrix3d& R) {
  const double sy = std::sqrt(R(0, 0) * R(0, 0) + R(1, 0) * R(1, 0));
  double rx, ry, rz;
  if (sy > 1e-6) {
    rx = std::atan2(R(2, 1), R(2, 2));
    ry = std::atan2(-R(2, 0), sy);
    rz = std::atan2(R(1, 0), R(0, 0));
  } else {
    rx = std::atan2(-R(1, 2), R(1, 1));
    ry = std::atan2(-R(2, 0), sy);
    rz = 0.0;
  }
  return Eigen::Vector3d(rx, ry, rz);
}

}  // namespace

void flying_pixels(const float* depth_mm, const uint8_t* valid, int H, int W,
                   int ks, float abs_mm, float rel, uint8_t* fly_out) {
  if (!depth_mm || !valid || !fly_out)
    throw std::invalid_argument("flying_pixels: null input/output");
  if (H <= 0 || W <= 0 || ks <= 0)
    throw std::invalid_argument("flying_pixels: bad shape or kernel size");
  const int r = ks / 2;
  std::vector<float> hmax(static_cast<size_t>(H) * W);
  std::vector<float> hmin(static_cast<size_t>(H) * W);

  for (int v = 0; v < H; ++v) {
    for (int u = 0; u < W; ++u) {
      const int u0 = std::max(0, u - r), u1 = std::min(W - 1, u + r);
      float mx = -std::numeric_limits<float>::infinity();
      float mn = std::numeric_limits<float>::infinity();
      for (int uu = u0; uu <= u1; ++uu) {
        const size_t j = pix_idx(v, uu, W);
        const bool use = depth_usable(depth_mm, valid, j);
        mx = std::max(mx, use ? depth_mm[j] : -1e9f);
        mn = std::min(mn, use ? depth_mm[j] : 1e9f);
      }
      const size_t i = pix_idx(v, u, W);
      hmax[i] = mx;
      hmin[i] = mn;
    }
  }
  for (int v = 0; v < H; ++v) {
    const int v0 = std::max(0, v - r), v1 = std::min(H - 1, v + r);
    for (int u = 0; u < W; ++u) {
      float mx = -std::numeric_limits<float>::infinity();
      float mn = std::numeric_limits<float>::infinity();
      for (int vv = v0; vv <= v1; ++vv) {
        const size_t j = pix_idx(vv, u, W);
        mx = std::max(mx, hmax[j]);
        mn = std::min(mn, hmin[j]);
      }
      const size_t i = pix_idx(v, u, W);
      const float d = depth_mm[i];
      const float span = mx - mn;
      const float thr =
          std::max(abs_mm, rel * (std::isfinite(d) ? d : 0.0f));
      fly_out[i] = (valid[i] != 0 && span > thr) ? 1 : 0;
    }
  }
}

void ellipse_erode(const uint8_t* mask, int H, int W, int r, uint8_t* out) {
  if (!mask || !out || H <= 0 || W <= 0 || r < 0)
    throw std::invalid_argument("ellipse_erode: bad input");
  const auto ker = ellipse_offsets(r);
  for (int v = 0; v < H; ++v)
    for (int u = 0; u < W; ++u)
      out[pix_idx(v, u, W)] = erode_at(mask, H, W, v, u, ker) ? 1 : 0;
}

void ellipse_dilate(const uint8_t* mask, int H, int W, int r, uint8_t* out) {
  if (!mask || !out || H <= 0 || W <= 0 || r < 0)
    throw std::invalid_argument("ellipse_dilate: bad input");
  const auto ker = ellipse_offsets(r);
  for (int v = 0; v < H; ++v)
    for (int u = 0; u < W; ++u)
      out[pix_idx(v, u, W)] = dilate_at(mask, H, W, v, u, ker) ? 1 : 0;
}

MatrixX3dRowMajor mask_cloud_base(
    const float* depth_mm, const uint8_t* mask, int H, int W,
    const Eigen::Matrix3d& K, const Eigen::Matrix4d& T_cam2base,
    int erode_px, int min_points, double trim_mult,
    double trim_min_width, int ks, float abs_mm, float rel) {
  if (!depth_mm || !mask)
    throw std::invalid_argument("mask_cloud_base: null input");
  if (H <= 0 || W <= 0 || ks <= 0 || erode_px < 0)
    throw std::invalid_argument("mask_cloud_base: bad shape/kernel");
  MatrixX3dRowMajor empty(0, 3);

  int v0 = H, v1 = -1, u0 = W, u1 = -1;
  size_t cnt = 0;
  for (int v = 0; v < H; ++v) {
    const uint8_t* row = mask + static_cast<size_t>(v) * W;
    int u = 0;
    // Most rows are completely empty in the object-mask use case. Eight-byte
    // zero-block skips keep the full-image bbox scan cheap without changing
    // the binary-mask semantics (nonzero bytes are still counted per pixel).
    for (; u + 8 <= W; u += 8) {
      uint64_t block = 0;
      std::memcpy(&block, row + u, sizeof(block));
      if (block == 0) continue;
      for (int k = 0; k < 8; ++k) {
        if (!row[u + k]) continue;
        ++cnt;
        u0 = std::min(u0, u + k);
        u1 = std::max(u1, u + k);
        v0 = std::min(v0, v);
        v1 = std::max(v1, v);
      }
    }
    for (; u < W; ++u) {
      if (!row[u]) continue;
      ++cnt;
      u0 = std::min(u0, u);
      u1 = std::max(u1, u);
      v0 = std::min(v0, v);
      v1 = std::max(v1, v);
    }
  }
  if (cnt == 0 || static_cast<int>(cnt) < min_points) return empty;

  const auto ker = ellipse_offsets(erode_px);
  // Horizontal run lengths inside the mask bounding box make ellipse erosion a
  // per-kernel-row interval test rather than a scan of every kernel pixel.
  // Positions outside the bbox are zero by construction; positions outside the
  // image remain ignored exactly like OpenCV's morphology border handling.
  const int bh = v1 - v0 + 1, bw = u1 - u0 + 1;
  std::vector<int> left_run(static_cast<size_t>(bh) * bw);
  std::vector<int> right_run(static_cast<size_t>(bh) * bw);
  for (int rv = 0; rv < bh; ++rv) {
    const int v = v0 + rv;
    for (int cu = 0; cu < bw; ++cu) {
      const int u = u0 + cu;
      const size_t j = static_cast<size_t>(rv) * bw + cu;
      left_run[j] = mask[pix_idx(v, u, W)]
                        ? (cu ? left_run[j - 1] : 0) + 1
                        : 0;
    }
    for (int cu = bw - 1; cu >= 0; --cu) {
      const int u = u0 + cu;
      const size_t j = static_cast<size_t>(rv) * bw + cu;
      right_run[j] = mask[pix_idx(v, u, W)]
                         ? (cu + 1 < bw ? right_run[j + 1] : 0) + 1
                         : 0;
    }
  }
  std::vector<int> kernel_row_half(static_cast<size_t>(2 * erode_px + 1), 0);
  for (const auto& [dv, du] : ker) {
    auto& width = kernel_row_half[static_cast<size_t>(dv + erode_px)];
    width = std::max(width, std::abs(du));
  }
  auto eroded_fast = [&](int v, int u) {
    if (!mask[pix_idx(v, u, W)]) return false;
    const int cu = u - u0;
    for (int dv = -erode_px; dv <= erode_px; ++dv) {
      const int vv = v + dv;
      if (vv < 0 || vv >= H) continue;  // OpenCV ignores outside-image samples
      if (vv < v0 || vv > v1) return false;  // inside image but all-zero row
      const int half_width =
          kernel_row_half[static_cast<size_t>(dv + erode_px)];
      int lo = u - half_width, hi = u + half_width;
      lo = std::max(lo, 0);
      hi = std::min(hi, W - 1);
      const size_t j = static_cast<size_t>(vv - v0) * bw + cu;
      const int run_lo = u - left_run[j] + 1;
      const int run_hi = u + right_run[j] - 1;
      if (run_lo > lo || run_hi < hi) return false;
    }
    return true;
  };

  auto valid_rule = [&](size_t j) {
    return std::isfinite(depth_mm[j]) && depth_mm[j] > 0.0f;
  };

  // Separable min/max flying-pixel evaluation over the mask bbox plus the
  // kernel halo. The two passes scan only a 5-wide strip per pixel (fixed-size
  // kernel, hence linear in the ROI) and avoid materialising full-frame arrays.
  const int rf = ks / 2;
  const int ev0 = std::max(0, v0 - rf), ev1 = std::min(H - 1, v1 + rf);
  const int eh = ev1 - ev0 + 1;
  std::vector<float> hmax(static_cast<size_t>(eh) * bw);
  std::vector<float> hmin(static_cast<size_t>(eh) * bw);
  for (int rv = 0; rv < eh; ++rv) {
    const int v = ev0 + rv;
    for (int cu = 0; cu < bw; ++cu) {
      const int u = u0 + cu;
      const int x0 = std::max(0, u - rf), x1 = std::min(W - 1, u + rf);
      float mx = -std::numeric_limits<float>::infinity();
      float mn = std::numeric_limits<float>::infinity();
      for (int uu = x0; uu <= x1; ++uu) {
        const size_t j = pix_idx(v, uu, W);
        const bool use = valid_rule(j) && std::isfinite(depth_mm[j]);
        mx = std::max(mx, use ? depth_mm[j] : -1e9f);
        mn = std::min(mn, use ? depth_mm[j] : 1e9f);
      }
      const size_t out = static_cast<size_t>(rv) * bw + cu;
      hmax[out] = mx;
      hmin[out] = mn;
    }
  }
  std::vector<uint8_t> fly_roi(static_cast<size_t>(bh) * bw, 0);
  for (int cu = 0; cu < bw; ++cu) {
    const int u = u0 + cu;
    for (int v = v0; v <= v1; ++v) {
      const int y0 = std::max(0, v - rf), y1 = std::min(H - 1, v + rf);
      float mx = -std::numeric_limits<float>::infinity();
      float mn = std::numeric_limits<float>::infinity();
      for (int vv = y0; vv <= y1; ++vv) {
        const size_t j = static_cast<size_t>(vv - ev0) * bw + cu;
        mx = std::max(mx, hmax[j]);
        mn = std::min(mn, hmin[j]);
      }
      const size_t center = pix_idx(v, u, W);
      const float d = depth_mm[center];
      const float span = mx - mn;
      const float thr =
          std::max(abs_mm, rel * (std::isfinite(d) ? d : 0.0f));
      fly_roi[static_cast<size_t>(v - v0) * bw + cu] =
          (valid_rule(center) && span > thr) ? 1 : 0;
    }
  }

  std::vector<double> xs, ys, zs;
  xs.reserve(cnt);
  ys.reserve(cnt);
  zs.reserve(cnt);
  size_t eroded_count = 0, selected_count = 0;
  for (int v = v0; v <= v1; ++v) {
    for (int u = u0; u <= u1; ++u) {
      if (!eroded_fast(v, u)) continue;
      ++eroded_count;
      const size_t i = pix_idx(v, u, W);
      if (!valid_rule(i)) continue;
      if (fly_roi[static_cast<size_t>(v - v0) * bw + (u - u0)]) continue;
      ++selected_count;
      append_base_point(depth_mm, v, u, W, K, T_cam2base, xs, ys, zs);
    }
  }
  if (static_cast<int>(eroded_count) < min_points ||
      static_cast<int>(selected_count) < min_points)
    return empty;

  const double med = median_copy(zs);
  std::vector<double> absdev;
  absdev.reserve(zs.size());
  for (double z : zs) absdev.push_back(std::abs(z - med));
  const double sig = 1.4826 * median_copy(absdev);
  const double half = std::max(trim_min_width, trim_mult * sig);
  std::vector<char> keep(zs.size(), 0);
  size_t nkeep = 0;
  for (size_t i = 0; i < zs.size(); ++i) {
    if (std::abs(zs[i] - med) <= half) {
      keep[i] = 1;
      ++nkeep;
    }
  }
  if (static_cast<int>(nkeep) < std::max(5, min_points / 3)) return empty;

  MatrixX3dRowMajor out(static_cast<Eigen::Index>(nkeep), 3);
  Eigen::Index row = 0;
  for (size_t i = 0; i < zs.size(); ++i) {
    if (!keep[i]) continue;
    out(row, 0) = xs[i];
    out(row, 1) = ys[i];
    out(row, 2) = zs[i];
    ++row;
  }
  return out;
}

std::optional<double> measure_local_table_z(
    const float* depth_mm, const uint8_t* mask_or_null, int H, int W,
    const Eigen::Matrix3d& K, const Eigen::Matrix4d& T_cam2base,
    const Eigen::Vector3d& obj_xyz_base, double r_in_m,
    double r_out_m, double max_depth_m, int min_points) {
  if (!depth_mm) throw std::invalid_argument("measure_local_table_z: null depth");
  if (H <= 0 || W <= 0)
    throw std::invalid_argument("measure_local_table_z: bad shape");
  if (r_out_m < 0.0 || r_in_m > r_out_m || !(max_depth_m > 0.0)) {
    return min_points > 0 ? std::nullopt : std::optional<double>(median_copy({}));
  }

  // Optional 15x15 (r=7) ellipse mask dilation via per-row prefix sums over
  // the mask bounding box, matching OpenCV MORPH_ELLIPSE + BORDER_CONSTANT.
  bool has_mask = false;
  int mv0 = H, mv1 = -1, mu0 = W, mu1 = -1;
  if (mask_or_null) {
    for (int v = 0; v < H; ++v) {
      const uint8_t* row = mask_or_null + static_cast<size_t>(v) * W;
      int u = 0;
      for (; u + 8 <= W; u += 8) {
        uint64_t block = 0;
        std::memcpy(&block, row + u, sizeof(block));
        if (block == 0) continue;
        for (int k = 0; k < 8; ++k) {
          if (!row[u + k]) continue;
          mu0 = std::min(mu0, u + k);
          mu1 = std::max(mu1, u + k);
          mv0 = std::min(mv0, v);
          mv1 = std::max(mv1, v);
          has_mask = true;
        }
      }
      for (; u < W; ++u) {
        if (!row[u]) continue;
        mu0 = std::min(mu0, u);
        mu1 = std::max(mu1, u);
        mv0 = std::min(mv0, v);
        mv1 = std::max(mv1, v);
        has_mask = true;
      }
    }
  }

  constexpr int kMaskDilR = 7;
  int dv0 = 0, dv1 = -1, du0 = 0, du1 = -1;
  int mbw = 0;
  int kernel_row_half[2 * kMaskDilR + 1] = {};
  std::vector<int32_t> mask_ps;
  if (has_mask) {
    const auto dil_ker = ellipse_offsets(kMaskDilR);
    for (const auto& [dv, du] : dil_ker) {
      auto& hw = kernel_row_half[dv + kMaskDilR];
      hw = std::max(hw, std::abs(du));
    }
    const int mbh = mv1 - mv0 + 1;
    mbw = mu1 - mu0 + 1;
    const int ps_stride = mbw + 1;
    mask_ps.assign(static_cast<size_t>(mbh) * ps_stride, 0);
    for (int rv = 0; rv < mbh; ++rv) {
      const uint8_t* mrow =
          mask_or_null + static_cast<size_t>(mv0 + rv) * W + mu0;
      int32_t* prow = mask_ps.data() + static_cast<size_t>(rv) * ps_stride;
      int32_t acc = 0;
      for (int cu = 0; cu < mbw; ++cu) {
        acc += (mrow[cu] != 0) ? 1 : 0;
        prow[cu + 1] = acc;
      }
    }
    dv0 = std::max(0, mv0 - kMaskDilR);
    dv1 = std::min(H - 1, mv1 + kMaskDilR);
    du0 = std::max(0, mu0 - kMaskDilR);
    du1 = std::min(W - 1, mu1 + kMaskDilR);
  }

  const int ps_stride = mbw + 1;
  auto dilated_fast = [&](int v, int u) -> bool {
    if (v < dv0 || v > dv1 || u < du0 || u > du1) return false;
    for (int dv = -kMaskDilR; dv <= kMaskDilR; ++dv) {
      const int vv = v + dv;
      if (vv < mv0 || vv > mv1) continue;
      const int hw = kernel_row_half[dv + kMaskDilR];
      const int lo = std::max(mu0, u - hw);
      const int hi = std::min(mu1, u + hw);
      if (lo <= hi) {
        const int32_t* prow =
            mask_ps.data() + static_cast<size_t>(vv - mv0) * ps_stride;
        if (prow[hi - mu0 + 1] - prow[lo - mu0] > 0) return true;
      }
    }
    return false;
  };

  // Pass 1: fast geometric annulus + Z ceiling + dilated-mask filter.
  // Eliminates >95% of pixels before running separable 5x5 flying-pixel check.
  const double max_mm = max_depth_m * 1000.0;
  const double inv_fx = 1.0 / K(0, 0);
  const double inv_fy = 1.0 / K(1, 1);
  const double cx = K(0, 2);
  const double cy = K(1, 2);
  const double r00 = T_cam2base(0, 0), r01 = T_cam2base(0, 1), r02 = T_cam2base(0, 2);
  const double r10 = T_cam2base(1, 0), r11 = T_cam2base(1, 1), r12 = T_cam2base(1, 2);
  const double r20 = T_cam2base(2, 0), r21 = T_cam2base(2, 1), r22 = T_cam2base(2, 2);
  const double tx_rel = T_cam2base(0, 3) - obj_xyz_base[0];
  const double ty_rel = T_cam2base(1, 3) - obj_xyz_base[1];
  const double t2 = T_cam2base(2, 3);
  const double z_ceil = obj_xyz_base[2] - 0.008;

  const double r_in_c = std::max(0.0, r_in_m);
  const double r_in_lo = std::max(0.0, r_in_c * (1.0 - 1e-9) - 1e-12);
  const double r_in2_lo = r_in_lo * r_in_lo;
  const double r_in_hi = r_in_c * (1.0 + 1e-9) + 1e-12;
  const double r_in2_hi = (r_in_m <= 0.0) ? -1.0 : (r_in_hi * r_in_hi);
  const double r_out_lo = std::max(0.0, r_out_m * (1.0 - 1e-9) - 1e-12);
  const double r_out2_lo = r_out_lo * r_out_lo;
  const double r_out_hi = r_out_m * (1.0 + 1e-9) + 1e-12;
  const double r_out2_hi = r_out_hi * r_out_hi;

  struct TableCand {
    int v;
    int u;
    double z;
  };
  std::vector<TableCand> cands;
  cands.reserve(static_cast<size_t>(H) * W / 16);
  int cv0 = H, cv1 = -1, cu0 = W, cu1 = -1;

  for (int v = 0; v < H; ++v) {
    const float* drow = depth_mm + static_cast<size_t>(v) * W;
    const double y_norm = (static_cast<double>(v) - cy) * inv_fy;
    const double row_x = r01 * y_norm + r02;
    const double row_y = r11 * y_norm + r12;
    const double row_z = r21 * y_norm + r22;
    for (int u = 0; u < W; ++u) {
      const float d = drow[u];
      if (!(d > 0.0f) || !std::isfinite(d) || static_cast<double>(d) >= max_mm)
        continue;
      const double zz = static_cast<double>(d) * 1e-3;
      const double x_norm = (static_cast<double>(u) - cx) * inv_fx;
      const double pb_z = (r20 * x_norm + row_z) * zz + t2;
      if (!(pb_z < z_ceil)) continue;

      const double dx = (r00 * x_norm + row_x) * zz + tx_rel;
      const double dy = (r10 * x_norm + row_y) * zz + ty_rel;
      const double d2 = dx * dx + dy * dy;
      if (d2 < r_in2_lo || d2 > r_out2_hi) continue;
      if (d2 <= r_in2_hi || d2 >= r_out2_lo) {
        const double dxy = std::hypot(dx, dy);
        if (dxy < r_in_m || dxy > r_out_m) continue;
      }
      if (has_mask && dilated_fast(v, u)) continue;

      cands.push_back({v, u, pb_z});
      cv0 = std::min(cv0, v);
      cv1 = std::max(cv1, v);
      cu0 = std::min(cu0, u);
      cu1 = std::max(cu1, u);
    }
  }

  if (static_cast<int>(cands.size()) < min_points) return std::nullopt;
  if (cands.empty()) return median_copy({});

  // Pass 2: 5-row rolling ring buffer for separable 5x5 flying-pixel filter,
  // evaluated only over [cu0..cu1] on rows actually needed by candidates.
  const int cbw = cu1 - cu0 + 1;
  const int rx0 = std::max(0, cu0 - 2);
  const int rx1 = std::min(W - 1, cu1 + 2);
  const int rlen = rx1 - rx0 + 1;
  std::vector<float> row_hi(static_cast<size_t>(rlen));
  std::vector<float> row_lo(static_cast<size_t>(rlen));
  std::vector<float> hmax(static_cast<size_t>(5) * cbw);
  std::vector<float> hmin(static_cast<size_t>(5) * cbw);
  int slot_row[5] = {-1, -1, -1, -1, -1};

  auto ensure_row = [&](int vv) {
    const int s = vv % 5;
    if (slot_row[s] == vv) return;
    slot_row[s] = vv;
    const float* drow = depth_mm + static_cast<size_t>(vv) * W;
    for (int i = 0; i < rlen; ++i) {
      const float dd = drow[rx0 + i];
      const bool ok =
          (dd > 0.0f) && std::isfinite(dd) && static_cast<double>(dd) < max_mm;
      row_hi[i] = ok ? dd : -1e9f;
      row_lo[i] = ok ? dd : 1e9f;
    }
    float* out_mx = hmax.data() + static_cast<size_t>(s) * cbw;
    float* out_mn = hmin.data() + static_cast<size_t>(s) * cbw;

    const int left_end = std::min(cu1, 1);
    for (int u = cu0; u <= left_end; ++u) {
      const int x0 = std::max(0, u - 2) - rx0;
      const int x1 = std::min(W - 1, u + 2) - rx0;
      float mx = -std::numeric_limits<float>::infinity();
      float mn = std::numeric_limits<float>::infinity();
      for (int x = x0; x <= x1; ++x) {
        mx = std::max(mx, row_hi[x]);
        mn = std::min(mn, row_lo[x]);
      }
      out_mx[u - cu0] = mx;
      out_mn[u - cu0] = mn;
    }
    const int mid_beg = std::max(cu0, 2);
    const int mid_end = std::min(cu1, W - 3);
    for (int u = mid_beg; u <= mid_end; ++u) {
      const int p = u - rx0;
      const float a0 = row_hi[p - 2], a1 = row_hi[p - 1], a2 = row_hi[p],
                  a3 = row_hi[p + 1], a4 = row_hi[p + 2];
      const float b0 = row_lo[p - 2], b1 = row_lo[p - 1], b2 = row_lo[p],
                  b3 = row_lo[p + 1], b4 = row_lo[p + 2];
      out_mx[u - cu0] =
          std::max(std::max(std::max(a0, a1), std::max(a2, a3)), a4);
      out_mn[u - cu0] =
          std::min(std::min(std::min(b0, b1), std::min(b2, b3)), b4);
    }
    const int right_beg = std::max(cu0, std::max(2, W - 2));
    for (int u = right_beg; u <= cu1; ++u) {
      const int x0 = std::max(0, u - 2) - rx0;
      const int x1 = std::min(W - 1, u + 2) - rx0;
      float mx = -std::numeric_limits<float>::infinity();
      float mn = std::numeric_limits<float>::infinity();
      for (int x = x0; x <= x1; ++x) {
        mx = std::max(mx, row_hi[x]);
        mn = std::min(mn, row_lo[x]);
      }
      out_mx[u - cu0] = mx;
      out_mn[u - cu0] = mn;
    }
  };

  std::vector<double> ring_z;
  ring_z.reserve(cands.size());
  size_t idx = 0;
  const size_t n_cands = cands.size();
  while (idx < n_cands) {
    const int v = cands[idx].v;
    const int y0 = std::max(0, v - 2);
    const int y1 = std::min(H - 1, v + 2);
    int n_rows = 0;
    const float* mx_ptrs[5];
    const float* mn_ptrs[5];
    for (int vv = y0; vv <= y1; ++vv) {
      ensure_row(vv);
      const int s = vv % 5;
      mx_ptrs[n_rows] = hmax.data() + static_cast<size_t>(s) * cbw;
      mn_ptrs[n_rows] = hmin.data() + static_cast<size_t>(s) * cbw;
      ++n_rows;
    }
    const float* drow = depth_mm + static_cast<size_t>(v) * W;
    while (idx < n_cands && cands[idx].v == v) {
      const int u = cands[idx].u;
      const int cu = u - cu0;
      float mx = mx_ptrs[0][cu];
      float mn = mn_ptrs[0][cu];
      for (int k = 1; k < n_rows; ++k) {
        mx = std::max(mx, mx_ptrs[k][cu]);
        mn = std::min(mn, mn_ptrs[k][cu]);
      }
      const float d = drow[u];
      const float span = mx - mn;
      const float thr = std::max(15.0f, 0.04f * d);
      if (!(span > thr)) ring_z.push_back(cands[idx].z);
      ++idx;
    }
  }
  if (static_cast<int>(ring_z.size()) < min_points) return std::nullopt;
  return median_copy(std::move(ring_z));
}

Eigen::Matrix3d nearest_rotation_matrix(const Eigen::Matrix3d& R) {
  if (!R.allFinite())
    throw std::invalid_argument("rotation matrix contains non-finite values");
  Eigen::JacobiSVD<Eigen::Matrix3d> svd(
      R, Eigen::ComputeFullU | Eigen::ComputeFullV);
  Eigen::Matrix3d U = svd.matrixU();
  const Eigen::Matrix3d V = svd.matrixV();
  Eigen::Matrix3d out = U * V.transpose();
  if (out.determinant() < 0.0) {
    U.col(2) *= -1.0;
    out = U * V.transpose();
  }
  return out;
}

Eigen::Vector3d rotation_matrix_to_euler_zyx(const Eigen::Matrix3d& R) {
  return euler_zyx_rotation_only(nearest_rotation_matrix(R));
}

Eigen::Matrix3d canonicalize_parallel_gripper_tcp_rotation(
    const Eigen::Matrix3d& R_in) {
  const Eigen::Matrix3d R = nearest_rotation_matrix(R_in);
  Eigen::Matrix3d flip = Eigen::Matrix3d::Identity();
  flip(1, 1) = -1.0;
  flip(2, 2) = -1.0;
  const Eigen::Matrix3d alt = R * flip;
  const double roll = euler_zyx_rotation_only(R)[0];
  const double alt_roll = euler_zyx_rotation_only(alt)[0];
  return std::abs(alt_roll) < std::abs(roll) ? alt : R;
}

Eigen::Matrix<double, 6, 1> mat4_to_pose6d(const Eigen::Matrix4d& T) {
  Eigen::Matrix<double, 6, 1> out;
  out.head<3>() = T.block<3, 1>(0, 3);
  out.tail<3>() = rotation_matrix_to_euler_zyx(T.block<3, 3>(0, 0));
  return out;
}

}  // namespace rebot::vision
