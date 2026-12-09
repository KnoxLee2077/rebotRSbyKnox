// [领域: perception] 只读 3D 环境视场零拷贝借用视图（PlanarFloorSpec + TriState + ESDF + 目标豁免 OBB + 相机支架 TCP 盒）。
// 契约：BorrowedTriStateView / BorrowedEsdfView 不拥有底层内存，调用方须确保查询期间缓冲有效；坐标单位 m，体素编码见 kVoxel*。
// rebot cpp_core — unified read-only 3D environment field (task book
// 20261208-03 T0). Zero-copy borrowed views over caller-owned tri-state /
// ESDF voxel memory plus the planar floor spec, target-exempt OBB and the
// measured camera-bracket TCP box. IkPlannerCore corridor audit, batch
// candidate evaluation and the SmolVLA safety shield all consume the same
// struct so a single build of the 3D map feeds every gate.
#pragma once

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace rebot {

inline constexpr uint8_t kVoxelUnseen = 0;
inline constexpr uint8_t kVoxelFree = 1;
inline constexpr uint8_t kVoxelOcc = 2;
inline constexpr uint8_t kVoxelShadow = 3;
inline constexpr uint8_t kVoxelStale = 4;

struct PlanarFloorSpec {
  bool enabled = false;
  double tz_a = 0.0, tz_b = 0.0, tz_c = 0.0;  // table_z(x,y) = tz_a*x + tz_b*y + tz_c
  double tableZ(double x, double y) const { return tz_a * x + tz_b * y + tz_c; }
};

struct Obb3d {
  Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
  Eigen::Vector3d center = Eigen::Vector3d::Zero();
  Eigen::Vector3d size_m = Eigen::Vector3d::Zero();  // full edge lengths (sx, sy, sz)

  bool containsPoint(const Eigen::Vector3d& p, double pad_m = 0.0) const {
    const Eigen::Vector3d loc = R.transpose() * (p - center);
    const Eigen::Vector3d half = 0.5 * size_m + Eigen::Vector3d::Constant(pad_m);
    return (loc.array().abs() <= half.array() + 1e-12).all();
  }
};

struct BorrowedTriStateView {
  const uint8_t* data = nullptr;  // row-major (nx, ny, nz) C-contiguous
  Eigen::Vector3d origin_m = Eigen::Vector3d::Zero();
  int nx = 0, ny = 0, nz = 0;
  double voxel_size_m = 0.008;
  bool valid() const {
    return data != nullptr && nx > 0 && ny > 0 && nz > 0 && voxel_size_m > 0.0;
  }
};

struct BorrowedEsdfView {
  const float* esdf_m = nullptr;  // row-major (nx, ny, nz) C-contiguous
  Eigen::Vector3d origin_m = Eigen::Vector3d::Zero();
  int nx = 0, ny = 0, nz = 0;
  double voxel_size_m = 0.008;
  bool valid() const {
    return esdf_m != nullptr && nx > 0 && ny > 0 && nz > 0 &&
           voxel_size_m > 0.0;
  }

  // Trilinear ESDF sample; indices clamp to the grid so a query just outside
  // the mapped box reads the nearest boundary distance instead of NaN.
  double queryTrilinear(const Eigen::Vector3d& p) const {
    if (!valid()) return std::numeric_limits<double>::infinity();
    const double fx = (p[0] - origin_m[0]) / voxel_size_m - 0.5;
    const double fy = (p[1] - origin_m[1]) / voxel_size_m - 0.5;
    const double fz = (p[2] - origin_m[2]) / voxel_size_m - 0.5;
    const int64_t nx64 = nx, ny64 = ny, nz64 = nz;
    const int64_t i0 = std::clamp<int64_t>(static_cast<int64_t>(std::floor(fx)), 0, nx64 - 1);
    const int64_t j0 = std::clamp<int64_t>(static_cast<int64_t>(std::floor(fy)), 0, ny64 - 1);
    const int64_t k0 = std::clamp<int64_t>(static_cast<int64_t>(std::floor(fz)), 0, nz64 - 1);
    const int64_t i1 = std::min(i0 + 1, nx64 - 1);
    const int64_t j1 = std::min(j0 + 1, ny64 - 1);
    const int64_t k1 = std::min(k0 + 1, nz64 - 1);
    const double tx = std::clamp(fx - static_cast<double>(i0), 0.0, 1.0);
    const double ty = std::clamp(fy - static_cast<double>(j0), 0.0, 1.0);
    const double tz = std::clamp(fz - static_cast<double>(k0), 0.0, 1.0);
    auto at = [&](int64_t i, int64_t j, int64_t k) -> double {
      return static_cast<double>(esdf_m[(i * ny64 + j) * nz64 + k]);
    };
    const double c00 = at(i0, j0, k0) * (1.0 - tx) + at(i1, j0, k0) * tx;
    const double c01 = at(i0, j0, k1) * (1.0 - tx) + at(i1, j0, k1) * tx;
    const double c10 = at(i0, j1, k0) * (1.0 - tx) + at(i1, j1, k0) * tx;
    const double c11 = at(i0, j1, k1) * (1.0 - tx) + at(i1, j1, k1) * tx;
    const double c0 = c00 * (1.0 - ty) + c10 * ty;
    const double c1 = c01 * (1.0 - ty) + c11 * ty;
    return c0 * (1.0 - tz) + c1 * tz;
  }
};

struct ObbVoxelCounts {
  int64_t free = 0, occ = 0, shadow = 0, unseen = 0, out = 0, intersecting = 0;
  int64_t occ_exempted = 0;
};

struct EnvFieldView {
  PlanarFloorSpec floor;
  BorrowedTriStateView tristate;
  BorrowedEsdfView esdf;
  bool has_target_exempt = false;
  Obb3d target_exempt_obb;
  double target_exempt_pad_m = 0.012;
  bool has_camera_box_tcp = false;
  Eigen::Vector3d cam_box_size_m = Eigen::Vector3d::Zero();
  Eigen::Vector3d cam_box_offset_from_cam_m = Eigen::Vector3d::Zero();

  // Bit-exact port of corridor_audit._obb_grid_counts: identical
  // tol = 0.5*size + 0.5*vs, ceil(lo_f - 1e-9)/floor(hi_f + 1e-9) index
  // bounds, |local| <= tol + 1e-12 inside test, empty -> out = 1.
  // When apply_target_exempt and has_target_exempt are both set, OCC/SHADOW
  // voxels whose centres fall inside the target-exempt OBB (+pad) are
  // diverted into occ_exempted so gripper parts can approach the target
  // body without self-killing every candidate.
  ObbVoxelCounts countObbVoxels(const Eigen::Matrix3d& R,
                                const Eigen::Vector3d& center,
                                const Eigen::Vector3d& size_m,
                                bool apply_target_exempt) const {
    ObbVoxelCounts counts;
    if (!tristate.valid()) {
      counts.out = 1;
      return counts;
    }
    const double vs = tristate.voxel_size_m;
    const Eigen::Vector3d tol = 0.5 * size_m + Eigen::Vector3d::Constant(0.5 * vs);
    const Eigen::Vector3d world_half = R.cwiseAbs() * tol;
    int64_t lo[3], hi[3];
    for (int d = 0; d < 3; ++d) {
      const double lo_f = (center[d] - world_half[d] - tristate.origin_m[d]) / vs - 0.5;
      const double hi_f = (center[d] + world_half[d] - tristate.origin_m[d]) / vs - 0.5;
      lo[d] = static_cast<int64_t>(std::ceil(lo_f - 1e-9));
      hi[d] = static_cast<int64_t>(std::floor(hi_f + 1e-9));
      if (hi[d] < lo[d]) {
        counts.out = 1;
        return counts;
      }
    }
    const bool exempt = apply_target_exempt && has_target_exempt;
    for (int64_t ii = lo[0]; ii <= hi[0]; ++ii) {
      const double dx = tristate.origin_m[0] + (static_cast<double>(ii) + 0.5) * vs - center[0];
      for (int64_t jj = lo[1]; jj <= hi[1]; ++jj) {
        const double dy = tristate.origin_m[1] + (static_cast<double>(jj) + 0.5) * vs - center[1];
        for (int64_t kk = lo[2]; kk <= hi[2]; ++kk) {
          const double dz = tristate.origin_m[2] + (static_cast<double>(kk) + 0.5) * vs - center[2];
          const double lx = dx * R(0, 0) + dy * R(1, 0) + dz * R(2, 0);
          const double ly = dx * R(0, 1) + dy * R(1, 1) + dz * R(2, 1);
          const double lz = dx * R(0, 2) + dy * R(1, 2) + dz * R(2, 2);
          if (std::abs(lx) > tol[0] + 1e-12 || std::abs(ly) > tol[1] + 1e-12 ||
              std::abs(lz) > tol[2] + 1e-12)
            continue;
          ++counts.intersecting;
          if (ii < 0 || ii >= tristate.nx || jj < 0 || jj >= tristate.ny ||
              kk < 0 || kk >= tristate.nz) {
            ++counts.out;
            continue;
          }
          const int64_t idx = (ii * tristate.ny + jj) * tristate.nz + kk;
          const uint8_t v = tristate.data[idx];
          if (exempt && (v == kVoxelOcc || v == kVoxelShadow)) {
            const Eigen::Vector3d vc(
                tristate.origin_m[0] + (static_cast<double>(ii) + 0.5) * vs,
                tristate.origin_m[1] + (static_cast<double>(jj) + 0.5) * vs,
                tristate.origin_m[2] + (static_cast<double>(kk) + 0.5) * vs);
            if (target_exempt_obb.containsPoint(vc, target_exempt_pad_m)) {
              ++counts.occ_exempted;
              continue;
            }
          }
          switch (v) {
            case kVoxelFree: ++counts.free; break;
            case kVoxelOcc: ++counts.occ; break;
            case kVoxelShadow: ++counts.shadow; break;
            default: ++counts.unseen; break;
          }
        }
      }
    }
    if (counts.intersecting == 0) counts.out = 1;
    return counts;
  }
};

}  // namespace rebot
