// [领域: bindings] L1 3D 体素 ESDF/网格/三态栅格/XY-8 连通域与持久世界地图的 pybind11 绑定（无 Pinocchio/RT 依赖）。
// rebot cpp_core — spatial 3D kernel bindings (task book 20261208-03a T1/T2).
// Ports the retired rust_core PyO3 exports (scene3d.rs / tristate_voxel.rs)
// with identical signatures, validation order and error types.
#include <array>
#include <cstring>
#include <optional>
#include <vector>

#include "bindings/bindings_common.hpp"
#include "perception/env_field_view.hpp"
#include "perception/spatial_3d_core.hpp"
#include "common/thread_pool.hpp"

namespace rebot_spatial3d {
namespace {

using ArrF32 = py::array_t<float, py::array::c_style | py::array::forcecast>;
using ArrF64 = py::array_t<double, py::array::c_style | py::array::forcecast>;
using ArrBool = py::array_t<bool, py::array::c_style | py::array::forcecast>;
using ArrU8 = py::array_t<uint8_t, py::array::c_style | py::array::forcecast>;

// extract_k_t equivalent: shape/finite/non-zero focal checks.
std::pair<std::array<double, 9>, std::array<double, 16>> extractKT(
    const ArrF64& k, const ArrF64& t) {
  if (k.ndim() != 2 || k.shape(0) != 3 || k.shape(1) != 3)
    throw py::value_error("K must have shape (3, 3)");
  std::array<double, 9> k9;
  std::memcpy(k9.data(), k.data(), 9 * sizeof(double));
  for (double v : k9)
    if (!std::isfinite(v))
      throw py::value_error("K must be finite with non-zero fx/fy");
  if (std::abs(k9[0]) <= 1e-12 || std::abs(k9[4]) <= 1e-12)
    throw py::value_error("K must be finite with non-zero fx/fy");
  if (t.ndim() != 2 || t.shape(0) != 4 || t.shape(1) != 4)
    throw py::value_error("T must have shape (4, 4)");
  std::array<double, 16> t16;
  std::memcpy(t16.data(), t.data(), 16 * sizeof(double));
  for (double v : t16)
    if (!std::isfinite(v)) throw py::value_error("T must be finite");
  return {k9, t16};
}

void validateBounds(const std::pair<double, double>& b, const char* name) {
  if (!std::isfinite(b.first) || !std::isfinite(b.second) ||
      b.second <= b.first)
    throw py::value_error(std::string(name) + " must be finite with lo < hi");
}

void validateVec3(const std::tuple<double, double, double>& v,
                  const char* name) {
  if (!std::isfinite(std::get<0>(v)) || !std::isfinite(std::get<1>(v)) ||
      !std::isfinite(std::get<2>(v)))
    throw py::value_error(std::string(name) + " must be finite");
}

py::array_t<bool> boolArray1d(const std::vector<bool>& v) {
  py::array_t<bool> out(static_cast<py::ssize_t>(v.size()));
  auto m = out.mutable_data();
  for (size_t i = 0; i < v.size(); ++i) m[i] = v[i];
  return out;
}

template <typename T>
py::array_t<T> flatArray(const std::vector<T>& v) {
  py::array_t<T> out(static_cast<py::ssize_t>(v.size()));
  std::memcpy(out.mutable_data(), v.data(), v.size() * sizeof(T));
  return out;
}

template <typename T>
py::array_t<T> flatArray2d(const std::vector<T>& v, int64_t rows, int64_t cols) {
  py::array_t<T> out(std::vector<py::ssize_t>{rows, cols});
  if (!v.empty()) std::memcpy(out.mutable_data(), v.data(), v.size() * sizeof(T));
  return out;
}

}  // namespace
}  // namespace rebot_spatial3d

void register_spatial3d(py::module_& m) {
  using namespace rebot_spatial3d;
  using rebot::PersistentWorldMapCore;
  using rebot::TemporalMedianCore;

  // ---------- neighbor_support_filter ----------
  m.def(
      "neighbor_support_filter",
      [](const ArrF32& mm, const ArrBool& valid, double tol_mm, double rel_tol,
         int64_t min_count) {
        if (!std::isfinite(tol_mm) || tol_mm < 0.0 || !std::isfinite(rel_tol) ||
            rel_tol < 0.0 || min_count < 0)
          throw py::value_error(
              "tol_mm, rel_tol, and min_count must be finite and >= 0");
        if (mm.ndim() != 2)
          throw py::value_error("mm must be 2-D");
        const int64_t h = mm.shape(0), w = mm.shape(1);
        if (valid.ndim() != 2 || valid.shape(0) != h || valid.shape(1) != w)
          throw py::value_error("valid shape must match mm");
        std::vector<bool> out;
        {
          py::gil_scoped_release release;
          out = rebot::neighborSupportFilterCore(mm.data(), valid.data(), h, w,
                                                 tol_mm, rel_tol, min_count);
        }
        return boolArray1d(out);
      },
      py::arg("mm"), py::arg("valid"), py::arg("tol_mm") = 12.0,
      py::arg("rel_tol") = 0.025, py::arg("min_count") = 3);

  // ---------- TemporalMedian ----------
  py::class_<TemporalMedianCore>(m, "TemporalMedian")
      .def(py::init([](int64_t window, double min_depth_m, double max_depth_m) {
             try {
               return TemporalMedianCore(window, min_depth_m, max_depth_m);
             } catch (const std::invalid_argument& e) {
               throw py::value_error(e.what());
             }
           }),
           py::arg("window"), py::arg("min_depth_m"), py::arg("max_depth_m"))
      .def("reset", &TemporalMedianCore::reset)
      .def_property_readonly("count", &TemporalMedianCore::count)
      .def(
          "push",
          [](TemporalMedianCore& self, const ArrF32& mm) {
            if (mm.ndim() != 2) throw py::value_error("mm must be 2-D");
            const int64_t h = mm.shape(0), w = mm.shape(1);
            std::pair<std::vector<float>, std::vector<bool>> res;
            try {
              py::gil_scoped_release release;
              res = self.push(mm.data(), h, w);
            } catch (const std::invalid_argument& e) {
              throw py::value_error(e.what());
            }
            return py::make_tuple(flatArray(res.first),
                                  boolArray1d(res.second));
          },
          py::arg("mm"));

  // ---------- backproject_pixels ----------
  m.def(
      "backproject_pixels",
      [](const ArrF64& vs, const ArrF64& us, const ArrF64& z_m,
         const ArrF64& k, const ArrF64& t_cam2base) {
        if (vs.ndim() != 1 || us.ndim() != 1 || z_m.ndim() != 1)
          throw py::value_error("vs/us/z_m must be 1-D");
        const int64_t n = vs.shape(0);
        if (us.shape(0) != n || z_m.shape(0) != n)
          throw py::value_error("length mismatch");
        const auto [k9, t16] = extractKT(k, t_cam2base);
        std::vector<double> out;
        {
          py::gil_scoped_release release;
          out = rebot::backprojectPixelsCore(vs.data(), us.data(), z_m.data(),
                                             n, k9, t16);
        }
        return flatArray(out);
      },
      py::arg("vs"), py::arg("us"), py::arg("z_m"), py::arg("k"),
      py::arg("t_cam2base"));

  // ---------- build_voxel_esdf_core ----------
  m.def(
      "build_voxel_esdf_core",
      [](const ArrF64& pts_fg_world, const ArrF32& pts_fg_rgb,
         const ArrF32& med_mm, const ArrF64& k, const ArrF64& t_corr,
         double voxel_size_m, std::pair<double, double> workspace_x_m,
         std::pair<double, double> workspace_y_m,
         std::pair<double, double> workspace_z_m, int64_t voxel_min_points,
         int64_t object_min_voxels, double esdf_slice_z_m, double eff_min_h,
         bool carve_rays) {
        if (pts_fg_world.ndim() != 2 || pts_fg_world.shape(1) != 3)
          throw py::value_error("pts_fg_world must have shape (N, 3)");
        const int64_t n_pts = pts_fg_world.shape(0);
        if (pts_fg_rgb.ndim() != 2 || pts_fg_rgb.shape(0) != n_pts ||
            pts_fg_rgb.shape(1) != 3)
          throw py::value_error(
              "pts_fg_rgb must have shape (N, 3) matching pts_fg_world");
        if (med_mm.ndim() != 2) throw py::value_error("med_mm must be 2-D");
        const int64_t h_img = med_mm.shape(0), w_img = med_mm.shape(1);
        const auto [k9, t16] = extractKT(k, t_corr);
        if (!std::isfinite(voxel_size_m) || voxel_size_m <= 0.0)
          throw py::value_error("voxel_size_m must be finite and > 0");
        validateBounds(workspace_x_m, "workspace_x_m");
        validateBounds(workspace_y_m, "workspace_y_m");
        validateBounds(workspace_z_m, "workspace_z_m");
        if (!std::isfinite(esdf_slice_z_m) || !std::isfinite(eff_min_h))
          throw py::value_error("esdf_slice_z_m and eff_min_h must be finite");
        const double nx_f =
            std::ceil((workspace_x_m.second - workspace_x_m.first) /
                      voxel_size_m);
        const double ny_f =
            std::ceil((workspace_y_m.second - workspace_y_m.first) /
                      voxel_size_m);
        const double nz_f =
            std::ceil((workspace_z_m.second - workspace_z_m.first) /
                      voxel_size_m);
        if (!std::isfinite(nx_f) || !std::isfinite(ny_f) ||
            !std::isfinite(nz_f) || nx_f > 4096.0 || ny_f > 4096.0 ||
            nz_f > 4096.0)
          throw py::value_error("voxel grid dimensions out of range");
        const int64_t nx = std::max<int64_t>(static_cast<int64_t>(nx_f), 1);
        const int64_t ny = std::max<int64_t>(static_cast<int64_t>(ny_f), 1);
        const int64_t nz = std::max<int64_t>(static_cast<int64_t>(nz_f), 1);
        if (nx * ny * nz > 64000000)
          throw py::value_error("voxel grid exceeds max capacity");

        rebot::VoxelEsdfOut o;
        {
          py::gil_scoped_release release;
          o = rebot::voxelEsdfCore(
              pts_fg_world.data(), pts_fg_rgb.data(), n_pts, med_mm.data(),
              h_img, w_img, k9, t16, voxel_size_m, workspace_x_m.first,
              workspace_x_m.second, workspace_y_m.first, workspace_y_m.second,
              workspace_z_m.first, workspace_z_m.second, voxel_min_points,
              object_min_voxels, esdf_slice_z_m, eff_min_h, carve_rays);
        }
        py::dict d;
        d["grid"] = flatArray(o.grid);
        d["occ"] = boolArray1d(o.occ);
        d["unk"] = boolArray1d(o.unk);
        d["esdf"] = flatArray(o.esdf);
        d["esdf_slice"] = flatArray(o.esdf_slice);
        d["esdf_slice_z_m"] = o.esdf_slice_z_m;
        d["occ_xyzrgb"] = flatArray(o.occ_xyzrgb);
        d["unk_xyz"] = flatArray(o.unk_xyz);
        d["fg_keep"] = boolArray1d(o.fg_keep);
        d["ix"] = flatArray(o.ix);
        d["iy"] = flatArray(o.iy);
        d["iz"] = flatArray(o.iz);
        return d;
      },
      py::arg("pts_fg_world"), py::arg("pts_fg_rgb"), py::arg("med_mm"),
      py::arg("k"), py::arg("t_corr"), py::arg("voxel_size_m"),
      py::arg("workspace_x_m"), py::arg("workspace_y_m"),
      py::arg("workspace_z_m"), py::arg("voxel_min_points"),
      py::arg("object_min_voxels"), py::arg("esdf_slice_z_m"),
      py::arg("eff_min_h"), py::arg("carve_rays"));

  // ---------- build_mesh_packed ----------
  m.def(
      "build_mesh_packed",
      [](const ArrU8& color_bgr, const ArrF32& depth_mm, const ArrF64& k,
         const ArrF64& t_corr, int64_t depth_stride, int64_t mesh_stride,
         double min_depth_m, double max_depth_m, double mesh_tear_mm,
         double mesh_tear_rel, std::pair<double, double> workspace_x_m,
         std::pair<double, double> workspace_y_m,
         std::pair<double, double> workspace_z_m,
         std::optional<ArrBool> self_mask, std::optional<ArrBool> valid_mask,
         bool edge_neighbor, double neighbor_tol_mm, double neighbor_rel_tol,
         int64_t neighbor_min_count, double eff_min_h_m, uint32_t seq) {
        if (depth_stride < 1 || mesh_stride < 1)
          throw py::value_error("depth_stride and mesh_stride must be >= 1");
        if (!std::isfinite(min_depth_m) || !std::isfinite(max_depth_m) ||
            max_depth_m <= min_depth_m)
          throw py::value_error("min_depth_m < max_depth_m must be finite");
        if (!std::isfinite(mesh_tear_mm) || mesh_tear_mm < 0.0 ||
            !std::isfinite(mesh_tear_rel) || mesh_tear_rel < 0.0 ||
            !std::isfinite(neighbor_tol_mm) || neighbor_tol_mm < 0.0 ||
            !std::isfinite(neighbor_rel_tol) || neighbor_rel_tol < 0.0 ||
            neighbor_min_count < 0 || !std::isfinite(eff_min_h_m))
          throw py::value_error(
              "mesh tolerances, neighbor_min_count, and eff_min_h_m must be "
              "finite non-negative");
        validateBounds(workspace_x_m, "workspace_x_m");
        validateBounds(workspace_y_m, "workspace_y_m");
        validateBounds(workspace_z_m, "workspace_z_m");
        if (depth_mm.ndim() != 2) throw py::value_error("depth_mm must be 2-D");
        const int64_t hi = depth_mm.shape(0), wi = depth_mm.shape(1);
        bool bgr_ok = false;
        const uint8_t* bgr = nullptr;
        if (color_bgr.ndim() == 3 && color_bgr.shape(0) == hi &&
            color_bgr.shape(1) == wi && color_bgr.shape(2) == 3) {
          bgr_ok = true;
          bgr = color_bgr.data();
        }
        const auto [k9, t16] = extractKT(k, t_corr);
        const bool* sm = nullptr;
        int64_t sm_h = 0, sm_w = 0;
        if (self_mask.has_value()) {
          if (self_mask->ndim() != 2)
            throw py::value_error("self_mask must be 2-D");
          sm_h = self_mask->shape(0);
          sm_w = self_mask->shape(1);
          sm = self_mask->data();
        }
        const bool* vm = nullptr;
        int64_t vm_h = 0, vm_w = 0;
        if (valid_mask.has_value()) {
          if (valid_mask->ndim() != 2)
            throw py::value_error("valid_mask must be 2-D");
          vm_h = valid_mask->shape(0);
          vm_w = valid_mask->shape(1);
          vm = valid_mask->data();
        }
        rebot::MeshOut out;
        {
          py::gil_scoped_release release;
          out = rebot::meshCore(depth_mm.data(), hi, wi, bgr, bgr_ok, k9, t16,
                                depth_stride, mesh_stride, min_depth_m,
                                max_depth_m, mesh_tear_mm, mesh_tear_rel,
                                workspace_x_m.first, workspace_x_m.second,
                                workspace_y_m.first, workspace_y_m.second,
                                workspace_z_m.first, workspace_z_m.second, sm,
                                sm_h, sm_w, vm, vm_h, vm_w, edge_neighbor,
                                neighbor_tol_mm, neighbor_rel_tol,
                                neighbor_min_count, eff_min_h_m, seq);
        }
        py::dict d;
        if (out.empty_reason) {
          d["n_verts"] = 0;
          d["n_tris"] = 0;
          d["build_ms"] = 0.0;
          d["reason"] = "empty depth";
        } else {
          d["n_verts"] = out.n_verts;
          d["n_tris"] = out.n_tris;
          d["n_indices"] = out.n_idx;
          d["mesh_hw"] = std::vector<int64_t>{out.hm, out.wm};
          d["input_hw"] = std::vector<int64_t>{out.hi, out.wi};
          d["mesh_stride"] = out.ms;
          d["depth_stride"] = out.ds;
          d["eff_min_h_m"] = eff_min_h_m;
          d["height_top_m"] = 0.18;
          d["build_ms"] = out.build_ms;
        }
        return py::make_tuple(py::bytes(
                                  reinterpret_cast<const char*>(out.packet.data()),
                                  out.packet.size()),
                              d);
      },
      py::arg("color_bgr"), py::arg("depth_mm"), py::arg("k"),
      py::arg("t_corr"), py::arg("depth_stride"), py::arg("mesh_stride"),
      py::arg("min_depth_m"), py::arg("max_depth_m"), py::arg("mesh_tear_mm"),
      py::arg("mesh_tear_rel"), py::arg("workspace_x_m"),
      py::arg("workspace_y_m"), py::arg("workspace_z_m"), py::arg("self_mask"),
      py::arg("valid_mask"), py::arg("edge_neighbor"),
      py::arg("neighbor_tol_mm"), py::arg("neighbor_rel_tol"),
      py::arg("neighbor_min_count"), py::arg("eff_min_h_m"), py::arg("seq"));

  // ---------- build_planning_tristate_grid_core ----------
  m.def(
      "build_planning_tristate_grid_core",
      [](const ArrF64& depth_mm, const ArrF64& k, const ArrF64& t_cb,
         std::pair<double, double> ws_x, std::pair<double, double> ws_y,
         std::pair<double, double> ws_z, double voxel_size_m,
         double inflation_m, double min_depth_m, double max_depth_m,
         std::optional<ArrBool> self_mask) {
        if (depth_mm.ndim() != 2)
          throw py::value_error("depth_mm must be non-empty");
        const int64_t h = depth_mm.shape(0), w = depth_mm.shape(1);
        if (h == 0 || w == 0) throw py::value_error("depth_mm must be non-empty");
        const int64_t n_px = h * w;
        std::vector<double> dm_m(static_cast<size_t>(n_px));
        for (int64_t i = 0; i < n_px; ++i) dm_m[i] = depth_mm.data()[i] * 0.001;
        const auto [k9, t16] = extractKT(k, t_cb);
        validateBounds(ws_x, "workspace_x_m");
        validateBounds(ws_y, "workspace_y_m");
        validateBounds(ws_z, "workspace_z_m");
        if (!std::isfinite(voxel_size_m) || voxel_size_m <= 0.0)
          throw py::value_error("voxel_size_m must be finite and > 0");
        if (!std::isfinite(inflation_m) || inflation_m < 0.0)
          throw py::value_error("inflation_m must be finite and >= 0");
        if (!std::isfinite(min_depth_m) || !std::isfinite(max_depth_m) ||
            !(min_depth_m > 0.0 && max_depth_m > min_depth_m))
          throw py::value_error(
              "min_depth_m/max_depth_m must satisfy 0 < min < max");
        const bool* sm = nullptr;
        if (self_mask.has_value()) {
          if (self_mask->ndim() != 2 || self_mask->shape(0) != h ||
              self_mask->shape(1) != w)
            throw py::value_error("self_mask shape must match depth_mm");
          sm = self_mask->data();
        }
        rebot::TriStateBuildOut o;
        {
          py::gil_scoped_release release;
          o = rebot::buildTriStateCore(dm_m.data(), h, w, k9, t16, ws_x.first,
                                       ws_x.second, ws_y.first, ws_y.second,
                                       ws_z.first, ws_z.second, voxel_size_m,
                                       inflation_m, min_depth_m, max_depth_m,
                                       sm);
        }
        py::dict stats;
        stats["voxels"] = o.counts[0];
        stats["unknown_unseen"] = o.counts[1];
        stats["free"] = o.counts[2];
        stats["occ"] = o.counts[3];
        stats["occ_raw"] = o.counts[4];
        stats["unknown_shadow"] = o.counts[5];
        stats["valid_depth_px"] = o.counts[6];
        stats["self_mask_px"] = o.counts[7];
        stats["depth_all_zero"] = o.counts[8] != 0;
        py::dict d;
        d["grid"] = flatArray(o.state);
        d["occ_raw"] = boolArray1d(o.occ_raw);
        d["shape"] = std::vector<int64_t>{o.nx, o.ny, o.nz};
        d["origin_m"] =
            std::vector<double>{o.origin[0], o.origin[1], o.origin[2]};
        d["stats"] = stats;
        return d;
      },
      py::arg("depth_mm"), py::arg("k"), py::arg("t_cb"), py::arg("ws_x"),
      py::arg("ws_y"), py::arg("ws_z"), py::arg("voxel_size_m"),
      py::arg("inflation_m"), py::arg("min_depth_m"), py::arg("max_depth_m"),
      py::arg("self_mask") = py::none());

  // ---------- obb_grid_counts_batch ----------
  m.def(
      "obb_grid_counts_batch",
      [](const ArrU8& grid, std::tuple<double, double, double> origin_m,
         double voxel_size_m, const ArrF64& r_mats, const ArrF64& centers,
         const ArrF64& sizes) {
        if (!std::isfinite(voxel_size_m) || voxel_size_m <= 0.0)
          throw py::value_error("voxel_size_m must be finite and > 0");
        validateVec3(origin_m, "origin_m");
        if (grid.ndim() != 3)
          throw py::value_error("grid must be non-empty");
        const int64_t nx = grid.shape(0), ny = grid.shape(1),
                      nz = grid.shape(2);
        if (nx == 0 || ny == 0 || nz == 0)
          throw py::value_error("grid must be non-empty");
        if (r_mats.ndim() != 3 || r_mats.shape(1) != 3 || r_mats.shape(2) != 3)
          throw py::value_error(
              "r_mats (N,3,3), centers (N,3), sizes (N,3) shape mismatch");
        const int64_t n = r_mats.shape(0);
        if (centers.ndim() != 2 || centers.shape(0) != n ||
            centers.shape(1) != 3 || sizes.ndim() != 2 ||
            sizes.shape(0) != n || sizes.shape(1) != 3)
          throw py::value_error(
              "r_mats (N,3,3), centers (N,3), sizes (N,3) shape mismatch");
        const double origin[3] = {std::get<0>(origin_m), std::get<1>(origin_m),
                                  std::get<2>(origin_m)};
        std::vector<int64_t> rows(static_cast<size_t>(n) * 6);
        {
          py::gil_scoped_release release;
          rebot::parallel_for(n, 1, [&](int64_t i) {
            double rm[9];
            std::memcpy(rm, r_mats.data() + i * 9, 9 * sizeof(double));
            const double ctr[3] = {centers.data()[i * 3],
                                   centers.data()[i * 3 + 1],
                                   centers.data()[i * 3 + 2]};
            const double sz[3] = {sizes.data()[i * 3], sizes.data()[i * 3 + 1],
                                  sizes.data()[i * 3 + 2]};
            const auto c = rebot::obbSingleCounts(grid.data(), nx, ny, nz,
                                                  origin, voxel_size_m, rm,
                                                  ctr, sz);
            for (int col = 0; col < 6; ++col) rows[i * 6 + col] = c[col];
          });
        }
        return flatArray2d(rows, n, 6);
      },
      py::arg("grid"), py::arg("origin_m"), py::arg("voxel_size_m"),
      py::arg("r_mats"), py::arg("centers"), py::arg("sizes"));

  // ---------- obb_grid_counts_batch_exempt ----------
  // Sibling of obb_grid_counts_batch (task book 20261208-03b T1): identical
  // per-OBB tri-state counting plus the EnvFieldView target-exempt divert —
  // OCC/SHADOW voxels whose centres fall inside the exempt OBB (+pad) are
  // reported in the extra occ_exempted column instead of occ/shadow.
  m.def(
      "obb_grid_counts_batch_exempt",
      [](const ArrU8& grid, std::tuple<double, double, double> origin_m,
         double voxel_size_m, const ArrF64& r_mats, const ArrF64& centers,
         const ArrF64& sizes, const ArrF64& exempt_r,
         std::tuple<double, double, double> exempt_center,
         std::tuple<double, double, double> exempt_size,
         double exempt_pad_m) {
        if (!std::isfinite(voxel_size_m) || voxel_size_m <= 0.0)
          throw py::value_error("voxel_size_m must be finite and > 0");
        validateVec3(origin_m, "origin_m");
        if (grid.ndim() != 3)
          throw py::value_error("grid must be non-empty");
        const int64_t nx = grid.shape(0), ny = grid.shape(1),
                      nz = grid.shape(2);
        if (nx == 0 || ny == 0 || nz == 0)
          throw py::value_error("grid must be non-empty");
        if (r_mats.ndim() != 3 || r_mats.shape(1) != 3 || r_mats.shape(2) != 3)
          throw py::value_error(
              "r_mats (N,3,3), centers (N,3), sizes (N,3) shape mismatch");
        const int64_t n = r_mats.shape(0);
        if (centers.ndim() != 2 || centers.shape(0) != n ||
            centers.shape(1) != 3 || sizes.ndim() != 2 ||
            sizes.shape(0) != n || sizes.shape(1) != 3)
          throw py::value_error(
              "r_mats (N,3,3), centers (N,3), sizes (N,3) shape mismatch");
        if (exempt_r.ndim() != 2 || exempt_r.shape(0) != 3 ||
            exempt_r.shape(1) != 3)
          throw py::value_error("exempt_r must have shape (3, 3)");
        Eigen::Matrix3d er;
        for (int r = 0; r < 3; ++r)
          for (int c = 0; c < 3; ++c)
            er(r, c) = exempt_r.data()[r * 3 + c];
        if (!er.allFinite())
          throw py::value_error("exempt_r must be finite");
        if ((er.transpose() * er - Eigen::Matrix3d::Identity())
                .cwiseAbs()
                .maxCoeff() > 1e-6)
          throw py::value_error("exempt_r must be orthonormal");
        validateVec3(exempt_center, "exempt_center");
        validateVec3(exempt_size, "exempt_size");
        if (std::get<0>(exempt_size) <= 0.0 || std::get<1>(exempt_size) <= 0.0 ||
            std::get<2>(exempt_size) <= 0.0)
          throw py::value_error("exempt_size must be > 0 on all axes");
        if (!std::isfinite(exempt_pad_m) || exempt_pad_m < 0.0)
          throw py::value_error("exempt_pad_m must be finite and >= 0");
        rebot::EnvFieldView env;
        env.tristate.data = grid.data();
        env.tristate.origin_m = Eigen::Vector3d(std::get<0>(origin_m),
                                                std::get<1>(origin_m),
                                                std::get<2>(origin_m));
        env.tristate.nx = static_cast<int>(nx);
        env.tristate.ny = static_cast<int>(ny);
        env.tristate.nz = static_cast<int>(nz);
        env.tristate.voxel_size_m = voxel_size_m;
        env.has_target_exempt = true;
        env.target_exempt_obb.R = er;
        env.target_exempt_obb.center = Eigen::Vector3d(
            std::get<0>(exempt_center), std::get<1>(exempt_center),
            std::get<2>(exempt_center));
        env.target_exempt_obb.size_m = Eigen::Vector3d(
            std::get<0>(exempt_size), std::get<1>(exempt_size),
            std::get<2>(exempt_size));
        env.target_exempt_pad_m = exempt_pad_m;
        std::vector<int64_t> rows(static_cast<size_t>(n) * 7);
        {
          py::gil_scoped_release release;
          rebot::parallel_for(n, 1, [&](int64_t i) {
            Eigen::Matrix3d rm;
            for (int r = 0; r < 3; ++r)
              for (int c = 0; c < 3; ++c)
                rm(r, c) = r_mats.data()[i * 9 + r * 3 + c];
            const Eigen::Vector3d ctr(centers.data()[i * 3],
                                      centers.data()[i * 3 + 1],
                                      centers.data()[i * 3 + 2]);
            const Eigen::Vector3d sz(sizes.data()[i * 3],
                                     sizes.data()[i * 3 + 1],
                                     sizes.data()[i * 3 + 2]);
            const auto c = env.countObbVoxels(rm, ctr, sz, true);
            const int64_t vals[7] = {c.free, c.occ, c.shadow, c.unseen,
                                     c.out, c.intersecting, c.occ_exempted};
            for (int col = 0; col < 7; ++col) rows[i * 7 + col] = vals[col];
          });
        }
        return flatArray2d(rows, n, 7);
      },
      py::arg("grid"), py::arg("origin_m"), py::arg("voxel_size_m"),
      py::arg("r_mats"), py::arg("centers"), py::arg("sizes"),
      py::arg("exempt_r"), py::arg("exempt_center"), py::arg("exempt_size"),
      py::arg("exempt_pad_m") = 0.012);

  // ---------- occ_connected_components_stats_core ----------
  m.def(
      "occ_connected_components_stats_core",
      [](const ArrBool& occ, int64_t min_voxels) {
        if (occ.ndim() != 3)
          throw py::value_error("occ must be non-empty");
        const int64_t nx = occ.shape(0), ny = occ.shape(1), nz = occ.shape(2);
        if (nx == 0 || ny == 0 || nz == 0)
          throw py::value_error("occ must be non-empty");
        rebot::OccCcOut o;
        {
          py::gil_scoped_release release;
          o = rebot::occConnectedComponentsStatsCore(occ.data(), nx, ny, nz,
                                                     min_voxels);
        }
        py::dict d;
        d["labels"] = flatArray2d(o.labels, nx, ny);
        d["n_voxels"] = flatArray(o.n_voxels);
        const int64_t nb = static_cast<int64_t>(o.n_voxels.size());
        d["bounds_ixyz"] = flatArray2d(o.bounds_ixyz, nb, 6);
        return d;
      },
      py::arg("occ"), py::arg("min_voxels"));

  // ---------- PersistentWorldMapCore ----------
  py::class_<PersistentWorldMapCore>(m, "PersistentWorldMapCore")
      .def(py::init([](std::pair<double, double> ws_x,
                       std::pair<double, double> ws_y,
                       std::pair<double, double> ws_z, double voxel_size_m,
                       double min_depth_m, double max_depth_m, int64_t l_occ,
                       int64_t l_free, int64_t l_min, int64_t l_max,
                       int64_t occ_thresh, int64_t free_thresh,
                       double no_carve_band_m, double still_qd_rad_s,
                       double skip_qd_rad_s, double moving_weight_scale,
                       double inflation_m, double memory_tint_scale,
                       int64_t max_render_voxels) {
             validateBounds(ws_x, "workspace_x_m");
             validateBounds(ws_y, "workspace_y_m");
             validateBounds(ws_z, "workspace_z_m");
             try {
               return PersistentWorldMapCore(
                   ws_x.first, ws_x.second, ws_y.first, ws_y.second, ws_z.first,
                   ws_z.second, voxel_size_m, min_depth_m, max_depth_m, l_occ,
                   l_free, l_min, l_max, occ_thresh, free_thresh,
                   no_carve_band_m, still_qd_rad_s, skip_qd_rad_s,
                   moving_weight_scale, inflation_m, memory_tint_scale,
                   max_render_voxels);
             } catch (const std::invalid_argument& e) {
               throw py::value_error(e.what());
             }
           }),
           py::arg("ws_x"), py::arg("ws_y"), py::arg("ws_z"),
           py::arg("voxel_size_m") = 0.008, py::arg("min_depth_m") = 0.14,
           py::arg("max_depth_m") = 0.95, py::arg("l_occ") = 24,
           py::arg("l_free") = 18, py::arg("l_min") = -100,
           py::arg("l_max") = 100, py::arg("occ_thresh") = 20,
           py::arg("free_thresh") = -15, py::arg("no_carve_band_m") = 0.016,
           py::arg("still_qd_rad_s") = 0.04, py::arg("skip_qd_rad_s") = 0.80,
           py::arg("moving_weight_scale") = 0.35,
           py::arg("inflation_m") = 0.014,
           py::arg("memory_tint_scale") = 0.55,
           py::arg("max_render_voxels") = 24000)
      .def(
          "integrate_frame",
          [](PersistentWorldMapCore& self, const ArrF64& depth_mm,
             std::optional<ArrU8> color_bgr, const ArrF64& k,
             const ArrF64& t_cam2base_raw, std::optional<ArrBool> self_mask,
             py::object max_qd_rad_s_obj) {
            if (depth_mm.ndim() != 2)
              throw py::value_error("depth_mm must be non-empty");
            const int64_t h = depth_mm.shape(0), w = depth_mm.shape(1);
            if (h == 0 || w == 0)
              throw py::value_error("depth_mm must be non-empty");
            const int64_t n_px = h * w;
            std::vector<double> dm_m(static_cast<size_t>(n_px));
            for (int64_t i = 0; i < n_px; ++i)
              dm_m[i] = depth_mm.data()[i] * 0.001;
            const auto [k9, t16] = extractKT(k, t_cam2base_raw);
            const uint8_t* bgr = nullptr;
            if (color_bgr.has_value()) {
              if (color_bgr->ndim() != 3 || color_bgr->shape(0) != h ||
                  color_bgr->shape(1) != w || color_bgr->shape(2) != 3)
                throw py::value_error(
                    "color_bgr shape must match depth_mm (H, W, 3)");
              bgr = color_bgr->data();
            }
            const bool* sm = nullptr;
            if (self_mask.has_value()) {
              if (self_mask->ndim() != 2 || self_mask->shape(0) != h ||
                  self_mask->shape(1) != w)
                throw py::value_error("self_mask shape must match depth_mm");
              sm = self_mask->data();
            }
            double qd = std::numeric_limits<double>::quiet_NaN();
            if (!max_qd_rad_s_obj.is_none())
              qd = py::cast<double>(max_qd_rad_s_obj);
            PersistentWorldMapCore::IntegrateOut res;
            {
              py::gil_scoped_release release;
              res = self.integrateFrame(dm_m.data(), bgr, h, w, k9, t16, sm,
                                        qd);
            }
            py::dict d;
            d["mode"] = res.mode;
            d["weight"] = res.weight;
            d["seq"] = res.seq;
            d["n_occ_cells"] = res.n_occ;
            d["n_free_cells"] = res.n_free;
            d["n_skipped_fast"] = res.n_skipped_fast;
            d["integrate_ms"] = res.integrate_ms;
            return d;
          },
          py::arg("depth_mm"), py::arg("color_bgr"), py::arg("k"),
          py::arg("t_cam2base_raw"), py::arg("self_mask") = py::none(),
          py::arg("max_qd_rad_s") = py::none())
      .def(
          "carve_obb",
          [](PersistentWorldMapCore& self, const ArrF64& r_mat,
             std::tuple<double, double, double> center,
             std::tuple<double, double, double> size_m) {
            if (r_mat.ndim() != 2 || r_mat.shape(0) != 3 || r_mat.shape(1) != 3)
              throw py::value_error("r_mat must have shape (3, 3)");
            validateVec3(center, "center");
            validateVec3(size_m, "size_m");
            double r9[9];
            std::memcpy(r9, r_mat.data(), 9 * sizeof(double));
            const double ctr[3] = {std::get<0>(center), std::get<1>(center),
                                   std::get<2>(center)};
            const double sz[3] = {std::get<0>(size_m), std::get<1>(size_m),
                                  std::get<2>(size_m)};
            py::gil_scoped_release release;
            self.carveObb(r9, ctr, sz);
          },
          py::arg("r_mat"), py::arg("center"), py::arg("size_m"))
      .def(
          "stamp_obb",
          [](PersistentWorldMapCore& self, const ArrF64& r_mat,
             std::tuple<double, double, double> center,
             std::tuple<double, double, double> size_m,
             std::tuple<uint8_t, uint8_t, uint8_t> rgb) {
            if (r_mat.ndim() != 2 || r_mat.shape(0) != 3 || r_mat.shape(1) != 3)
              throw py::value_error("r_mat must have shape (3, 3)");
            validateVec3(center, "center");
            validateVec3(size_m, "size_m");
            double r9[9];
            std::memcpy(r9, r_mat.data(), 9 * sizeof(double));
            const double ctr[3] = {std::get<0>(center), std::get<1>(center),
                                   std::get<2>(center)};
            const double sz[3] = {std::get<0>(size_m), std::get<1>(size_m),
                                  std::get<2>(size_m)};
            py::gil_scoped_release release;
            self.stampObb(r9, ctr, sz, std::get<0>(rgb), std::get<1>(rgb),
                          std::get<2>(rgb));
          },
          py::arg("r_mat"), py::arg("center"), py::arg("size_m"),
          py::arg("rgb") = std::make_tuple<uint8_t>(220, 140, 40))
      .def(
          "mark_stale_box",
          [](PersistentWorldMapCore& self,
             std::tuple<double, double, double> lo_xyz,
             std::tuple<double, double, double> hi_xyz) {
            validateVec3(lo_xyz, "lo_xyz");
            validateVec3(hi_xyz, "hi_xyz");
            const double lo[3] = {std::get<0>(lo_xyz), std::get<1>(lo_xyz),
                                  std::get<2>(lo_xyz)};
            const double hi[3] = {std::get<0>(hi_xyz), std::get<1>(hi_xyz),
                                  std::get<2>(hi_xyz)};
            py::gil_scoped_release release;
            return self.markStaleBox(lo, hi);
          },
          py::arg("lo_xyz"), py::arg("hi_xyz"))
      .def(
          "query_obb_batch",
          [](PersistentWorldMapCore& self, const ArrF64& r_mats,
             const ArrF64& centers, const ArrF64& sizes, bool use_inflated) {
            if (r_mats.ndim() != 3 || r_mats.shape(1) != 3 ||
                r_mats.shape(2) != 3)
              throw py::value_error(
                  "r_mats (N,3,3), centers (N,3), sizes (N,3) shape mismatch");
            const int64_t n = r_mats.shape(0);
            if (centers.ndim() != 2 || centers.shape(0) != n ||
                centers.shape(1) != 3 || sizes.ndim() != 2 ||
                sizes.shape(0) != n || sizes.shape(1) != 3)
              throw py::value_error(
                  "r_mats (N,3,3), centers (N,3), sizes (N,3) shape mismatch");
            std::vector<int64_t> rows;
            {
              py::gil_scoped_release release;
              rows = self.queryObbBatch(r_mats.data(), centers.data(),
                                        sizes.data(), n, use_inflated);
            }
            return flatArray2d(rows, n, 6);
          },
          py::arg("r_mats"), py::arg("centers"), py::arg("sizes"),
          py::arg("use_inflated") = true)
      .def(
          "export_display",
          [](PersistentWorldMapCore& self, double esdf_slice_z_m,
             std::optional<ArrF64> t_level, double min_height_m) {
            if (!std::isfinite(esdf_slice_z_m) ||
                !std::isfinite(min_height_m))
              throw py::value_error(
                  "esdf_slice_z_m and min_height_m must be finite");
            std::array<double, 16> tl{};
            const double* tl_ptr = nullptr;
            if (t_level.has_value()) {
              if (t_level->ndim() != 2 || t_level->shape(0) != 4 ||
                  t_level->shape(1) != 4)
                throw py::value_error("t_level must have shape (4, 4)");
              std::memcpy(tl.data(), t_level->data(), 16 * sizeof(double));
              for (double v : tl)
                if (!std::isfinite(v))
                  throw py::value_error("t_level must be finite");
              tl_ptr = tl.data();
            }
            PersistentWorldMapCore::DisplayOut o;
            {
              py::gil_scoped_release release;
              o = self.exportDisplay(esdf_slice_z_m, tl_ptr, min_height_m);
            }
            py::dict d;
            const int64_t n_occ =
                static_cast<int64_t>(o.occ_xyzrgb.size()) / 6;
            const int64_t n_unk = static_cast<int64_t>(o.unk_xyz.size()) / 3;
            d["occ_xyzrgb"] = flatArray2d(o.occ_xyzrgb, n_occ, 6);
            d["unk_xyz"] = flatArray2d(o.unk_xyz, n_unk, 3);
            d["esdf_slice"] = flatArray2d(o.esdf_slice, self.nx(), self.ny());
            d["esdf_slice_z_m"] = o.slice_z_m;
            return d;
          },
          py::arg("esdf_slice_z_m") = 0.060, py::arg("t_level") = py::none(),
          py::arg("min_height_m") = 0.009)
      .def("reset", &PersistentWorldMapCore::reset)
      .def(
          "stats",
          [](const PersistentWorldMapCore& self) {
            int64_t unseen, free, occ, shadow, stale;
            self.stateCounts(unseen, free, occ, shadow, stale);
            py::dict d;
            d["backend"] = "cpp";
            d["seq"] = self.seq();
            d["shape"] = std::vector<int64_t>{self.nx(), self.ny(), self.nz()};
            d["voxels"] = self.nx() * self.ny() * self.nz();
            d["unseen"] = unseen;
            d["free"] = free;
            d["occ"] = occ;
            d["shadow"] = shadow;
            d["stale"] = stale;
            d["n_skipped_fast"] = self.nSkippedFast();
            d["dirty_edt"] = self.dirtyEdt();
            d["last_integrate_ms"] = self.lastIntegrateMs();
            d["last_edt_ms"] = self.lastEdtMs();
            return d;
          })
      .def(
          "snapshot_arrays",
          [](const PersistentWorldMapCore& self) {
            py::dict d;
            d["log_odds"] = flatArray(self.logOdds());
            d["state"] = flatArray(self.state());
            d["last_seen_seq"] = flatArray(self.lastSeenSeq());
            d["shape"] = std::vector<int64_t>{self.nx(), self.ny(), self.nz()};
            return d;
          });
}
