// [领域: bindings] L1 3D 放置栅格/容器口沿/ICP/NBV 的 pybind11 绑定（无 Pinocchio/RT 依赖）。
// rebot cpp_core — geometry 3D kernel bindings (task book 20261208-03a T3).
// Exact ports of the retired rust_core PyO3 contracts (place_grid.rs /
// container_rim.rs / scene3d.rs ICP/NBV/nn_stats): same parameter names,
// order, defaults, validation messages and dict keys.
#include <cmath>
#include <cstring>
#include <tuple>
#include <vector>

#include "bindings/bindings_common.hpp"
#include "perception/geometry_3d_core.hpp"
#include "common/thread_pool.hpp"

namespace rebot_geometry3d {
namespace {

using ArrF32 = py::array_t<float, py::array::c_style | py::array::forcecast>;
using ArrF64 = py::array_t<double, py::array::c_style | py::array::forcecast>;
using ArrBool = py::array_t<bool, py::array::c_style | py::array::forcecast>;
using ArrU8 = py::array_t<uint8_t, py::array::c_style | py::array::forcecast>;
using ArrI64 = py::array_t<int64_t, py::array::c_style | py::array::forcecast>;

void requireFinite(double v, const char* msg) {
  if (!std::isfinite(v)) throw py::value_error(msg);
}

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

template <typename T>
py::array_t<T> flatArray(const std::vector<T>& v) {
  py::array_t<T> out(static_cast<py::ssize_t>(v.size()));
  if (!v.empty()) std::memcpy(out.mutable_data(), v.data(), v.size() * sizeof(T));
  return out;
}

template <typename T>
py::array_t<T> flatArray2d(const std::vector<T>& v, int64_t rows, int64_t cols) {
  py::array_t<T> out(std::vector<py::ssize_t>{rows, cols});
  if (!v.empty()) std::memcpy(out.mutable_data(), v.data(), v.size() * sizeof(T));
  return out;
}

py::array_t<bool> boolArray1d(const std::vector<uint8_t>& v) {
  py::array_t<bool> out(static_cast<py::ssize_t>(v.size()));
  auto m = out.mutable_data();
  for (size_t i = 0; i < v.size(); ++i) m[i] = v[i] != 0;
  return out;
}

py::dict rimOutcomeToDict(const rebot::RimOutcome& o) {
  py::dict d;
  d["ok"] = o.ok;
  d["reason"] = o.reason;
  d["center_xy_m"] = py::make_tuple(o.center_x, o.center_y);
  d["radius_m"] = o.radius;
  d["z_rim_m"] = o.z_rim;
  d["inlier_count"] = o.inlier_count;
  d["arc_span_deg"] = o.arc_span_deg;
  d["residual_mad_m"] = o.residual_mad;
  d["cavity_high_frac"] = o.cavity_high_frac;
  d["cavity_fill_warn"] = o.cavity_fill_warn;
  return d;
}

}  // namespace
}  // namespace rebot_geometry3d

void register_geometry3d(py::module_& m) {
  using namespace rebot_geometry3d;

  // ---------- place_grid_build ----------
  m.def(
      "place_grid_build",
      [](const ArrI64& us, const ArrI64& vs_px, const ArrF64& z_m,
         const ArrF64& k, const ArrF64& t_cb,
         std::pair<double, double> center_xy, double zone_yaw_rad,
         std::optional<std::pair<double, double>> zone_half_xy,
         double zone_radius_m, double roi_radius_m,
         std::pair<double, double> len_0, std::pair<double, double> open_0,
         int64_t nu, int64_t nv, double res, double rx, double ry,
         double cell_height_quantile, double z0_quantile,
         double self_occlusion_depth_m) {
        if (us.ndim() != 1 || vs_px.ndim() != 1 || z_m.ndim() != 1)
          throw py::value_error("us/vs/z_m must be 1-D");
        const int64_t n = us.shape(0);
        if (vs_px.shape(0) != n || z_m.shape(0) != n)
          throw py::value_error("length mismatch");
        const auto [k9, t16] = extractKT(k, t_cb);
        if (nu <= 0 || nv <= 0)
          throw py::value_error("nu and nv must be >= 1");
        if (nu > 10000000 / nv)
          throw py::value_error("grid size overflow");
        if (!std::isfinite(res) || res <= 0.0 || !std::isfinite(rx) ||
            rx <= 0.0 || !std::isfinite(ry) || ry <= 0.0)
          throw py::value_error("res, rx, and ry must be finite and > 0");
        if (!std::isfinite(roi_radius_m) || roi_radius_m <= 0.0 ||
            !std::isfinite(zone_radius_m) || !std::isfinite(zone_yaw_rad) ||
            !std::isfinite(self_occlusion_depth_m) ||
            !std::isfinite(center_xy.first) ||
            !std::isfinite(center_xy.second) || !std::isfinite(len_0.first) ||
            !std::isfinite(len_0.second) || !std::isfinite(open_0.first) ||
            !std::isfinite(open_0.second))
          throw py::value_error(
              "place_grid_build geometric parameters must be finite");
        const bool has_half = zone_half_xy.has_value();
        double zhx = 0.0, zhy = 0.0;
        if (has_half) {
          zhx = zone_half_xy->first;
          zhy = zone_half_xy->second;
          if (!std::isfinite(zhx) || zhx <= 0.0 || !std::isfinite(zhy) ||
              zhy <= 0.0)
            throw py::value_error("zone_half_xy must be finite and > 0");
        }
        if (!std::isfinite(cell_height_quantile) ||
            cell_height_quantile < 0.0 || cell_height_quantile > 1.0)
          throw py::value_error(
              "cell_height_quantile must be finite and in [0, 1]");
        if (!std::isfinite(z0_quantile) || z0_quantile < 0.0 || z0_quantile > 1.0)
          throw py::value_error("z0_quantile must be finite and in [0, 1]");
        rebot::PlaceGridBuildOut o;
        {
          py::gil_scoped_release release;
          o = rebot::placeGridBuild(
              us.data(), vs_px.data(), z_m.data(), n, k9, t16, center_xy.first,
              center_xy.second, zone_yaw_rad, has_half, zhx, zhy,
              zone_radius_m, roi_radius_m, len_0.first, len_0.second,
              open_0.first, open_0.second, nu, nv, res, rx, ry,
              cell_height_quantile, z0_quantile, self_occlusion_depth_m);
        }
        py::dict d;
        d["H"] = flatArray(o.h);
        d["counts"] = flatArray(o.counts);
        d["inside"] = boolArray1d(o.inside);
        d["known_raw"] = boolArray1d(o.known_raw);
        d["XY"] = flatArray(o.xy);
        d["uu"] = flatArray(o.uu);
        d["vv"] = flatArray(o.vv);
        d["nu"] = nu;
        d["nv"] = nv;
        d["roi_count"] = o.roi_count;
        d["pts_base_count"] = o.pts_base_count;
        d["inside_idx_count"] = o.inside_idx_count;
        d["denom"] = o.denom;
        d["coverage"] = o.coverage;
        return d;
      },
      py::arg("us"), py::arg("vs"), py::arg("z_m"), py::arg("k"),
      py::arg("t_cb"), py::arg("center_xy"), py::arg("zone_yaw_rad"),
      py::arg("zone_half_xy"), py::arg("zone_radius_m"), py::arg("roi_radius_m"),
      py::arg("len_0"), py::arg("open_0"), py::arg("nu"), py::arg("nv"),
      py::arg("res"), py::arg("rx"), py::arg("ry"),
      py::arg("cell_height_quantile"), py::arg("z0_quantile"),
      py::arg("self_occlusion_depth_m"));

  // ---------- place_grid_finish ----------
  m.def(
      "place_grid_finish",
      [](const ArrF64& h, const ArrBool& known, const ArrBool& inside,
         const ArrF64& z_plane, int64_t nu, int64_t nv,
         double obstacle_height_m) {
        if (nu <= 0 || nv <= 0)
          throw py::value_error("nu and nv must be >= 1");
        if (!std::isfinite(obstacle_height_m) || obstacle_height_m < 0.0)
          throw py::value_error("obstacle_height_m must be finite and >= 0");
        const int64_t ncell = nu * nv;
        if (h.ndim() != 1 || h.shape(0) != ncell || known.ndim() != 1 ||
            known.shape(0) != ncell || inside.ndim() != 1 ||
            inside.shape(0) != ncell || z_plane.ndim() != 1 ||
            z_plane.shape(0) != ncell)
          throw py::value_error("grid size mismatch");
        rebot::PlaceGridFinishOut o;
        {
          py::gil_scoped_release release;
          o = rebot::placeGridFinish(h.data(), known.data(), inside.data(),
                                     z_plane.data(), nu, nv,
                                     obstacle_height_m);
        }
        py::dict d;
        d["h_res_smooth"] = flatArray(o.h_res_smooth);
        d["obstacle"] = boolArray1d(o.obstacle);
        d["blocked_strict"] = flatArray(o.blocked_strict);
        d["obstacle_only"] = flatArray(o.obstacle_only);
        d["occupied_frac"] = o.occupied_frac;
        return d;
      },
      py::arg("h"), py::arg("known"), py::arg("inside"), py::arg("z_plane"),
      py::arg("nu"), py::arg("nv"), py::arg("obstacle_height_m"));

  // ---------- place_evaluate_yaws_batch ----------
  m.def(
      "place_evaluate_yaws_batch",
      [](const ArrBool& inside, const ArrF32& blocked_strict,
         const ArrF32& obstacle_only, const ArrF64& h_res_smooth,
         const ArrF64& xy, const ArrF32& strict_masks, const ArrF32& soft_masks,
         double flat_thr, std::pair<double, double> pref_xy,
         std::pair<double, double> center_xy,
         std::tuple<double, double, double> plane_n, double plane_d) {
        if (inside.ndim() != 2)
          throw py::value_error("inside must be non-empty");
        const int64_t nv = inside.shape(0), nu = inside.shape(1);
        if (nv == 0 || nu == 0) throw py::value_error("inside must be non-empty");
        auto check2d = [&](const char* name, int64_t nd, int64_t s0,
                           int64_t s1) {
          if (nd != 2 || s0 != nv || s1 != nu)
            throw py::value_error(std::string(name) +
                                  " shape must match inside");
        };
        check2d("blocked_strict", blocked_strict.ndim(), blocked_strict.shape(0),
                blocked_strict.shape(1));
        check2d("obstacle_only", obstacle_only.ndim(), obstacle_only.shape(0),
                obstacle_only.shape(1));
        check2d("h_res_smooth", h_res_smooth.ndim(), h_res_smooth.shape(0),
                h_res_smooth.shape(1));
        if (xy.ndim() != 3 || xy.shape(0) != nv || xy.shape(1) != nu ||
            xy.shape(2) != 2)
          throw py::value_error("xy must have shape (nv, nu, 2)");
        if (strict_masks.ndim() != 3 || soft_masks.ndim() != 3)
          throw py::value_error(
              "strict_masks/soft_masks must share shape (n_yaw, k, k) with odd k");
        const int64_t n_yaw = strict_masks.shape(0);
        const int64_t ksz = strict_masks.shape(1);
        if (n_yaw == 0 || strict_masks.shape(2) != ksz ||
            soft_masks.shape(0) != n_yaw || soft_masks.shape(1) != ksz ||
            soft_masks.shape(2) != ksz || ksz % 2 == 0)
          throw py::value_error(
              "strict_masks/soft_masks must share shape (n_yaw, k, k) with odd k");
        if (!std::isfinite(flat_thr) || flat_thr < 0.0)
          throw py::value_error("flat_thr must be finite and >= 0");
        const double pn[3] = {std::get<0>(plane_n), std::get<1>(plane_n),
                              std::get<2>(plane_n)};
        for (double v : {pref_xy.first, pref_xy.second, center_xy.first,
                         center_xy.second, pn[0], pn[1], pn[2], plane_d})
          requireFinite(v, "pref_xy/center_xy/plane params must be finite");
        const int64_t ncell = nu * nv;
        std::vector<uint8_t> ins_u8(static_cast<size_t>(ncell));
        for (int64_t i = 0; i < ncell; ++i) ins_u8[i] = inside.data()[i] ? 1 : 0;
        std::vector<rebot::YawCands> results(static_cast<size_t>(n_yaw));
        {
          py::gil_scoped_release release_all;
          rebot::parallel_for(n_yaw, 1, [&](int64_t yi) {
            results[yi] = rebot::placeEvaluateYawCore(
                ins_u8.data(), blocked_strict.data(), obstacle_only.data(),
                h_res_smooth.data(), xy.data(), nu, nv,
                strict_masks.data() + yi * ksz * ksz,
                soft_masks.data() + yi * ksz * ksz, ksz, flat_thr, pref_xy.first,
                pref_xy.second, center_xy.first, center_xy.second, pn, plane_d);
          });
        }
        py::list out;
        for (int64_t yi = 0; yi < n_yaw; ++yi) {
          const auto& res = results[yi];
          py::dict cd;
          cd["rows"] = flatArray(res.rows);
          cd["cols"] = flatArray(res.cols);
          cd["scores"] = flatArray(res.scores);
          cd["roughs"] = flatArray(res.roughs);
          cd["z_locals"] = flatArray(res.z_locals);
          cd["vis"] = flatArray(res.vis);
          out.append(cd);
        }
        return out;
      },
      py::arg("inside"), py::arg("blocked_strict"), py::arg("obstacle_only"),
      py::arg("h_res_smooth"), py::arg("xy"), py::arg("strict_masks"),
      py::arg("soft_masks"), py::arg("flat_thr"), py::arg("pref_xy"),
      py::arg("center_xy"), py::arg("plane_n"), py::arg("plane_d"));

  // ---------- inspect_in_hand_object_core ----------
  m.def(
      "inspect_in_hand_object_core",
      [](const ArrF32& depth_mm, const ArrF64& k, const ArrF64& t_cam2tcp,
         double jaw_gap_m, std::pair<double, double> in_hand_depth_range_m,
         std::pair<double, double> finger_box_x_range_m,
         double finger_pad_thickness_m, double finger_z_half_m,
         double palm_housing_back_x_m, double max_in_hand_tcp_x_m,
         int64_t min_in_hand_pts, double min_radial_clearance_m,
         std::optional<double> r_inner_m, int64_t max_object_points) {
        if (depth_mm.ndim() != 2 || depth_mm.shape(0) == 0 ||
            depth_mm.shape(1) == 0)
          throw py::value_error("depth_mm must be a non-empty 2D array");
        const int64_t h = depth_mm.shape(0), w = depth_mm.shape(1);
        const auto [k9, t16] = extractKT(k, t_cam2tcp);
        if (!std::isfinite(jaw_gap_m) || jaw_gap_m < 0.0)
          throw py::value_error("jaw_gap_m must be a finite non-negative number");
        bool has_r = false;
        double r_inner = 0.0;
        if (r_inner_m.has_value()) {
          r_inner = *r_inner_m;
          if (!std::isfinite(r_inner) || r_inner <= 0.0)
            throw py::value_error(
                "R_inner_m must be positive and finite when provided");
          has_r = true;
        }
        rebot::InspectInHandOut o;
        {
          py::gil_scoped_release release;
          o = rebot::inspectInHandObjectCore(
              depth_mm.data(), h, w, k9, t16, jaw_gap_m,
              in_hand_depth_range_m.first, in_hand_depth_range_m.second,
              finger_box_x_range_m.first, finger_box_x_range_m.second,
              finger_pad_thickness_m, finger_z_half_m, palm_housing_back_x_m,
              max_in_hand_tcp_x_m, min_in_hand_pts, min_radial_clearance_m,
              has_r, r_inner, max_object_points);
        }
        py::dict d;
        d["present"] = o.present;
        d["reason"] = o.reason;
        d["n_pts"] = o.n_pts;
        const int64_t n_rows = static_cast<int64_t>(o.points_tcp_flat.size()) / 3;
        d["points_tcp_m"] = flatArray2d(o.points_tcp_flat, n_rows, 3);
        d["center_tcp_m"] = std::vector<double>{o.center_tcp[0], o.center_tcp[1],
                                                o.center_tcp[2]};
        d["protrusion_below_tcp_m"] = o.protrusion;
        d["horiz_radius_m"] = o.horiz_radius;
        d["clearance_m"] = o.clearance;
        d["center_cam_m"] = std::vector<double>{o.center_cam[0], o.center_cam[1],
                                                o.center_cam[2]};
        return d;
      },
      py::arg("depth_mm"), py::arg("k"), py::arg("t_cam2tcp"),
      py::arg("jaw_gap_m"), py::arg("in_hand_depth_range_m"),
      py::arg("finger_box_x_range_m"), py::arg("finger_pad_thickness_m"),
      py::arg("finger_z_half_m"), py::arg("palm_housing_back_x_m"),
      py::arg("max_in_hand_tcp_x_m"), py::arg("min_in_hand_pts"),
      py::arg("min_radial_clearance_m"), py::arg("r_inner_m") = py::none(),
      py::arg("max_object_points") = 2048);

  // ---------- fit_cylinder_rim_core ----------
  m.def(
      "fit_cylinder_rim_core",
      [](const ArrF64& points_base, std::pair<double, double> rough_xy_m,
         double table_z_m, int64_t min_rim_inliers, double min_arc_span_deg,
         double max_residual_mad_m, double cavity_warn_high_frac,
         double cavity_warn_below_rim_m, std::optional<double> prior_radius_m,
         std::optional<double> prior_height_m) {
        if (points_base.ndim() != 2 || points_base.shape(1) != 3)
          throw py::value_error("points_base must have shape (N, 3)");
        const int64_t n = points_base.shape(0);
        requireFinite(rough_xy_m.first, "rough_xy_m must be a finite (x, y) pair");
        requireFinite(rough_xy_m.second, "rough_xy_m must be a finite (x, y) pair");
        requireFinite(table_z_m, "table_z_m must be finite");
        bool has_r = false, has_h = false;
        double pr = 0.0, ph = 0.0;
        if (prior_radius_m.has_value()) {
          pr = *prior_radius_m;
          if (!std::isfinite(pr) || pr <= 0.0)
            throw py::value_error("prior_radius_m must be positive and finite");
          has_r = true;
        }
        if (prior_height_m.has_value()) {
          ph = *prior_height_m;
          if (!std::isfinite(ph) || ph <= 0.0)
            throw py::value_error("prior_height_m must be positive and finite");
          has_h = true;
        }
        rebot::RimOutcome o;
        {
          py::gil_scoped_release release;
          o = rebot::fitCylinderRimCore(
              points_base.data(), n, rough_xy_m.first, rough_xy_m.second,
              table_z_m, min_rim_inliers, min_arc_span_deg, max_residual_mad_m,
              cavity_warn_high_frac, cavity_warn_below_rim_m, has_r, pr, has_h,
              ph);
        }
        return rimOutcomeToDict(o);
      },
      py::arg("points_base"), py::arg("rough_xy_m"), py::arg("table_z_m"),
      py::arg("min_rim_inliers") = 120, py::arg("min_arc_span_deg") = 90.0,
      py::arg("max_residual_mad_m") = 0.005,
      py::arg("cavity_warn_high_frac") = 0.25,
      py::arg("cavity_warn_below_rim_m") = 0.030,
      py::arg("prior_radius_m") = py::none(),
      py::arg("prior_height_m") = py::none());

  // ---------- fit_rim_locked_radius_core ----------
  m.def(
      "fit_rim_locked_radius_core",
      [](const ArrF64& points_base, std::pair<double, double> init_xy_m,
         double fixed_radius_m, double z_rim_hint_m, int64_t min_rim_inliers,
         double min_arc_span_deg, double max_residual_mad_m,
         double cavity_warn_high_frac, double cavity_warn_below_rim_m) {
        if (points_base.ndim() != 2 || points_base.shape(1) != 3)
          throw py::value_error("points_base must have shape (N, 3)");
        const int64_t n = points_base.shape(0);
        requireFinite(init_xy_m.first, "init_xy_m must be a finite (x, y) pair");
        requireFinite(init_xy_m.second, "init_xy_m must be a finite (x, y) pair");
        if (!std::isfinite(fixed_radius_m) || fixed_radius_m < 0.015 ||
            fixed_radius_m > 0.120)
          throw py::value_error(
              "fixed_radius_m must be finite and inside [0.015, 0.120] m");
        requireFinite(z_rim_hint_m, "z_rim_hint_m must be finite");
        rebot::RimOutcome o;
        {
          py::gil_scoped_release release;
          o = rebot::fitRimLockedRadiusCore(
              points_base.data(), n, init_xy_m.first, init_xy_m.second,
              fixed_radius_m, z_rim_hint_m, min_rim_inliers, min_arc_span_deg,
              max_residual_mad_m, cavity_warn_high_frac,
              cavity_warn_below_rim_m);
        }
        return rimOutcomeToDict(o);
      },
      py::arg("points_base"), py::arg("init_xy_m"), py::arg("fixed_radius_m"),
      py::arg("z_rim_hint_m"), py::arg("min_rim_inliers") = 120,
      py::arg("min_arc_span_deg") = 90.0,
      py::arg("max_residual_mad_m") = 0.005,
      py::arg("cavity_warn_high_frac") = 0.25,
      py::arg("cavity_warn_below_rim_m") = 0.030);

  // ---------- trimmed_icp_rigid ----------
  m.def(
      "trimmed_icp_rigid",
      [](const ArrF64& p1, const ArrF64& p2, std::vector<double> gates_m,
         int64_t max_iters, bool bidirectional, const std::string& step_mode,
         double trim_pct, double trim_floor_m, int64_t min_pairs, double eps_m,
         bool translation_only) {
        if (p1.ndim() != 2 || p1.shape(1) != 3 || p2.ndim() != 2 ||
            p2.shape(1) != 3)
          throw py::value_error("p1/p2 must be (N, 3) arrays");
        const int64_t n1 = p1.shape(0), n2 = p2.shape(0);
        bool gates_ok = !gates_m.empty();
        for (double g : gates_m)
          if (!std::isfinite(g) || g <= 0.0) gates_ok = false;
        if (!gates_ok)
          throw py::value_error(
              "gates_m must be non-empty finite positive values");
        if (step_mode != "median" && step_mode != "trimmed_mean_75")
          throw py::value_error("step_mode must be 'median' or 'trimmed_mean_75'");
        if (!(trim_pct > 0.0 && trim_pct <= 100.0) ||
            !std::isfinite(trim_floor_m) || trim_floor_m < 0.0 ||
            !std::isfinite(eps_m) || eps_m <= 0.0)
          throw py::value_error("trim/eps params out of range");
        if (max_iters < 0 || min_pairs < 0)
          throw py::value_error("max_iters and min_pairs must be >= 0");
        for (int64_t i = 0; i < n1 * 3; ++i)
          if (!std::isfinite(p1.data()[i]))
            throw py::value_error("p1/p2 must be finite");
        for (int64_t i = 0; i < n2 * 3; ++i)
          if (!std::isfinite(p2.data()[i]))
            throw py::value_error("p1/p2 must be finite");
        rebot::IcpResult r;
        {
          py::gil_scoped_release release;
          r = rebot::trimmedIcpCore(
              p1.data(), n1, p2.data(), n2, gates_m.data(),
              static_cast<int64_t>(gates_m.size()), max_iters, bidirectional,
              step_mode, trim_pct, trim_floor_m, min_pairs, eps_m,
              translation_only);
        }
        py::dict d;
        d["shift_xyz_m"] =
            flatArray(std::vector<double>{r.shift[0], r.shift[1], r.shift[2]});
        d["rot"] = flatArray(std::vector<double>(r.rot, r.rot + 9));
        d["iters"] = r.iters;
        d["converged"] = r.converged;
        d["aborted"] = r.aborted;
        d["aborted_gate"] = r.aborted_gate;
        d["n_pairs"] = r.n_pairs;
        d["post_median_3d_m"] = r.post_median_m;
        return d;
      },
      py::arg("p1"), py::arg("p2"), py::arg("gates_m"),
      py::arg("max_iters") = 15, py::arg("bidirectional") = false,
      py::arg("step_mode") = "median", py::arg("trim_pct") = 80.0,
      py::arg("trim_floor_m") = 1e-4, py::arg("min_pairs") = 30,
      py::arg("eps_m") = 1e-5, py::arg("translation_only") = true);

  // ---------- nbv_visibility_gain_batch ----------
  m.def(
      "nbv_visibility_gain_batch",
      [](const ArrU8& grid, const ArrF64& bounds_m, double voxel_size_m,
         const ArrF64& shadow_pts, const ArrF64& k, const ArrF64& t_cands,
         std::pair<int64_t, int64_t> img_hw, int64_t margin_px,
         double min_depth_m, double max_depth_m, double distance_m,
         uint8_t occ_state) {
        if (grid.ndim() != 3 || grid.shape(0) == 0 || grid.shape(1) == 0 ||
            grid.shape(2) == 0)
          throw py::value_error("grid must be non-empty");
        const int64_t shape[3] = {grid.shape(0), grid.shape(1), grid.shape(2)};
        if (bounds_m.ndim() != 2 || bounds_m.shape(0) != 3 ||
            bounds_m.shape(1) != 2)
          throw py::value_error("bounds_m must be (3, 2)");
        if (!std::isfinite(voxel_size_m) || voxel_size_m <= 0.0)
          throw py::value_error("voxel_size_m must be > 0");
        if (shadow_pts.ndim() != 2 || shadow_pts.shape(1) != 3)
          throw py::value_error("shadow_pts must be (N, 3)");
        const int64_t n_sh = shadow_pts.shape(0);
        if (k.ndim() != 2 || k.shape(0) != 3 || k.shape(1) != 3)
          throw py::value_error("K must have shape (3, 3)");
        double k9[9];
        std::memcpy(k9, k.data(), 9 * sizeof(double));
        bool k_ok = true;
        for (double v : k9)
          if (!std::isfinite(v)) k_ok = false;
        if (!k_ok || std::abs(k9[0]) <= 1e-12 || std::abs(k9[4]) <= 1e-12)
          throw py::value_error("K must be finite with non-zero fx/fy");
        if (t_cands.ndim() != 3 || t_cands.shape(1) != 4 ||
            t_cands.shape(2) != 4)
          throw py::value_error("t_cands must be (C, 4, 4)");
        const int64_t nc = t_cands.shape(0);
        if (!std::isfinite(min_depth_m) || !std::isfinite(max_depth_m) ||
            !(min_depth_m > 0.0 && max_depth_m > min_depth_m))
          throw py::value_error(
              "min_depth_m/max_depth_m must satisfy 0 < min < max");
        if (!std::isfinite(distance_m) || distance_m <= 0.0)
          throw py::value_error("distance_m must be > 0");
        const double fx = k9[0], fy = k9[4];
        const int64_t bin_factor = std::max<int64_t>(
            static_cast<int64_t>(std::min(fx, fy) * voxel_size_m / distance_m),
            1);
        double bnd[3][2];
        for (int a = 0; a < 3; ++a) {
          bnd[a][0] = bounds_m.data()[a * 2];
          bnd[a][1] = bounds_m.data()[a * 2 + 1];
        }
        const double origin[3] = {bnd[0][0], bnd[1][0], bnd[2][0]};
        std::vector<int64_t> out(static_cast<size_t>(nc));
        {
          py::gil_scoped_release release;
          rebot::parallel_for(nc, 1, [&](int64_t i) {
            double t16[16];
            std::memcpy(t16, t_cands.data() + i * 16, 16 * sizeof(double));
            out[i] = rebot::hintRaysCount(
                grid.data(), shape, origin, voxel_size_m, bnd,
                shadow_pts.data(), n_sh, k9, t16, img_hw.second, img_hw.first,
                margin_px, min_depth_m, max_depth_m, bin_factor, occ_state);
          });
        }
        return flatArray(out);
      },
      py::arg("grid"), py::arg("bounds_m"), py::arg("voxel_size_m"),
      py::arg("shadow_pts"), py::arg("k"), py::arg("t_cands"),
      py::arg("img_hw"), py::arg("margin_px"), py::arg("min_depth_m"),
      py::arg("max_depth_m"), py::arg("distance_m"), py::arg("occ_state"));

  // ---------- symmetric_nn_stats_core ----------
  m.def(
      "symmetric_nn_stats_core",
      [](const ArrF64& pts1, const ArrF64& pts2, int64_t max_pts,
         double max_dist_m) {
        if (pts1.ndim() != 2 || pts1.shape(1) != 3 || pts2.ndim() != 2 ||
            pts2.shape(1) != 3)
          throw py::value_error("pts must have shape (N, 3)");
        const int64_t n1 = pts1.shape(0), n2 = pts2.shape(0);
        requireFinite(max_dist_m, "max_dist_m must be finite");
        int64_t n_ov = 0;
        double vals[7];
        {
          py::gil_scoped_release release;
          rebot::symmetricNnStatsCore(pts1.data(), n1, pts2.data(), n2, max_pts,
                                      max_dist_m, n_ov, vals);
        }
        py::dict d;
        d["n_overlap"] = n_ov;
        if (n_ov >= 20 && std::isfinite(vals[0])) {
          d["median_3d_mm"] = vals[0];
          d["p90_3d_mm"] = vals[1];
          d["rms_3d_mm"] = vals[2];
          d["median_xy_mm"] = vals[3];
          d["p90_xy_mm"] = vals[4];
          d["median_z_mm"] = vals[5];
          d["p90_z_mm"] = vals[6];
        }
        return d;
      },
      py::arg("pts1"), py::arg("pts2"), py::arg("max_pts") = 8000,
      py::arg("max_dist_m") = 0.050);
}
