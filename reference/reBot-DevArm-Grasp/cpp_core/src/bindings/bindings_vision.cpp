// [领域: bindings] L1 视觉点云/桌面拟合/TCP 旋转规范化算子的 pybind11 绑定（无 Pinocchio/RT 依赖）。
// rebot cpp_core — vision cloud bindings (task book 20261125-02, adjusted to
// the split-binding layout by 20261125-04 T1/T4).
#include "bindings/bindings_common.hpp"
#include "perception/vision_cloud_core.hpp"

namespace rebot::vision {
namespace {

using ArrF = py::array_t<float, py::array::c_style | py::array::forcecast>;
using ArrU8 = py::array_t<uint8_t, py::array::c_style | py::array::forcecast>;

void check_same_image_shape(const ArrF& depth, const ArrU8& m,
                            const char* what) {
  if (depth.ndim() != 2)
    throw py::value_error(std::string(what) + ": depth_mm must be 2-D");
  if (m.ndim() != 2 || m.shape(0) != depth.shape(0) ||
      m.shape(1) != depth.shape(1))
    throw py::value_error(std::string(what) + ": mask/valid shape must match depth_mm");
}

}  // namespace
}  // namespace rebot::vision

void register_vision(py::module_& m) {
  using rebot::vision::ArrF;
  using rebot::vision::ArrU8;
  using rebot::vision::check_same_image_shape;

  m.def(
      "flying_pixels",
      [](const ArrF& depth, const ArrU8& valid, int ks, float abs_mm,
         float rel) {
        check_same_image_shape(depth, valid, "flying_pixels");
        const py::ssize_t H = depth.shape(0), W = depth.shape(1);
        py::array_t<uint8_t> out(std::vector<py::ssize_t>{H, W});
        {
          py::gil_scoped_release release;
          rebot::vision::flying_pixels(depth.data(), valid.data(),
                                       static_cast<int>(H),
                                       static_cast<int>(W), ks, abs_mm, rel,
                                       out.mutable_data());
        }
        return out;
      },
      py::arg("depth_mm"), py::arg("valid"), py::arg("ks") = 5,
      py::arg("abs_mm") = 15.0f, py::arg("rel") = 0.04f);

  auto bind_morph = [&](const char* name, bool erode) {
    m.def(
        name,
        [erode, name](const ArrU8& mask, int r) {
          if (mask.ndim() != 2)
            throw py::value_error(std::string(name) + ": mask must be 2-D");
          const py::ssize_t H = mask.shape(0), W = mask.shape(1);
          py::array_t<uint8_t> out(std::vector<py::ssize_t>{H, W});
          {
            py::gil_scoped_release release;
            if (erode)
              rebot::vision::ellipse_erode(mask.data(), static_cast<int>(H),
                                           static_cast<int>(W), r,
                                           out.mutable_data());
            else
              rebot::vision::ellipse_dilate(mask.data(), static_cast<int>(H),
                                            static_cast<int>(W), r,
                                            out.mutable_data());
          }
          return out;
        },
        py::arg("mask"), py::arg("r"));
  };
  bind_morph("_ellipse_erode", true);
  bind_morph("_ellipse_dilate", false);

  m.def(
      "mask_cloud_base",
      [](const ArrF& depth, const ArrU8& mask, const Eigen::Matrix3d& K,
         const Eigen::Matrix4d& T_cam2base, int erode_px, int min_points,
         double trim_mult, double trim_min_width, int ks, float abs_mm,
         float rel) -> py::object {
        check_same_image_shape(depth, mask, "mask_cloud_base");
        rebot::vision::MatrixX3dRowMajor pts;
        {
          py::gil_scoped_release release;
          pts = rebot::vision::mask_cloud_base(
              depth.data(), mask.data(), static_cast<int>(depth.shape(0)),
              static_cast<int>(depth.shape(1)), K, T_cam2base, erode_px,
              min_points, trim_mult, trim_min_width, ks, abs_mm, rel);
        }
        if (pts.rows() == 0) return py::none();
        return py::cast(pts);
      },
      py::arg("depth_mm"), py::arg("mask"), py::arg("K"),
      py::arg("T_cam2base"), py::arg("erode_px") = 3,
      py::arg("min_points") = 30, py::arg("trim_mult") = 3.0,
      py::arg("trim_min_width") = 0.02, py::arg("ks") = 5,
      py::arg("abs_mm") = 15.0f, py::arg("rel") = 0.04f);

  m.def(
      "measure_local_table_z",
      [](const ArrF& depth, py::object mask, const Eigen::Matrix3d& K,
         const Eigen::Matrix4d& T_cam2base, const Eigen::Vector3d& obj_xyz,
         double r_in_m, double r_out_m, double max_depth_m,
         int min_points) -> py::object {
        if (depth.ndim() != 2)
          throw py::value_error("measure_local_table_z: depth_mm must be 2-D");
        std::optional<ArrU8> mask_arr;
        const uint8_t* mask_ptr = nullptr;
        if (!mask.is_none()) {
          mask_arr.emplace(py::cast<ArrU8>(mask));
          check_same_image_shape(depth, *mask_arr, "measure_local_table_z");
          mask_ptr = mask_arr->data();
        }
        std::optional<double> z;
        {
          py::gil_scoped_release release;
          z = rebot::vision::measure_local_table_z(
              depth.data(), mask_ptr, static_cast<int>(depth.shape(0)),
              static_cast<int>(depth.shape(1)), K, T_cam2base, obj_xyz,
              r_in_m, r_out_m, max_depth_m, min_points);
        }
        if (!z) return py::none();
        return py::cast(*z);
      },
      py::arg("depth_mm"), py::arg("mask"), py::arg("K"),
      py::arg("T_cam2base"), py::arg("obj_xyz_base"),
      py::arg("r_in_m") = 0.04, py::arg("r_out_m") = 0.22,
      py::arg("max_depth_m") = 0.9, py::arg("min_points") = 200);

  m.def(
      "fit_table_plane_base",
      [](const ArrF& depth, py::object exclude_mask, const Eigen::Matrix3d& K,
         const Eigen::Matrix4d& T_cam2base, double max_depth_m, double tol_m,
         int trials, int sample_cap, int min_inliers,
         uint64_t seed) -> py::object {
        if (depth.ndim() != 2)
          throw py::value_error("fit_table_plane_base: depth_mm must be 2-D");
        std::optional<ArrU8> mask_arr;
        const uint8_t* mask_ptr = nullptr;
        if (!exclude_mask.is_none()) {
          mask_arr.emplace(py::cast<ArrU8>(exclude_mask));
          check_same_image_shape(depth, *mask_arr, "fit_table_plane_base");
          mask_ptr = mask_arr->data();
        }
        std::optional<rebot::vision::TablePlaneResult> plane;
        {
          py::gil_scoped_release release;
          plane = rebot::vision::fit_table_plane_base(
              depth.data(), mask_ptr, static_cast<int>(depth.shape(0)),
              static_cast<int>(depth.shape(1)), K, T_cam2base, max_depth_m,
              tol_m, trials, sample_cap, min_inliers, seed);
        }
        if (!plane) return py::none();
        py::list n_list;
        n_list.append(plane->n[0]);
        n_list.append(plane->n[1]);
        n_list.append(plane->n[2]);
        py::dict out;
        out["n"] = std::move(n_list);
        out["d"] = plane->d;
        out["n_inliers"] = plane->n_inliers;
        out["tilt_deg"] = plane->tilt_deg;
        out["height_m"] = plane->height_m;
        return out;
      },
      py::arg("depth_mm"), py::arg("exclude_mask"), py::arg("K"),
      py::arg("T_cam2base"), py::arg("max_depth_m") = 0.9,
      py::arg("tol_m") = 0.005, py::arg("trials") = 80,
      py::arg("sample_cap") = 30000, py::arg("min_inliers") = 5000,
      py::arg("seed") = 0);

  m.def("canonicalize_parallel_gripper_tcp_rotation",
        &rebot::vision::canonicalize_parallel_gripper_tcp_rotation,
        py::arg("R"));
  m.def("rotation_matrix_to_euler_zyx",
        &rebot::vision::rotation_matrix_to_euler_zyx, py::arg("R"));
  m.def("mat4_to_pose6d", &rebot::vision::mat4_to_pose6d, py::arg("T"));
}
