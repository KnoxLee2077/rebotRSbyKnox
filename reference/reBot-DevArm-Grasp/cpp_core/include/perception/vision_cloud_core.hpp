// [领域: perception] L1 视觉点云与旋转规范化纯计算内核（飞点剔除、遮罩反投影点云、局部桌面 Z、RANSAC 桌面平面、TCP 旋转规范化）。
// 契约：无锁无状态算子，depth_mm 单位 mm（float32），输出坐标与距离单位 m；缺失或不足点数返回 std::nullopt（不编造零）。
// rebot cpp_core — vision cloud and rotation cleanup kernels
// (task book 20261125-02 / 20261125-04 T4).
#pragma once

#include <Eigen/Dense>

#include <cstdint>
#include <optional>

namespace rebot::vision {

using MatrixX3dRowMajor =
    Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>;

void flying_pixels(const float* depth_mm, const uint8_t* valid, int H, int W,
                   int ks, float abs_mm, float rel, uint8_t* fly_out);

// Diagnostic morphology helpers used by the parity tests to prove that the
// OpenCV-compatible ellipse kernels/border semantics are exact. Production
// kernels keep their fused/ROI forms for speed.
void ellipse_erode(const uint8_t* mask, int H, int W, int r, uint8_t* out);
void ellipse_dilate(const uint8_t* mask, int H, int W, int r, uint8_t* out);

MatrixX3dRowMajor mask_cloud_base(
    const float* depth_mm, const uint8_t* mask, int H, int W,
    const Eigen::Matrix3d& K, const Eigen::Matrix4d& T_cam2base,
    int erode_px = 3, int min_points = 30, double trim_mult = 3.0,
    double trim_min_width = 0.02, int ks = 5, float abs_mm = 15.0f,
    float rel = 0.04f);

std::optional<double> measure_local_table_z(
    const float* depth_mm, const uint8_t* mask_or_null, int H, int W,
    const Eigen::Matrix3d& K, const Eigen::Matrix4d& T_cam2base,
    const Eigen::Vector3d& obj_xyz_base, double r_in_m = 0.04,
    double r_out_m = 0.22, double max_depth_m = 0.9,
    int min_points = 200);

struct TablePlaneResult {
  Eigen::Vector3d n;
  double d = 0.0;
  int n_inliers = 0;
  double tilt_deg = 0.0;
  double height_m = 0.0;
};

std::optional<TablePlaneResult> fit_table_plane_base(
    const float* depth_mm, const uint8_t* exclude_mask_or_null, int H, int W,
    const Eigen::Matrix3d& K, const Eigen::Matrix4d& T_cam2base,
    double max_depth_m = 0.9, double tol_m = 0.005, int trials = 80,
    int sample_cap = 30000, int min_inliers = 5000, uint64_t seed = 0);

Eigen::Matrix3d nearest_rotation_matrix(const Eigen::Matrix3d& R);
Eigen::Vector3d rotation_matrix_to_euler_zyx(const Eigen::Matrix3d& R);
Eigen::Matrix3d canonicalize_parallel_gripper_tcp_rotation(
    const Eigen::Matrix3d& R);
Eigen::Matrix<double, 6, 1> mat4_to_pose6d(const Eigen::Matrix4d& T);

}  // namespace rebot::vision
