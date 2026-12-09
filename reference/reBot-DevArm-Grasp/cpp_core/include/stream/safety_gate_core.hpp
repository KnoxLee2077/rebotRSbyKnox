// [领域: stream] 目标源无关的 6-DoF 几何与关节安全门（leader->follower / hand_servo / SmolVLA 共用，AGENTS §8）。
// 契约：全部配置字段以 NaN / -1 为缺省哨兵，validate() 上电前 fail-closed（0<=margin<30 deg，wall_slide_mode 显式 0/1）；
// checkViolations / projectSafeStep 供 500 Hz RT 环只读无锁调用，硬限位绝不放行、软边界仅允许单调逃逸恢复。
// Target-source-independent geometric/joint safety gate for 500 Hz motion.
// Split from teleop_core.hpp (move-only).
#pragma once

#include <cstdint>
#include <limits>

#include <Eigen/Dense>

#include "planning/ik_planner_core.hpp"

namespace rebot {

using Vec6d = Eigen::Matrix<double, 6, 1>;
using Vec3d = Eigen::Vector3d;
using Mat4d = Eigen::Matrix4d;

enum TeleopViolationBits : uint32_t {
  TV_JOINT_LIMIT = 1u << 0,
  TV_Z_FLOOR = 1u << 1,
  TV_TILT = 1u << 2,
  TV_CAMERA_FLOOR = 1u << 3,
  TV_CAMERA_BOX_FLOOR = 1u << 4,
  TV_FK_ERROR = 1u << 5,
  TV_SELF_COLLISION = 1u << 6,
  TV_CAMERA_FK_ERROR = 1u << 7,
};

inline constexpr uint32_t TV_HARD_BITS =
    TV_FK_ERROR | TV_SELF_COLLISION | TV_CAMERA_FK_ERROR | TV_JOINT_LIMIT;

struct SafetyGateConfig {
  Vec6d joint_lo = Vec6d::Constant(std::numeric_limits<double>::quiet_NaN());
  Vec6d joint_hi = Vec6d::Constant(std::numeric_limits<double>::quiet_NaN());
  double joint_margin_deg = std::numeric_limits<double>::quiet_NaN();
  double table_z_m = std::numeric_limits<double>::quiet_NaN();
  double floor_extra_margin_m = std::numeric_limits<double>::quiet_NaN();
  double camera_min_z_m = std::numeric_limits<double>::quiet_NaN();
  double max_tilt_deg = std::numeric_limits<double>::quiet_NaN();
  double fingertip_beyond_tcp_m = std::numeric_limits<double>::quiet_NaN();
  double finger_half_thickness_m = std::numeric_limits<double>::quiet_NaN();
  double palm_half_z_m = std::numeric_limits<double>::quiet_NaN();
  double palm_back_x_m = std::numeric_limits<double>::quiet_NaN();
  Mat4d T_hand_eye = Mat4d::Constant(std::numeric_limits<double>::quiet_NaN());
  Mat4d T_he_comp = Mat4d::Constant(std::numeric_limits<double>::quiet_NaN());
  Vec3d cam_box_size_m = Vec3d::Constant(std::numeric_limits<double>::quiet_NaN());
  Vec3d cam_box_offset_m = Vec3d::Constant(std::numeric_limits<double>::quiet_NaN());
  int wall_slide_mode = -1;

  void validate() const;
};

class SafetyGateCore {
 public:
  explicit SafetyGateCore(const SafetyGateConfig& cfg);

  uint32_t checkViolations(const Vec6d& q, IkPlannerCore& planner,
                           bool self_col_hit,
                           double* out_min_clearance_z = nullptr,
                           double* out_tilt_deg = nullptr) const;
  Vec6d projectSafeStep(const Vec6d& q_base, const Vec6d& q_step,
                        IkPlannerCore& planner, bool self_col_hit) const;
  bool lowEscapeAllowed(uint32_t violations, double clearance_before,
                        double clearance_after,
                        double min_delta = 1e-6) const;
  bool softEscapeAllowed(uint32_t violations, double clearance_before,
                         double clearance_after, double tilt_before,
                         double tilt_after, double min_delta = 1e-6) const;
  double cameraBoxMinZ(const Mat4d& T_tcp) const;
  const SafetyGateConfig& cfg() const { return cfg_; }

 private:
  SafetyGateConfig cfg_;
  Eigen::Matrix<double, 8, 3> cam_corners_local_;
};

}  // namespace rebot
