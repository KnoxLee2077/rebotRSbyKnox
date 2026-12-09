// Shared SE3 conversion helper for planner and trajectory bindings.
#pragma once

#include <Eigen/Dense>

#include "planning/ik_planner_core.hpp"

namespace rebot_bindings_detail {

inline pinocchio::SE3 to_se3(const Eigen::Matrix4d& T) {
  return pinocchio::SE3(T.block<3, 3>(0, 0), T.block<3, 1>(0, 3));
}

}  // namespace rebot_bindings_detail
