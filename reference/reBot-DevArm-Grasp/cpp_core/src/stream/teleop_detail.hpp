// [领域: stream（内部）] stream 与 teleop 共用的数值校验与 fail-closed 检查辅助；仅在 src/{stream,teleop}/ 内包含。
// Internal shared math/validation helpers for the split teleop_core modules.
#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

#include <Eigen/Dense>

namespace rebot::teleop_detail {

using Vec6d = Eigen::Matrix<double, 6, 1>;

inline constexpr double kPi = 3.14159265358979323846;
inline constexpr double kNan = std::numeric_limits<double>::quiet_NaN();

inline bool finite(double x) { return std::isfinite(x); }

inline double clampd(double x, double lo, double hi) {
  return std::min(std::max(x, lo), hi);
}

inline void requireFinite(double x, const char* name) {
  if (!finite(x))
    throw std::invalid_argument(std::string(name) + " must be finite/required");
}

inline void requirePositive(double x, const char* name) {
  requireFinite(x, name);
  if (!(x > 0.0))
    throw std::invalid_argument(std::string(name) + " must be positive");
}

inline void requireVec(const Vec6d& v, const char* name) {
  for (int i = 0; i < 6; ++i) requireFinite(v[i], name);
}

inline void requirePositiveVec(const Vec6d& v, const char* name) {
  for (int i = 0; i < 6; ++i) requirePositive(v[i], name);
}

}  // namespace rebot::teleop_detail
