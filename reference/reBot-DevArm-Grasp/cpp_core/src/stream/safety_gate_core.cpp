// [领域: stream] 6-DoF 关节与桌面/相机盒几何安全门及单调软墙滑移投影实现（RT 线程无锁无分配）。
#include "stream/safety_gate_core.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "stream/teleop_detail.hpp"

namespace rebot {

using teleop_detail::clampd;
using teleop_detail::finite;
using teleop_detail::kNan;
using teleop_detail::kPi;
using teleop_detail::requireFinite;
using teleop_detail::requirePositive;
using teleop_detail::requireVec;

void SafetyGateConfig::validate() const {
  requireVec(joint_lo, "safety.joint_lo");
  requireVec(joint_hi, "safety.joint_hi");
  for (int i = 0; i < 6; ++i) {
    if (!(joint_lo[i] < joint_hi[i]))
      throw std::invalid_argument("safety joint limits must be strictly ordered");
  }
  requireFinite(joint_margin_deg, "safety.joint_margin_deg");
  if (!(joint_margin_deg >= 0.0 && joint_margin_deg < 30.0))
    throw std::invalid_argument("safety.joint_margin_deg out of range");
  requireFinite(table_z_m, "safety.table_z_m");
  requireFinite(floor_extra_margin_m, "safety.floor_extra_margin_m");
  requireFinite(camera_min_z_m, "safety.camera_min_z_m");
  requirePositive(max_tilt_deg, "safety.max_tilt_deg");
  requirePositive(fingertip_beyond_tcp_m, "safety.fingertip_beyond_tcp_m");
  requirePositive(finger_half_thickness_m, "safety.finger_half_thickness_m");
  requirePositive(palm_half_z_m, "safety.palm_half_z_m");
  requirePositive(palm_back_x_m, "safety.palm_back_x_m");
  if (!T_hand_eye.allFinite())
    throw std::invalid_argument("safety.T_hand_eye must be finite/required");
  if (!T_he_comp.allFinite())
    throw std::invalid_argument("safety.T_he_comp must be finite/required");
  if (!cam_box_size_m.allFinite() || !cam_box_offset_m.allFinite())
    throw std::invalid_argument("safety camera box geometry must be finite/required");
  if (wall_slide_mode != 0 && wall_slide_mode != 1)
    throw std::invalid_argument("safety.wall_slide_mode must be explicit bool");
}

SafetyGateCore::SafetyGateCore(const SafetyGateConfig& cfg) : cfg_(cfg) {
  cfg_.validate();
  int n = 0;
  for (int sx : {-1, 1})
    for (int sy : {-1, 1})
      for (int sz : {-1, 1}) {
        cam_corners_local_.row(n++) <<
            sx * cfg_.cam_box_size_m[0] * 0.5,
            sy * cfg_.cam_box_size_m[1] * 0.5,
            sz * cfg_.cam_box_size_m[2] * 0.5;
      }
}

double SafetyGateCore::cameraBoxMinZ(const Mat4d& T_tcp) const {
  const Eigen::Matrix3d R = T_tcp.block<3, 3>(0, 0);
  const Eigen::Vector3d center_tcp =
      cfg_.T_hand_eye.block<3, 1>(0, 3) + cfg_.cam_box_offset_m;
  const Eigen::Vector3d rz = R.row(2).transpose();
  const double c_w_z = rz.dot(center_tcp) + T_tcp(2, 3);
  double minz = std::numeric_limits<double>::infinity();
  for (int i = 0; i < 8; ++i) {
    minz = std::min(minz, cam_corners_local_.row(i).transpose().dot(rz) + c_w_z);
  }
  return minz;
}

uint32_t SafetyGateCore::checkViolations(
    const Vec6d& q, IkPlannerCore& planner, bool self_col_hit,
    double* out_min_clearance_z, double* out_tilt_deg) const {
  uint32_t bits = 0;
  const double margin = cfg_.joint_margin_deg * kPi / 180.0;
  for (int i = 0; i < 6; ++i) {
    if (!finite(q[i]) || q[i] < cfg_.joint_lo[i] + margin ||
        q[i] > cfg_.joint_hi[i] - margin)
      bits |= TV_JOINT_LIMIT;
  }
  const double floor_lim = cfg_.table_z_m + cfg_.floor_extra_margin_m;
  double tip_z = kNan, cam_z = kNan, c3 = -1.0, tilt_deg = kNan;
  Mat4d T_tcp = Mat4d::Identity();
  try {
    T_tcp = planner.fk(q);
    if (!T_tcp.allFinite()) throw std::runtime_error("non-finite FK");
    const Eigen::Matrix3d R = T_tcp.block<3, 3>(0, 0);
    const Eigen::Vector3d p = T_tcp.block<3, 1>(0, 3);
    const double tool_x_z = R(2, 0);
    const double tool_z_z = R(2, 2);
    const double drop_tip = cfg_.fingertip_beyond_tcp_m * std::abs(tool_x_z) +
        cfg_.finger_half_thickness_m * std::abs(tool_z_z);
    const double drop_palm = std::max(
        0.0, cfg_.palm_half_z_m * std::abs(tool_z_z) +
        cfg_.palm_back_x_m * tool_x_z);
    const double z_floor = cfg_.table_z_m + std::max(drop_tip, drop_palm) +
        cfg_.floor_extra_margin_m;
    tip_z = p.z() - z_floor;
    if (p.z() < z_floor) bits |= TV_Z_FLOOR;
    const double cos_tilt = clampd(-tool_x_z, -1.0, 1.0);
    const double tilt_rad = std::acos(cos_tilt);
    tilt_deg = tilt_rad * 180.0 / kPi;
    if (tilt_deg > cfg_.max_tilt_deg) bits |= TV_TILT;
    const Mat4d T_cam = cfg_.T_he_comp * T_tcp * cfg_.T_hand_eye;
    c3 = T_cam(2, 3) - (cfg_.table_z_m + cfg_.camera_min_z_m);
    if (T_cam(2, 3) < cfg_.table_z_m + cfg_.camera_min_z_m)
      bits |= TV_CAMERA_FLOOR;
    cam_z = cameraBoxMinZ(T_tcp);
    if (cam_z < floor_lim) bits |= TV_CAMERA_BOX_FLOOR;
  } catch (...) {
    bits |= TV_FK_ERROR | TV_CAMERA_FK_ERROR;
  }
  if (self_col_hit) bits |= TV_SELF_COLLISION;
  const double c1 = finite(tip_z) ? tip_z : -1.0;
  const double c2 = finite(cam_z) ? cam_z - floor_lim : -1.0;
  if (out_min_clearance_z) *out_min_clearance_z = std::min(c1, std::min(c2, c3));
  if (out_tilt_deg) *out_tilt_deg = tilt_deg;
  return bits;
}

bool SafetyGateCore::lowEscapeAllowed(uint32_t violations,
                                      double clearance_before,
                                      double clearance_after,
                                      double min_delta) const {
  if ((violations & (TV_Z_FLOOR | TV_CAMERA_FLOOR | TV_CAMERA_BOX_FLOOR)) == 0)
    return false;
  if ((violations & (TV_HARD_BITS | TV_TILT)) != 0) return false;
  return finite(clearance_before) && finite(clearance_after) &&
         clearance_after > clearance_before + min_delta;
}

bool SafetyGateCore::softEscapeAllowed(uint32_t violations,
                                       double clearance_before,
                                       double clearance_after,
                                       double tilt_before,
                                       double tilt_after,
                                       double min_delta) const {
  constexpr uint32_t kSoftBits =
      TV_Z_FLOOR | TV_CAMERA_FLOOR | TV_CAMERA_BOX_FLOOR | TV_TILT;
  if ((violations & kSoftBits) == 0) return false;
  if ((violations & TV_HARD_BITS) != 0) return false;
  if ((violations & (TV_Z_FLOOR | TV_CAMERA_FLOOR | TV_CAMERA_BOX_FLOOR)) != 0) {
    if (!finite(clearance_before) || !finite(clearance_after) ||
        clearance_after <= clearance_before + min_delta) {
      return false;
    }
  }
  if ((violations & TV_TILT) != 0) {
    if (!finite(tilt_before) || !finite(tilt_after) ||
        tilt_after >= tilt_before - 1e-9) {
      return false;
    }
  }
  return true;
}

Vec6d SafetyGateCore::projectSafeStep(const Vec6d& q_base, const Vec6d& q_step,
                                      IkPlannerCore& planner,
                                      bool self_col_hit) const {
  const uint32_t step_v0 = checkViolations(q_step, planner, self_col_hit);
  if (!step_v0) return q_step;
  if (!cfg_.wall_slide_mode) return q_base;

  double base_clear = -1.0, step_clear = -1.0;
  double base_tilt = kNan, step_tilt = kNan;
  const uint32_t base_v =
      checkViolations(q_base, planner, self_col_hit, &base_clear, &base_tilt);
  checkViolations(q_step, planner, self_col_hit, &step_clear, &step_tilt);
  // 软墙单调逃逸窗口：当当前已处于低桌面/低相机/超倾角软越界时，允许向净空增大或倾角减小方向退出，防止在边界死锁
  // Soft-wall escape: monotonic clearance recovery or tilt reduction toward safe pose.
  if ((base_v & (TV_Z_FLOOR | TV_CAMERA_FLOOR | TV_CAMERA_BOX_FLOOR | TV_TILT)) != 0 &&
      softEscapeAllowed(step_v0, base_clear, step_clear, base_tilt, step_tilt, 1e-6)) {
    return q_step;
  }
  if ((base_v & (TV_FK_ERROR | TV_CAMERA_FK_ERROR)) != 0) return q_base;

  double lo = 0.0, hi = 1.0;
  Vec6d best = q_base;
  for (int it = 0; it < 5; ++it) {
    const double alpha = 0.5 * (lo + hi);
    const Vec6d cand = q_base + alpha * (q_step - q_base);
    const uint32_t v = checkViolations(cand, planner, self_col_hit);
    if (!v) {
      best = cand;
      lo = alpha;
    } else {
      hi = alpha;
    }
  }

  // Axis-wise wall slide in the same deterministic priority as the Python
  // reference: J1, J6, J5, J4, J3, J2. Cartesian guards relax when escaping
  // an active floor/tilt boundary or reducing tilt, preventing TILT chord lock.
  Mat4d T_base, T_step;
  try {
    T_base = planner.fk(q_base);
    T_step = planner.fk(q_step);
  } catch (...) {
    return best;
  }
  const Eigen::Vector3d p_base = T_base.block<3, 1>(0, 3);
  const Eigen::Vector3d p_step = T_step.block<3, 1>(0, 3);
  const Eigen::Vector3d dp_want = p_step - p_base;
  const double xy_want = std::hypot(dp_want.x(), dp_want.y());
  Eigen::Vector3d p_best;
  try {
    p_best = planner.fk(best).block<3, 1>(0, 3);
  } catch (...) {
    return best;
  }
  double best_tilt = kNan;
  checkViolations(best, planner, self_col_hit, nullptr, &best_tilt);
  const bool low_active =
      (base_v & (TV_Z_FLOOR | TV_CAMERA_FLOOR | TV_CAMERA_BOX_FLOOR | TV_TILT)) != 0;
  for (int j : {0, 5, 4, 3, 2, 1}) {
    if (std::abs(q_step[j] - best[j]) < 1e-9) continue;
    Vec6d cand = best;
    cand[j] = q_step[j];
    double cand_tilt = kNan;
    if (checkViolations(cand, planner, self_col_hit, nullptr, &cand_tilt)) continue;
    Eigen::Vector3d p_cand;
    try {
      p_cand = planner.fk(cand).block<3, 1>(0, 3);
    } catch (...) {
      continue;
    }
    const Eigen::Vector3d dp_j = p_cand - p_best;
    const bool tilt_escape = ((base_v | step_v0) & TV_TILT) != 0 &&
        finite(cand_tilt) && finite(best_tilt) && cand_tilt <= best_tilt + 1e-3;
    if (!low_active && !tilt_escape && dp_want.z() <= 0.0 && dp_j.z() > 0.002)
      continue;
    if (!tilt_escape && xy_want > 1e-4 &&
        dp_j.x() * dp_want.x() + dp_j.y() * dp_want.y() < -0.002 * xy_want - 1e-5)
      continue;
    best = cand;
    p_best = p_cand;
    best_tilt = cand_tilt;
  }
  return best;
}

}  // namespace rebot
