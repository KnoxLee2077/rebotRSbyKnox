#include "teleop_core.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace rebot {
namespace {
constexpr double kPi = 3.14159265358979323846;
constexpr double kNan = std::numeric_limits<double>::quiet_NaN();

bool finite(double x) { return std::isfinite(x); }
double clampd(double x, double lo, double hi) {
  return std::min(std::max(x, lo), hi);
}
void requireFinite(double x, const char* name) {
  if (!finite(x)) throw std::invalid_argument(std::string(name) + " must be finite/required");
}
void requirePositive(double x, const char* name) {
  requireFinite(x, name);
  if (!(x > 0.0)) throw std::invalid_argument(std::string(name) + " must be positive");
}
void requireVec(const Vec6d& v, const char* name) {
  for (int i = 0; i < 6; ++i) requireFinite(v[i], name);
}
void requirePositiveVec(const Vec6d& v, const char* name) {
  for (int i = 0; i < 6; ++i) requirePositive(v[i], name);
}
}  // namespace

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
  if (!T_hand_eye.allFinite()) throw std::invalid_argument("safety.T_hand_eye must be finite/required");
  if (!T_he_comp.allFinite()) throw std::invalid_argument("safety.T_he_comp must be finite/required");
  if (!cam_box_size_m.allFinite() || !cam_box_offset_m.allFinite())
    throw std::invalid_argument("safety camera box geometry must be finite/required");
  if (wall_slide_mode != 0 && wall_slide_mode != 1)
    throw std::invalid_argument("safety.wall_slide_mode must be explicit bool");
}

SafetyGateCore::SafetyGateCore(const SafetyGateConfig& cfg) : cfg_(cfg) {
  cfg_.validate();
  int n = 0;
  for (int sx : {-1, 1}) for (int sy : {-1, 1}) for (int sz : {-1, 1}) {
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
        q[i] > cfg_.joint_hi[i] - margin) bits |= TV_JOINT_LIMIT;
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
  const uint32_t base_v = checkViolations(q_base, planner, self_col_hit, &base_clear, &base_tilt);
  checkViolations(q_step, planner, self_col_hit, &step_clear, &step_tilt);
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

void TeleopCoreConfig::validate() const {
  safety.validate();
  bool seen_ids[7] = {};
  for (int i = 0; i < 7; ++i) {
    const JointMapEntry& e = joints[i];
    if (e.leader_id < 0 || e.leader_id > 6)
      throw std::invalid_argument("joints[].leader_id must be in 0..6");
    if (seen_ids[e.leader_id])
      throw std::invalid_argument("joint map contains duplicate leader_id");
    seen_ids[e.leader_id] = true;
    requireFinite(e.direction, "joints[].direction");
    requirePositive(e.scale, "joints[].scale");
    requireFinite(e.leader_zero_deg, "joints[].leader_zero_deg");
    requireFinite(e.follower_zero_rad, "joints[].follower_zero_rad");
    requireFinite(e.leader_range_deg[0], "joints[].leader_range_deg");
    requireFinite(e.leader_range_deg[1], "joints[].leader_range_deg");
    requireFinite(e.follower_limit_rad[0], "joints[].follower_limit_rad");
    requireFinite(e.follower_limit_rad[1], "joints[].follower_limit_rad");
  }
  requirePositive(poll_hz, "teleop.poll_hz");
  requirePositive(vel_scale, "teleop.vel_scale");
  requirePositive(engage_tol_deg, "teleop.engage_tol_deg");
  requirePositive(align_vel_rad_s, "teleop.align_vel_rad_s");
  requirePositive(disconnect_timeout_s, "teleop.disconnect_timeout_s");
  requirePositive(self_collision_check_hz, "teleop.self_collision_check_hz");
  requirePositive(gripper_leader_open_ratio, "teleop.gripper_leader_open_ratio");
  requirePositive(gripper_open_max_rad, "teleop.gripper_open_max_rad");
  requirePositive(leader_filter_alpha, "teleop.leader_filter_alpha");
  requireFinite(leader_deadzone_deg, "teleop.leader_deadzone_deg");
  if (soft_deadzone_enabled != 0 && soft_deadzone_enabled != 1)
    throw std::invalid_argument("teleop.soft_deadzone_enabled must be explicit bool");
  requireFinite(leader_one_euro_min_cutoff, "teleop.leader_one_euro_min_cutoff");
  requireFinite(leader_one_euro_beta, "teleop.leader_one_euro_beta");
  if (leader_one_euro_min_cutoff < 0.0 || leader_one_euro_beta < 0.0)
    throw std::invalid_argument("teleop One-Euro parameters must be non-negative");
  requireFinite(hover_lock_arm_deg, "teleop.hover_lock_arm_deg");
  requireFinite(hover_lock_wrist_deg, "teleop.hover_lock_wrist_deg");
  if (hover_lock_arm_deg < 0.0 || hover_lock_wrist_deg < 0.0)
    throw std::invalid_argument("teleop hover lock thresholds must be non-negative");
  requirePositive(hover_lock_hold_s, "teleop.hover_lock_hold_s");
  requireFinite(pinch_hold_s, "teleop.pinch_hold_s");
  requirePositive(pinch_trigger_deg_s, "teleop.pinch_trigger_deg_s");
  requireFinite(pinch_release_ramp_s, "teleop.pinch_release_ramp_s");
  if (pinch_hold_s < 0.0 || pinch_release_ramp_s < 0.0)
    throw std::invalid_argument("teleop pinch timings must be non-negative");
  requirePositive(precision_scale, "teleop.precision_scale");
  requirePositive(max_lead_deg, "teleop.max_lead_deg");
  requirePositive(max_tcp_vel_m_s, "teleop.max_tcp_vel_m_s");
  // 20261209-01 T1: per-axis clutch offset caps — finite and in [0.05, pi].
  for (int j = 0; j < 6; ++j) {
    const double c = clutch_max_offset_rad[j];
    if (!finite(c) || c < 0.05 || c > kPi)
      throw std::runtime_error("teleop.clutch_max_offset_rad out of range");
  }
  requirePositiveVec(max_joint_vel, "teleop.max_joint_vel");
  requirePositiveVec(max_joint_acc, "teleop.max_joint_acc");
  requirePositiveVec(max_joint_jerk, "teleop.max_joint_jerk");
}

OneEuro6::OneEuro6(double min_cutoff, double beta, double d_cutoff)
    : min_cutoff_(min_cutoff), beta_(beta), d_cutoff_(d_cutoff) {}

double OneEuro6::alpha(double cutoff, double dt) {
  const double tau = 1.0 / (2.0 * kPi * std::max(cutoff, 1e-6));
  return 1.0 / (1.0 + tau / std::max(dt, 1e-6));
}

Vec6d OneEuro6::filter(const Vec6d& x, double t) {
  if (!init_) {
    x_ = x;
    dx_.setZero();
    t_ = t;
    init_ = true;
    return x_;
  }
  double dt = t - t_;
  if (!(dt >= 1e-3)) dt = 1e-3;
  t_ = t;
  const Vec6d xdot = (x - x_) / dt;
  const double ad = alpha(d_cutoff_, dt);
  dx_ = ad * xdot + (1.0 - ad) * dx_;
  Vec6d out;
  for (int i = 0; i < 6; ++i) {
    const double cutoff = min_cutoff_ + beta_ * std::abs(dx_[i]);
    const double a = alpha(cutoff, dt);
    out[i] = a * x[i] + (1.0 - a) * x_[i];
  }
  x_ = out;
  return out;
}

void OneEuro6::reset() {
  init_ = false;
  x_.setZero();
  dx_.setZero();
  t_ = 0.0;
}

SelfCollisionGuard::SelfCollisionGuard(
    const std::string& urdf_path, const std::string& ee_frame, int n_ctrl,
    const std::vector<std::string>& package_dirs,
    const Eigen::VectorXd& gripper_q,
    const std::optional<CollisionBoxSpec>& camera_bracket, double check_hz)
    : period_s_(1.0 / std::max(check_hz, 0.1)) {
  planner_ = std::make_unique<IkPlannerCore>(urdf_path, ee_frame, n_ctrl,
                                             IkParams{}, 0.0);
  planner_->initCollisionModel(package_dirs, gripper_q, camera_bracket);
  if (!planner_->collisionReady()) {
    throw std::runtime_error(
        "teleop cpp collision model unavailable (fail-closed)");
  }
  th_ = std::thread([this] { run(); });
}

SelfCollisionGuard::~SelfCollisionGuard() { stop(); }

void SelfCollisionGuard::stop() {
  stop_.store(true, std::memory_order_release);
  cv_.notify_all();
  if (th_.joinable()) th_.join();
}

void SelfCollisionGuard::publishProbe(const Vec6d& q) {
  probe_.write(q);
  if (checks_.load(std::memory_order_acquire) == 0) {
    wake_seq_.fetch_add(1, std::memory_order_acq_rel);
    cv_.notify_one();
    return;
  }
  Vec6d checked;
  if (hit_.load(std::memory_order_acquire) && last_checked_slot_.read(checked)) {
    double mx = 0.0;
    for (int i = 0; i < 6; ++i) mx = std::max(mx, std::abs(q[i] - checked[i]));
    if (mx > 0.5 * kPi / 180.0) {
      wake_seq_.fetch_add(1, std::memory_order_acq_rel);
      cv_.notify_one();
    }
  }
}

void SelfCollisionGuard::publishTargetProbe(const Vec6d& q) {
  target_probe_.write(q);
  if (target_checks_.load(std::memory_order_acquire) == 0) {
    wake_seq_.fetch_add(1, std::memory_order_acq_rel);
    cv_.notify_one();
    return;
  }
  Vec6d checked;
  if (last_target_checked_slot_.read(checked)) {
    double mx = 0.0;
    for (int i = 0; i < 6; ++i) mx = std::max(mx, std::abs(q[i] - checked[i]));
    if (mx > 0.5 * kPi / 180.0) {
      wake_seq_.fetch_add(1, std::memory_order_acq_rel);
      cv_.notify_one();
    }
  }
}

void SelfCollisionGuard::run() {
  uint64_t seen_wake = wake_seq_.load(std::memory_order_acquire);
  while (!stop_.load(std::memory_order_acquire)) {
    Vec6d q;
    if (probe_.read(q)) {
      bool h = true;
      try {
        h = !planner_->checkCollisionQ(q, {}, "none").empty();
      } catch (...) {
        h = true;
      }
      hit_.store(h, std::memory_order_release);
      last_checked_slot_.write(q);
      generation_.fetch_add(1, std::memory_order_acq_rel);
      checks_.fetch_add(1, std::memory_order_relaxed);
    }
    Vec6d qt;
    if (target_probe_.read(qt)) {
      bool ht = true;
      try {
        ht = !planner_->checkCollisionQ(qt, {}, "none").empty();
      } catch (...) {
        ht = true;
      }
      target_hit_.store(ht, std::memory_order_release);
      last_target_checked_slot_.write(qt);
      target_checks_.fetch_add(1, std::memory_order_relaxed);
    }
    seen_wake = wake_seq_.load(std::memory_order_acquire);
    std::unique_lock<std::mutex> lk(cv_mu_);
    cv_.wait_for(lk, std::chrono::duration<double>(period_s_), [this, seen_wake] {
      return stop_.load(std::memory_order_acquire) ||
             wake_seq_.load(std::memory_order_acquire) != seen_wake;
    });
  }
}

OnlineC2Tracker::OnlineC2Tracker(const TeleopCoreConfig& cfg) : cfg_(cfg) {}

void OnlineC2Tracker::reset(const Vec6d& q, const Vec6d& qd, const Vec6d& qdd) {
  q_ = q;
  qd_ = qd;
  qdd_ = qdd;
  q_meas_prev_ = q;
  qd_meas_est_.setZero();
  has_q_meas_prev_ = false;
  last_violations_ = 0;
}

double OnlineC2Tracker::stopDistanceWithJerk(double v, double a, double a_b,
                                             double j_m) {
  // Exact O(1) closed-form 3-phase constant-jerk stopping distance bringing
  // (v, a) smoothly to rest (v = 0, a = 0). Zero time-stepping loop.
  if (a_b <= 0.0 || j_m <= 0.0) return 0.0;
  const double s = (std::abs(v) > 1e-12) ? (v > 0.0 ? 1.0 : -1.0)
                   : (std::abs(a) > 1e-12 ? (a > 0.0 ? 1.0 : -1.0) : 0.0);
  if (s == 0.0) return 0.0;
  double vv = std::abs(v);
  double aa = (std::abs(v) > 1e-12) ? (a * s) : std::abs(a);
  aa = std::max(aa, -a_b);
  double x = 0.0;
  if (aa > 0.0) {
    const double t0 = aa / j_m;
    x += vv * t0 + 0.5 * aa * t0 * t0 - (aa * aa * aa) / (6.0 * j_m * j_m);
    vv += 0.5 * aa * aa / j_m;
    aa = 0.0;
  }
  const double v_min_recover = (aa * aa) / (2.0 * j_m);
  if (vv < v_min_recover) {
    const double disc = std::max(0.0, aa * aa - 2.0 * j_m * vv);
    const double tz = (-aa - std::sqrt(disc)) / j_m;
    x += vv * tz + 0.5 * aa * tz * tz + (j_m * tz * tz * tz) / 6.0;
    return std::max(0.0, x);
  }
  const double v_reach_ab = (2.0 * a_b * a_b - aa * aa) / (2.0 * j_m);
  if (vv >= v_reach_ab) {
    const double t1 = (a_b + aa) / j_m;
    const double v1 = vv + (aa * aa - a_b * a_b) / (2.0 * j_m);
    const double d1 = vv * t1 + 0.5 * aa * t1 * t1 - (j_m * t1 * t1 * t1) / 6.0;
    const double v2 = (a_b * a_b) / (2.0 * j_m);
    const double d2 = (v1 * v1 - v2 * v2) / (2.0 * a_b);
    const double d3 = (a_b * a_b * a_b) / (6.0 * j_m * j_m);
    return std::max(0.0, x + d1 + d2 + d3);
  }
  const double ap = std::sqrt(std::max(0.0, j_m * vv + 0.5 * aa * aa));
  const double t1 = (ap + aa) / j_m;
  const double d1 = vv * t1 + 0.5 * aa * t1 * t1 - (j_m * t1 * t1 * t1) / 6.0;
  const double d3 = (ap * ap * ap) / (6.0 * j_m * j_m);
  return std::max(0.0, x + d1 + d3);
}

double OnlineC2Tracker::safeSpeedEnvelopeWithAccel(double d_rem, double /*v*/,
                                                   double a, double a_b,
                                                   double j_m) {
  if (d_rem <= 0.0 || a_b <= 0.0 || j_m <= 0.0) return 0.0;
  const double a0 = std::max(0.0, a);
  const double tj = a_b / j_m;
  if (a0 == 0.0) {
    if (d_rem >= a_b * tj * tj) {
      const double b = 0.5 * a_b * tj;
      return std::max(0.0, -b + std::sqrt(b * b + 2.0 * a_b * d_rem));
    }
    return std::max(0.0, std::cbrt(j_m * d_rem * d_rem));
  }
  if (stopDistanceWithJerk(0.0, a0, a_b, j_m) >= d_rem) return 0.0;
  const double t0 = a0 / j_m;
  const double v_boost = 0.5 * a0 * a0 / j_m;
  const double d_eff = d_rem + (a0 * a0 * a0) / (6.0 * j_m * j_m);
  const double vz_thresh = a_b * tj;
  const double d_eff_thresh = t0 * vz_thresh + a_b * tj * tj;
  double vz = 0.0;
  if (d_eff >= d_eff_thresh) {
    const double b = a_b * (0.5 * tj + t0);
    vz = -b + std::sqrt(b * b + 2.0 * a_b * d_eff);
  } else {
    const double sj = std::sqrt(j_m);
    const double c2 = t0 * sj;
    const double c0 = std::max(0.0, d_eff * sj);
    double u = std::cbrt(c0);
    for (int it = 0; it < 6; ++it) {
      const double f = u * u * u + c2 * u * u - c0;
      const double fp = 3.0 * u * u + 2.0 * c2 * u;
      if (fp > 1e-18) u = std::max(0.0, u - f / fp);
    }
    vz = u * u;
  }
  return std::max(0.0, vz - v_boost);
}

double OnlineC2Tracker::safeSpeedEnvelope(double d_rem, double a_b, double j_m) {
  return safeSpeedEnvelopeWithAccel(d_rem, 0.0, 0.0, a_b, j_m);
}

Vec6d OnlineC2Tracker::predictStopPoint(const Vec6d& q, const Vec6d& qd,
                                        const Vec6d& qdd) const {
  Vec6d stop = q;
  for (int j = 0; j < 6; ++j) {
    const double ab = 0.85 * cfg_.max_joint_acc[j];
    const double jm = cfg_.max_joint_jerk[j];
    const double d = stopDistanceWithJerk(qd[j], qdd[j], ab, jm);
    const double sgn = (std::abs(qd[j]) > 1e-12) ? (qd[j] > 0.0 ? 1.0 : -1.0)
                       : (std::abs(qdd[j]) > 1e-12 ? (qdd[j] > 0.0 ? 1.0 : -1.0) : 0.0);
    stop[j] += sgn * d;
  }
  return stop;
}

Vec6d OnlineC2Tracker::integrateLimited(const Vec6d& v_des, double dt) const {
  Vec6d q_next;
  for (int j = 0; j < 6; ++j) {
    double a_des = clampd((v_des[j] - qd_[j]) / dt,
                          -cfg_.max_joint_acc[j], cfg_.max_joint_acc[j]);
    const double jerk = clampd((a_des - qdd_[j]) / dt,
                               -cfg_.max_joint_jerk[j], cfg_.max_joint_jerk[j]);
    const double qdd_next = qdd_[j] + jerk * dt;
    const double qd_next = qd_[j] + qdd_[j] * dt + 0.5 * jerk * dt * dt;
    q_next[j] = q_[j] + qd_[j] * dt + 0.5 * qdd_[j] * dt * dt +
                jerk * dt * dt * dt / 6.0;
    (void)qdd_next;
    (void)qd_next;
  }
  return q_next;
}

Vec6d OnlineC2Tracker::step(const Vec6d& q_goal, const Vec6d& qd_goal,
                            double dt, IkPlannerCore& planner,
                            const SafetyGateCore& gate, bool self_col_hit,
                            double max_abs_vel, bool brake_mode,
                            const Vec6d* q_meas) {
  dt = std::max(dt, 1e-6);
  const Vec6d err = q_goal - q_;
  const double margin = cfg_.safety.joint_margin_deg * kPi / 180.0;
  const double tau = std::max(0.06, 4.0 * dt);
  constexpr double kStallEngageLagRad = 5.5 * kPi / 180.0;
  constexpr double kStallHardCapRad = 10.5 * kPi / 180.0;
  const double stall_cap =
      (cfg_.max_lead_deg > 0.0)
          ? std::min(cfg_.max_lead_deg * kPi / 180.0, kStallHardCapRad)
          : kStallHardCapRad;
  if (q_meas != nullptr && q_meas->allFinite()) {
    if (!has_q_meas_prev_) {
      q_meas_prev_ = *q_meas;
      qd_meas_est_.setZero();
      has_q_meas_prev_ = true;
    } else {
      const double alpha_m = clampd(dt / 0.025, 0.01, 1.0);
      for (int j = 0; j < 6; ++j) {
        const double v_inst = ((*q_meas)[j] - q_meas_prev_[j]) / dt;
        qd_meas_est_[j] = (1.0 - alpha_m) * qd_meas_est_[j] + alpha_m * v_inst;
      }
      q_meas_prev_ = *q_meas;
    }
  } else {
    has_q_meas_prev_ = false;
    qd_meas_est_.setZero();
  }

  std::array<double, 6> cap_pos{};
  std::array<double, 6> cap_neg{};
  std::array<double, 6> lo_lim{};
  std::array<double, 6> hi_lim{};
  Vec6d v_base = Vec6d::Zero();
  double scale = 1.0;

  for (int j = 0; j < 6; ++j) {
    const double ab = 0.85 * cfg_.max_joint_acc[j];
    const double jm = cfg_.max_joint_jerk[j];
    double vmax = cfg_.max_joint_vel[j] * cfg_.vel_scale;
    if (max_abs_vel > 0.0) vmax = std::min(vmax, max_abs_vel);

    lo_lim[j] = cfg_.safety.joint_lo[j] + margin;
    hi_lim[j] = cfg_.safety.joint_hi[j] - margin;
    const double d_hi = std::max(0.0, hi_lim[j] - q_[j] - 2e-4);
    const double d_lo = std::max(0.0, q_[j] - lo_lim[j] - 2e-4);
    double c_pos = std::min(
        vmax,
        safeSpeedEnvelopeWithAccel(
            std::max(0.0, d_hi - 2.0 * std::max(0.0, qd_[j]) * dt -
                              std::max(0.0, qdd_[j]) * dt * dt),
            qd_[j], std::max(0.0, qdd_[j]), ab, jm));
    double c_neg = -std::min(
        vmax,
        safeSpeedEnvelopeWithAccel(
            std::max(0.0, d_lo - 2.0 * std::max(0.0, -qd_[j]) * dt -
                              std::max(0.0, -qdd_[j]) * dt * dt),
            -qd_[j], std::max(0.0, -qdd_[j]), ab, jm));
    if (q_meas != nullptr && finite((*q_meas)[j])) {
      const double lag = q_[j] - (*q_meas)[j];
      if (lag > kStallEngageLagRad) {
        const double d_sh = std::max(0.0, (*q_meas)[j] + stall_cap - q_[j] - 2e-4);
        c_pos = std::min(
            c_pos,
            safeSpeedEnvelopeWithAccel(
                std::max(0.0, d_sh - 2.0 * std::max(0.0, qd_[j]) * dt -
                                  std::max(0.0, qdd_[j]) * dt * dt),
                qd_[j], std::max(0.0, qdd_[j]), ab, jm));
      }
      if (lag < -kStallEngageLagRad) {
        const double d_sl = std::max(0.0, q_[j] - ((*q_meas)[j] - stall_cap) - 2e-4);
        c_neg = std::max(
            c_neg,
            -safeSpeedEnvelopeWithAccel(
                std::max(0.0, d_sl - 2.0 * std::max(0.0, -qd_[j]) * dt -
                                  std::max(0.0, -qdd_[j]) * dt * dt),
                -qd_[j], std::max(0.0, -qdd_[j]), ab, jm));
      }
    }

    if (!brake_mode) {
      double ff = 0.0;
      if (qd_goal[j] * err[j] > 0.0) ff = qd_goal[j];
      v_base[j] = err[j] / tau + ff;
      if (err[j] > 1e-10) {
        c_pos = std::min(
            c_pos,
            safeSpeedEnvelopeWithAccel(
                std::max(0.0, err[j] - 2.0 * std::max(0.0, qd_[j]) * dt),
                qd_[j], std::max(0.0, qdd_[j]), ab, jm));
      } else if (err[j] < -1e-10) {
        c_neg = std::max(
            c_neg,
            -safeSpeedEnvelopeWithAccel(
                std::max(0.0, -err[j] - 2.0 * std::max(0.0, -qd_[j]) * dt),
                -qd_[j], std::max(0.0, -qdd_[j]), ab, jm));
      }
      const double dir_cap = v_base[j] >= 0.0 ? c_pos : -c_neg;
      if (std::abs(v_base[j]) > 1e-12)
        scale = std::min(scale, dir_cap / std::abs(v_base[j]));
    }
    cap_pos[j] = std::max(0.0, c_pos);
    cap_neg[j] = std::min(0.0, c_neg);
  }

  Vec6d v_des = Vec6d::Zero();
  if (!brake_mode) {
    scale = clampd(scale, 0.0, 1.0);
    v_des = v_base * scale;
    for (int j = 0; j < 6; ++j)
      v_des[j] = clampd(v_des[j], cap_neg[j], cap_pos[j]);
    // TCP speed is scaled before jerk/acceleration smoothing; never overwrite
    // the actual command velocity discontinuously.
    try {
      const double ee = planner.eeSpeed(q_, v_des).first;
      if (std::isfinite(ee) && ee > cfg_.max_tcp_vel_m_s)
        v_des *= cfg_.max_tcp_vel_m_s / std::max(ee, 1e-12);
    } catch (...) {
      v_des.setZero();
    }
  }

  auto integrate_axis = [&](int j, double vd_j) {
    const double amax = cfg_.max_joint_acc[j];
    const double jmax = cfg_.max_joint_jerk[j];
    const double dv = vd_j - qd_[j];
    double jerk = 0.0;
    if (std::abs(dv) < 1e-13 && std::abs(qdd_[j]) <= jmax * dt) {
      jerk = clampd(-qdd_[j] / dt, -jmax, jmax);
    } else {
      const double s = dv >= 0.0 ? 1.0 : -1.0;
      const double a_dir = s * qdd_[j];
      const double rem_dv = std::abs(dv) - 0.5 * a_dir * dt;
      double a_env_s;
      if (rem_dv <= 0.0) {
        a_env_s = -amax;
      } else {
        const double jdt = jmax * dt;
        a_env_s = std::min(
            amax, -jdt + std::sqrt(jdt * jdt + 2.0 * jmax * rem_dv));
      }
      double a_des = s * a_env_s;
      const double a_lin = clampd(dv / dt, -amax, amax);
      if (s * a_lin < a_env_s && s * a_lin >= -amax) a_des = a_lin;
      jerk = clampd((a_des - qdd_[j]) / dt, -jmax, jmax);
    }
    const double qdd_next = clampd(qdd_[j] + jerk * dt, -amax, amax);
    const double qd_next = qd_[j] + qdd_[j] * dt + 0.5 * jerk * dt * dt;
    const double q_next = q_[j] + qd_[j] * dt + 0.5 * qdd_[j] * dt * dt +
                          (jerk * dt * dt * dt) / 6.0;
    return std::array<double, 3>{q_next, qd_next, qdd_next};
  };

  auto commit_candidate = [&](const Vec6d& vd, bool check_axis_stop) {
    std::array<Vec6d, 3> out{q_, qd_, qdd_};
    for (int j = 0; j < 6; ++j) {
      auto step_j = integrate_axis(j, vd[j]);
      if (check_axis_stop && !brake_mode) {
        const double ab = 0.85 * cfg_.max_joint_acc[j];
        const double jm = cfg_.max_joint_jerk[j];
        const double vn = step_j[1];
        const double an = step_j[2];
        const double sgn = (std::abs(vn) > 1e-12) ? (vn > 0.0 ? 1.0 : -1.0)
                           : (std::abs(an) > 1e-12 ? (an > 0.0 ? 1.0 : -1.0) : 0.0);
        const double qs_j = step_j[0] + sgn * (stopDistanceWithJerk(vn, an, ab, jm) + 0.5 * std::abs(vn) * dt);
        const bool over_goal =
            (err[j] > 0.0 && vn > 0.0 && qs_j > q_goal[j]) ||
            (err[j] < 0.0 && vn < 0.0 && qs_j < q_goal[j]);
        const bool over_lim =
            (vn > 0.0 && qs_j > hi_lim[j]) || (vn < 0.0 && qs_j < lo_lim[j]);
        bool over_stall = false;
        if (q_meas != nullptr && finite((*q_meas)[j])) {
          const double meas_follow_pos = std::max(0.0, qd_meas_est_[j]) * 0.30;
          const double meas_follow_neg = std::max(0.0, -qd_meas_est_[j]) * 0.30;
          if ((vn > 0.0 && qs_j > (*q_meas)[j] + stall_cap + meas_follow_pos) ||
              (vn < 0.0 && qs_j < (*q_meas)[j] - stall_cap - meas_follow_neg)) {
            over_stall = true;
          }
        }
        if (over_goal || over_lim || over_stall) step_j = integrate_axis(j, 0.0);
      }
      out[0][j] = step_j[0];
      out[1][j] = step_j[1];
      out[2][j] = step_j[2];
    }
    return out;
  };

  auto validate_candidate = [&](const std::array<Vec6d, 3>& cand,
                                uint32_t* viol_out) {
    double clear_next = -1.0, clear_stop = -1.0;
    double tilt_next = kNan, tilt_stop = kNan;
    const uint32_t vn = gate.checkViolations(cand[0], planner, self_col_hit, &clear_next, &tilt_next);
    const Vec6d qs = predictStopPoint(cand[0], cand[1], cand[2]) + 0.5 * dt * cand[1];
    const uint32_t vs = gate.checkViolations(qs, planner, self_col_hit, &clear_stop, &tilt_stop);
    *viol_out = vn | vs;
    if (!vn && !vs) return true;
    double clear_before = -1.0, tilt_before = kNan;
    (void)gate.checkViolations(q_, planner, self_col_hit, &clear_before, &tilt_before);
    const bool next_ok =
        !vn || gate.softEscapeAllowed(vn, clear_before, clear_next, tilt_before, tilt_next, 1e-11);
    const bool stop_ok = !vs || (
        gate.softEscapeAllowed(vs, clear_before, clear_stop, tilt_before, tilt_stop, 1e-11) &&
        ((vs & (TV_Z_FLOOR | TV_CAMERA_FLOOR | TV_CAMERA_BOX_FLOOR)) == 0 ||
         clear_stop >= clear_next - 1e-9) &&
        ((vs & TV_TILT) == 0 || !finite(tilt_next) ||
         (finite(tilt_stop) && tilt_stop <= tilt_next + 1e-6)));
    return next_ok && stop_ok;
  };

  uint32_t viol = 0;
  auto cand = commit_candidate(v_des, !brake_mode);
  if (!validate_candidate(cand, &viol)) {
    if (!brake_mode) {
      bool rescued = false;
      if ((viol & TV_HARD_BITS) == 0) {
        for (double alpha : {0.5, 0.25}) {
          auto scaled = commit_candidate(v_des * alpha, true);
          uint32_t v_sc = 0;
          if (validate_candidate(scaled, &v_sc)) {
            cand = scaled;
            viol = v_sc;
            rescued = true;
            break;
          }
        }
        if (!rescued) {
          Vec6d vd_safe = Vec6d::Zero();
          std::array<Vec6d, 3> accepted_c = cand;
          uint32_t v_accepted = viol;
          bool any_added = false;
          for (int j : {2, 3, 4, 5, 0, 1}) {
            if (std::abs(v_des[j]) <= 1e-12) continue;
            Vec6d vd_try = vd_safe;
            vd_try[j] = v_des[j];
            auto c_try = commit_candidate(vd_try, true);
            uint32_t v_try = 0;
            if (validate_candidate(c_try, &v_try)) {
              vd_safe = vd_try;
              accepted_c = c_try;
              v_accepted = v_try;
              any_added = true;
            }
          }
          if (any_added) {
            cand = accepted_c;
            viol = v_accepted;
            rescued = true;
          }
        }
      }
      if (!rescued) {
        cand = commit_candidate(Vec6d::Zero(), false);
        uint32_t viol_stop = 0;
        if (!validate_candidate(cand, &viol_stop)) {
          // Already inside a doomed state or braking past soft floor: keep pure
          // jerk-limited braking and surface the violation bits.
          viol |= viol_stop;
        } else {
          viol = viol_stop;
        }
      }
    }
  }
  last_violations_ = viol;
  q_ = cand[0];
  qd_ = cand[1];
  qdd_ = cand[2];
  return q_;
}

TeleopCore::TeleopCore(const TeleopCoreConfig& cfg, IkPlannerCore& rt_planner,
                       const std::string& urdf_path,
                       const std::string& ee_frame,
                       const std::vector<std::string>& package_dirs)
    : cfg_(cfg), planner_(rt_planner), gate_(cfg.safety), tracker_(cfg) {
  cfg_.validate();
  if (cfg_.leader_one_euro_min_cutoff > 0.0) {
    one_euro_ = std::make_unique<OneEuro6>(cfg_.leader_one_euro_min_cutoff,
                                           cfg_.leader_one_euro_beta);
  }
  Eigen::VectorXd grip_q(2);
  grip_q << cfg_.collision_gripper_q[0], cfg_.collision_gripper_q[1];
  std::optional<CollisionBoxSpec> bracket;
  if (cfg_.collision_camera_bracket_enabled) {
    CollisionBoxSpec b;
    b.size_m = cfg_.collision_camera_bracket_size_m;
    b.xyz_m = cfg_.collision_camera_bracket_xyz_m;
    b.rpy = cfg_.collision_camera_bracket_rpy;
    bracket = b;
  }
  collision_guard_ = std::make_unique<SelfCollisionGuard>(
      urdf_path, ee_frame, 6, package_dirs, grip_q, bracket,
      cfg_.self_collision_check_hz);
  resetFilters();
}

void TeleopCore::validateCollisionSetup(
    const TeleopCoreConfig& cfg, const std::string& urdf_path,
    const std::string& ee_frame, const std::vector<std::string>& package_dirs) {
  cfg.validate();
  IkPlannerCore planner(urdf_path, ee_frame, 6, IkParams{}, 0.0);
  Eigen::VectorXd grip_q(2);
  grip_q << cfg.collision_gripper_q[0], cfg.collision_gripper_q[1];
  std::optional<CollisionBoxSpec> bracket;
  if (cfg.collision_camera_bracket_enabled) {
    CollisionBoxSpec b;
    b.size_m = cfg.collision_camera_bracket_size_m;
    b.xyz_m = cfg.collision_camera_bracket_xyz_m;
    b.rpy = cfg.collision_camera_bracket_rpy;
    bracket = b;
  }
  planner.initCollisionModel(package_dirs, grip_q, bracket);
  if (!planner.collisionReady()) {
    throw std::runtime_error(
        "teleop cpp collision model unavailable (fail-closed)");
  }
}

TeleopCore::~TeleopCore() = default;

void TeleopCore::pushLeaderSample(const std::array<double, 7>& raw_deg,
                                  double t_mono, bool ok, int err_code) {
  LeaderSample s;
  s.raw_deg = raw_deg;
  s.t_mono = t_mono;
  s.ok = ok;
  s.err_code = err_code;
  s.epoch = leader_push_seq_.fetch_add(1, std::memory_order_acq_rel) + 1;
  leader_slot_.write(s);
  leader_t_mono_.store(t_mono, std::memory_order_relaxed);
}

void TeleopCore::pushJointTarget(const Vec6d& q_goal, const Vec6d& qd_goal,
                                 double t_mono, bool ok) {
  JointTargetSample s;
  s.q_goal = q_goal;
  s.qd_goal = qd_goal;
  s.t_mono = t_mono;
  s.ok = ok;
  s.epoch = joint_push_seq_.fetch_add(1, std::memory_order_acq_rel) + 1;
  joint_target_slot_.write(s);
}

void TeleopCore::requestArm() {
  ownership_wanted_.store(true, std::memory_order_release);
  commands_.fetch_or(CMD_ARM, std::memory_order_acq_rel);
}
void TeleopCore::requestArmWithSeed(const Vec6d& q0) {
  arm_seed_slot_.write(q0);
  has_arm_seed_req_.store(true, std::memory_order_release);
  ownership_wanted_.store(true, std::memory_order_release);
  commands_.fetch_or(CMD_ARM, std::memory_order_acq_rel);
}
void TeleopCore::requestStartAlign() { commands_.fetch_or(CMD_START_ALIGN, std::memory_order_acq_rel); }
void TeleopCore::requestCancelAlign() { commands_.fetch_or(CMD_CANCEL_ALIGN, std::memory_order_acq_rel); }
void TeleopCore::requestFreeze() { commands_.fetch_or(CMD_FREEZE, std::memory_order_acq_rel); }
void TeleopCore::requestDisarm() { commands_.fetch_or(CMD_DISARM, std::memory_order_acq_rel); }
void TeleopCore::requestClearEstop() { commands_.fetch_or(CMD_CLEAR_ESTOP, std::memory_order_acq_rel); }
void TeleopCore::requestEstop() {
  ownership_wanted_.store(true, std::memory_order_release);
  commands_.fetch_or(CMD_ESTOP, std::memory_order_acq_rel);
}
void TeleopCore::requestPrecision(bool enabled) {
  precision_req_.store(enabled, std::memory_order_release);
  commands_.fetch_or(CMD_PRECISION, std::memory_order_acq_rel);
}
void TeleopCore::requestClutch(bool engaged) {
  clutch_req_engaged_.store(engaged, std::memory_order_release);
  commands_.fetch_or(CMD_CLUTCH, std::memory_order_acq_rel);
}
void TeleopCore::requestEngageRelative() {
  commands_.fetch_or(CMD_RELATIVE_ENGAGE, std::memory_order_acq_rel);
}

void TeleopCore::cancelUnappliedArm() {
  if (!arm_applied_.load(std::memory_order_acquire)) {
    commands_.fetch_and(~(CMD_ARM | CMD_START_ALIGN | CMD_DISARM),
                        std::memory_order_acq_rel);
    has_arm_seed_req_.store(false, std::memory_order_release);
    ownership_wanted_.store(false, std::memory_order_release);
  }
}

double TeleopCore::unwrapDeg(double angle_deg, double lo_deg, double hi_deg) {
  // Exact match to JointMapCalibration.unwrap_deg: wrap into center +- 180 deg.
  const double center = 0.5 * (lo_deg + hi_deg);
  const double lo = center - 180.0;
  const double hi = center + 180.0;
  const double v = angle_deg;
  for (int k = 0; k < 64; ++k) {
    for (double sign : {1.0, -1.0}) {
      const double cand = v + sign * k * 360.0;
      if (cand >= lo && cand <= hi) return cand;
    }
  }
  return v - std::round((v - center) / 360.0) * 360.0;
}

double TeleopCore::unwrapContinuousDeg(double angle_deg, double ref_deg) {
  double cand = angle_deg;
  while (cand - ref_deg > 180.0) cand -= 360.0;
  while (cand - ref_deg < -180.0) cand += 360.0;
  return cand;
}

double TeleopCore::unwrapCenterDeg(int joint_idx) const {
  const JointMapEntry& e = cfg_.joints[joint_idx];
  const double lo_rad = cfg_.safety.joint_lo[joint_idx];
  const double hi_rad = cfg_.safety.joint_hi[joint_idx];
  const double center_rad = 0.5 * (lo_rad + hi_rad);
  return e.leader_zero_deg +
      ((center_rad - e.follower_zero_rad) / (e.direction * e.scale)) * 180.0 / kPi;
}

std::pair<Vec6d, double> TeleopCore::mapLeader(
    const std::array<double, 7>& leader_deg, bool update_state,
    std::array<double, 6>* unwrapped_out) {
  Vec6d q;
  std::array<double, 6> unw{};
  for (int j = 0; j < 6; ++j) {
    const JointMapEntry& e = cfg_.joints[j];
    const double raw = leader_deg[e.leader_id];
    const double ref = !has_prev_unwrapped_ ? unwrapCenterDeg(j) : prev_unwrapped_deg_[j];
    const double a = unwrapContinuousDeg(raw, ref);
    unw[j] = a;
    q[j] = e.follower_zero_rad + e.direction * e.scale *
           (a - e.leader_zero_deg) * kPi / 180.0;
  }
  double grip = 0.0;
  const JointMapEntry& ge = cfg_.joints[6];
  const double rawg = leader_deg[ge.leader_id];
  const double closed = finite(ge.leader_closed_deg) ? ge.leader_closed_deg
                                                     : ge.leader_range_deg[0];
  const double open = finite(ge.leader_open_deg) ? ge.leader_open_deg
                                                 : ge.leader_range_deg[1];
  const double rg = unwrapDeg(rawg, std::min(closed, open), std::max(closed, open));
  const double denom = open - closed;
  if (std::abs(denom) < 25.0)
    throw std::invalid_argument("gripper leader measured travel must be >= 25 deg");
  const double ratio = clampd((rg - closed) / (denom * cfg_.gripper_leader_open_ratio), 0.0, 1.0);
  double glo = std::min(ge.follower_limit_rad[0], ge.follower_limit_rad[1]);
  double ghi = std::max(ge.follower_limit_rad[0], ge.follower_limit_rad[1]);
  ghi = std::min(ghi, cfg_.gripper_open_max_rad);
  grip = clampd(glo + ratio * (ghi - glo), glo, ghi);
  if (update_state) {
    for (int j = 0; j < 6; ++j) prev_unwrapped_deg_[j] = unw[j];
    has_prev_unwrapped_ = true;
    last_leader_raw_ = leader_deg;
  }
  if (unwrapped_out) *unwrapped_out = unw;
  return {q, grip};
}

void TeleopCore::resetFilters() {
  if (one_euro_) one_euro_->reset();
  has_q_filt_ = false;
  axis_moving_.fill(false);
  axis_still_since_.fill(0.0);
  has_prev_grip_raw_ = false;
  pinch_hold_until_ = 0.0;
  precision_mode_.store(false, std::memory_order_release);
  has_prec_anchor_ = false;
  has_prev_q_target_ = false;
  last_qd_target_.setZero();
}


void TeleopCore::resetClutch() {
  clutch_braking_.store(false, std::memory_order_release);
  clutch_engaged_.store(false, std::memory_order_release);
  clutch_offset_active_.store(false, std::memory_order_release);
  clutch_pause_start_t_.store(-1.0, std::memory_order_release);
  clutch_offset_.setZero();
}

bool TeleopCore::offsetWithinCap(const Vec6d& off) const {
  for (int j = 0; j < 6; ++j)
    if (std::abs(off[j]) > cfg_.clutch_max_offset_rad[j] + 1e-9) return false;
  return true;
}

void TeleopCore::enterFault(int reason_code) {
  reason_code_ = reason_code;
  resetClutch();
  state_.store(TELEOP_FAULT_HOLD, std::memory_order_release);
  align_active_.store(false, std::memory_order_release);
  q_target_ = q_cmd_;
  qd_target_.setZero();
  braking_to_hold_ = true;
  has_q_safe_ = true;
  last_recording_allowed_ = false;
  last_bridge_violations_ = 0;
}

void TeleopCore::applyCommands(const double q_meas[6], bool meas_ok) {
  const int bits = commands_.exchange(0, std::memory_order_acq_rel);
  if (!bits) return;
  Vec6d qm = q_cmd_;
  if (meas_ok) for (int i = 0; i < 6; ++i) qm[i] = q_meas[i];

  auto begin_brake = [&](int st, bool shutdown) {
    if (st >= 0) state_.store(st, std::memory_order_release);
    align_active_.store(false, std::memory_order_release);
    q_target_ = q_cmd_;
    qd_target_.setZero();
    braking_to_hold_ = true;
    shutdown_pending_ = shutdown;
    has_q_safe_ = true;
    last_recording_allowed_ = false;
    last_bridge_violations_ = 0;
  };

  // ARM is applied before START_ALIGN in the same command batch; otherwise a
  // back-to-back arm()+start_align() pair would erase the align request.
  if (bits & CMD_ARM) {
    Vec6d seed_q = q_cmd_;
    bool have_seed = false;
    if (has_arm_seed_req_.exchange(false, std::memory_order_acq_rel)) {
      Vec6d tmp;
      if (arm_seed_slot_.read(tmp) && tmp.allFinite()) {
        seed_q = tmp;
        have_seed = true;
      }
    }
    if (state() == TELEOP_DISARMED || state() == TELEOP_FAULT_HOLD) {
      if (!meas_ok && !have_seed && !has_q_safe_) {
        // Never fall back to Vec6d::Zero() if follower feedback is missing and
        // no arm seed / prior safe pose exists (AGENTS §4).
        ownership_wanted_.store(false, std::memory_order_release);
        arm_applied_.store(false, std::memory_order_release);
        state_.store(TELEOP_FAULT_HOLD, std::memory_order_release);
        resetClutch();
        reason_code_ = 1;
        return;
      }
      ownership_wanted_.store(true, std::memory_order_release);
      q_safe_ = meas_ok ? qm : (have_seed ? seed_q : q_safe_);
      q_cmd_ = q_safe_;
      qd_cmd_.setZero();
      qdd_cmd_.setZero();
      q_target_ = q_safe_;
      qd_target_.setZero();
      has_q_safe_ = true;
      arm_applied_.store(true, std::memory_order_release);
      tracker_.reset(q_safe_, Vec6d::Zero(), Vec6d::Zero());
      resetFilters();
      resetClutch();
      has_prev_unwrapped_ = false;
      active_target_source_ = 0;
      braking_to_hold_ = false;
      freeze_hold_ = false;
      shutdown_pending_ = false;
      last_recording_allowed_ = false;
      last_align_err_deg_ = 0.0;
      last_bridge_violations_ = 0;
      reason_code_ = 0;
      state_.store(TELEOP_ALIGNING, std::memory_order_release);
      align_active_.store(false, std::memory_order_release);
    }
  }
  if ((bits & CMD_CLEAR_ESTOP) && state() == TELEOP_ESTOP_HOLD) {
    state_.store(TELEOP_ALIGNING, std::memory_order_release);
    freeze_hold_ = false;
    resetFilters();
    resetClutch();
    has_prev_unwrapped_ = false;
    active_target_source_ = 0;
    last_leader_ok_t_ = -1.0;
    last_joint_ok_t_ = -1.0;
    last_leader_sample_ok_ = true;
    last_recording_allowed_ = false;
    last_bridge_violations_ = 0;
    reason_code_ = 0;
    if (!braking_to_hold_ && meas_ok) {
      q_safe_ = qm;
      q_cmd_ = qm;
      qd_cmd_.setZero();
      qdd_cmd_.setZero();
      q_target_ = qm;
      qd_target_.setZero();
      tracker_.reset(qm, Vec6d::Zero(), Vec6d::Zero());
    }
  }
  if (bits & CMD_START_ALIGN) {
    if (state() == TELEOP_ALIGNING) {
      freeze_hold_ = false;
      align_active_.store(true, std::memory_order_release);
    }
  }
  if (bits & CMD_CANCEL_ALIGN) {
    if (state() == TELEOP_ALIGNING) begin_brake(TELEOP_ALIGNING, false);
  }
  if (bits & CMD_FREEZE) {
    if (state() == TELEOP_ACTIVE || state() == TELEOP_ALIGNING) {
      freeze_hold_ = true;
      resetClutch();
      begin_brake(TELEOP_ALIGNING, false);
    }
  }
  if (bits & CMD_DISARM) {
    if (state() != TELEOP_DISARMED) {
      resetClutch();
      begin_brake(-1, true);
    }
  }
  if (bits & CMD_ESTOP) {
    if (!arm_applied_.load(std::memory_order_acquire) && meas_ok) {
      q_safe_ = qm;
      q_cmd_ = qm;
      qd_cmd_.setZero();
      qdd_cmd_.setZero();
      q_target_ = qm;
      qd_target_.setZero();
      has_q_safe_ = true;
      arm_applied_.store(true, std::memory_order_release);
      tracker_.reset(qm, Vec6d::Zero(), Vec6d::Zero());
    }
    ownership_wanted_.store(true, std::memory_order_release);
    resetClutch();
    begin_brake(TELEOP_ESTOP_HOLD, false);
    reason_code_ = 5;
  }
  if (bits & CMD_PRECISION) {
    const bool on = precision_req_.load(std::memory_order_acquire);
    if (on && state() == TELEOP_ACTIVE && has_q_safe_ && has_last_q_map_) {
      precision_mode_.store(true, std::memory_order_release);
      // Anchor on the clutched map (raw map + current clutch offset).
      prec_leader_anchor_ = last_q_map_ + clutch_offset_;
      prec_follower_anchor_ = q_safe_;
      has_prec_anchor_ = true;
      axis_moving_.fill(false);
      axis_still_since_.fill(0.0);
      if (one_euro_) one_euro_->reset();
    } else {
      precision_mode_.store(false, std::memory_order_release);
      has_prec_anchor_ = false;
      has_prev_q_target_ = false;
      last_qd_target_.setZero();
      if (one_euro_) one_euro_->reset();
    }
  }
  if (bits & CMD_CLUTCH) {
    const bool want = clutch_req_engaged_.load(std::memory_order_acquire);
    if (want) {
      // CLUTCH_BRAKE: keep recording through the soft-brake curve; the brake
      // displacement (~0.18 rad) is real data required for later stitching.
      if (state() == TELEOP_ACTIVE &&
          !clutch_engaged_.load(std::memory_order_acquire) &&
          !clutch_braking_.load(std::memory_order_acquire)) {
        clutch_braking_.store(true, std::memory_order_release);
        q_target_ = q_cmd_;
        qd_target_.setZero();
        braking_to_hold_ = true;
        shutdown_pending_ = false;
        has_q_safe_ = true;
      }
    } else if (clutch_braking_.load(std::memory_order_acquire) &&
               state() == TELEOP_ACTIVE) {
      // Released mid-brake: cancel the clutch when the current offset fits the
      // per-axis caps (no pause hole); otherwise continue braking into HOLD.
      // NOTE: do NOT tracker_.reset() here — the follower may still be
      // decelerating at up to 1.4 rad/s and zeroing the tracker's vel/acc
      // state injects an unbounded jerk step (breaks C2). The tracker
      // continues smoothly from its current state instead.
      const Vec6d cand_off = q_cmd_ - last_q_map_;
      if (meas_ok && has_last_q_map_ && last_leader_sample_ok_ &&
          offsetWithinCap(cand_off)) {
        clutch_braking_.store(false, std::memory_order_release);
        braking_to_hold_ = false;
        clutch_offset_ = cand_off;
        clutch_offset_active_.store(true, std::memory_order_release);
        clutch_pause_start_t_.store(-1.0, std::memory_order_release);
        if (precision_mode_.load(std::memory_order_acquire) && has_prec_anchor_) {
          prec_leader_anchor_ = q_cmd_;
          prec_follower_anchor_ = q_cmd_;
        }
        q_safe_ = q_cmd_;
        q_target_ = q_cmd_;
        qd_target_.setZero();
        if (one_euro_) one_euro_->reset();
        has_prev_q_target_ = false;
        last_qd_target_.setZero();
        axis_moving_.fill(false);
        axis_still_since_.fill(0.0);
        last_active_t_ = -1.0;
      }
    } else if (clutch_engaged_.load(std::memory_order_acquire) &&
               state() == TELEOP_ACTIVE) {
      // Release from HOLD: re-anchor the 1:1 coupling with a stored offset so
      // the follower resumes without any jump. Reject stays in CLUTCH_HOLD.
      const Vec6d cand_off = q_cmd_ - last_q_map_;
      if (meas_ok && has_last_q_map_ && last_leader_sample_ok_ &&
          offsetWithinCap(cand_off)) {
        clutch_offset_ = cand_off;
        clutch_offset_active_.store(true, std::memory_order_release);
        clutch_pause_start_t_.store(-1.0, std::memory_order_release);
        clutch_engaged_.store(false, std::memory_order_release);
        if (precision_mode_.load(std::memory_order_acquire) && has_prec_anchor_) {
          prec_leader_anchor_ = q_cmd_;
          prec_follower_anchor_ = q_cmd_;
        }
        if (one_euro_) one_euro_->reset();
        has_prev_q_target_ = false;
        last_qd_target_.setZero();
        axis_moving_.fill(false);
        axis_still_since_.fill(0.0);
        q_safe_ = q_cmd_;
        q_target_ = q_cmd_;
        qd_target_.setZero();
        tracker_.reset(q_cmd_, Vec6d::Zero(), Vec6d::Zero());
        last_active_t_ = -1.0;
      }
    }
  }
  if (bits & CMD_RELATIVE_ENGAGE) {
    // 20261209-01 T1: relative takeover from ALIGNING (V while not engaged).
    // Skips the >=tol absolute re-align requirement: the leader resumes as a
    // relative offset clamped by per-axis caps, fail-closed otherwise.
    if (state() == TELEOP_ALIGNING &&
        !align_active_.load(std::memory_order_acquire) && !freeze_hold_ &&
        !braking_to_hold_ && meas_ok && has_last_q_map_ &&
        last_leader_sample_ok_ &&
        collision_guard_->checks() > 0 && !collision_guard_->hit()) {
      const Vec6d cand_off = q_cmd_ - last_q_map_;
      const uint32_t hardv =
          gate_.checkViolations(q_cmd_, planner_, false) & TV_HARD_BITS;
      if (hardv == 0 && offsetWithinCap(cand_off)) {
        clutch_offset_ = cand_off;
        clutch_offset_active_.store(true, std::memory_order_release);
        clutch_pause_start_t_.store(-1.0, std::memory_order_release);
        q_safe_ = q_cmd_;
        q_target_ = q_cmd_;
        qd_target_.setZero();
        has_q_safe_ = true;
        resetFilters();
        last_active_t_ = -1.0;
        state_.store(TELEOP_ACTIVE, std::memory_order_release);
        last_recording_allowed_ = true;
      }
    }
  }
}

BridgeStepResult TeleopCore::processLeaderSample(
    const std::array<double, 7>& leader_deg, const Vec6d& q_follower,
    double now, bool sample_fresh) {
  BridgeStepResult out;
  out.state = state();
  out.q_cmd = has_q_safe_ ? q_safe_ : q_follower;
  out.grip_rad = grip_safe_;
  const double tnow = now;
  const Vec6d q_cur = q_follower;

  std::pair<Vec6d, double> mapped;
  try {
    mapped = mapLeader(leader_deg, true, nullptr);
  } catch (...) {
    enterFault(2);
    out.state = state();
    out.q_cmd = q_safe_;
    out.reason_code = reason_code_;
    return out;
  }
  const Vec6d q_map = mapped.first;
  const double grip_map = mapped.second;
  last_q_map_ = q_map;
  q_map_last_ = q_map;
  has_last_q_map_ = true;
  if (sample_fresh) last_leader_ok_t_ = tnow;

  if (!has_q_safe_) {
    q_safe_ = q_cur;
    has_q_safe_ = true;
  }
  const int st0 = state();
  if (st0 == TELEOP_ESTOP_HOLD) {
    out.state = st0;
    out.q_cmd = q_safe_;
    out.reason_code = 5;
    return out;
  }

  // Precision scaling happens before wall clamping and before denoising,
  // exactly as TeleopSafetyBridge.update does. The stored clutch offset (zero
  // until first re-engage) is applied to the raw leader map first.
  const Vec6d q_clutched = q_map + clutch_offset_;
  Vec6d q_map_scaled = q_clutched;
  if (precision_mode_.load(std::memory_order_acquire) && st0 == TELEOP_ACTIVE &&
      has_prec_anchor_) {
    q_map_scaled = prec_follower_anchor_ +
        cfg_.precision_scale * (q_clutched - prec_leader_anchor_);
  }
  Vec6d q_map_eff = q_map_scaled;
  const double margin = cfg_.safety.joint_margin_deg * kPi / 180.0;
  if (cfg_.safety.wall_slide_mode) {
    for (int j = 0; j < 6; ++j)
      q_map_eff[j] = clampd(q_map_eff[j],
                            cfg_.safety.joint_lo[j] + margin,
                            cfg_.safety.joint_hi[j] - margin);
  }
  double err_deg = 0.0, err_safe_deg = 0.0;
  for (int j = 0; j < 6; ++j) {
    err_deg = std::max(err_deg, std::abs(q_map_eff[j] - q_cur[j]) * 180.0 / kPi);
    err_safe_deg = std::max(err_safe_deg, std::abs(q_map_eff[j] - q_safe_[j]) * 180.0 / kPi);
  }
  align_err_deg_.store(err_deg, std::memory_order_relaxed);

  if (st0 == TELEOP_DISARMED || st0 == TELEOP_FAULT_HOLD) {
    resetFilters();
    out.state = st0;
    out.q_cmd = q_safe_;
    out.align_err_deg = err_deg;
    return out;
  }

  // CLUTCH_HOLD: the follower is frozen while the leader map keeps tracking
  // above, so a release re-anchors with zero jump. Grip target stays locked.
  if (clutch_engaged_.load(std::memory_order_acquire) && st0 == TELEOP_ACTIVE) {
    out.state = TELEOP_ACTIVE;
    out.q_cmd = q_safe_;
    out.grip_rad = grip_safe_;
    out.align_err_deg = err_deg;
    out.recording_allowed = false;
    return out;
  }

  bool just_engaged = false;
  if (st0 == TELEOP_ALIGNING) {
    if (!freeze_hold_ && err_deg <= cfg_.engage_tol_deg) {
      state_.store(TELEOP_ACTIVE, std::memory_order_release);
      align_active_.store(false, std::memory_order_release);
      last_active_t_ = tnow;
      just_engaged = true;
    } else {
      out.state = TELEOP_ALIGNING;
      out.q_cmd = q_safe_;
      out.grip_rad = grip_safe_;
      out.align_err_deg = err_deg;
      return out;
    }
  }

  const double dt = (just_engaged || last_active_t_ < 0.0)
      ? 1.0 / cfg_.poll_hz
      : clampd(tnow - last_active_t_, 0.002, 0.10);
  Vec6d q_target = q_map_scaled;
  bool clamped_joint_wall = false;
  if (cfg_.safety.wall_slide_mode && (q_map_eff - q_target).cwiseAbs().maxCoeff() > 1e-9) {
    clamped_joint_wall = true;
    q_target = q_map_eff;
  }

  // Denoising: One-Euro + hysteresis hover lock, or the continuous soft
  // deadzone when hover locking is disabled. The legacy hard deadzone is only
  // used when soft_deadzone_enabled=false and One-Euro is off.
  const bool use_hover = cfg_.hover_lock_arm_deg > 0.0 || cfg_.hover_lock_wrist_deg > 0.0;
  if (one_euro_) {
    if (just_engaged || !one_euro_->initialized()) {
      one_euro_->reset();
      (void)one_euro_->filter(q_safe_, tnow - dt);
    }
    q_target = one_euro_->filter(q_target, tnow);
    if (use_hover) {
      const double lo_deg = cfg_.leader_deadzone_deg > 0.0
          ? std::min(cfg_.leader_deadzone_deg, 0.25) : 0.20;
      const double lo_rad = lo_deg * kPi / 180.0;
      for (int j = 0; j < 6; ++j) {
        const double hi_deg = j < 3 ? cfg_.hover_lock_arm_deg : cfg_.hover_lock_wrist_deg;
        const double hi_rad = std::max(lo_rad, hi_deg * kPi / 180.0);
        const double errj = q_target[j] - q_safe_[j];
        const double aerr = std::abs(errj);
        if (!axis_moving_[j]) {
          if (aerr <= hi_rad) {
            q_target[j] = q_safe_[j];
          } else {
            axis_moving_[j] = true;
            axis_still_since_[j] = tnow;
            q_target[j] = q_safe_[j] + std::copysign(aerr - hi_rad, errj);
          }
        } else {
          if (aerr <= lo_rad) {
            q_target[j] = q_safe_[j];
            if (axis_still_since_[j] <= 0.0) axis_still_since_[j] = tnow;
            else if (tnow - axis_still_since_[j] >= cfg_.hover_lock_hold_s) axis_moving_[j] = false;
          } else {
            axis_still_since_[j] = tnow;
            q_target[j] = q_safe_[j] + std::copysign(aerr - lo_rad, errj);
          }
        }
      }
    } else if (cfg_.leader_deadzone_deg > 0.0) {
      const double dz = cfg_.leader_deadzone_deg * kPi / 180.0;
      for (int j = 0; j < 6; ++j) {
        const double d = q_target[j] - q_safe_[j];
        const double ad = std::abs(d);
        q_target[j] = ad <= dz ? q_safe_[j]
                               : q_safe_[j] + std::copysign(ad - dz, d);
      }
    }
  } else {
    if (cfg_.leader_deadzone_deg > 0.0) {
      const double dz = cfg_.leader_deadzone_deg * kPi / 180.0;
      for (int j = 0; j < 6; ++j) {
        const double d = q_target[j] - q_safe_[j];
        const double ad = std::abs(d);
        if (cfg_.soft_deadzone_enabled)
          q_target[j] = ad <= dz ? q_safe_[j]
                                 : q_safe_[j] + std::copysign(ad - dz, d);
        else if (ad < dz) q_target[j] = q_safe_[j];
      }
    }
    if (cfg_.leader_filter_alpha < 1.0) {
      if (!has_q_filt_ || just_engaged) q_filt_ = q_safe_;
      const double a = cfg_.leader_filter_alpha;
      q_filt_ = a * q_target + (1.0 - a) * q_filt_;
      q_target = q_filt_;
      has_q_filt_ = true;
    }
  }

  // Pinch shield uses raw trigger degrees/sec (not the mapped 0.65-truncated
  // radian value), and suppresses only the continuous <=4deg wrist band.
  if (cfg_.pinch_hold_s > 0.0) {
    const JointMapEntry& ge = cfg_.joints[6];
    const double closed = finite(ge.leader_closed_deg) ? ge.leader_closed_deg : ge.leader_range_deg[0];
    const double open = finite(ge.leader_open_deg) ? ge.leader_open_deg : ge.leader_range_deg[1];
    const double grip_raw_deg = unwrapDeg(leader_deg[6], std::min(closed, open), std::max(closed, open));
    const double ramp_s = cfg_.pinch_release_ramp_s;
    if (!just_engaged && has_prev_grip_raw_ &&
        std::abs(grip_raw_deg - prev_grip_raw_deg_) / std::max(dt, 1e-3) > cfg_.pinch_trigger_deg_s) {
      pinch_hold_until_ = std::max(pinch_hold_until_, tnow + cfg_.pinch_hold_s + ramp_s);
    }
    prev_grip_raw_deg_ = grip_raw_deg;
    has_prev_grip_raw_ = true;
    prev_grip_map_ = grip_map;
    has_prev_grip_map_ = true;
    if (tnow <= pinch_hold_until_) {
      double scale = 1.0;
      if (ramp_s > 0.0) scale = std::min(1.0, std::max(0.0, pinch_hold_until_ - tnow) / ramp_s);
      const double guard = 4.0 * kPi / 180.0 * scale;
      for (int j = 3; j < 6; ++j) {
        const double d = q_target[j] - q_safe_[j];
        const double ad = std::abs(d);
        q_target[j] = ad <= guard ? q_safe_[j]
                                  : q_safe_[j] + std::copysign(ad - guard, d);
      }
    }
  }

  double grip_eff = grip_map;
  if (cfg_.leader_deadzone_deg > 0.0 && !just_engaged &&
      std::abs(grip_eff - grip_safe_) < 0.04) grip_eff = grip_safe_;

  Vec6d vmax_eff;
  for (int j = 0; j < 6; ++j) vmax_eff[j] = cfg_.max_joint_vel[j] * cfg_.vel_scale;
  Vec6d qd_est = Vec6d::Zero();
  if (one_euro_ && one_euro_->initialized() && !just_engaged) {
    qd_est = one_euro_->dx();
    for (int j = 0; j < 6; ++j) qd_est[j] = clampd(qd_est[j], -vmax_eff[j], vmax_eff[j]);
  } else if (has_prev_q_target_ && !just_engaged) {
    qd_est = (q_target - prev_q_target_) / std::max(dt, 1e-3);
    for (int j = 0; j < 6; ++j) qd_est[j] = clampd(qd_est[j], -vmax_eff[j], vmax_eff[j]);
  }
  prev_q_target_ = q_target;
  has_prev_q_target_ = true;
  last_qd_target_ = qd_est;

  Vec6d q_base = q_safe_;
  if (cfg_.max_lead_deg > 0.0) {
    for (int j = 0; j < 6; ++j) {
      const double lead = q_base[j] - q_cur[j];
      const double want = q_target[j] - q_cur[j];
      if (lead * want < 0.0) {
        q_base[j] = q_cur[j];
        if (has_q_filt_) q_filt_[j] = q_cur[j];
      }
    }
  }
  // Native tracking owns exact vmax/amax/jmax continuity, so the bridge output
  // is the real target rather than a single 20 ms microstep (cruise semantics).
  Vec6d q_step = q_target;
  if (cfg_.max_lead_deg > 0.0) {
    Vec6d q_anchor = q_base;
    double lead_scale = 1.0;
    for (int j = 0; j < 6; ++j) {
      const double cap = std::max(cfg_.max_lead_deg * kPi / 180.0, vmax_eff[j] * 0.16);
      const double lo_j = q_cur[j] - cap;
      const double hi_j = q_cur[j] + cap;
      q_anchor[j] = clampd(q_anchor[j], lo_j, hi_j);
      const double d = q_step[j] - q_anchor[j];
      if (d > 1e-12 && q_step[j] > hi_j) {
        if (hi_j - q_anchor[j] > 1e-6) {
          lead_scale = std::min(lead_scale, (hi_j - q_anchor[j]) / d);
        } else {
          q_step[j] = hi_j;
        }
      } else if (d < -1e-12 && q_step[j] < lo_j) {
        if (q_anchor[j] - lo_j > 1e-6) {
          lead_scale = std::min(lead_scale, (q_anchor[j] - lo_j) / (-d));
        } else {
          q_step[j] = lo_j;
        }
      }
    }
    if (lead_scale < 1.0) q_step = q_anchor + clampd(lead_scale, 0.0, 1.0) * (q_step - q_anchor);
  }

  const bool col_hit = collision_guard_->checks() > 0 && collision_guard_->hit();
  const uint32_t violations = gate_.checkViolations(q_step, planner_, col_hit);
  if (violations) {
    if (cfg_.safety.wall_slide_mode) {
      const bool hard = (violations & (TV_FK_ERROR | TV_CAMERA_FK_ERROR | TV_SELF_COLLISION)) != 0;
      if (hard) {
        last_qd_target_.setZero();
        out.state = TELEOP_ACTIVE;
        out.q_cmd = q_safe_;
        out.grip_rad = grip_safe_;
        out.align_err_deg = err_deg;
        out.recording_allowed = false;
        out.violations = violations;
        return out;
      }
      const Vec6d proj_base = !gate_.checkViolations(q_base, planner_, col_hit) ? q_base : q_safe_;
      const Vec6d q_proj = gate_.projectSafeStep(proj_base, q_step, planner_, col_hit);
      for (int j = 0; j < 6; ++j)
        last_qd_target_[j] = clampd((q_proj[j] - proj_base[j]) / std::max(dt, 1e-3),
                                    -vmax_eff[j], vmax_eff[j]);
      last_active_t_ = tnow;
      q_safe_ = q_proj;
      if (has_q_filt_) q_filt_ = q_proj;
      grip_safe_ = grip_eff;
      out.state = TELEOP_ACTIVE;
      out.q_cmd = q_safe_;
      out.qd_target = last_qd_target_;
      out.grip_rad = grip_safe_;
      out.align_err_deg = err_deg;
      out.recording_allowed = true;
      out.violations = violations | (clamped_joint_wall ? TV_JOINT_LIMIT : 0u);
      return out;
    }
    if (err_safe_deg > cfg_.engage_tol_deg) {
      state_.store(TELEOP_ALIGNING, std::memory_order_release);
      resetFilters();
      last_active_t_ = -1.0;
    }
    out.state = state();
    out.q_cmd = q_safe_;
    out.grip_rad = grip_safe_;
    out.align_err_deg = err_deg;
    out.recording_allowed = false;
    out.violations = violations;
    return out;
  }

  last_active_t_ = tnow;
  q_safe_ = q_step;
  grip_safe_ = grip_eff;
  out.state = TELEOP_ACTIVE;
  out.q_cmd = q_step;
  out.qd_target = qd_est;
  out.grip_rad = grip_eff;
  out.align_err_deg = err_deg;
  out.recording_allowed = true;
  out.violations = clamped_joint_wall ? TV_JOINT_LIMIT : 0u;
  return out;
}

void TeleopCore::publishState(const BridgeStepResult& out) {
  grip_target_.store(out.grip_rad, std::memory_order_relaxed);
  violations_.store(out.violations, std::memory_order_relaxed);
}

BridgeStepResult TeleopCore::stepBridgePure(
    const std::array<double, 7>& leader_deg, const Vec6d& q_follower,
    double now) {
  applyCommands(q_follower.data(), true);
  return processLeaderSample(leader_deg, q_follower, now, true);
}

BridgeStepResult TeleopCore::tick500Hz(double now, double dt,
                                       const double q_meas[6], bool meas_ok) {
  applyCommands(q_meas, meas_ok);
  Vec6d qm = q_cmd_;
  if (meas_ok) for (int i = 0; i < 6; ++i) qm[i] = q_meas[i];
  if (meas_ok) collision_guard_->publishProbe(qm);

  BridgeStepResult out;
  out.state = state();
  out.q_cmd = q_cmd_;
  out.grip_rad = grip_safe_;
  if (out.state == TELEOP_ACTIVE && !braking_to_hold_) {
    out.recording_allowed = last_recording_allowed_;
    out.align_err_deg = last_align_err_deg_;
    out.violations = last_bridge_violations_;
  } else if (out.state == TELEOP_ALIGNING) {
    out.align_err_deg = last_align_err_deg_;
  }

  if (!meas_ok && state() != TELEOP_DISARMED && !braking_to_hold_) enterFault(1);

  bool fresh_leader = false;
  std::array<double, 7> leader{};
  LeaderSample ls;
  const bool have_leader_slot = leader_slot_.read(ls);
  if (have_leader_slot) {
    if (!ls.ok) {
      last_leader_sample_ok_ = false;
    } else if (ls.epoch != last_leader_epoch_processed_ ||
               ls.t_mono != last_leader_t_mono_processed_) {
      last_leader_sample_ok_ = true;
      leader = ls.raw_deg;
      fresh_leader = true;
    }
  }
  JointTargetSample js;
  bool fresh_joint = false;
  if (joint_target_slot_.read(js)) {
    fresh_joint = (js.epoch != last_joint_epoch_processed_ ||
                   js.t_mono != last_joint_t_mono_processed_) &&
                  js.ok;
  }

  if (!braking_to_hold_ && fresh_joint) {
    last_joint_epoch_processed_ = js.epoch;
    last_joint_t_mono_processed_ = js.t_mono;
    last_joint_ok_t_ = now;
    active_target_source_ = 2;
    q_target_ = js.q_goal;
    qd_target_ = js.qd_goal;
    last_recording_allowed_ = false;
    last_bridge_violations_ = 0;
    if (state() == TELEOP_ALIGNING) state_.store(TELEOP_ACTIVE, std::memory_order_release);
  } else if (fresh_leader && (state() == TELEOP_ALIGNING || state() == TELEOP_ACTIVE) &&
             (clutch_braking_.load(std::memory_order_acquire) ||
              clutch_engaged_.load(std::memory_order_acquire))) {
    // 20261209-01 T1: during clutch brake/hold the follower stays put, but the
    // leader map + unwrap state keep tracking so a release can re-anchor with
    // zero jump. Grip target stays latched at grip_safe_ (held-object safety).
    last_leader_epoch_processed_ = ls.epoch;
    last_leader_t_mono_processed_ = ls.t_mono;
    active_target_source_ = 1;
    try {
      auto mapped = mapLeader(leader, true, nullptr);
      last_q_map_ = mapped.first;
      q_map_last_ = mapped.first;
      has_last_q_map_ = true;
      last_leader_ok_t_ = now;
    } catch (...) {
      enterFault(2);
    }
    out.state = state();
    out.grip_rad = grip_safe_;
    out.recording_allowed = clutch_braking_.load(std::memory_order_acquire)
        ? last_recording_allowed_ : false;
    out.align_err_deg = last_align_err_deg_;
    out.violations = last_bridge_violations_;
  } else if (!braking_to_hold_ && fresh_leader && (state() == TELEOP_ALIGNING || state() == TELEOP_ACTIVE)) {
    last_leader_epoch_processed_ = ls.epoch;
    last_leader_t_mono_processed_ = ls.t_mono;
    active_target_source_ = 1;
    BridgeStepResult br = processLeaderSample(leader, meas_ok ? qm : q_cmd_, now, true);
    if (state() == TELEOP_ALIGNING && align_active_.load(std::memory_order_acquire)) {
      q_target_ = last_q_map_;
      qd_target_.setZero();
    } else {
      q_target_ = br.q_cmd;
      qd_target_ = br.qd_target;
    }
    last_align_err_deg_ = br.align_err_deg;
    last_recording_allowed_ = (br.state == TELEOP_ACTIVE) ? br.recording_allowed : false;
    last_bridge_violations_ = (br.state == TELEOP_ACTIVE) ? br.violations : 0u;
    out.state = br.state;
    out.align_err_deg = last_align_err_deg_;
    out.recording_allowed = last_recording_allowed_;
    out.grip_rad = br.grip_rad;
    out.violations = last_bridge_violations_;
  }

  // Staleness is evaluated only for the currently active target source. A
  // stale inactive leader slot must not fault a joint-target/hand-servo client.
  if ((state() == TELEOP_ACTIVE || align_active_.load(std::memory_order_acquire)) &&
      !braking_to_hold_) {
    if (active_target_source_ == 1 && last_leader_ok_t_ > 0.0 &&
        now - last_leader_ok_t_ > cfg_.disconnect_timeout_s) {
      enterFault(last_leader_sample_ok_ ? 3 : 2);
    } else if (active_target_source_ == 2 && last_joint_ok_t_ > 0.0 &&
               now - last_joint_ok_t_ > cfg_.disconnect_timeout_s) {
      enterFault(3);
    }
  }

  const bool active_tracking =
      state() == TELEOP_ACTIVE ||
      (state() == TELEOP_ALIGNING && align_active_.load(std::memory_order_acquire));
  const bool clutch_frozen =
      clutch_engaged_.load(std::memory_order_acquire) && state() == TELEOP_ACTIVE;
  if (braking_to_hold_ || clutch_frozen || (active_tracking && meas_ok)) {
    if (!braking_to_hold_ && !clutch_frozen) collision_guard_->publishTargetProbe(q_target_);
    if (!braking_to_hold_ && !clutch_frozen && collision_guard_->checks() == 0) {
      // Collision bootstrap is fail-closed: hold the current command without
      // synthesizing feedback or pretending the first check has completed.
      q_target_ = q_cmd_;
      qd_target_.setZero();
      tracker_.reset(q_cmd_, Vec6d::Zero(), Vec6d::Zero());
      last_recording_allowed_ = false;
      out.recording_allowed = false;
    } else {
      // 20261209-01: CLUTCH_HOLD keeps the tracker pinned at q_cmd_ — without
      // this the stale pre-brake q_target_ drags the follower back ~0.18 rad.
      const bool brake_mode = braking_to_hold_ || clutch_frozen;
      const bool col_hit = collision_guard_->hit();
      const bool target_col_ready = collision_guard_->targetChecks() > 0;
      const bool target_col_hit = target_col_ready && collision_guard_->targetHit();
      const bool target_safe_escape = target_col_ready && !target_col_hit;
      const bool approach_col_wall = !brake_mode && !col_hit && target_col_hit;
      const bool gate_col_hit = col_hit && !target_safe_escape;
      Vec6d gated = brake_mode
          ? q_cmd_
          : (approach_col_wall
                 ? gate_.projectSafeStep(q_cmd_, q_cmd_, planner_, false)
                 : gate_.projectSafeStep(q_cmd_, q_target_, planner_, gate_col_hit));
      const double vel_cap = (!brake_mode && state() == TELEOP_ALIGNING &&
                              align_active_.load(std::memory_order_acquire))
          ? cfg_.align_vel_rad_s : -1.0;
      const Vec6d q_next = tracker_.step(
          gated, (brake_mode || approach_col_wall) ? Vec6d::Zero() : qd_target_,
          dt, planner_, gate_, gate_col_hit, vel_cap, brake_mode,
          meas_ok ? &qm : nullptr);
      q_cmd_ = q_next;
      qd_cmd_ = tracker_.qd();
      qdd_cmd_ = tracker_.qdd();
      const uint32_t tviol = tracker_.lastViolations();
      out.violations |= tviol | (approach_col_wall ? TV_SELF_COLLISION : 0u);
      if (approach_col_wall) out.recording_allowed = false;
      if (!brake_mode) {
        bool hard_limit_breach = false;
        if (tviol & TV_JOINT_LIMIT) {
          for (int i = 0; i < 6; ++i) {
            if (q_cmd_[i] < cfg_.safety.joint_lo[i] || q_cmd_[i] > cfg_.safety.joint_hi[i])
              hard_limit_breach = true;
          }
        }
        const bool fatal =
            (tviol & (TV_FK_ERROR | TV_CAMERA_FK_ERROR)) != 0 ||
            ((tviol & TV_SELF_COLLISION) != 0 && col_hit && !target_safe_escape) ||
            (!cfg_.safety.wall_slide_mode && (tviol & TV_JOINT_LIMIT) != 0) ||
            hard_limit_breach;
        if (fatal) enterFault(4);
      }
    }
  } else if (!braking_to_hold_) {
    if (!has_q_safe_) {
      if (meas_ok) {
        q_safe_ = qm;
        has_q_safe_ = true;
      } else if (arm_applied_.load(std::memory_order_acquire)) {
        q_safe_ = q_cmd_;
        has_q_safe_ = true;
      }
    }
    if (has_q_safe_) {
      q_cmd_ = q_safe_;
      tracker_.reset(q_cmd_, Vec6d::Zero(), Vec6d::Zero());
    }
    qd_cmd_.setZero();
    qdd_cmd_.setZero();
  }

  if (braking_to_hold_) {
    // 20261209-01 T1: clutch brake keeps recording (the brake curve is real
    // data needed for stitching); every other brake still pauses recording.
    out.recording_allowed = clutch_braking_.load(std::memory_order_acquire)
        ? last_recording_allowed_ : false;
    double max_qd = 0.0, max_qdd = 0.0;
    for (int i = 0; i < 6; ++i) {
      max_qd = std::max(max_qd, std::abs(qd_cmd_[i]));
      max_qdd = std::max(max_qdd, std::abs(qdd_cmd_[i]));
    }
    if (max_qd < 1e-4 && max_qdd < 2e-3) {
      q_safe_ = q_cmd_;
      has_q_safe_ = true;
      qdd_cmd_.setZero();
      tracker_.reset(q_cmd_, Vec6d::Zero(), Vec6d::Zero());
      q_target_ = q_cmd_;
      qd_target_.setZero();
      braking_to_hold_ = false;
      if (clutch_braking_.exchange(false, std::memory_order_acq_rel)) {
        clutch_engaged_.store(true, std::memory_order_release);
        clutch_pause_start_t_.store(now, std::memory_order_release);
        last_recording_allowed_ = false;
        out.recording_allowed = false;
      }
      if (shutdown_pending_) {
        shutdown_pending_ = false;
        freeze_hold_ = false;
        state_.store(TELEOP_DISARMED, std::memory_order_release);
        ownership_wanted_.store(false, std::memory_order_release);
        arm_applied_.store(false, std::memory_order_release);
        active_target_source_ = 0;
        last_recording_allowed_ = false;
        last_align_err_deg_ = 0.0;
        last_bridge_violations_ = 0;
        resetFilters();
        has_prev_unwrapped_ = false;
      }
    }
  }

  out.state = state();
  out.q_cmd = q_cmd_;
  const bool clutch_hold = clutch_engaged_.load(std::memory_order_acquire);
  if (out.state != TELEOP_ACTIVE ||
      (braking_to_hold_ && !clutch_braking_.load(std::memory_order_acquire)) ||
      clutch_hold) {
    out.recording_allowed = false;
  }
  if (!fresh_leader) out.grip_rad = grip_safe_;
  out.reason_code = reason_code_;
  publishState(out);
  return out;
}

Vec6d TeleopCore::qSafe() const { return q_safe_; }
Vec6d TeleopCore::qCmd() const { return q_cmd_; }
Vec6d TeleopCore::qdCmd() const { return qd_cmd_; }
Vec6d TeleopCore::qddCmd() const { return qdd_cmd_; }
uint64_t TeleopCore::collisionChecks() const {
  return collision_guard_ ? collision_guard_->checks() : 0;
}
std::array<double, 7> TeleopCore::lastLeaderRaw() const { return last_leader_raw_; }

const char* teleopStateName(int state) {
  switch (state) {
    case TELEOP_DISARMED: return "DISARMED";
    case TELEOP_ALIGNING: return "ALIGNING";
    case TELEOP_ACTIVE: return "ACTIVE";
    case TELEOP_FAULT_HOLD: return "FAULT_HOLD";
    case TELEOP_ESTOP_HOLD: return "ESTOP_HOLD";
    default: return "UNKNOWN";
  }
}

std::vector<std::string> teleopViolationNames(uint32_t bits) {
  std::vector<std::string> out;
  if (bits & TV_JOINT_LIMIT) out.push_back("JOINT_LIMIT");
  if (bits & TV_Z_FLOOR) out.push_back("Z_FLOOR");
  if (bits & TV_TILT) out.push_back("TILT");
  if (bits & TV_CAMERA_FLOOR) out.push_back("CAMERA_FLOOR");
  if (bits & TV_CAMERA_BOX_FLOOR) out.push_back("CAMERA_BOX_FLOOR");
  if (bits & TV_FK_ERROR) out.push_back("FK_ERROR");
  if (bits & TV_SELF_COLLISION) out.push_back("SELF_COLLISION");
  if (bits & TV_CAMERA_FK_ERROR) out.push_back("CAMERA_FK_ERROR");
  return out;
}

}  // namespace rebot
