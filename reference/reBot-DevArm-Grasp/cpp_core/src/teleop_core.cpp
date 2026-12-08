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
    double* out_min_clearance_z) const {
  uint32_t bits = 0;
  const double margin = cfg_.joint_margin_deg * kPi / 180.0;
  for (int i = 0; i < 6; ++i) {
    if (!finite(q[i]) || q[i] < cfg_.joint_lo[i] + margin ||
        q[i] > cfg_.joint_hi[i] - margin) bits |= TV_JOINT_LIMIT;
  }
  const double floor_lim = cfg_.table_z_m + cfg_.floor_extra_margin_m;
  double tip_z = kNan, palm_z = kNan, cam_z = kNan;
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
    palm_z = tip_z;
    if (p.z() < z_floor) bits |= TV_Z_FLOOR;
    const double cos_tilt = clampd(-tool_x_z, -1.0, 1.0);
    const double tilt_rad = std::acos(cos_tilt);
    if (tilt_rad * 180.0 / kPi > cfg_.max_tilt_deg) bits |= TV_TILT;
    const Mat4d T_cam = cfg_.T_he_comp * T_tcp * cfg_.T_hand_eye;
    if (T_cam(2, 3) < cfg_.table_z_m + cfg_.camera_min_z_m)
      bits |= TV_CAMERA_FLOOR;
    cam_z = cameraBoxMinZ(T_tcp);
    if (cam_z < floor_lim) bits |= TV_CAMERA_BOX_FLOOR;
  } catch (...) {
    bits |= TV_FK_ERROR | TV_CAMERA_FK_ERROR;
  }
  if (self_col_hit) bits |= TV_SELF_COLLISION;
  const double c1 = finite(tip_z) ? tip_z - floor_lim : -1.0;
  const double c2 = finite(palm_z) ? palm_z - floor_lim : -1.0;
  const double c3 = finite(cam_z) ? cam_z - floor_lim : -1.0;
  if (out_min_clearance_z) *out_min_clearance_z = std::min(c1, std::min(c2, c3));
  return bits;
}

bool SafetyGateCore::lowEscapeAllowed(uint32_t violations,
                                      double clearance_before,
                                      double clearance_after) const {
  if ((violations & (TV_Z_FLOOR | TV_CAMERA_FLOOR | TV_CAMERA_BOX_FLOOR)) == 0)
    return false;
  if ((violations & TV_HARD_BITS) != 0) return false;
  return finite(clearance_before) && finite(clearance_after) &&
         clearance_after > clearance_before + 0.0005;
}

Vec6d SafetyGateCore::projectSafeStep(const Vec6d& q_base, const Vec6d& q_step,
                                      IkPlannerCore& planner,
                                      bool self_col_hit) const {
  if (!cfg_.wall_slide_mode) return q_step;
  const uint32_t base_v = checkViolations(q_base, planner, self_col_hit);
  const uint32_t step_v = checkViolations(q_step, planner, self_col_hit);
  if (!step_v) return q_step;
  double base_clear = -1.0;
  checkViolations(q_base, planner, self_col_hit, &base_clear);
  if ((base_v & (TV_Z_FLOOR | TV_CAMERA_FLOOR | TV_CAMERA_BOX_FLOOR)) != 0 &&
      (base_v & TV_HARD_BITS) == 0) {
    return q_base;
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
  requirePositive(leader_one_euro_min_cutoff, "teleop.leader_one_euro_min_cutoff");
  requireFinite(leader_one_euro_beta, "teleop.leader_one_euro_beta");
  requireFinite(hover_lock_arm_deg, "teleop.hover_lock_arm_deg");
  requireFinite(hover_lock_wrist_deg, "teleop.hover_lock_wrist_deg");
  if (hover_lock_arm_deg < 0.0 || hover_lock_wrist_deg < 0.0)
    throw std::invalid_argument("teleop hover lock thresholds must be non-negative");
  requirePositive(hover_lock_hold_s, "teleop.hover_lock_hold_s");
  requirePositive(pinch_hold_s, "teleop.pinch_hold_s");
  requirePositive(pinch_trigger_deg_s, "teleop.pinch_trigger_deg_s");
  requirePositive(pinch_release_ramp_s, "teleop.pinch_release_ramp_s");
  requirePositive(precision_scale, "teleop.precision_scale");
  requirePositive(max_lead_deg, "teleop.max_lead_deg");
  requirePositive(max_tcp_vel_m_s, "teleop.max_tcp_vel_m_s");
  requirePositiveVec(max_joint_vel, "teleop.max_joint_vel");
  requirePositiveVec(max_joint_acc, "teleop.max_joint_acc");
  requirePositiveVec(max_joint_jerk, "teleop.max_joint_jerk");
}

OneEuro6::OneEuro6(double min_cutoff, double beta, double d_cutoff)
    : min_cutoff_(min_cutoff), beta_(beta), d_cutoff_(d_cutoff) {}

double OneEuro6::alpha(double cutoff, double dt) {
  const double tau = 1.0 / (2.0 * kPi * cutoff);
  return 1.0 / (1.0 + tau / std::max(dt, 1e-9));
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
  if (!(dt > 1e-9)) dt = 1e-3;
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
  if (hit_.load(std::memory_order_acquire) && has_last_checked_) {
    double mx = 0.0;
    for (int i = 0; i < 6; ++i) mx = std::max(mx, std::abs(q[i] - last_checked_[i]));
    if (mx > 0.5 * kPi / 180.0) cv_.notify_one();
  }
}

void SelfCollisionGuard::run() {
  Vec6d q;
  bool have = false;
  while (!stop_.load(std::memory_order_acquire)) {
    Vec6d cand;
    if (probe_.read(cand)) {
      q = cand;
      have = true;
    }
    if (have) {
      const bool need = true;
      if (need) {
        bool h = true;
        try {
          h = !planner_->checkCollisionQ(q, {}, "none").empty();
        } catch (...) {
          h = true;
        }
        hit_.store(h, std::memory_order_release);
        last_checked_ = q;
        has_last_checked_ = true;
        generation_.fetch_add(1, std::memory_order_acq_rel);
        checks_.fetch_add(1, std::memory_order_relaxed);
      }
    }
    std::unique_lock<std::mutex> lk(cv_mu_);
    cv_.wait_for(lk, std::chrono::duration<double>(period_s_), [this] {
      return stop_.load(std::memory_order_acquire);
    });
  }
}

OnlineC2Tracker::OnlineC2Tracker(const TeleopCoreConfig& cfg) : cfg_(cfg) {}

void OnlineC2Tracker::reset(const Vec6d& q, const Vec6d& qd, const Vec6d& qdd) {
  q_ = q;
  qd_ = qd;
  qdd_ = qdd;
  last_violations_ = 0;
}

double OnlineC2Tracker::stopDistanceWithJerk(double v, double a, double a_b,
                                             double j_m) {
  const double s = (std::abs(v) > 1e-12) ? (v > 0 ? 1.0 : -1.0)
                   : (std::abs(a) > 1e-12 ? (a > 0 ? 1.0 : -1.0) : 0.0);
  if (s == 0.0) return 0.0;
  const double vv = std::abs(v);
  const double aa = a * s;
  const double tj = a_b / j_m;
  const double t_full = (aa + a_b) / j_m;
  double d1 = 0.0, v1 = 0.0, a1 = 0.0, t1 = t_full;
  const double disc = aa * aa + 2.0 * j_m * vv;
  if (disc >= 0.0) {
    const double tz = (aa + std::sqrt(disc)) / j_m;
    if (tz < t_full) t1 = tz;
  }
  d1 = vv * t1 + 0.5 * aa * t1 * t1 - (j_m * t1 * t1 * t1) / 6.0;
  v1 = vv + aa * t1 - 0.5 * j_m * t1 * t1;
  a1 = aa - j_m * t1;
  if (v1 <= 1e-12) return std::max(d1, 0.0);
  double d23 = 0.0;
  if (v1 >= a_b * tj) {
    const double v_peak = v1 + (a_b * a_b - a1 * a1) / (2.0 * j_m);
    d23 = (v_peak * v_peak + a_b * tj * tj) / (2.0 * a_b) -
          (a_b * tj * tj) / (6.0);
  } else {
    d23 = (v1 * v1) / (2.0 * a_b) + (v1 * a_b) / (2.0 * j_m);
  }
  return std::max(d1, 0.0) + std::max(d23, 0.0);
}

double OnlineC2Tracker::safeSpeedEnvelope(double d_rem, double a_b, double j_m) {
  if (d_rem <= 0.0) return 0.0;
  const double tj = a_b / j_m;
  const double d_acc = (2.0 / 3.0) * a_b * tj * tj;
  if (d_rem >= d_acc) {
    const double term = d_rem - d_acc;
    return std::sqrt(std::max(0.0, 2.0 * a_b * term)) + a_b * tj;
  }
  const double x = 1.5 * j_m * d_rem;
  return std::cbrt(std::max(0.0, x));
}

Vec6d OnlineC2Tracker::predictStopPoint(const Vec6d& q, const Vec6d& qd,
                                        const Vec6d& qdd) const {
  Vec6d stop = q;
  for (int j = 0; j < 6; ++j) {
    const double ab = 0.85 * cfg_.max_joint_acc[j];
    const double jm = cfg_.max_joint_jerk[j];
    double d = stopDistanceWithJerk(qd[j], qdd[j], ab, jm);
    const double s = (std::abs(qd[j]) > 1e-12) ? (qd[j] > 0 ? 1.0 : -1.0)
                     : (std::abs(qdd[j]) > 1e-12 ? (qdd[j] > 0 ? 1.0 : -1.0) : 0.0);
    stop[j] += s * d;
  }
  return stop;
}

Vec6d OnlineC2Tracker::integrateLimited(const Vec6d& v_des, double dt) const {
  Vec6d q_next;
  for (int j = 0; j < 6; ++j) {
    double a_des = (v_des[j] - qd_[j]) / std::max(dt, 1e-9);
    a_des = clampd(a_des, -cfg_.max_joint_acc[j], cfg_.max_joint_acc[j]);
    const double da_max = cfg_.max_joint_jerk[j] * dt;
    const double da = clampd(a_des - qdd_[j], -da_max, da_max);
    const double qdd_next = qdd_[j] + da;
    const double qd_next = qd_[j] + qdd_next * dt;
    q_next[j] = q_[j] + qd_next * dt;
  }
  return q_next;
}

Vec6d OnlineC2Tracker::step(const Vec6d& q_goal, const Vec6d& qd_goal,
                            double dt, IkPlannerCore& planner,
                            const SafetyGateCore& gate, bool self_col_hit) {
  dt = std::max(dt, 1e-6);
  const Vec6d dq = q_goal - q_;
  Vec6d v_des;
  double t_sync = dt;
  const double margin = cfg_.safety.joint_margin_deg * kPi / 180.0;
  for (int j = 0; j < 6; ++j) {
    const double vmax = cfg_.max_joint_vel[j] * cfg_.vel_scale;
    if (vmax > 1e-9) t_sync = std::max(t_sync, std::abs(dq[j]) / vmax);
  }
  t_sync = std::min(t_sync, 0.5);
  double max_ee = 0.0;
  for (int j = 0; j < 6; ++j) {
    v_des[j] = dq[j] / t_sync;
    if (qd_goal[j] * v_des[j] > 0.0)
      v_des[j] += std::min(std::abs(qd_goal[j]), std::abs(v_des[j])) *
                  (qd_goal[j] > 0 ? 1.0 : -1.0);
  }
  try {
    max_ee = planner.eeSpeed(q_, v_des).first;
  } catch (...) {
    max_ee = std::numeric_limits<double>::infinity();
  }
  if (finite(max_ee) && max_ee > cfg_.max_tcp_vel_m_s) {
    v_des *= cfg_.max_tcp_vel_m_s / std::max(max_ee, 1e-12);
  }
  for (int j = 0; j < 6; ++j) {
    const double lo = cfg_.safety.joint_lo[j] + margin;
    const double hi = cfg_.safety.joint_hi[j] - margin;
    const double ab = 0.85 * cfg_.max_joint_acc[j];
    const double jm = cfg_.max_joint_jerk[j];
    double vmax = cfg_.max_joint_vel[j] * cfg_.vel_scale;
    const double d_hi = hi - q_[j];
    const double d_lo = q_[j] - lo;
    double vlim_hi = safeSpeedEnvelope(d_hi, ab, jm);
    double vlim_lo = safeSpeedEnvelope(d_lo, ab, jm);
    if (qdd_[j] > 0.0)
      vlim_hi = std::max(0.0, vlim_hi - qdd_[j] * qdd_[j] / (2.0 * jm));
    if (qdd_[j] < 0.0)
      vlim_lo = std::max(0.0, vlim_lo - qdd_[j] * qdd_[j] / (2.0 * jm));
    const double d_stop = stopDistanceWithJerk(qd_[j], qdd_[j], ab, jm);
    if (qd_[j] > 0.0 && d_stop >= d_hi) vmax = std::min(vmax, qd_[j]);
    if (qd_[j] < 0.0 && d_stop >= d_lo) vmax = std::min(vmax, -qd_[j]);
    v_des[j] = clampd(v_des[j], -std::min(vmax, vlim_lo), std::min(vmax, vlim_hi));
  }
  if (dq.norm() < 1e-6 && qd_.norm() < 1e-5) {
    v_des.setZero();
  }

  auto commit_candidate = [&](const Vec6d& vd) {
    Vec6d qn = q_;
    Vec6d qdn = qd_;
    Vec6d qddn = qdd_;
    for (int j = 0; j < 6; ++j) {
      double a_des = (vd[j] - qd_[j]) / dt;
      a_des = clampd(a_des, -cfg_.max_joint_acc[j], cfg_.max_joint_acc[j]);
      const double da_max = cfg_.max_joint_jerk[j] * dt;
      const double da = clampd(a_des - qdd_[j], -da_max, da_max);
      qddn[j] = qdd_[j] + da;
      qdn[j] = qd_[j] + qddn[j] * dt;
      qn[j] = q_[j] + qdn[j] * dt;
    }
    return std::array<Vec6d, 3>{qn, qdn, qddn};
  };

  auto valid_candidate = [&](const Vec6d& qn, const Vec6d& qdn,
                             const Vec6d& qddn) {
    double clear_before = -1.0, clear_next = -1.0, clear_stop = -1.0;
    (void)gate.checkViolations(q_, planner, self_col_hit, &clear_before);
    const uint32_t vn = gate.checkViolations(qn, planner, self_col_hit, &clear_next);
    const Vec6d qs = predictStopPoint(qn, qdn, qddn);
    const uint32_t vs = gate.checkViolations(qs, planner, self_col_hit, &clear_stop);
    const bool next_ok = !vn || gate.lowEscapeAllowed(vn, clear_before, clear_next);
    const bool stop_ok = !vs || gate.lowEscapeAllowed(vs, clear_before, clear_stop);
    last_violations_ = vn | vs;
    return next_ok && stop_ok;
  };

  auto cand = commit_candidate(v_des);
  if (!valid_candidate(cand[0], cand[1], cand[2])) {
    cand = commit_candidate(Vec6d::Zero());
    if (!valid_candidate(cand[0], cand[1], cand[2])) {
      cand = {q_, Vec6d::Zero(), Vec6d::Zero()};
      double clear_before = -1.0, clear_q = -1.0;
      gate.checkViolations(q_, planner, self_col_hit, &clear_before);
      gate.checkViolations(q_, planner, self_col_hit, &clear_q);
    }
  }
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

TeleopCore::~TeleopCore() = default;

void TeleopCore::pushLeaderSample(const std::array<double, 7>& raw_deg,
                                  double t_mono, bool ok, int err_code) {
  LeaderSample s;
  s.raw_deg = raw_deg;
  s.t_mono = t_mono;
  s.ok = ok;
  s.err_code = err_code;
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
  joint_target_slot_.write(s);
}

void TeleopCore::requestArm() { commands_.fetch_or(CMD_ARM, std::memory_order_acq_rel); }
void TeleopCore::requestStartAlign() { commands_.fetch_or(CMD_START_ALIGN, std::memory_order_acq_rel); }
void TeleopCore::requestCancelAlign() { commands_.fetch_or(CMD_CANCEL_ALIGN, std::memory_order_acq_rel); }
void TeleopCore::requestFreeze() { commands_.fetch_or(CMD_FREEZE, std::memory_order_acq_rel); }
void TeleopCore::requestDisarm() { commands_.fetch_or(CMD_DISARM, std::memory_order_acq_rel); }
void TeleopCore::requestClearEstop() { commands_.fetch_or(CMD_CLEAR_ESTOP, std::memory_order_acq_rel); }
void TeleopCore::requestEstop() { commands_.fetch_or(CMD_ESTOP, std::memory_order_acq_rel); }
void TeleopCore::requestPrecision(bool enabled) {
  precision_req_.store(enabled, std::memory_order_release);
  commands_.fetch_or(CMD_PRECISION, std::memory_order_acq_rel);
}

double TeleopCore::unwrapDeg(double angle_deg, double lo_deg, double hi_deg) {
  const double width = hi_deg - lo_deg;
  double best = angle_deg;
  double best_cost = std::numeric_limits<double>::infinity();
  for (int k = 0; k <= 8; ++k) {
    for (double sign : {1.0, -1.0}) {
      const double cand = angle_deg + sign * k * 360.0;
      if (cand >= lo_deg - 1e-9 && cand <= hi_deg + 1e-9) {
        const double cost = std::abs(cand - angle_deg);
        if (cost < best_cost) {
          best_cost = cost;
          best = cand;
        }
      }
    }
  }
  (void)width;
  return best;
}

double TeleopCore::unwrapContinuousDeg(double angle_deg, double ref_deg) {
  double cand = angle_deg;
  while (cand - ref_deg > 180.0) cand -= 360.0;
  while (cand - ref_deg < -180.0) cand += 360.0;
  return cand;
}

double TeleopCore::unwrapCenterDeg(int joint_idx) const {
  const JointMapEntry& e = cfg_.joints[joint_idx];
  const double center_rad = 0.5 * (e.follower_limit_rad[0] + e.follower_limit_rad[1]);
  return center_rad * 180.0 / kPi / (e.direction * e.scale) + e.leader_zero_deg;
}

std::pair<Vec6d, double> TeleopCore::mapLeader(
    const std::array<double, 7>& leader_deg, bool update_state,
    std::array<double, 6>* unwrapped_out) {
  Vec6d q;
  std::array<double, 6> unw{};
  for (int j = 0; j < 6; ++j) {
    const JointMapEntry& e = cfg_.joints[j];
    double raw = leader_deg[e.leader_id];
    double a;
    if (!has_prev_unwrapped_) {
      if (j == 1 || j == 2) a = unwrapContinuousDeg(raw, unwrapCenterDeg(j));
      else a = unwrapDeg(raw, e.leader_range_deg[0], e.leader_range_deg[1]);
    } else {
      a = unwrapContinuousDeg(raw, prev_unwrapped_deg_[j]);
      if ((j == 1 || j == 2) &&
          (a < e.leader_range_deg[0] - 1e-9 || a > e.leader_range_deg[1] + 1e-9)) {
        const double center = unwrapCenterDeg(j);
        for (int k = -2; k <= 2; ++k) {
          const double cand = a + 360.0 * k;
          if (cand >= e.leader_range_deg[0] - 1e-9 &&
              cand <= e.leader_range_deg[1] + 1e-9 &&
              std::abs(cand - center) < std::abs(a - center)) {
            a = cand;
            break;
          }
        }
      }
    }
    unw[j] = a;
    q[j] = e.follower_zero_rad + e.direction * e.scale *
           (a - e.leader_zero_deg) * kPi / 180.0;
  }
  double grip = 0.0;
  const JointMapEntry& ge = cfg_.joints[6];
  const double rawg = leader_deg[ge.leader_id];
  const double rg = unwrapDeg(rawg, ge.leader_range_deg[0], ge.leader_range_deg[1]);
  if (finite(ge.leader_closed_deg) && finite(ge.leader_open_deg) &&
      ge.leader_open_deg > ge.leader_closed_deg) {
    const double thresh = ge.leader_closed_deg +
        cfg_.gripper_leader_open_ratio * (ge.leader_open_deg - ge.leader_closed_deg);
    grip = cfg_.gripper_open_max_rad *
           clampd((rg - ge.leader_closed_deg) / std::max(thresh - ge.leader_closed_deg, 1e-9),
                  0.0, 1.0);
  }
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
  has_prec_anchor_ = false;
  has_prev_q_target_ = false;
  last_qd_target_.setZero();
}


void TeleopCore::enterFault(int reason_code) {
  reason_code_ = reason_code;
  state_.store(TELEOP_FAULT_HOLD, std::memory_order_release);
  align_active_.store(false, std::memory_order_release);
  q_safe_ = q_cmd_;
  has_q_safe_ = true;
  tracker_.reset(q_cmd_, Vec6d::Zero(), Vec6d::Zero());
}

void TeleopCore::applyCommands(const double q_meas[6], bool meas_ok) {
  const int bits = commands_.exchange(0, std::memory_order_acq_rel);
  if (!bits) return;
  Vec6d qm = q_cmd_;
  if (meas_ok) for (int i = 0; i < 6; ++i) qm[i] = q_meas[i];
  if (bits & CMD_ESTOP) {
    state_.store(TELEOP_ESTOP_HOLD, std::memory_order_release);
    align_active_.store(false, std::memory_order_release);
    q_safe_ = q_cmd_;
    has_q_safe_ = true;
    tracker_.reset(q_cmd_, Vec6d::Zero(), Vec6d::Zero());
  }
  if ((bits & CMD_CLEAR_ESTOP) && state() == TELEOP_ESTOP_HOLD) {
    state_.store(TELEOP_ALIGNING, std::memory_order_release);
  }
  if (bits & CMD_FREEZE) {
    if (state() == TELEOP_ACTIVE || state() == TELEOP_ALIGNING) {
      q_safe_ = q_cmd_;
      has_q_safe_ = true;
      align_active_.store(false, std::memory_order_release);
      state_.store(TELEOP_ALIGNING, std::memory_order_release);
      tracker_.reset(q_cmd_, Vec6d::Zero(), Vec6d::Zero());
    }
  }
  if (bits & CMD_CANCEL_ALIGN) {
    align_active_.store(false, std::memory_order_release);
    if (state() == TELEOP_ALIGNING) {
      q_safe_ = q_cmd_;
      has_q_safe_ = true;
      tracker_.reset(q_cmd_, Vec6d::Zero(), Vec6d::Zero());
    }
  }
  if (bits & CMD_START_ALIGN) {
    if (state() == TELEOP_ALIGNING) {
      align_active_.store(true, std::memory_order_release);
    }
  }
  if (bits & CMD_ARM) {
    if (state() == TELEOP_DISARMED || state() == TELEOP_FAULT_HOLD) {
      q_safe_ = meas_ok ? qm : q_cmd_;
      q_cmd_ = q_safe_;
      qd_cmd_.setZero();
      qdd_cmd_.setZero();
      has_q_safe_ = true;
      tracker_.reset(q_safe_, Vec6d::Zero(), Vec6d::Zero());
      resetFilters();
      reason_code_ = 0;
      state_.store(TELEOP_ALIGNING, std::memory_order_release);
      align_active_.store(false, std::memory_order_release);
    }
  }
  if (bits & CMD_DISARM) {
    if (state() != TELEOP_DISARMED) {
      q_safe_ = q_cmd_;
      has_q_safe_ = true;
      state_.store(TELEOP_DISARMED, std::memory_order_release);
      align_active_.store(false, std::memory_order_release);
      tracker_.reset(q_cmd_, Vec6d::Zero(), Vec6d::Zero());
    }
  }
  if (bits & CMD_PRECISION) {
    precision_mode_.store(precision_req_.load(std::memory_order_acquire),
                          std::memory_order_release);
    has_prec_anchor_ = false;
  }
}

BridgeStepResult TeleopCore::processLeaderSample(
    const std::array<double, 7>& leader_deg, const Vec6d& q_follower,
    double now, bool sample_fresh) {
  BridgeStepResult out;
  out.state = state();
  out.q_cmd = has_q_safe_ ? q_safe_ : q_follower;
  out.grip_rad = grip_safe_;
  auto mapped = mapLeader(leader_deg, true, nullptr);
  Vec6d q_map_raw = mapped.first;
  double grip_raw = mapped.second;
  q_map_last_ = q_map_raw;
  if (sample_fresh) last_leader_ok_t_ = now;

  const int st = state();
  if (st == TELEOP_DISARMED || st == TELEOP_ESTOP_HOLD || st == TELEOP_FAULT_HOLD) {
    out.q_cmd = has_q_safe_ ? q_safe_ : q_follower;
    out.state = st;
    out.recording_allowed = false;
    return out;
  }

  // Filtering and continuous micro-motion deadzone. This is the fixed-rate
  // map/filter half of TeleopSafetyBridge.update; no segmented chunking here.
  Vec6d q_filt = q_map_raw;
  const double dt_nom = 1.0 / cfg_.poll_hz;
  if (one_euro_) {
    q_filt = one_euro_->filter(q_map_raw, now);
  } else if (has_q_filt_) {
    const double a = cfg_.leader_filter_alpha;
    q_filt = a * q_map_raw + (1.0 - a) * q_filt_;
  }
  Vec6d delta = q_filt - (has_q_filt_ ? q_filt_ : q_filt);
  if (!has_q_filt_) delta.setZero();
  q_filt_ = q_filt;
  has_q_filt_ = true;

  const bool precision = precision_mode_.load(std::memory_order_acquire);
  if (precision && !has_prec_anchor_) {
    prec_leader_anchor_ = q_map_raw;
    prec_follower_anchor_ = has_q_safe_ ? q_safe_ : q_follower;
    has_prec_anchor_ = true;
  } else if (!precision) {
    has_prec_anchor_ = false;
  }
  if (precision && has_prec_anchor_) {
    q_filt = prec_follower_anchor_ +
             (q_map_raw - prec_leader_anchor_) * cfg_.precision_scale;
  }

  // Pinch shield: attenuate wrist coupling while the trigger is squeezed or
  // released, with the configured linear release ramp.
  if (has_prev_grip_raw_ && dt_nom > 0.0) {
    const double grip_vel = std::abs(grip_raw - prev_grip_raw_deg_) / dt_nom;
    if (grip_vel > cfg_.pinch_trigger_deg_s)
      pinch_hold_until_ = now + cfg_.pinch_hold_s;
  }
  prev_grip_raw_deg_ = grip_raw;
  has_prev_grip_raw_ = true;
  double pinch_scale = 1.0;
  if (now < pinch_hold_until_) {
    pinch_scale = 0.25;
  } else if (now < pinch_hold_until_ + cfg_.pinch_release_ramp_s) {
    pinch_scale = 0.25 + 0.75 *
        (now - pinch_hold_until_) / cfg_.pinch_release_ramp_s;
  }
  if (pinch_scale < 1.0) {
    for (int j = 3; j < 6; ++j)
      q_filt[j] = q_filt_[j] + (q_filt[j] - q_filt_[j]) * pinch_scale;
  }

  Vec6d q_target = q_filt;
  const double dz = cfg_.leader_deadzone_deg * kPi / 180.0;
  if (dz > 0.0) {
    for (int j = 0; j < 6; ++j) {
      const double d = q_target[j] - (has_q_safe_ ? q_safe_[j] : q_follower[j]);
      const double mag = std::abs(d);
      if (mag <= dz) {
        q_target[j] = (has_q_safe_ ? q_safe_[j] : q_follower[j]);
      } else {
        q_target[j] -= (d > 0 ? dz : -dz);
      }
    }
  }

  // Hover locks (production default disables them with zero thresholds).
  for (int j = 0; j < 6; ++j) {
    const double lock_deg = j < 3 ? cfg_.hover_lock_arm_deg : cfg_.hover_lock_wrist_deg;
    if (lock_deg <= 0.0) continue;
    const double thr = lock_deg * kPi / 180.0;
    const double d = std::abs(q_target[j] - q_map_last_[j]);
    if (d > thr) {
      axis_moving_[j] = true;
      axis_still_since_[j] = now;
    } else if (now - axis_still_since_[j] > cfg_.hover_lock_hold_s) {
      axis_moving_[j] = false;
    } else {
      axis_still_since_[j] = now;
    }
    if (!axis_moving_[j] && has_q_safe_) q_target[j] = q_safe_[j];
  }

  // Follower joint clamp, velocity cap and lead cap — mathematically the
  // same order as TeleopSafetyBridge.update.
  for (int j = 0; j < 6; ++j) {
    const JointMapEntry& e = cfg_.joints[j];
    q_target[j] = clampd(q_target[j], e.follower_limit_rad[0], e.follower_limit_rad[1]);
  }
  Vec6d qd_target;
  if (has_prev_q_target_) {
    qd_target = (q_target - prev_q_target_) / dt_nom;
    for (int j = 0; j < 6; ++j) {
      const double vmax = cfg_.max_joint_vel[j] * cfg_.vel_scale;
      qd_target[j] = clampd(qd_target[j], -vmax, vmax);
    }
    q_target = prev_q_target_ + qd_target * dt_nom;
  } else {
    qd_target.setZero();
  }
  const double max_lead = cfg_.max_lead_deg * kPi / 180.0;
  const Vec6d q_ref = has_q_safe_ ? q_safe_ : q_follower;
  for (int j = 0; j < 6; ++j) {
    q_target[j] = clampd(q_target[j], q_ref[j] - max_lead, q_ref[j] + max_lead);
  }
  qd_target = (q_target - q_ref) / std::max(0.15, dt_nom);
  for (int j = 0; j < 6; ++j) {
    const double vmax = cfg_.max_joint_vel[j] * cfg_.vel_scale;
    qd_target[j] = clampd(qd_target[j], -vmax, vmax);
  }
  prev_q_target_ = q_target;
  has_prev_q_target_ = true;
  last_qd_target_ = qd_target;

  double align_err = 0.0;
  for (int j = 0; j < 6; ++j)
    align_err = std::max(align_err, std::abs(q_map_raw[j] - q_follower[j]) * 180.0 / kPi);
  align_err_deg_.store(align_err, std::memory_order_relaxed);

  if (st == TELEOP_ALIGNING) {
    if (align_err <= cfg_.engage_tol_deg) {
      state_.store(TELEOP_ACTIVE, std::memory_order_release);
      align_active_.store(false, std::memory_order_release);
      q_safe_ = q_target;
      last_active_t_ = now;
    } else {
      out.state = TELEOP_ALIGNING;
      out.align_err_deg = align_err;
      if (align_active_.load(std::memory_order_acquire)) {
        out.q_cmd = q_target;
        out.qd_target = qd_target;
      } else {
        out.q_cmd = has_q_safe_ ? q_safe_ : q_follower;
        out.qd_target.setZero();
      }
      out.grip_rad = grip_raw;
      return out;
    }
  }

  q_safe_ = q_target;
  grip_safe_ = grip_raw;
  last_active_t_ = now;
  out.state = TELEOP_ACTIVE;
  out.q_cmd = q_target;
  out.qd_target = qd_target;
  out.grip_rad = grip_raw;
  out.align_err_deg = align_err;
  out.recording_allowed = true;
  return out;
}

void TeleopCore::publishState(const BridgeStepResult& out) {
  grip_target_.store(out.grip_rad, std::memory_order_relaxed);
  violations_.store(out.violations, std::memory_order_relaxed);
}

BridgeStepResult TeleopCore::stepBridgePure(
    const std::array<double, 7>& leader_deg, const Vec6d& q_follower,
    double now) {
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
  out.grip_rad = grip_target_.load(std::memory_order_relaxed);

  if (!meas_ok && state() != TELEOP_DISARMED) enterFault(1);

  bool fresh_leader = false;
  std::array<double, 7> leader{};
  LeaderSample ls;
  if (leader_slot_.read(ls)) {
    if (!ls.ok && state() != TELEOP_DISARMED) enterFault(2);
    else if (ls.t_mono != last_leader_t_mono_processed_) {
      leader = ls.raw_deg;
      fresh_leader = true;
    }
  }
  JointTargetSample js;
  bool fresh_joint = false;
  if (joint_target_slot_.read(js)) {
    fresh_joint = (js.t_mono != last_joint_t_mono_processed_) && js.ok;
  }

  Vec6d desired = q_cmd_;
  Vec6d desired_qd = Vec6d::Zero();
  if (fresh_joint) {
    last_joint_t_mono_processed_ = js.t_mono;
    desired = js.q_goal;
    desired_qd = js.qd_goal;
    if (state() == TELEOP_ALIGNING) state_.store(TELEOP_ACTIVE, std::memory_order_release);
  } else if (fresh_leader && (state() == TELEOP_ALIGNING || state() == TELEOP_ACTIVE)) {
    last_leader_t_mono_processed_ = ls.t_mono;
    BridgeStepResult br = processLeaderSample(leader, meas_ok ? qm : q_cmd_, now, true);
    desired = br.q_cmd;
    desired_qd = br.qd_target;
    out.state = br.state;
    out.align_err_deg = br.align_err_deg;
    out.recording_allowed = br.recording_allowed;
    out.grip_rad = br.grip_rad;
  }

  if ((state() == TELEOP_ACTIVE || align_active_.load(std::memory_order_acquire)) &&
      meas_ok) {
    if (last_leader_ok_t_ > 0.0 && now - last_leader_ok_t_ > cfg_.disconnect_timeout_s &&
        !fresh_joint) {
      enterFault(3);
    } else if (collision_guard_->checks() == 0) {
      q_cmd_ = has_q_safe_ ? q_safe_ : qm;
      qd_cmd_.setZero();
      qdd_cmd_.setZero();
      tracker_.reset(q_cmd_, Vec6d::Zero(), Vec6d::Zero());
    } else {
      const bool col_hit = collision_guard_->hit();
      Vec6d gated = gate_.projectSafeStep(q_cmd_, desired, planner_, col_hit);
      const Vec6d q_next = tracker_.step(gated, desired_qd, dt, planner_, gate_, col_hit);
      q_cmd_ = q_next;
      qd_cmd_ = tracker_.qd();
      qdd_cmd_ = tracker_.qdd();
      out.violations = tracker_.lastViolations();
      if ((out.violations & TV_HARD_BITS) != 0) enterFault(4);
    }
  } else if (state() == TELEOP_ALIGNING || state() == TELEOP_FAULT_HOLD ||
             state() == TELEOP_ESTOP_HOLD || state() == TELEOP_DISARMED) {
    if (!has_q_safe_) q_safe_ = meas_ok ? qm : q_cmd_;
    q_cmd_ = q_safe_;
    qd_cmd_.setZero();
    qdd_cmd_.setZero();
    tracker_.reset(q_cmd_, Vec6d::Zero(), Vec6d::Zero());
  }

  out.state = state();
  out.q_cmd = q_cmd_;
  if (out.grip_rad == 0.0) out.grip_rad = grip_safe_;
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
