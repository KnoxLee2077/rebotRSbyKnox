// [领域: teleop] One-Euro 滤波、多圈解缠、主从离合偏移重锚与 500 Hz 遥操作仲裁状态机实现。
#include "teleop/teleop_core.hpp"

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
using teleop_detail::requirePositiveVec;

C2TrackerConfig TeleopCoreConfig::c2TrackerConfig() const {
  C2TrackerConfig c;
  c.joint_lo = safety.joint_lo;
  c.joint_hi = safety.joint_hi;
  c.joint_margin_deg = safety.joint_margin_deg;
  c.vel_scale = vel_scale;
  c.max_lead_deg = max_lead_deg;
  c.max_tcp_vel_m_s = max_tcp_vel_m_s;
  c.max_joint_vel = max_joint_vel;
  c.max_joint_acc = max_joint_acc;
  c.max_joint_jerk = max_joint_jerk;
  return c;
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

TeleopCore::TeleopCore(const TeleopCoreConfig& cfg, IkPlannerCore& rt_planner,
                       const std::string& urdf_path,
                       const std::string& ee_frame,
                       const std::vector<std::string>& package_dirs)
    : cfg_(cfg),
      planner_(rt_planner),
      gate_(cfg.safety),
      tracker_(cfg.c2TrackerConfig()) {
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
      // NOTE: 中途取消刹车时严禁调 tracker_.reset()——此时从臂可能仍在减速，强行清零速度/加速度会注入无界加加速度阶跃破坏 C2 连续性。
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
