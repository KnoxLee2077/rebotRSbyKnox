// Target-source-independent native teleoperation/target-stream core.
// 20261208-02 T1/T2: safety gate + jerk-limited online C2 tracker + async
// self-collision guard. The RT thread uses fixed-size state and no heap
// allocation on the per-tick path.
#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include <Eigen/Dense>

#include "ik_planner_core.hpp"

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

struct JointMapEntry {
  int leader_id = -1;
  double direction = std::numeric_limits<double>::quiet_NaN();
  double scale = std::numeric_limits<double>::quiet_NaN();
  double leader_zero_deg = std::numeric_limits<double>::quiet_NaN();
  double follower_zero_rad = std::numeric_limits<double>::quiet_NaN();
  std::array<double, 2> leader_range_deg{
      std::numeric_limits<double>::quiet_NaN(),
      std::numeric_limits<double>::quiet_NaN()};
  std::array<double, 2> follower_limit_rad{
      std::numeric_limits<double>::quiet_NaN(),
      std::numeric_limits<double>::quiet_NaN()};
  double leader_closed_deg = std::numeric_limits<double>::quiet_NaN();
  double leader_open_deg = std::numeric_limits<double>::quiet_NaN();
};

struct TeleopCoreConfig {
  SafetyGateConfig safety;
  std::array<JointMapEntry, 7> joints{};

  double poll_hz = std::numeric_limits<double>::quiet_NaN();
  double vel_scale = std::numeric_limits<double>::quiet_NaN();
  double engage_tol_deg = std::numeric_limits<double>::quiet_NaN();
  double align_vel_rad_s = std::numeric_limits<double>::quiet_NaN();
  double disconnect_timeout_s = std::numeric_limits<double>::quiet_NaN();
  double self_collision_check_hz = std::numeric_limits<double>::quiet_NaN();
  double gripper_leader_open_ratio = std::numeric_limits<double>::quiet_NaN();
  double gripper_open_max_rad = std::numeric_limits<double>::quiet_NaN();
  double leader_filter_alpha = std::numeric_limits<double>::quiet_NaN();
  double leader_deadzone_deg = std::numeric_limits<double>::quiet_NaN();
  int soft_deadzone_enabled = -1;
  double leader_one_euro_min_cutoff = std::numeric_limits<double>::quiet_NaN();
  double leader_one_euro_beta = std::numeric_limits<double>::quiet_NaN();
  double hover_lock_arm_deg = std::numeric_limits<double>::quiet_NaN();
  double hover_lock_wrist_deg = std::numeric_limits<double>::quiet_NaN();
  double hover_lock_hold_s = std::numeric_limits<double>::quiet_NaN();
  double pinch_hold_s = std::numeric_limits<double>::quiet_NaN();
  double pinch_trigger_deg_s = std::numeric_limits<double>::quiet_NaN();
  double pinch_release_ramp_s = std::numeric_limits<double>::quiet_NaN();
  double precision_scale = std::numeric_limits<double>::quiet_NaN();
  double max_lead_deg = std::numeric_limits<double>::quiet_NaN();
  double max_tcp_vel_m_s = std::numeric_limits<double>::quiet_NaN();
  // 20261209-01 T1: per-axis joint-space clutch offset caps (rad). NaN sentinel:
  // the entry layer must inject the flattened teleop.clutch_max_offset_deg —
  // no business default lives inside the core (AGENTS.md §8).
  Vec6d clutch_max_offset_rad = Vec6d::Constant(std::numeric_limits<double>::quiet_NaN());
  Vec6d max_joint_vel = Vec6d::Constant(std::numeric_limits<double>::quiet_NaN());
  Vec6d max_joint_acc = Vec6d::Constant(std::numeric_limits<double>::quiet_NaN());
  Vec6d max_joint_jerk = Vec6d::Constant(std::numeric_limits<double>::quiet_NaN());

  std::array<double, 2> collision_gripper_q{0.04, 0.04};
  int collision_camera_bracket_enabled = 0;
  Vec3d collision_camera_bracket_size_m = Vec3d::Zero();
  Vec3d collision_camera_bracket_xyz_m = Vec3d::Zero();
  Vec3d collision_camera_bracket_rpy = Vec3d::Zero();

  void validate() const;
};

class OneEuro6 {
 public:
  OneEuro6(double min_cutoff, double beta, double d_cutoff = 1.0);
  Vec6d filter(const Vec6d& x, double t);
  void reset();
  bool initialized() const { return init_; }
  const Vec6d& dx() const { return dx_; }

 private:
  static double alpha(double cutoff, double dt);
  double min_cutoff_, beta_, d_cutoff_;
  bool init_ = false;
  Vec6d x_ = Vec6d::Zero();
  Vec6d dx_ = Vec6d::Zero();
  double t_ = 0.0;
};

struct LeaderSample {
  std::array<double, 7> raw_deg{};
  double t_mono = 0.0;
  bool ok = false;
  int err_code = 0;
  uint64_t epoch = 0;
};

struct JointTargetSample {
  Vec6d q_goal = Vec6d::Zero();
  Vec6d qd_goal = Vec6d::Zero();
  double t_mono = 0.0;
  bool ok = false;
  uint64_t epoch = 0;
};

template <typename T>
struct AtomicSampleSlot {
  std::atomic<uint64_t> seq{0};
  T value{};

  void write(const T& v) {
    seq.fetch_add(1, std::memory_order_acq_rel);
    value = v;
    seq.fetch_add(1, std::memory_order_release);
  }
  bool read(T& out) const {
    for (uint32_t spins = 0;; ++spins) {
      const uint64_t s0 = seq.load(std::memory_order_acquire);
      if (s0 == 0) return false;
      if (s0 & 1) {
        if (spins > (1u << 16)) return false;
        continue;
      }
      out = value;
      if (seq.load(std::memory_order_acquire) == s0) return true;
      if (spins > (1u << 12)) std::this_thread::yield();
    }
  }
};

struct BridgeStepResult {
  int state = 0;
  Vec6d q_cmd = Vec6d::Zero();
  Vec6d qd_target = Vec6d::Zero();
  double grip_rad = 0.0;
  double align_err_deg = 0.0;
  bool recording_allowed = false;
  uint32_t violations = 0;
  int reason_code = 0;
};

enum TeleopState : int {
  TELEOP_DISARMED = 0,
  TELEOP_ALIGNING = 1,
  TELEOP_ACTIVE = 2,
  TELEOP_FAULT_HOLD = 3,
  TELEOP_ESTOP_HOLD = 4,
};

class SelfCollisionGuard {
 public:
  SelfCollisionGuard(const std::string& urdf_path, const std::string& ee_frame,
                     int n_ctrl, const std::vector<std::string>& package_dirs,
                     const Eigen::VectorXd& gripper_q,
                     const std::optional<CollisionBoxSpec>& camera_bracket,
                     double check_hz);
  ~SelfCollisionGuard();
  void publishProbe(const Vec6d& q);
  void publishTargetProbe(const Vec6d& q);
  bool hit() const { return hit_.load(std::memory_order_acquire); }
  bool targetHit() const { return target_hit_.load(std::memory_order_acquire); }
  uint64_t checks() const { return checks_.load(std::memory_order_relaxed); }
  uint64_t targetChecks() const { return target_checks_.load(std::memory_order_relaxed); }
  uint64_t generation() const { return generation_.load(std::memory_order_acquire); }
  void stop();

 private:
  void run();
  std::unique_ptr<IkPlannerCore> planner_;
  AtomicSampleSlot<Vec6d> probe_;
  AtomicSampleSlot<Vec6d> target_probe_;
  std::atomic<bool> hit_{true};
  std::atomic<bool> target_hit_{false};
  std::atomic<uint64_t> generation_{0};
  std::atomic<uint64_t> checks_{0};
  std::atomic<uint64_t> target_checks_{0};
  std::atomic<bool> stop_{false};
  std::mutex cv_mu_;
  std::condition_variable cv_;
  std::thread th_;
  double period_s_ = 0.1;
  AtomicSampleSlot<Vec6d> last_checked_slot_;
  AtomicSampleSlot<Vec6d> last_target_checked_slot_;
  std::atomic<uint64_t> wake_seq_{0};
};

class OnlineC2Tracker {
 public:
  explicit OnlineC2Tracker(const TeleopCoreConfig& cfg);
  void reset(const Vec6d& q, const Vec6d& qd, const Vec6d& qdd);
  Vec6d step(const Vec6d& q_goal, const Vec6d& qd_goal, double dt,
             IkPlannerCore& planner, const SafetyGateCore& gate,
             bool self_col_hit, double max_abs_vel = -1.0,
             bool brake_mode = false, const Vec6d* q_meas = nullptr);
  const Vec6d& q() const { return q_; }
  const Vec6d& qd() const { return qd_; }
  const Vec6d& qdd() const { return qdd_; }
  uint32_t lastViolations() const { return last_violations_; }
  Vec6d predictStopPoint(const Vec6d& q, const Vec6d& qd,
                         const Vec6d& qdd) const;
  static double stopDistanceWithJerk(double v, double a, double a_b,
                                     double j_m);
  static double safeSpeedEnvelope(double d_rem, double a_b, double j_m);
  static double safeSpeedEnvelopeWithAccel(double d_rem, double v, double a,
                                           double a_b, double j_m);

 private:
  Vec6d integrateLimited(const Vec6d& v_des, double dt) const;
  const TeleopCoreConfig cfg_;
  Vec6d q_ = Vec6d::Zero();
  Vec6d qd_ = Vec6d::Zero();
  Vec6d qdd_ = Vec6d::Zero();
  Vec6d q_meas_prev_ = Vec6d::Zero();
  Vec6d qd_meas_est_ = Vec6d::Zero();
  bool has_q_meas_prev_ = false;
  uint32_t last_violations_ = 0;
};

class TeleopCore {
 public:
  TeleopCore(const TeleopCoreConfig& cfg, IkPlannerCore& rt_planner,
             const std::string& urdf_path, const std::string& ee_frame,
             const std::vector<std::string>& package_dirs);
  ~TeleopCore();

  static void validateCollisionSetup(
      const TeleopCoreConfig& cfg, const std::string& urdf_path,
      const std::string& ee_frame,
      const std::vector<std::string>& package_dirs);

  void pushLeaderSample(const std::array<double, 7>& raw_deg, double t_mono,
                        bool ok, int err_code);
  void pushJointTarget(const Vec6d& q_goal, const Vec6d& qd_goal,
                       double t_mono, bool ok);

  void requestArm();
  void requestArmWithSeed(const Vec6d& q0);
  void requestStartAlign();
  void requestCancelAlign();
  void requestFreeze();
  void requestDisarm();
  void requestClearEstop();
  void requestEstop();
  void requestPrecision(bool enabled);
  // 20261209-01 T1: joint-space clutch — disengage the 1:1 leader coupling
  // (brake to hold) or release it back with a re-anchored relative offset.
  void requestClutch(bool engaged);
  void requestEngageRelative();

  BridgeStepResult tick500Hz(double now, double dt, const double q_meas[6],
                             bool meas_ok);
  BridgeStepResult stepBridgePure(const std::array<double, 7>& leader_deg,
                                  const Vec6d& q_follower, double now);
  int state() const { return state_.load(std::memory_order_acquire); }
  bool precisionMode() const { return precision_mode_.load(std::memory_order_acquire); }
  bool clutchBraking() const { return clutch_braking_.load(std::memory_order_acquire); }
  bool clutchEngaged() const { return clutch_engaged_.load(std::memory_order_acquire); }
  bool clutchOffsetActive() const { return clutch_offset_active_.load(std::memory_order_acquire); }
  double clutchPauseStartT() const { return clutch_pause_start_t_.load(std::memory_order_acquire); }
  Vec6d clutchOffset() const { return clutch_offset_; }
  Vec6d qSafe() const;
  Vec6d qCmd() const;
  Vec6d qdCmd() const;
  Vec6d qddCmd() const;
  double gripTarget() const { return grip_target_.load(std::memory_order_relaxed); }
  uint32_t violations() const { return violations_.load(std::memory_order_relaxed); }
  bool alignActive() const { return align_active_.load(std::memory_order_acquire); }
  bool isOwningCommand() const { return ownership_wanted_.load(std::memory_order_acquire); }
  bool hasValidCmd() const { return arm_applied_.load(std::memory_order_acquire); }
  void cancelUnappliedArm();
  double alignErrDeg() const { return align_err_deg_.load(std::memory_order_relaxed); }
  double leaderTmono() const { return leader_t_mono_.load(std::memory_order_relaxed); }
  uint64_t collisionChecks() const;
  std::array<double, 7> lastLeaderRaw() const;
  const TeleopCoreConfig& cfg() const { return cfg_; }

  static double unwrapDeg(double angle_deg, double lo_deg, double hi_deg);
  static double unwrapContinuousDeg(double angle_deg, double ref_deg);

 private:
  enum CmdBits : int {
    CMD_ARM = 1 << 0,
    CMD_START_ALIGN = 1 << 1,
    CMD_CANCEL_ALIGN = 1 << 2,
    CMD_FREEZE = 1 << 3,
    CMD_DISARM = 1 << 4,
    CMD_CLEAR_ESTOP = 1 << 5,
    CMD_ESTOP = 1 << 6,
    CMD_PRECISION = 1 << 7,
    CMD_CLUTCH = 1 << 8,
    CMD_RELATIVE_ENGAGE = 1 << 9,
  };

  void applyCommands(const double q_meas[6], bool meas_ok);
  void resetFilters();
  double unwrapCenterDeg(int joint_idx) const;
  std::pair<Vec6d, double> mapLeader(const std::array<double, 7>& leader_deg,
                                     bool update_state,
                                     std::array<double, 6>* unwrapped_out);
  BridgeStepResult processLeaderSample(const std::array<double, 7>& leader_deg,
                                       const Vec6d& q_follower, double now,
                                       bool sample_fresh);
  void enterFault(int reason_code);
  void resetClutch();
  bool offsetWithinCap(const Vec6d& off) const;
  void publishState(const BridgeStepResult& out);

  TeleopCoreConfig cfg_;
  IkPlannerCore& planner_;
  SafetyGateCore gate_;
  OnlineC2Tracker tracker_;
  std::unique_ptr<SelfCollisionGuard> collision_guard_;

  AtomicSampleSlot<LeaderSample> leader_slot_;
  AtomicSampleSlot<JointTargetSample> joint_target_slot_;
  AtomicSampleSlot<Vec6d> arm_seed_slot_;
  std::atomic<bool> has_arm_seed_req_{false};
  std::atomic<uint64_t> leader_push_seq_{0};
  std::atomic<uint64_t> joint_push_seq_{0};
  std::atomic<int> commands_{0};
  std::atomic<bool> precision_req_{false};
  std::atomic<bool> clutch_req_engaged_{false};
  std::atomic<bool> clutch_braking_{false};
  std::atomic<bool> clutch_engaged_{false};
  std::atomic<bool> clutch_offset_active_{false};
  std::atomic<double> clutch_pause_start_t_{-1.0};
  std::atomic<bool> ownership_wanted_{false};
  std::atomic<bool> arm_applied_{false};
  std::atomic<int> state_{TELEOP_DISARMED};
  std::atomic<bool> align_active_{false};
  std::atomic<bool> precision_mode_{false};
  std::atomic<uint32_t> violations_{0};
  std::atomic<double> grip_target_{0.0};
  std::atomic<double> align_err_deg_{0.0};
  std::atomic<double> leader_t_mono_{0.0};

  Vec6d q_safe_ = Vec6d::Zero();
  Vec6d q_cmd_ = Vec6d::Zero();
  Vec6d qd_cmd_ = Vec6d::Zero();
  Vec6d qdd_cmd_ = Vec6d::Zero();
  Vec6d q_target_ = Vec6d::Zero();
  Vec6d qd_target_ = Vec6d::Zero();
  Vec6d last_q_map_ = Vec6d::Zero();
  Vec6d clutch_offset_ = Vec6d::Zero();
  bool has_last_q_map_ = false;
  int active_target_source_ = 0;  // 0 none, 1 leader, 2 joint
  bool braking_to_hold_ = false;
  bool freeze_hold_ = false;
  bool shutdown_pending_ = false;
  double last_joint_ok_t_ = -1.0;
  double prev_grip_map_ = 0.0;
  bool has_prev_grip_map_ = false;
  Vec6d q_map_last_ = Vec6d::Zero();
  Vec6d q_filt_ = Vec6d::Zero();
  bool has_q_safe_ = false;
  bool has_q_filt_ = false;
  bool has_prev_unwrapped_ = false;
  std::array<double, 6> prev_unwrapped_deg_{};
  std::array<double, 7> last_leader_raw_{};
  std::unique_ptr<OneEuro6> one_euro_;
  std::array<bool, 6> axis_moving_{};
  std::array<double, 6> axis_still_since_{};
  bool has_prev_grip_raw_ = false;
  double prev_grip_raw_deg_ = 0.0;
  double pinch_hold_until_ = 0.0;
  bool has_prec_anchor_ = false;
  Vec6d prec_leader_anchor_ = Vec6d::Zero();
  Vec6d prec_follower_anchor_ = Vec6d::Zero();
  Vec6d prev_q_target_ = Vec6d::Zero();
  bool has_prev_q_target_ = false;
  Vec6d last_qd_target_ = Vec6d::Zero();
  double last_leader_ok_t_ = -1.0;
  bool last_leader_sample_ok_ = true;
  double last_active_t_ = -1.0;
  double grip_safe_ = 0.0;
  double last_leader_t_mono_processed_ = -1.0;
  double last_joint_t_mono_processed_ = -1.0;
  uint64_t last_leader_epoch_processed_ = 0;
  uint64_t last_joint_epoch_processed_ = 0;
  bool last_recording_allowed_ = false;
  double last_align_err_deg_ = 0.0;
  uint32_t last_bridge_violations_ = 0;
  double disarm_wait_start_ = -1.0;
  int reason_code_ = 0;
};

const char* teleopStateName(int state);
std::vector<std::string> teleopViolationNames(uint32_t bits);

}  // namespace rebot
