// [领域: teleop] 主从遥操作与目标流仲裁核心（组合 SafetyGateCore + OnlineC2Tracker + SelfCollisionGuard + OneEuro6）。
// 契约：全部业务配置均由入口层注入（NaN / -1 为缺省哨兵），clutch_max_offset_rad 合法范围 [0.05, pi] rad；
// tick500Hz() 仅在 RT 线程执行（零堆分配、零互斥、零 GIL），非 RT 线程通过原子命令位与采样槽通信。
// Target-source-independent native teleoperation/target-stream core.
// 20261208-02 T1/T2: safety gate + jerk-limited online C2 tracker + async
// self-collision guard. The RT thread uses fixed-size state and no heap
// allocation on the per-tick path.
#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include "planning/ik_planner_core.hpp"
#include "stream/online_c2_tracker.hpp"
#include "stream/safety_gate_core.hpp"
#include "stream/self_collision_guard.hpp"

namespace rebot {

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

  C2TrackerConfig c2TrackerConfig() const;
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
