// [领域: stream] 目标源无关加加速度受限在线 C2 追踪器（仅依赖窄配置 C2TrackerConfig，无遥操作私有字段）。
// 契约：C2TrackerConfig 全部参数以 NaN 为哨兵，validate() 检查 joint_lo<joint_hi、0<=margin<30 deg 且速度/加速度/加加速度>0；
// step() 供 500 Hz RT 环调用（max_abs_vel<0 不额外限速，q_meas==nullptr 仅用内部预测状态）。
// Target-source-independent jerk-limited online C2 tracker.
// Split from teleop_core.hpp with narrow C2TrackerConfig (zero dependency on
// TeleopCoreConfig / leader mapping / clutch / pinch fields).
#pragma once

#include <cstdint>
#include <limits>

#include "planning/ik_planner_core.hpp"
#include "stream/safety_gate_core.hpp"

namespace rebot {

struct C2TrackerConfig {
  Vec6d joint_lo = Vec6d::Constant(std::numeric_limits<double>::quiet_NaN());
  Vec6d joint_hi = Vec6d::Constant(std::numeric_limits<double>::quiet_NaN());
  double joint_margin_deg = std::numeric_limits<double>::quiet_NaN();
  double vel_scale = std::numeric_limits<double>::quiet_NaN();
  double max_lead_deg = std::numeric_limits<double>::quiet_NaN();
  double max_tcp_vel_m_s = std::numeric_limits<double>::quiet_NaN();
  Vec6d max_joint_vel = Vec6d::Constant(std::numeric_limits<double>::quiet_NaN());
  Vec6d max_joint_acc = Vec6d::Constant(std::numeric_limits<double>::quiet_NaN());
  Vec6d max_joint_jerk = Vec6d::Constant(std::numeric_limits<double>::quiet_NaN());

  void validate() const;
};

class OnlineC2Tracker {
 public:
  explicit OnlineC2Tracker(const C2TrackerConfig& cfg);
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
  const C2TrackerConfig cfg_;
  Vec6d q_ = Vec6d::Zero();
  Vec6d qd_ = Vec6d::Zero();
  Vec6d qdd_ = Vec6d::Zero();
  Vec6d q_meas_prev_ = Vec6d::Zero();
  Vec6d qd_meas_est_ = Vec6d::Zero();
  bool has_q_meas_prev_ = false;
  uint32_t last_violations_ = 0;
};

}  // namespace rebot
