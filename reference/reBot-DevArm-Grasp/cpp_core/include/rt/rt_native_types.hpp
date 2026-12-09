// [领域: rt] 500 Hz 控制环配置（RtLoopConfig / RtTeachConfig）与原生急停/示教状态枚举（零 pybind11 依赖）。
// 契约：位置 [rad]、速度 [rad/s]、加速度 [rad/s^2]、时间 [s]；overshoot_rad<0 禁用过冲锁存，
// deep_check_period_ticks<=0 禁用 SDO 核对；hold_only=true 使 ES_FREEZE->ES_HOLD 直转 ES_DONE。
#pragma once

#include <array>
#include <cstdint>

#include <Eigen/Dense>

namespace rebot {

// ---------------------------------------------------------------------------
// config + core
// ---------------------------------------------------------------------------
struct RtLoopConfig {
  int n = 6;
  double dt = 0.002;
  int rt_priority = 0;
  bool mode_mit = true;            // false => posvel
  bool use_gravity_ff = true;
  double vel_ff_gain = 1.0, vel_ff_max = 1.5;
  // python path switch: fric/iner off => the upstream SDK _loop_cb
  // behaviour (explicit request frames + pos-or-0.0 gravity base).
  bool fric_on = false;
  // 20261124-04 T2: per-axis Coulomb feedforward. J2..J6 default to
  // enabled:false / all-zero (never engage); the legacy flat J1 dict maps
  // to fric_axes[0] unchanged. latch_min_prog/latch_fade_s keep the J1
  // baseline (0.50 / 0.0 = the original single-tick hard latch).
  struct RtAxisFriction {
    bool enabled = false;
    double fc_pos = 0.0, fc_neg = 0.0, fs = 0.0, vs = 1.0, scale = 1.0;
    double overshoot_rad = -1.0;   // <0: overshoot latch disabled
    double latch_min_prog = 0.5;   // latch evaluation window start
    double latch_fade_s = 0.0;     // 0 => original one-tick hard cut
  };
  std::array<RtAxisFriction, 6> fric_axes{};
  bool iner_on = false;
  double iner_scale = 1, iner_acc_clip = 4;
  Eigen::VectorXd iner_tau_clip;   // n
  bool mon_enabled = true;
  double mon_track_err_rad = 0.2094, mon_track_hold_s = 0.25;
  double mon_limit_overshoot_rad = 0.0698, mon_active_tail_s = 0.6;
  Eigen::VectorXd lo, hi;          // joint limits (n)
  // N3: zero-GIL native estop/teach engine switch (default OFF).
  bool native_owned_branch = false;
  struct RtEstopConfig {
    double freeze_decel_rad_s2 = 20.0;
    double freeze_max_ramp_s = 0.08;
    double pause_ramp_s = 0.15;
    double resume_ramp_s = 0.5;
    double retrace_dt = 0.01;
    // recovery_mode="hold_only": after FREEZE -> HOLD go straight to ES_DONE
    // (hold the freeze pose until released); no retrace plan is awaited.
    bool hold_only = false;
  } estop;
};

struct RtTeachConfig {
  int n = 6;
  Eigen::VectorXd hold_kp;
  Eigen::VectorXd hold_kd;
  Eigen::VectorXd comp_kp;
  Eigen::VectorXd comp_kd;
  std::array<bool, 6> mask{true, true, true, true, true, true};
  Eigen::VectorXd tau_scale;
  Eigen::VectorXd joint_lo;
  Eigen::VectorXd joint_hi;
  double ki = 1.0;
  double integral_limit = 0.3;
  double transition_duration = 0.5;
  double lin_release = 0.04;
  double ang_release = 0.08;
  double lin_lock = 0.02;
  double ang_lock = 0.04;
  double lock_settle_s = 0.15;
  double vel_filter_tau = 0.03;
  double max_valid_sample_dt = 0.1;
  double integral_clamp_dt = 0.02;
  double overspeed_rad_s = 2.0943951023931953;  // 120 deg/s
  double overspeed_sustain_s = 0.05;
  bool always_follow = false;
  int deep_check_period_ticks = 0;  // <=0 disables SDO check
};

enum NativeEstopState : int {
  ES_IDLE = 0,
  ES_PENDING = 1,
  ES_FREEZE = 2,
  ES_HOLD = 3,
  ES_RETRACE = 4,
  ES_DONE = 5,
  ES_FAILED = 6,
};

enum NativeTeachState : int {
  TEACH_OFF = 0,
  TEACH_SOFTEN = 1,
  TEACH_ACTIVE = 2,
  TEACH_STIFFEN = 3,
};

}  // namespace rebot
