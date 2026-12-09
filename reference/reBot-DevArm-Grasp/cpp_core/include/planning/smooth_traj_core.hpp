// [领域: planning] 闭式五次/C2 平滑轨迹规划配置与结果结构（PTP 相移 / 抬升耦合回归 arc / C2 在线重规划 / 多航点样条）。
// 契约：所有时间字段单位 s、角度 rad、角速度 rad/s、加加速度 rad/s^3、空间净空 m；
// 哨兵语义：max_line_dev_m <= 0 与 max_lift_j2/j3_inc_deg <= 0 表示关闭对应门禁，vel_scale >= 0.1。
// rebot cpp_core — smooth trajectory planning (task book 20261124-04 T1).
//
// Two native planners living on IkPlannerCore:
//   * planPhaseSyncPtp      — outbound 6-axis phase-synchronised quintic PTP.
//                             J1-scale axes whose synchronised peak speed
//                             would sit inside the stick-slip band may
//                             finish EARLY (phase-shifted duration); every
//                             axis still starts at t=0. On any gate failure
//                             the planner regenerates the equal-time
//                             synchronised quintic itself and reports
//                             used_phase_sync=false.
//   * planBlendedLiftReturn — post-grasp return that first lifts straight
//                             up >= min_lift_m off the table (J1 locked,
//                             horizontal drift gated), then blends arm-fold
//                             and J1-swing arcs on top of the still-moving
//                             lift — zero stopped joints between phases.
//
// Both emit closed-form quintic (Q, V, A) on the dt grid and validate the
// WHOLE path natively: joint limits / step / per-axis velocity /
// acceleration, optional chord line-deviation via Pinocchio FK, and the
// densify + checkPointsBatch table clearance gate — no Python FK loops,
// no np.gradient anywhere in the chain.
#pragma once

#include <Eigen/Dense>
#include <pinocchio/spatial/se3.hpp>

#include <optional>
#include <string>
#include <vector>

namespace rebot {

// ---- shared table-clearance context (checkPointsBatch arguments) --------
struct TableGateCtx {
  bool check_clearance = true;
  // table_z(x, y) = tz_a*x + tz_b*y + tz_c (constant/planar only).
  double tz_a = 0.0, tz_b = 0.0, tz_c = 0.0;
  Eigen::MatrixXd finger_pts;    // (k,3) finger-local sample points
  Eigen::MatrixXd housing_pts;   // (k,3) housing-local sample points
  std::vector<std::string> body_frames;
  std::optional<pinocchio::SE3> T_he;
  double finger_clearance_m = 0.005;
  double body_clearance_m = 0.02;
};

// ---- engine A: outbound phase-sync PTP ----------------------------------
struct PtpPlanConfig {
  double nominal_s = 2.0;
  double dt = 0.01;
  Eigen::VectorXd max_vel;           // (n_ctrl) rad/s, per axis
  double max_acc = 4.0;              // rad/s^2
  double max_step_rad = 0.0174533;   // 1 deg inter-row step
  bool has_jerk_cap = false;
  Eigen::VectorXd jerk_cap;          // (n_ctrl) rad/s^3
  bool phase_sync = false;
  Eigen::VectorXd v_escape;          // (n_ctrl) stick-slip escape speed
  double min_phase_deg = 5.0;        // phase shift only for >= this move
  double min_phase_dur_s = 0.55;     // floor for any axis duration
  double phase_acc_cap = 2.2;        // rad/s^2 anti-jerk cap (short moves)
  double short_min_dur_s = 0.45;     // < min_phase_deg move duration floor
  double max_line_dev_m = -1.0;      // <=0 disables the chord gate
  TableGateCtx table;
};

struct PtpPlanResult {
  bool ok = false;
  bool used_phase_sync = false;
  std::string reason;
  double duration_s = 0.0;
  Eigen::VectorXd T_axes;            // per-axis quintic durations
  Eigen::MatrixXd Q, V, A;           // (rows, n_ctrl) closed-form
};

// ---- engine B: blended lift + return arc --------------------------------
struct LiftReturnConfig {
  double dt = 0.01;
  Eigen::VectorXd max_vel;           // (n_ctrl)
  double max_acc = 4.0;
  double max_step_rad = 0.0174533;
  double pregrasp_offset_m = 0.062;  // probe start: max(this, 0.065)
  double min_lift_m = 0.050;         // pure-vertical lift hard floor
  double lift_probe_step_m = 0.01;   // -10 mm probe decrement
  double t_lift_min_s = 0.65;
  double fold_start_frac = 0.685;    // s5(0.685) = 0.80 lift completed
  int fold_stretch_iters = 4;
  double fold_stretch_factor = 1.15;
  double j1_v_escape = 1.10;         // J1 arc escape speed (>=5 deg swing)
  double j1_min_dur_s = 0.60;
  double j1_min_phase_deg = 5.0;
  double j1_phase_acc_cap = 2.4;
  double j1_short_min_dur_s = 0.50;
  double drift_xy_m = 0.006;         // early-lift horizontal drift bound
  double dip_z_m = 0.0005;           // no sample may dip below z(0) - this
  double drift_frac = 0.78;          // gate window: min(50mm, frac*dz_lift)
  TableGateCtx table;
  int overlap_stretch_iters = 8;     // Step 3a coupled T_lift+T_fold stretch budget
  double max_lift_j2_inc_deg = 0.0;  // <=0 off; lift dJ2 anti-slump cap
  double max_lift_j3_inc_deg = 0.0;  // <=0 off; lift dJ3 anti-singularity cap
  double sing_min_lift_m = 0.035;    // singularity-shortened lift floor (>=0.020 m)
};

struct LiftReturnResult {
  bool ok = false;
  std::string reason;
  double duration_s = 0.0;
  double dz_lift_m = 0.0;
  double t_lift = 0.0, t_arm0 = 0.0, t_fold = 0.0;
  double t_j10 = 0.0, t_j1 = 0.0;
  Eigen::VectorXd q_lift, q_ready;
  Eigen::MatrixXd Q, V, A;
};

// ---- engine C: two-segment C2 continuous-retarget hot swap --------------
// Starts from the exact flying boundary state (q0,v0,a0), passes through the
// updated pregrasp configuration with nonzero pass velocity and zero pass
// acceleration, then pushes on to the updated grasp configuration with zero
// terminal velocity/acceleration. Both segments are general quintics sharing
// the same strict dt grid; row idx_pre is the single handoff sample.
struct C2RetargetConfig {
  double dt = 0.01;
  Eigen::VectorXd max_vel;           // (n_ctrl) rad/s, per axis
  double max_acc = 3.8;              // adaptive-stretch target rad/s^2
  Eigen::VectorXd max_acc_vec;       // optional (n_ctrl) per-axis target; empty -> scalar max_acc
  double hard_max_acc = 4.0;         // gate_limits hard cap rad/s^2
  double max_step_rad = 0.0174533;   // 1 deg inter-row step
  bool has_jerk_cap = false;
  Eigen::VectorXd jerk_cap;          // (n_ctrl) rad/s^3
  double beta_pass = 0.75;
  double t1_min_s = 0.25;
  double t2_min_s = 0.55;
  double max_line_dev_m = 0.004;
  double max_backup_m = 0.0015;
  int stretch_iters = 12;
  double stretch_factor = 1.15;
  TableGateCtx table;
};

struct C2RetargetResult {
  bool ok = false;
  std::string reason;
  double duration_s = 0.0;
  double t1_s = 0.0, t2_s = 0.0;
  double beta_used = 0.0;
  int idx_pre = 0;
  Eigen::VectorXd q_pre, q_grasp;
  Eigen::MatrixXd Q, V, A;
};

// ---- engine D: general multi-waypoint RDP + clamped C2 spline ---------
struct MultiWaypointC2Config {
  MultiWaypointC2Config() { table.check_clearance = false; }
  double dt = 0.01;
  Eigen::VectorXd max_vel;           // (n_ctrl) rad/s, per axis
  double max_acc = 4.0;              // rad/s^2
  double max_step_rad = 0.0174533;   // 1 deg inter-row step
  bool has_jerk_cap = false;
  Eigen::VectorXd jerk_cap;          // (n_ctrl) rad/s^3
  double vel_scale = 1.0;            // >= 0.1
  double min_step_rad = 0.004;
  double rdp_eps_rad = 0.006;
  double smooth_sigma = 1.5;
  double min_duration_s = 0.45;
  int stretch_iters = 6;
  bool enforce_limits_gate = true;
  TableGateCtx table;                // check_clearance=false by default
};

struct MultiWaypointC2Result {
  bool ok = false;
  std::string reason;
  double duration_s = 0.0;
  int n_knots = 0;
  Eigen::MatrixXd Q, V, A;           // (rows, n_ctrl)
};

}  // namespace rebot
