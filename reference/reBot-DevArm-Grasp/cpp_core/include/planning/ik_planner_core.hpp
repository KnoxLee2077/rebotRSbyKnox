// [领域: planning] Pinocchio+Coal 运动学/逆解/批量碰撞与候选评估内核（IkPlannerCore + se3_interp）。
// 契约：内部复用 preallocated scratch 与 Pinocchio::Data，非线程安全——每条调用线程独立持有实例；
// angle 相关配置采用 rad（marginDeg 等明确带后缀字段为 deg），空间位置单位为 m。
// rebot cpp_core — IkPlannerCore (task book 20261124-01 T3).
//
// Faithful port of the Python planning-side IK chain the --side candidate
// selection replays at ~300-900 ms per call:
//   * solve_ik            <- reBotArm_control_py/kinematics/
//                          inverse_kinematics.py:163-265 (damped CLIK with
//                          active joint limits, adaptive damping, 8-halving
//                          backtracking line search)
//   * solve_ik_checked    <- utils/base_frame_grasp.py:1024-1039
//                          (solve_ik + joint-margin gate + last_reason)
//   * geodesic            <- utils/side_gates.py:86-109 (chained SE3
//                          geodesic IK sampling, same u grid)
//   * densify             <- utils/side_gates.py:112-128 (2 deg joint densify)
//   * check_points_batch  <- utils/arm_planner.py:248-266 (table clearance
//                          of finger/body/camera points; constant or planar
//                          table_z only — anything else stays in Python)
//   * solve_ik_all        <- utils/arm_planner.py:185-246 (multi-seed IK
//                          with deterministic extra seeds, J6 wrap, FK and
//                          margin gates, sv_min scoring fields, dedup)
//
// The pinocchio::Model is built from the SAME URDF file the Python side
// loads (resolved by the caller), never from a Boost.Python object.
// NOT thread-safe — one IkPlannerCore per calling thread (the control
// thread RT core owns its own model instance in rt_loop_core).
#pragma once

#include <Eigen/Dense>
#include <pinocchio/geometry.hpp>
#include <pinocchio/multibody/data.hpp>
#include <pinocchio/multibody/model.hpp>
#include <pinocchio/spatial/se3.hpp>

#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace rebot {

struct C2RetargetConfig;
struct C2RetargetResult;
struct LiftReturnConfig;
struct LiftReturnResult;
struct MultiWaypointC2Config;
struct MultiWaypointC2Result;
struct PtpPlanConfig;
struct PtpPlanResult;

struct IkParams {
  int max_iter = 1000;
  double tolerance = 1e-4;
  double step_size = 0.5;
  double damping = 1e-6;
};

struct IkSolveResult {
  Eigen::VectorXd q;      // n_ctrl entries (solve_ik returns q[:n_ctrl])
  bool success = false;
  double error = 0.0;
  int iterations = 0;
};

struct IkAllSolution {
  Eigen::VectorXd q;
  std::string seed;
  double margin_deg = 0.0;
  double sv_min = 0.0;
  bool near_singular = false;
  double dq_prefer = 0.0;
  bool dedup = false;
};

struct IkAllResult {
  std::vector<IkAllSolution> kept;
  std::vector<std::string> tried;
  std::vector<std::string> clamped;
  int n_solutions = 0;
};

// -- T5 batch candidate evaluator structs (20261130-03) ------------------
struct CandEvalInput {
  pinocchio::SE3 T_grasp = pinocchio::SE3::Identity();
  pinocchio::SE3 T_pre = pinocchio::SE3::Identity();
  bool has_pre = false;
  bool is_template = false;
  bool is_top = false;
  bool is_steepest = false;
  double pregrasp_offset_m = 0.08;
  double pre_min_m = 0.08;
  bool has_prior_q = false;
  Eigen::VectorXd prior_q;
};

struct CandEvalConfig {
  Eigen::VectorXd q_seed;
  bool has_j1_needed = false;
  double j1_needed_rad = 0.0;
  bool side_active = false;
  bool check_paths = true;
  int n_path_samples = 20;
  Eigen::MatrixXd finger_pts;
  bool has_finger_pts = false;
  bool has_table_plane = false;
  double tz_a = 0.0;
  double tz_b = 0.0;
  double tz_c = 0.0;
};

struct CandEvalOutput {
  bool feasible = false;
  std::string dead_stage;
  std::string dead_reason;
  bool alt_seed = false;
  double pregrasp_offset_used_m = 0.0;
  pinocchio::SE3 T_pre_used = pinocchio::SE3::Identity();
  bool has_q_pre = false;
  Eigen::VectorXd q_pre;
  bool has_q_g = false;
  Eigen::VectorXd q_g;
  bool has_q_m = false;
  Eigen::VectorXd q_m;
  double margin_min_norm = 1.0;
  double sv_min = 0.15;
  double finger_low_m = std::numeric_limits<double>::quiet_NaN();
};

// -- T5 swept corridor kinematics structs (20261130-03) ------------------
struct CorridorPartSpec {
  std::string parent_frame;  // joint name (preferred) or frame name
  pinocchio::SE3 T_local = pinocchio::SE3::Identity();
  Eigen::Vector3d center_local = Eigen::Vector3d::Zero();
  Eigen::Vector3d size_m = Eigen::Vector3d::Zero();
};

struct CorridorKinematicsResult {
  Eigen::MatrixXd dense_q;  // (S, n_ctrl)
  double max_vertex_step = 0.0;
  int refine_iterations = 0;
  std::vector<double> r_mats;   // M * 9 (row-major 3x3 per OBB, M = S * n_parts)
  std::vector<double> centers;  // M * 3
  std::vector<double> sizes;    // M * 3
  int table_hit_sample = -1;
  double table_min_z = std::numeric_limits<double>::infinity();
};

// -- N4 native coal collision structs -------------------------------------
struct CollisionBoxSpec {
  Eigen::Vector3d size_m = Eigen::Vector3d::Zero();
  Eigen::Vector3d xyz_m = Eigen::Vector3d::Zero();
  Eigen::Vector3d rpy = Eigen::Vector3d::Zero();
};

struct CollisionSceneObj {
  std::string name;
  std::string kind;  // "box" | "sphere"
  Eigen::Vector3d size_m = Eigen::Vector3d::Zero();
  double radius = 0.0;
  pinocchio::SE3 pose = pinocchio::SE3::Identity();
};

struct CollisionTrajResult {
  bool ok = true;
  int checked = 0;
  int densified = 0;
  int first_sample = -1;
  std::vector<std::string> hits;
};

class IkPlannerCore {
 public:
  IkPlannerCore(const std::string& urdf_path, const std::string& ee_frame,
                int n_ctrl, IkParams params, double margin_rad);

  int nq() const { return model_.nq; }
  int nv() const { return model_.nv; }
  int n_ctrl() const { return n_ctrl_; }
  double margin_rad() const { return margin_rad_; }
  void set_margin_rad(double m) { margin_rad_ = m; }
  Eigen::VectorXd lowerLimit() const { return model_.lowerPositionLimit; }
  Eigen::VectorXd upperLimit() const { return model_.upperPositionLimit; }

  // -- inverse_kinematics.py ports --------------------------------------
  IkSolveResult solveIk(const pinocchio::SE3& target,
                        const Eigen::VectorXd& q_init,
                        bool position_only = false) {
    return solveIkP(target, q_init, position_only, params_);
  }
  // Explicit-params variant — ArmPlanner.ik_all runs its own
  // IKParams(max_iter=200,...) rather than the controller's.
  IkSolveResult solveIkP(const pinocchio::SE3& target,
                         const Eigen::VectorXd& q_init, bool position_only,
                         const IkParams& params);

  // make_controller_ik_check.check: margin gate + last_reason.
  std::optional<Eigen::VectorXd> solveIkChecked(
      const pinocchio::SE3& target, const Eigen::VectorXd& q_seed,
      std::string& reason_out, double margin_rad = -1.0);

  // -- side_gates.py ports ------------------------------------------------
  // Chained SE3-geodesic IK samples -> (n_samples, n_ctrl) or nullopt;
  // reason_out carries the failing solve_ik_checked last_reason so callers
  // can mirror geodesic_q_samples' check.last_reason behaviour exactly.
  std::optional<Eigen::MatrixXd> geodesic(
      const pinocchio::SE3& T0, const pinocchio::SE3& T1,
      const Eigen::VectorXd& q_seed, int n_samples,
      std::string& reason_out);
  Eigen::MatrixXd densify(const Eigen::MatrixXd& qs, double step_rad) const;

  // -- arm_planner.py ports -----------------------------------------------
  // table_z(x, y) = tz_a * x + tz_b * y + tz_c (constant or planar table —
  // the Python side probes affinity and keeps arbitrary fns in Python).
  // Returns (m, 3): [finger, body, camera]; camera is NaN when T_he null.
  Eigen::MatrixXd checkPointsBatch(
      const Eigen::MatrixXd& qs, const Eigen::MatrixXd& finger_pts,
      const Eigen::MatrixXd& housing_pts,
      const std::vector<std::string>& body_frames,
      const std::optional<pinocchio::SE3>& T_he,
      double tz_a, double tz_b, double tz_c);

  IkAllResult solveIkAll(const pinocchio::SE3& target,
                         const std::vector<std::optional<Eigen::VectorXd>>& seeds,
                         const Eigen::VectorXd& prefer, double margin_deg,
                         double dedup_tol_deg, int extra_seeds,
                         int max_solutions, const IkParams& ik_params);

  const IkParams& params() const { return params_; }
  void setParams(const IkParams& p) { params_ = p; }

  // -- model helpers (consistency gate + diagnostics) ---------------------
  Eigen::Matrix4d fk(const Eigen::VectorXd& q);
  double marginDeg(const Eigen::VectorXd& q) const;
  double taskSvMin(const Eigen::VectorXd& q);
  Eigen::VectorXd wrapJ6(const Eigen::VectorXd& q,
                        const Eigen::VectorXd& ref) const;
  void addPayload(const std::string& parent_joint, double mass_kg,
                  const Eigen::Vector3d& com, const Eigen::Vector3d& box_m);
  bool payloadApplied() const { return payload_applied_; }
  Eigen::VectorXd gravity(const Eigen::VectorXd& q);
  Eigen::VectorXd rnea(const Eigen::VectorXd& q, const Eigen::VectorXd& qd,
                       const Eigen::VectorXd& qdd);
  std::pair<double, double> eeSpeed(const Eigen::VectorXd& q,
                                    const Eigen::VectorXd& qd);

  // -- smooth_traj (task book 20261124-04 T1) ----------------------------
  // Closed-form quintic (Q,V,A) planners with the full-path native gates
  // (limits/step/vel/acc, FK line deviation, densify + checkPointsBatch).
  // Implemented in src/smooth_traj_core.cpp.
  PtpPlanResult planPhaseSyncPtp(const pinocchio::SE3& T_goal,
                                 const Eigen::VectorXd& qa,
                                 const Eigen::VectorXd& q_seed_fallback,
                                 const PtpPlanConfig& cfg);
  LiftReturnResult planBlendedLiftReturn(const pinocchio::SE3& T_ready,
                                         const Eigen::VectorXd& qa,
                                         const Eigen::VectorXd& q_seed_fallback,
                                         const LiftReturnConfig& cfg);
  // 20261126-01 T2: two-segment C2 continuous-retarget hot-swap planner.
  C2RetargetResult planC2Retarget(const pinocchio::SE3& T_pre,
                                  const pinocchio::SE3& T_grasp,
                                  const Eigen::VectorXd& q0,
                                  const Eigen::VectorXd& v0,
                                  const Eigen::VectorXd& a0,
                                  const C2RetargetConfig& cfg);
  // N6: general multi-waypoint RDP + clamped C2 spline planner.
  MultiWaypointC2Result planMultiWaypointC2(const Eigen::MatrixXd& waypoints,
                                            const MultiWaypointC2Config& cfg);

  // 20261130-03 T5: batched candidate validation + swept corridor FK.
  std::vector<CandEvalOutput> evaluateCandidatesBatch(
      const std::vector<CandEvalInput>& cands,
      const CandEvalConfig& cfg);

  CorridorKinematicsResult auditSweptCorridorKinematics(
      const Eigen::MatrixXd& q_traj,
      const std::vector<CorridorPartSpec>& parts_spec,
      double step_deg,
      double max_swept_disp_m,
      double table_z_m);

  // N4: native Pinocchio+Coal mesh/primitive collision checking.
  void initCollisionModel(
      const std::vector<std::string>& package_dirs,
      const Eigen::VectorXd& gripper_q,
      const std::optional<CollisionBoxSpec>& camera_bracket = std::nullopt);
  bool collisionReady() const { return col_initialized_; }
  bool collisionMissingGeometry() const { return col_missing_geometry_; }
  int attachHeldObjectBox(
      const Eigen::Vector3d& size_m,
      const pinocchio::SE3& T_obj_in_gripper,
      const std::vector<std::string>& exempt_geom_names);
  void clearHeldObjects();
  std::vector<std::string> checkCollisionQ(
      const Eigen::VectorXd& q,
      const std::vector<CollisionSceneObj>& scene,
      const std::string& block_mode);
  CollisionTrajResult checkCollisionTrajBatch(
      const Eigen::MatrixXd& pts,
      const std::vector<CollisionSceneObj>& scene,
      const std::string& block_mode,
      double step_deg,
      bool interpolate);

 private:
  Eigen::VectorXd padQ(const Eigen::VectorXd& q) const;
  Eigen::VectorXd padCollisionQ(const Eigen::VectorXd& q) const;
  void rebuildCollisionWorkingCaches();
  Eigen::VectorXd clampConfig(const Eigen::VectorXd& q) const;
  double computeError(const pinocchio::SE3& target, const Eigen::VectorXd& q,
                      bool position_only, Eigen::VectorXd& err_out);
  Eigen::VectorXd dampedStep(const Eigen::VectorXd& q,
                             const Eigen::MatrixXd& J,
                             const Eigen::VectorXd& err, double lam,
                             double step);

  std::string urdf_path_;
  pinocchio::Model model_;
  pinocchio::Data data_;
  pinocchio::FrameIndex fid_;
  int n_ctrl_;
  IkParams params_;
  double margin_rad_;
  bool payload_applied_ = false;
  // Preallocated solver scratch (sized in ctor; the hot damped loop does
  // not allocate on the heap beyond these).
  Eigen::VectorXd dq_buf_;
  std::vector<Eigen::Index> free_idx_;

  // N4 collision state
  bool col_initialized_ = false;
  bool col_missing_geometry_ = true;
  Eigen::VectorXd col_gripper_q_;
  pinocchio::GeometryModel col_geom_base_;
  pinocchio::GeometryModel col_geom_;
  pinocchio::GeometryData col_gdata_;
  std::vector<pinocchio::PairIndex> col_active_base_;
  std::vector<pinocchio::PairIndex> col_active_;
  std::vector<uint8_t> col_scene_skip_;
  std::vector<uint8_t> col_is_finger_;
};

// SE3 geodesic: T0 * exp6(log6(T0^-1 * T1) * u) — same expression
// smooth_motion._interpolate_se3 uses via pin.exp6/pin.log6.
pinocchio::SE3 se3_interp(const pinocchio::SE3& T0, const pinocchio::SE3& T1,
                          double u);

}  // namespace rebot
