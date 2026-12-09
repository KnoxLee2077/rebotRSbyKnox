// [领域: planning] 闭式五次/C2 平滑轨迹规划器实现（见 include/planning/smooth_traj_core.hpp 契约）。
// rebot cpp_core — smooth trajectory planning (task book 20261124-04 T1).
// See include/planning/smooth_traj_core.hpp for the contract.
#include "planning/smooth_traj_core.hpp"

#include "planning/ik_planner_core.hpp"

#include <algorithm>
#include <cmath>

namespace rebot {
namespace {

constexpr double kRad2Deg = 180.0 / M_PI;
constexpr double kDeg2Rad = M_PI / 180.0;
// quintic extrema: max s5'(u) = 1.875, max |s5''(u)| = 5.7735, max|s5'''| = 60
constexpr double kS5VelPeak = 1.875;
constexpr double kS5AccPeak = 5.7735;
constexpr double kS5JerkPeak = 60.0;

inline double s5(double u) {
  const double u2 = u * u;
  return u2 * u * (10.0 - 15.0 * u + 6.0 * u2);
}
inline double s5d(double u) { return 30.0 * u * u * (1.0 - u) * (1.0 - u); }
inline double s5dd(double u) {
  return 60.0 * u * (1.0 - u) * (1.0 - 2.0 * u);
}

// Whole-path limits/step/velocity/acceleration gate — the C++ port of
// estop.verify_traj (same extended-limit rule, same tolerances) with the
// per-axis velocity vector the smooth-motion config already uses.
bool gate_limits(const Eigen::MatrixXd& Q, const Eigen::MatrixXd& V,
                 const Eigen::MatrixXd& A, const Eigen::VectorXd& qa,
                 const Eigen::VectorXd& lo, const Eigen::VectorXd& hi,
                 const Eigen::VectorXd& max_vel, double max_acc,
                 double max_step_rad, std::string& reason) {
  const int n = qa.size();
  if ((Q.row(0) - qa.transpose()).cwiseAbs().maxCoeff() > 1e-6) {
    reason = "trajectory does not start at the frozen command";
    return false;
  }
  if (!Q.allFinite() || !V.allFinite() || !A.allFinite()) {
    reason = "non-finite sample";
    return false;
  }
  double step = 0.0;
  if (Q.rows() > 1)
    step = (Q.bottomRows(Q.rows() - 1) - Q.topRows(Q.rows() - 1))
               .cwiseAbs()
               .maxCoeff();
  if (step > max_step_rad) {
    reason = "step " + std::to_string(step * kRad2Deg) + " deg > limit";
    return false;
  }
  for (int j = 0; j < n; ++j) {
    const double vpk = V.col(j).cwiseAbs().maxCoeff();
    if (vpk > max_vel[j] + 1e-6) {
      reason = "J" + std::to_string(j + 1) + " vel " +
               std::to_string(vpk) + " rad/s > limit";
      return false;
    }
  }
  const double apk = A.cwiseAbs().maxCoeff();
  if (apk > max_acc + 0.05) {
    reason = "acc " + std::to_string(apk) + " rad/s^2 > limit";
    return false;
  }
  // estop.verify_traj extended limits: endpoints may read slightly outside
  // the URDF limit (encoder zero); nothing may exceed both ends by >5 deg.
  const double tol = 0.5 * kDeg2Rad, cap = 5.0 * kDeg2Rad;
  for (int j = 0; j < n; ++j) {
    const double lo_e = std::max(std::min(lo[j], std::min(Q(0, j),
                                                        Q(Q.rows() - 1, j))),
                                 lo[j] - cap) -
                        tol;
    const double hi_e = std::min(std::max(hi[j], std::max(Q(0, j),
                                                        Q(Q.rows() - 1, j))),
                                 hi[j] + cap) +
                        tol;
    for (Eigen::Index r = 0; r < Q.rows(); ++r) {
      if (Q(r, j) < lo_e || Q(r, j) > hi_e) {
        reason = "joint limit J" + std::to_string(j + 1);
        return false;
      }
    }
  }
  return true;
}

// Full-path chord line-deviation via Pinocchio FK on every sample.
bool gate_line_dev(IkPlannerCore& core, const Eigen::MatrixXd& Q,
                   double max_line_dev_m, std::string& reason) {
  if (max_line_dev_m <= 0.0 || Q.rows() < 3) return true;
  const Eigen::Vector3d pa = core.fk(Q.row(0)).block<3, 1>(0, 3);
  const Eigen::Vector3d pb = core.fk(Q.row(Q.rows() - 1)).block<3, 1>(0, 3);
  const Eigen::Vector3d ab = pb - pa;
  const double L = ab.norm();
  const Eigen::Vector3d u =
      L > 1e-12 ? Eigen::Vector3d(ab / L) : Eigen::Vector3d::Zero();
  for (Eigen::Index r = 1; r < Q.rows() - 1; ++r) {
    const Eigen::Vector3d p = core.fk(Q.row(r)).block<3, 1>(0, 3);
    const Eigen::Vector3d ap = p - pa;
    const double dev =
        L > 1e-12 ? (ap - u * ap.dot(u)).norm() : ap.norm();
    if (dev > max_line_dev_m) {
      reason = "line dev " + std::to_string(dev * 1000.0) + " mm > limit";
      return false;
    }
  }
  return true;
}

// Reject any backward TCP excursion along the push-in axis (p_grasp - p_pre)
// exceeding max_backup_m across the entire sampled trajectory.
bool gate_no_backup(IkPlannerCore& core, const Eigen::MatrixXd& Q,
                    const pinocchio::SE3& T_pre,
                    const pinocchio::SE3& T_grasp, double max_backup_m,
                    std::string& reason) {
  if (max_backup_m < 0.0 || Q.rows() < 2) return true;
  const Eigen::Vector3d d = T_grasp.translation() - T_pre.translation();
  const Eigen::Vector3d u_x =
      (d.norm() > 1e-6) ? d.normalized() : T_grasp.rotation().col(0).normalized();
  const Eigen::Vector3d p0 = core.fk(Q.row(0)).block<3, 1>(0, 3);
  double max_s = 0.0;
  double worst_drop = 0.0;
  double min_s = 0.0;
  for (Eigen::Index r = 0; r < Q.rows(); ++r) {
    const Eigen::Vector3d p = core.fk(Q.row(r)).block<3, 1>(0, 3);
    const double s = (p - p0).dot(u_x);
    if (s > max_s) max_s = s;
    const double drop = max_s - s;
    if (drop > worst_drop) worst_drop = drop;
    if (s < min_s) min_s = s;
  }
  if (worst_drop > max_backup_m + 1e-9) {
    reason = "backup " + std::to_string(worst_drop * 1000.0) +
             " mm (min " + std::to_string(min_s * 1000.0) +
             " mm) > limit " + std::to_string(max_backup_m * 1000.0) + " mm";
    return false;
  }
  return true;
}

// densify(2 deg) + checkPointsBatch over the WHOLE path (Neon guardrail #2:
// never a start/end-only check).
bool gate_clearance(IkPlannerCore& core, const Eigen::MatrixXd& Q,
                    const TableGateCtx& t, std::string& reason) {
  if (!t.check_clearance) return true;
  const Eigen::MatrixXd dense = core.densify(Q, 2.0 * kDeg2Rad);
  const Eigen::MatrixXd m =
      core.checkPointsBatch(dense, t.finger_pts, t.housing_pts, t.body_frames,
                            t.T_he, t.tz_a, t.tz_b, t.tz_c);
  for (Eigen::Index r = 0; r < m.rows(); ++r) {
    if (m(r, 0) < t.finger_clearance_m) {
      reason = "finger " + std::to_string(m(r, 0) * 1000.0) +
               " mm < " + std::to_string(t.finger_clearance_m * 1000.0) +
               " mm";
      return false;
    }
    if (m(r, 1) < t.body_clearance_m) {
      reason = "body " + std::to_string(m(r, 1) * 1000.0) + " mm < " +
               std::to_string(t.body_clearance_m * 1000.0) + " mm";
      return false;
    }
    const double cam = m(r, 2);
    if (std::isfinite(cam) && cam < t.body_clearance_m) {
      reason = "camera " + std::to_string(cam * 1000.0) + " mm < " +
               std::to_string(t.body_clearance_m * 1000.0) + " mm";
      return false;
    }
  }
  return true;
}

// plan_safe_duration_joint's baseline equal-time duration.
double baseline_duration(const Eigen::VectorXd& dq, double nominal_s,
                         const Eigen::VectorXd& max_vel, double max_acc) {
  double T = nominal_s;
  double max_dq = 0.0;
  for (Eigen::Index j = 0; j < dq.size(); ++j) {
    T = std::max(T, kS5VelPeak * std::abs(dq[j]) / max_vel[j]);
    max_dq = std::max(max_dq, std::abs(dq[j]));
  }
  T = std::max(T, std::sqrt(kS5AccPeak * max_dq / max_acc));
  return T;
}

// _apply_jerk_floor's quintic jerk floor (60*|dq|/T^3 <= jerk_cap).
double jerk_floor(const Eigen::VectorXd& dq, const Eigen::VectorXd& jerk_cap,
                  bool has_cap) {
  if (!has_cap) return 0.0;
  double T = 0.0;
  for (Eigen::Index j = 0; j < dq.size(); ++j)
    if (jerk_cap[j] > 0.0)
      T = std::max(T, std::cbrt(kS5JerkPeak * std::abs(dq[j]) / jerk_cap[j]));
  return T;
}

// Closed-form quintic (Q, V, A) for per-axis durations T_axes, all axes
// starting at t=0 and each ending at its own T_axes[i].
void gen_quintic(const Eigen::VectorXd& qa, const Eigen::VectorXd& dq,
                 const Eigen::VectorXd& T_axes, double dt,
                 Eigen::MatrixXd& Q, Eigen::MatrixXd& V, Eigen::MatrixXd& A) {
  const int n = qa.size();
  const double T_total = T_axes.maxCoeff();
  const int rows = int(std::ceil(T_total / dt)) + 1;
  Q.resize(rows, n);
  V.resize(rows, n);
  A.resize(rows, n);
  for (int k = 0; k < rows; ++k) {
    const double t = std::min(k * dt, T_total);
    for (int j = 0; j < n; ++j) {
      const double Ti = T_axes[j];
      const double u = std::clamp(t / Ti, 0.0, 1.0);
      Q(k, j) = qa[j] + dq[j] * s5(u);
      V(k, j) = dq[j] * s5d(u) / Ti;
      A(k, j) = dq[j] * s5dd(u) / (Ti * Ti);
    }
  }
}

// ---------------------------------------------------------------------------
// General boundary-value quintic helpers for planC2Retarget.
// q(tau) = qa + va tau + 1/2 aa tau^2 + c3 tau^3 + c4 tau^4 + c5 tau^5.
// ---------------------------------------------------------------------------
struct Quintic3 {
  double c3 = 0.0, c4 = 0.0, c5 = 0.0;
};

inline Quintic3 quintic_boundary_coeffs(double qa, double va, double aa,
                                        double qb, double vb, double ab,
                                        double T) {
  const double T2 = T * T;
  const double dq = qb - qa - va * T - 0.5 * aa * T2;
  const double dv = vb - va - aa * T;
  const double da = ab - aa;
  Quintic3 c;
  c.c3 = (10.0 * dq - 4.0 * dv * T + 0.5 * da * T2) / (T2 * T);
  c.c4 = (-15.0 * dq + 7.0 * dv * T - da * T2) / (T2 * T2);
  c.c5 = (6.0 * dq - 3.0 * dv * T + 0.5 * da * T2) / (T2 * T2 * T);
  return c;
}

inline void eval_boundary_quintic(double qa, double va, double aa,
                                  const Quintic3& c, double tau,
                                  double& q, double& qd, double& qdd) {
  const double t2 = tau * tau;
  q = qa + va * tau + 0.5 * aa * t2 + c.c3 * t2 * tau +
      c.c4 * t2 * t2 + c.c5 * t2 * t2 * tau;
  qd = va + aa * tau + 3.0 * c.c3 * t2 + 4.0 * c.c4 * t2 * tau +
       5.0 * c.c5 * t2 * t2;
  qdd = aa + 6.0 * c.c3 * tau + 12.0 * c.c4 * t2 +
        20.0 * c.c5 * t2 * tau;
}

// Generate rows [0..n_rows-1] on the exact uniform grid. T is already
// n_intervals*dt; endpoint snapping removes the last-bit boundary residual.
void gen_boundary_quintic(const Eigen::VectorXd& qa,
                          const Eigen::VectorXd& va,
                          const Eigen::VectorXd& aa,
                          const Eigen::VectorXd& qb,
                          const Eigen::VectorXd& vb,
                          const Eigen::VectorXd& ab, double T, double dt,
                          int n_rows, Eigen::MatrixXd& Q,
                          Eigen::MatrixXd& V, Eigen::MatrixXd& A,
                          Eigen::MatrixXd& coeffs) {
  const int n = qa.size();
  Q.resize(n_rows, n);
  V.resize(n_rows, n);
  A.resize(n_rows, n);
  coeffs.resize(n, 3);
  for (int j = 0; j < n; ++j) {
    const Quintic3 c = quintic_boundary_coeffs(qa[j], va[j], aa[j], qb[j],
                                               vb[j], ab[j], T);
    coeffs(j, 0) = c.c3;
    coeffs(j, 1) = c.c4;
    coeffs(j, 2) = c.c5;
    for (int k = 0; k < n_rows; ++k) {
      const double tau = std::min(k * dt, T);
      eval_boundary_quintic(qa[j], va[j], aa[j], c, tau, Q(k, j), V(k, j),
                            A(k, j));
    }
    Q(0, j) = qa[j];
    V(0, j) = va[j];
    A(0, j) = aa[j];
    Q(n_rows - 1, j) = qb[j];
    V(n_rows - 1, j) = vb[j];
    A(n_rows - 1, j) = ab[j];
  }
}

inline int grid_intervals(double T, double dt) {
  return std::max(2, int(std::ceil(T / dt - 1e-12)));
}

// Analytic jerk maximum of 6c3 + 24c4 tau + 60c5 tau^2 on [0,T].
double jerk_peak(const Eigen::MatrixXd& coeffs, int j, double T) {
  const double c3 = coeffs(j, 0), c4 = coeffs(j, 1), c5 = coeffs(j, 2);
  auto jk = [&](double tau) {
    return 6.0 * c3 + 24.0 * c4 * tau + 60.0 * c5 * tau * tau;
  };
  double out = std::max(std::abs(jk(0.0)), std::abs(jk(T)));
  if (std::abs(c5) > 1e-14) {
    const double tau_v = -c4 / (5.0 * c5);  // 24c4 + 120c5 tau = 0
    if (tau_v > 0.0 && tau_v < T) out = std::max(out, std::abs(jk(tau_v)));
  }
  return out;
}

// a0_bound (seg1 only): the immutable row-0 boundary A1(0) = a0. A legal
// flying boundary (|a0[j]| <= hard_max_acc + 0.05) above the axis' target
// cap can never be stretched away, so that axis' effective seg1 cap is
// raised to just above the boundary value instead of false-rejecting.
bool segment_caps_ok(const Eigen::MatrixXd& V, const Eigen::MatrixXd& A,
                     const Eigen::MatrixXd& coeffs, double T,
                     const C2RetargetConfig& cfg, const char* label,
                     const Eigen::VectorXd* a0_bound,
                     std::string& reason) {
  const int n = V.cols();
  const bool per_axis = cfg.max_acc_vec.size() == n;
  for (int j = 0; j < n; ++j) {
    const double vpk = V.col(j).cwiseAbs().maxCoeff();
    if (vpk > cfg.max_vel[j] + 1e-9) {
      reason = std::string(label) + " J" + std::to_string(j + 1) +
               " vel cap";
      return false;
    }
    double cap = per_axis ? cfg.max_acc_vec[j] : cfg.max_acc;
    if (a0_bound != nullptr) {
      const double ab = std::abs((*a0_bound)[j]);
      if (ab > cap && ab <= cfg.hard_max_acc + 0.05) {
        cap = std::max(cap, std::min(cfg.hard_max_acc + 0.05, ab) + 1e-3);
      }
    }
    const double apk = A.col(j).cwiseAbs().maxCoeff();
    if (apk > cap + 1e-9) {
      reason = std::string(label) + " acc cap";
      return false;
    }
  }
  if (cfg.has_jerk_cap && cfg.jerk_cap.size() == n) {
    for (int j = 0; j < n; ++j) {
      if (cfg.jerk_cap[j] <= 0.0) continue;
      const double jpk = jerk_peak(coeffs, j, T);
      if (jpk > cfg.jerk_cap[j] + 1e-9) {
        reason = std::string(label) + " J" + std::to_string(j + 1) +
                 " jerk cap";
        return false;
      }
    }
  }
  return true;
}

void build_c2_samples(const Eigen::VectorXd& q0, const Eigen::VectorXd& v0,
                      const Eigen::VectorXd& a0,
                      const Eigen::VectorXd& q_pre,
                      const Eigen::VectorXd& q_grasp, double beta_pass,
                      double T1, double T2, double dt, int n1, int n2,
                      Eigen::MatrixXd& Q, Eigen::MatrixXd& V,
                      Eigen::MatrixXd& A, Eigen::MatrixXd& Q1,
                      Eigen::MatrixXd& V1, Eigen::MatrixXd& A1,
                      Eigen::MatrixXd& C1, Eigen::MatrixXd& Q2,
                      Eigen::MatrixXd& V2, Eigen::MatrixXd& A2,
                      Eigen::MatrixXd& C2) {
  const Eigen::VectorXd zero = Eigen::VectorXd::Zero(q0.size());
  const Eigen::VectorXd v_mid =
      beta_pass * (q_grasp - q_pre) / T2;
  gen_boundary_quintic(q0, v0, a0, q_pre, v_mid, zero, T1, dt, n1 + 1,
                       Q1, V1, A1, C1);
  gen_boundary_quintic(q_pre, v_mid, zero, q_grasp, zero, zero, T2, dt,
                       n2 + 1, Q2, V2, A2, C2);
  const int rows = n1 + n2 + 1;
  Q.resize(rows, q0.size());
  V.resize(rows, q0.size());
  A.resize(rows, q0.size());
  Q.topRows(n1 + 1) = Q1;
  V.topRows(n1 + 1) = V1;
  A.topRows(n1 + 1) = A1;
  Q.bottomRows(n2) = Q2.bottomRows(n2);
  V.bottomRows(n2) = V2.bottomRows(n2);
  A.bottomRows(n2) = A2.bottomRows(n2);
}

}  // namespace

// ---------------------------------------------------------------------------
// Engine A — outbound 6-axis phase-synchronised PTP.
// ---------------------------------------------------------------------------
PtpPlanResult IkPlannerCore::planPhaseSyncPtp(
    const pinocchio::SE3& T_goal, const Eigen::VectorXd& qa,
    const Eigen::VectorXd& q_seed_fallback, const PtpPlanConfig& cfg) {
  PtpPlanResult res;
  const int n = n_ctrl_;
  // Step 1 — goal IK (checked chain, J6-wrapped to the start).
  std::string reason;
  auto sol = solveIkChecked(T_goal, qa, reason);
  if (!sol && q_seed_fallback.size() == n)
    sol = solveIkChecked(T_goal, q_seed_fallback, reason);
  if (!sol) {
    res.reason = "goal_ik:" + reason;
    return res;
  }
  const Eigen::VectorXd qb = wrapJ6(*sol, qa);
  const Eigen::VectorXd dq = qb - qa;
  const double max_dq = dq.cwiseAbs().maxCoeff();
  const double max_dq_deg = max_dq * kRad2Deg;

  // Step 2 — per-axis durations.
  const double T_base =
      baseline_duration(dq, cfg.nominal_s, cfg.max_vel, cfg.max_acc);
  Eigen::VectorXd T_axes(n);
  bool phase = false;
  if (cfg.phase_sync && max_dq_deg >= cfg.min_phase_deg) {
    // Mid/long move: skip the jerk floor (Neon #4 applies to <5 deg only),
    // floor the synchronised duration, then let qualifying axes escape the
    // stick-slip band by finishing early.
    const double T_sync = std::max(T_base, cfg.min_phase_dur_s);
    T_axes.setConstant(T_sync);
    phase = true;
    for (int j = 0; j < n; ++j) {
      const double d = std::abs(dq[j]);
      if (d < cfg.min_phase_deg * kDeg2Rad || cfg.v_escape[j] <= 0.0)
        continue;
      if (kS5VelPeak * d / T_sync < cfg.v_escape[j]) {
        const double cand = std::max(
            {kS5VelPeak * d / cfg.v_escape[j], cfg.min_phase_dur_s,
             kS5VelPeak * d / cfg.max_vel[j],
             std::sqrt(kS5AccPeak * d / cfg.phase_acc_cap)});
        T_axes[j] = std::min(T_sync, cand);
      }
    }
  } else {
    // Equal-time synchronised move; for a <5 deg micro-move under the
    // phase-sync flag the anti-jerk/anti-pull floors apply (Neon #4).
    double T = T_base;
    if (cfg.phase_sync)
      T = std::max({T, cfg.short_min_dur_s,
                    std::sqrt(kS5AccPeak * max_dq / cfg.phase_acc_cap)});
    T = std::max(T, jerk_floor(dq, cfg.jerk_cap, cfg.has_jerk_cap));
    T_axes.setConstant(T);
  }

  auto run_gates = [&](Eigen::MatrixXd& Q, Eigen::MatrixXd& V,
                       Eigen::MatrixXd& A, std::string& out) {
    return gate_limits(Q, V, A, qa, model_.lowerPositionLimit.head(n),
                       model_.upperPositionLimit.head(n), cfg.max_vel,
                       cfg.max_acc, cfg.max_step_rad, out) &&
           gate_line_dev(*this, Q, cfg.max_line_dev_m, out) &&
           gate_clearance(*this, Q, cfg.table, out);
  };

  Eigen::MatrixXd Q, V, A;
  gen_quintic(qa, dq, T_axes, cfg.dt, Q, V, A);
  std::string why;
  if (run_gates(Q, V, A, why)) {
    res.ok = true;
    res.used_phase_sync = phase;
    res.duration_s = T_axes.maxCoeff();
    res.T_axes = T_axes;
    res.Q = std::move(Q);
    res.V = std::move(V);
    res.A = std::move(A);
    return res;
  }
  if (phase) {
    // Auto fallback: equal-time synchronised quintic WITH the jerk floor,
    // re-running the same four gates (Neon #2).
    const double T_fb = std::max(
        std::max(T_base, cfg.min_phase_dur_s),
        jerk_floor(dq, cfg.jerk_cap, cfg.has_jerk_cap));
    T_axes.setConstant(T_fb);
    gen_quintic(qa, dq, T_axes, cfg.dt, Q, V, A);
    std::string why2;
    if (run_gates(Q, V, A, why2)) {
      res.ok = true;
      res.used_phase_sync = false;
      res.reason = "phase_sync rejected (" + why + ") -> equal-time";
      res.duration_s = T_fb;
      res.T_axes = T_axes;
      res.Q = std::move(Q);
      res.V = std::move(V);
      res.A = std::move(A);
      return res;
    }
    res.reason = "phase_sync rejected (" + why + "); fallback: " + why2;
    return res;
  }
  res.reason = why;
  return res;
}

// ---------------------------------------------------------------------------
// Engine B — post-grasp vertical lift + blended return arc.
// ---------------------------------------------------------------------------
LiftReturnResult IkPlannerCore::planBlendedLiftReturn(
    const pinocchio::SE3& T_ready, const Eigen::VectorXd& qa,
    const Eigen::VectorXd& q_seed_fallback, const LiftReturnConfig& cfg) {
  LiftReturnResult res;
  const int n = n_ctrl_;
  std::string reason;

  // Step 1 — commanded start anchor (NEVER the measured pose: q_meas static
  // lag used to drag J1 sideways at lift-off).
  const pinocchio::SE3 T_cur(fk(qa));
  Eigen::VectorXd q_lift;
  double dz_lift = 0.0;
  const bool sing_guard =
      cfg.max_lift_j2_inc_deg > 0.0 || cfg.max_lift_j3_inc_deg > 0.0;
  const double probe = std::max(cfg.pregrasp_offset_m, 0.065);
  const double probe_floor =
      sing_guard
          ? std::min(cfg.min_lift_m, std::max(0.020, cfg.sing_min_lift_m))
          : cfg.min_lift_m;
  Eigen::VectorXd fallback_q;
  double fallback_dz = 0.0;
  for (double dz = probe; dz >= probe_floor - 1e-9;
       dz -= cfg.lift_probe_step_m) {
    // Chained-seed walk in ~10 mm steps: keeps the IK on the same branch
    // and J1 near qa[0] — a cold solve at the full height can wander to a
    // far J1 branch whose post-lock TCP is no longer vertical.
    Eigen::VectorXd q_c = qa;
    const int steps = std::max(1, int(std::ceil(dz / 0.01)));
    bool ok = true;
    for (int s = 1; s <= steps; ++s) {
      pinocchio::SE3 T_i = T_cur;
      T_i.translation()[2] += dz * double(s) / double(steps);
      auto sol_i = solveIkChecked(T_i, q_c, reason);
      if (!sol_i) {
        ok = false;
        break;
      }
      q_c = *sol_i;
    }
    if (ok) {
      q_c[0] = qa[0];  // J1 stays locked through the pure-vertical leg
      if (fallback_q.size() != n) {
        fallback_q = q_c;
        fallback_dz = dz;
      }
      if (sing_guard) {
        const double d_j2 = (q_c[1] - qa[1]) * kRad2Deg;
        const double d_j3 = (q_c[2] - qa[2]) * kRad2Deg;
        const bool sing_ok =
            (cfg.max_lift_j2_inc_deg <= 0.0 ||
             d_j2 <= cfg.max_lift_j2_inc_deg) &&
            (cfg.max_lift_j3_inc_deg <= 0.0 ||
             d_j3 <= cfg.max_lift_j3_inc_deg);
        if (!sing_ok) continue;
      }
      q_lift = q_c;
      dz_lift = dz;
      break;
    }
  }
  if (q_lift.size() != n && fallback_q.size() == n) {
    q_lift = fallback_q;
    dz_lift = fallback_dz;
  }
  if (q_lift.size() != n) {
    res.reason = "lift_ik:" + reason;
    return res;
  }
  auto sol = solveIkChecked(T_ready, qa, reason);
  if (!sol && q_seed_fallback.size() == n)
    sol = solveIkChecked(T_ready, q_seed_fallback, reason);
  if (!sol) {
    res.reason = "ready_ik:" + reason;
    return res;
  }
  const Eigen::VectorXd q_ready = wrapJ6(*sol, qa);
  res.q_lift = q_lift;
  res.q_ready = q_ready;
  res.dz_lift_m = dz_lift;

  // Step 2 — C2 superposition: lift -> arm fold (from 80% height) -> J1
  // swing (from 100% height). Zero dwell between the phases.
  const Eigen::VectorXd dq_lift = q_lift - qa;
  Eigen::VectorXd dq_fold = q_ready - q_lift;
  dq_fold[0] = 0.0;
  Eigen::VectorXd dq_j1 = Eigen::VectorXd::Zero(n);
  dq_j1[0] = q_ready[0] - qa[0];

  double T_lift = cfg.t_lift_min_s;
  double max_l = 0.0;
  for (int j = 0; j < n; ++j) {
    T_lift = std::max(T_lift, kS5VelPeak * std::abs(dq_lift[j]) /
                                  cfg.max_vel[j]);
    max_l = std::max(max_l, std::abs(dq_lift[j]));
  }
  T_lift = std::max(T_lift, std::sqrt(kS5AccPeak * max_l / cfg.max_acc));

  double T_fold = 0.0, max_f = 0.0;
  for (int j = 0; j < n; ++j) {
    T_fold = std::max(T_fold, kS5VelPeak * std::abs(dq_fold[j]) /
                                  cfg.max_vel[j]);
    max_f = std::max(max_f, std::abs(dq_fold[j]));
  }
  T_fold = std::max(T_fold, std::sqrt(kS5AccPeak * max_f / cfg.max_acc));
  T_fold = std::max(T_fold, 0.10);

  const double d_j1 = std::abs(dq_j1[0]);
  double T_j1;
  if (d_j1 >= cfg.j1_min_phase_deg * kDeg2Rad) {
    T_j1 = std::max({kS5VelPeak * d_j1 / cfg.j1_v_escape,
                     kS5VelPeak * d_j1 / cfg.max_vel[0],
                     std::sqrt(kS5AccPeak * d_j1 / cfg.j1_phase_acc_cap),
                     cfg.j1_min_dur_s});
  } else {
    T_j1 = std::max({cfg.j1_short_min_dur_s,
                     kS5VelPeak * d_j1 / cfg.max_vel[0],
                     std::sqrt(kS5AccPeak * d_j1 / cfg.j1_phase_acc_cap)});
  }

  auto calc_t_j10 = [&](double T_l, double T_f) {
    const double t_arm0_l = cfg.fold_start_frac * T_l;
    return std::max(T_l, t_arm0_l + T_f - T_j1);
  };

  auto calc_total_dur = [&](double T_l, double T_f) {
    const double t_arm0_l = cfg.fold_start_frac * T_l;
    const double t_j10_l = calc_t_j10(T_l, T_f);
    return std::max({T_l, t_arm0_l + T_f, t_j10_l + T_j1});
  };

  auto gen = [&](double T_l, double T_f, Eigen::MatrixXd& Q,
                 Eigen::MatrixXd& V, Eigen::MatrixXd& A) {
    const double t_arm0_l = cfg.fold_start_frac * T_l;
    const double t_j10_l = calc_t_j10(T_l, T_f);
    const double T_total = calc_total_dur(T_l, T_f);
    const int rows = int(std::ceil(T_total / cfg.dt)) + 1;
    Q.resize(rows, n);
    V.resize(rows, n);
    A.resize(rows, n);
    for (int k = 0; k < rows; ++k) {
      const double t = std::min(k * cfg.dt, T_total);
      const double ul = std::clamp(t / T_l, 0.0, 1.0);
      const double uf = std::clamp((t - t_arm0_l) / T_f, 0.0, 1.0);
      const double uj = std::clamp((t - t_j10_l) / T_j1, 0.0, 1.0);
      for (int j = 0; j < n; ++j) {
        Q(k, j) = qa[j] + dq_lift[j] * s5(ul) + dq_fold[j] * s5(uf) +
                  dq_j1[j] * s5(uj);
        V(k, j) = dq_lift[j] * s5d(ul) / T_l +
                  dq_fold[j] * s5d(uf) / T_f + dq_j1[j] * s5d(uj) / T_j1;
        A(k, j) = dq_lift[j] * s5dd(ul) / (T_l * T_l) +
                  dq_fold[j] * s5dd(uf) / (T_f * T_f) +
                  dq_j1[j] * s5dd(uj) / (T_j1 * T_j1);
      }
    }
  };

  auto caps_ok = [&](const Eigen::MatrixXd& V, const Eigen::MatrixXd& A) {
    bool capped = A.cwiseAbs().maxCoeff() <= cfg.max_acc;
    for (int j = 0; capped && j < n; ++j)
      capped = V.col(j).cwiseAbs().maxCoeff() <= cfg.max_vel[j];
    return capped;
  };

  // Step 3a (20261128-04 T1): fast-path nominal paths identically when
  // (T_lift0, T_fold0) already passes caps_ok; otherwise race incumbent
  // T_fold-only stretch (Cand A) against fine 1.10x directed lift/fold
  // window stretch (Cand B) and pick the shorter total duration, with the
  // runner-up kept as a Gate 1/2/3 fallback.
  struct StretchCand {
    double T_l = 0.0;
    double T_f = 0.0;
    double T_total = 0.0;
    bool capped = false;
    Eigen::MatrixXd Q, V, A;
  };
  auto eval_cand = [&](StretchCand& c) {
    c.T_total = calc_total_dur(c.T_l, c.T_f);
    gen(c.T_l, c.T_f, c.Q, c.V, c.A);
    c.capped = caps_ok(c.V, c.A);
  };

  StretchCand cand0;
  cand0.T_l = T_lift;
  cand0.T_f = T_fold;
  eval_cand(cand0);

  StretchCand primary;
  StretchCand secondary;
  bool has_secondary = false;
  if (cand0.capped) {
    primary = std::move(cand0);
  } else {
    StretchCand cand_a = cand0;
    for (int it = 1; it <= cfg.fold_stretch_iters; ++it) {
      cand_a.T_f *= cfg.fold_stretch_factor;
      eval_cand(cand_a);
      if (cand_a.capped) break;
    }

    const int budget_b = (cfg.overlap_stretch_iters > 0)
                             ? std::max(cfg.overlap_stretch_iters, 12)
                             : 0;
    StretchCand cand_b = std::move(cand0);
    constexpr double kDirectedStretchFactor = 1.10;
    for (int it = 0; !cand_b.capped && it < budget_b; ++it) {
      Eigen::Index r_a = 0, c_a = 0;
      const double a_pk = cand_b.A.cwiseAbs().maxCoeff(&r_a, &c_a);
      bool lift_window_peak =
          a_pk > cfg.max_acc && double(r_a) * cfg.dt <= cand_b.T_l + 1e-6;
      for (int j = 0; !lift_window_peak && j < n; ++j) {
        Eigen::Index r_v = 0, c_v = 0;
        const double v_pk = cand_b.V.col(j).cwiseAbs().maxCoeff(&r_v, &c_v);
        if (v_pk > cfg.max_vel[j] &&
            double(r_v) * cfg.dt <= cand_b.T_l + 1e-6) {
          lift_window_peak = true;
        }
      }
      if (lift_window_peak) {
        cand_b.T_l *= kDirectedStretchFactor;
      } else {
        cand_b.T_f *= kDirectedStretchFactor;
      }
      eval_cand(cand_b);
    }

    const bool pick_b =
        cand_b.capped &&
        (!cand_a.capped || cand_b.T_total < cand_a.T_total - 1e-9);
    if (pick_b) {
      primary = std::move(cand_b);
      if (cand_a.capped) {
        secondary = std::move(cand_a);
        has_secondary = true;
      }
    } else {
      primary = std::move(cand_a);
      if (cand_b.capped) {
        secondary = std::move(cand_b);
        has_secondary = true;
      }
    }
  }

  // Step 3b — three hard gates (Neon #2), with fallback to the other
  // capped candidate if the shorter one is unexpectedly rejected.
  auto eval_gates = [&](const StretchCand& cand,
                        std::string& gate_reason) -> bool {
    const Eigen::Vector3d p0 = T_cur.translation();
    const double gate_z = std::min(0.050, cfg.drift_frac * dz_lift);
    for (Eigen::Index r = 0; r < cand.Q.rows(); ++r) {
      const Eigen::Vector3d p = fk(cand.Q.row(r)).block<3, 1>(0, 3);
      const double dz = p[2] - p0[2];
      if (dz < gate_z) {
        const double dxy = std::hypot(p[0] - p0[0], p[1] - p0[1]);
        if (dxy > cfg.drift_xy_m) {
          gate_reason = "lift drift " + std::to_string(dxy * 1000.0) +
                        " mm > " +
                        std::to_string(cfg.drift_xy_m * 1000.0) + " mm";
          return false;
        }
        if (dz < -cfg.dip_z_m) {
          gate_reason = "lift dips " + std::to_string(-dz * 1000.0) +
                        " mm below start";
          return false;
        }
      }
    }
    if (!gate_limits(cand.Q, cand.V, cand.A, qa,
                     model_.lowerPositionLimit.head(n),
                     model_.upperPositionLimit.head(n), cfg.max_vel,
                     cfg.max_acc, cfg.max_step_rad, gate_reason)) {
      return false;
    }
    if (!gate_clearance(*this, cand.Q, cfg.table, gate_reason)) {
      return false;
    }
    return true;
  };
  auto set_timing = [&](const StretchCand& c) {
    res.t_lift = c.T_l;
    res.t_arm0 = cfg.fold_start_frac * c.T_l;
    res.t_fold = c.T_f;
    res.t_j10 = calc_t_j10(c.T_l, c.T_f);
    res.t_j1 = T_j1;
    res.duration_s = c.T_total;
  };
  auto commit_cand = [&](StretchCand& c) {
    set_timing(c);
    res.ok = true;
    res.Q = std::move(c.Q);
    res.V = std::move(c.V);
    res.A = std::move(c.A);
  };

  std::string gate_reason;
  if (eval_gates(primary, gate_reason)) {
    commit_cand(primary);
    return res;
  }
  if (has_secondary) {
    std::string fb_reason;
    if (eval_gates(secondary, fb_reason)) {
      commit_cand(secondary);
      return res;
    }
  }
  set_timing(primary);
  res.reason = gate_reason;
  return res;
}

// ---------------------------------------------------------------------------
// Engine C — two-segment C2 continuous-retarget hot swap (20261126-01 T2).
// ---------------------------------------------------------------------------
C2RetargetResult IkPlannerCore::planC2Retarget(
    const pinocchio::SE3& T_pre, const pinocchio::SE3& T_grasp,
    const Eigen::VectorXd& q0, const Eigen::VectorXd& v0,
    const Eigen::VectorXd& a0, const C2RetargetConfig& cfg) {
  C2RetargetResult res;
  const int n = n_ctrl_;
  if (q0.size() != n || v0.size() != n || a0.size() != n) {
    res.reason = "boundary state size mismatch";
    return res;
  }
  if (!q0.allFinite() || !v0.allFinite() || !a0.allFinite()) {
    res.reason = "non-finite boundary state";
    return res;
  }
  if (!std::isfinite(cfg.dt) || cfg.dt <= 0.0 ||
      !std::isfinite(cfg.beta_pass) || !std::isfinite(cfg.max_backup_m) ||
      !std::isfinite(cfg.t1_min_s) || cfg.t1_min_s <= 0.0 ||
      !std::isfinite(cfg.t2_min_s) || cfg.t2_min_s <= 0.0 ||
      !std::isfinite(cfg.stretch_factor) || cfg.stretch_factor <= 1.0 ||
      cfg.max_vel.size() != n || !cfg.max_vel.allFinite() ||
      (cfg.max_vel.array() <= 0.0).any() ||
      (cfg.max_acc_vec.size() != 0 &&
       (cfg.max_acc_vec.size() != n || !cfg.max_acc_vec.allFinite() ||
        (cfg.max_acc_vec.array() <= 0.0).any()))) {
    res.reason = "bad c2 retarget config";
    return res;
  }
  if (cfg.has_jerk_cap &&
      (cfg.jerk_cap.size() != n || !cfg.jerk_cap.allFinite())) {
    res.reason = "bad jerk cap";
    return res;
  }

  // Same-branch chained IK: pregrasp seeded at the flying boundary state,
  // grasp seeded at pregrasp. J6 wrapping never jumps to the opposite wrist.
  std::string reason;
  auto qp = solveIkChecked(T_pre, q0, reason);
  if (!qp) {
    res.reason = "pre_ik:" + reason;
    return res;
  }
  const Eigen::VectorXd q_pre = wrapJ6(*qp, q0);
  auto qg = solveIkChecked(T_grasp, q_pre, reason);
  if (!qg) {
    res.reason = "grasp_ik:" + reason;
    return res;
  }
  const Eigen::VectorXd q_grasp = wrapJ6(*qg, q_pre);
  res.q_pre = q_pre;
  res.q_grasp = q_grasp;

  // Anti-backup beta_pass ladder: try requested beta_pass first, then step
  // down through {0.75, 0.45, 0.20, 0.0} if the tool_x backup gate rejects.
  std::vector<double> beta_ladder;
  beta_ladder.push_back(cfg.beta_pass);
  for (double b : {0.75, 0.45, 0.20, 0.0}) {
    if (b < beta_ladder.back() - 1e-9) beta_ladder.push_back(b);
  }

  std::string last_reason;
  for (double beta : beta_ladder) {
    double T1_cand = cfg.t1_min_s;
    double T2_cand = cfg.t2_min_s;
    int n1 = 2, n2 = 2;
    double T1 = 2.0 * cfg.dt, T2 = 2.0 * cfg.dt;
    Eigen::MatrixXd Q, V, A, Q1, V1, A1, C1, Q2, V2, A2, C2;
    bool caps1 = false, caps2 = false;
    std::string why1, why2;
    for (int it = 0;; ++it) {
      n1 = grid_intervals(T1_cand, cfg.dt);
      n2 = grid_intervals(T2_cand, cfg.dt);
      T1 = n1 * cfg.dt;
      T2 = n2 * cfg.dt;
      build_c2_samples(q0, v0, a0, q_pre, q_grasp, beta, T1, T2,
                       cfg.dt, n1, n2, Q, V, A, Q1, V1, A1, C1, Q2, V2, A2,
                       C2);
      why1.clear();
      why2.clear();
      caps1 = segment_caps_ok(V1, A1, C1, T1, cfg, "seg1", &a0, why1);
      caps2 = segment_caps_ok(V2, A2, C2, T2, cfg, "seg2", nullptr, why2);
      if ((caps1 && caps2) || it >= cfg.stretch_iters) break;
      T1_cand = caps1 ? T1 : T1 * cfg.stretch_factor;
      T2_cand = caps2 ? T2 : T2 * cfg.stretch_factor;
    }
    if (!caps1 || !caps2) {
      last_reason = (!caps1 ? why1 : why2) + " after stretch";
      continue;
    }

    // Hard native gates in the required order: limits/step/hard acceleration,
    // Segment-2 TCP chord deviation, anti-backup along tool_x (retries lower
    // beta_pass), then densified full-path table clearance.
    const double hard_eff = std::max(
        cfg.hard_max_acc,
        std::min(cfg.hard_max_acc + 0.05,
                 a0.cwiseAbs().maxCoeff()) + 1e-3);
    if (!gate_limits(Q, V, A, q0, model_.lowerPositionLimit.head(n),
                     model_.upperPositionLimit.head(n), cfg.max_vel,
                     hard_eff, cfg.max_step_rad, reason)) {
      res.reason = reason;
      return res;
    }
    const Eigen::MatrixXd Q_seg2 = Q.bottomRows(n2 + 1);
    if (!gate_line_dev(*this, Q_seg2, cfg.max_line_dev_m, reason)) {
      res.reason = reason;
      return res;
    }
    if (!gate_no_backup(*this, Q, T_pre, T_grasp, cfg.max_backup_m, reason)) {
      last_reason = reason;
      continue;
    }
    if (!gate_clearance(*this, Q, cfg.table, reason)) {
      res.reason = reason;
      return res;
    }

    res.ok = true;
    res.duration_s = T1 + T2;
    res.t1_s = T1;
    res.t2_s = T2;
    res.beta_used = beta;
    res.idx_pre = n1;
    res.Q = std::move(Q);
    res.V = std::move(V);
    res.A = std::move(A);
    return res;
  }

  res.reason = last_reason.empty() ? "c2 retarget failed" : last_reason;
  return res;
}

// ===========================================================================
// N6: General Multi-Waypoint RDP + Clamped C2 Cubic Spline Planner
// ===========================================================================

namespace {

std::vector<Eigen::VectorXd> rdpSimplifyNd(
    const std::vector<Eigen::VectorXd>& poly, double eps) {
  const int n = static_cast<int>(poly.size());
  if (n <= 2 || eps <= 0.0) return poly;
  std::vector<uint8_t> keep(static_cast<size_t>(n), 0);
  keep.front() = 1;
  keep.back() = 1;
  std::vector<std::pair<int, int>> stack;
  stack.emplace_back(0, n - 1);
  while (!stack.empty()) {
    const auto [lo, hi] = stack.back();
    stack.pop_back();
    if (hi - lo <= 1) continue;
    const Eigen::VectorXd& a = poly[static_cast<size_t>(lo)];
    const Eigen::VectorXd ab = poly[static_cast<size_t>(hi)] - a;
    const double ab_norm2 = ab.squaredNorm();
    int best_idx = -1;
    double best_dist = -1.0;
    for (int k = lo + 1; k < hi; ++k) {
      const Eigen::VectorXd seg = poly[static_cast<size_t>(k)] - a;
      double d = 0.0;
      if (ab_norm2 <= 1e-18) {
        d = seg.norm();
      } else {
        const double t = std::clamp(seg.dot(ab) / ab_norm2, 0.0, 1.0);
        d = (seg - t * ab).norm();
      }
      if (d > best_dist) {
        best_dist = d;
        best_idx = k;
      }
    }
    if (best_idx > lo && best_dist > eps) {
      keep[static_cast<size_t>(best_idx)] = 1;
      stack.emplace_back(lo, best_idx);
      stack.emplace_back(best_idx, hi);
    }
  }
  std::vector<Eigen::VectorXd> out;
  out.reserve(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) {
    if (keep[static_cast<size_t>(i)]) out.push_back(poly[static_cast<size_t>(i)]);
  }
  return out;
}

Eigen::MatrixXd smoothPathOddReflect(const Eigen::MatrixXd& Q,
                                     double sigma_samples) {
  const Eigen::Index N = Q.rows();
  const Eigen::Index D = Q.cols();
  if (N < 5 || sigma_samples <= 0.0) return Q;
  const int r = static_cast<int>(std::ceil(3.0 * sigma_samples));
  const int k_len = 2 * r + 1;
  std::vector<double> kernel(static_cast<size_t>(k_len));
  double k_sum = 0.0;
  for (int d = -r; d <= r; ++d) {
    const double z = static_cast<double>(d) / sigma_samples;
    const double w = std::exp(-0.5 * z * z);
    kernel[static_cast<size_t>(d + r)] = w;
    k_sum += w;
  }
  for (double& w : kernel) w /= k_sum;

  auto odd_sample = [&](Eigen::Index idx, Eigen::Index col) -> double {
    Eigen::Index i = idx;
    double anchor = 0.0;
    double sign = 1.0;
    while (i < 0 || i >= N) {
      if (i < 0) {
        anchor += 2.0 * sign * Q(0, col);
        sign = -sign;
        i = -i;
      } else {
        anchor += 2.0 * sign * Q(N - 1, col);
        sign = -sign;
        i = 2 * (N - 1) - i;
      }
    }
    return anchor + sign * Q(i, col);
  };

  Eigen::MatrixXd F(N, D);
  for (Eigen::Index col = 0; col < D; ++col) {
    for (Eigen::Index row = 0; row < N; ++row) {
      double acc = 0.0;
      for (int k = 0; k < k_len; ++k) {
        acc += kernel[static_cast<size_t>(k)] *
               odd_sample(row + k - r, col);
      }
      F(row, col) = acc;
    }
    const double off0 = Q(0, col) - F(0, col);
    const double off1 = Q(N - 1, col) - F(N - 1, col);
    for (Eigen::Index row = 0; row < N; ++row) {
      const double w = static_cast<double>(row) / static_cast<double>(N - 1);
      F(row, col) += (1.0 - w) * off0 + w * off1;
    }
  }
  return F;
}

// Clamped C2 cubic Hermite spline (m_0 = m_{K-1} = 0), matching
// scipy.interpolate.CubicSpline(..., bc_type="clamped").
struct ClampedCubicSpline {
  Eigen::VectorXd s;   // (K)
  Eigen::MatrixXd Y;   // (K, D)
  Eigen::MatrixXd M;   // (K, D) first derivatives dy/ds

  void fit(const Eigen::VectorXd& s_knots, const Eigen::MatrixXd& poly) {
    const Eigen::Index K = poly.rows();
    const Eigen::Index D = poly.cols();
    s = s_knots;
    Y = poly;
    M = Eigen::MatrixXd::Zero(K, D);
    if (K < 3) return;

    const int n_int = static_cast<int>(K) - 2;
    std::vector<double> inv_h(static_cast<size_t>(K - 1));
    std::vector<double> inv_h2(static_cast<size_t>(K - 1));
    for (Eigen::Index i = 0; i < K - 1; ++i) {
      const double h = s[i + 1] - s[i];
      inv_h[static_cast<size_t>(i)] = 1.0 / h;
      inv_h2[static_cast<size_t>(i)] = 1.0 / (h * h);
    }

    // Solve tridiagonal system cleanly using shared decomposition across D cols.
    std::vector<double> a(static_cast<size_t>(n_int));
    std::vector<double> b(static_cast<size_t>(n_int));
    std::vector<double> c(static_cast<size_t>(n_int));
    for (int r = 0; r < n_int; ++r) {
      const size_t i = static_cast<size_t>(r + 1);
      a[static_cast<size_t>(r)] = inv_h[i - 1];
      b[static_cast<size_t>(r)] = 2.0 * (inv_h[i - 1] + inv_h[i]);
      c[static_cast<size_t>(r)] = inv_h[i];
    }
    std::vector<double> c_prime(static_cast<size_t>(n_int), 0.0);
    std::vector<double> b_inv(static_cast<size_t>(n_int), 0.0);
    b_inv[0] = 1.0 / b[0];
    if (n_int > 1) c_prime[0] = c[0] * b_inv[0];
    for (int r = 1; r < n_int; ++r) {
      const double denom = b[static_cast<size_t>(r)] -
                           a[static_cast<size_t>(r)] * c_prime[static_cast<size_t>(r - 1)];
      b_inv[static_cast<size_t>(r)] = 1.0 / denom;
      if (r < n_int - 1) {
        c_prime[static_cast<size_t>(r)] =
            c[static_cast<size_t>(r)] * b_inv[static_cast<size_t>(r)];
      }
    }

    std::vector<double> d_prime(static_cast<size_t>(n_int), 0.0);
    for (Eigen::Index col = 0; col < D; ++col) {
      for (int r = 0; r < n_int; ++r) {
        const Eigen::Index i = r + 1;
        const double rhs = 3.0 * (
            (Y(i, col) - Y(i - 1, col)) * inv_h2[static_cast<size_t>(i - 1)] +
            (Y(i + 1, col) - Y(i, col)) * inv_h2[static_cast<size_t>(i)]);
        if (r == 0) {
          d_prime[0] = rhs * b_inv[0];
        } else {
          d_prime[static_cast<size_t>(r)] =
              (rhs - a[static_cast<size_t>(r)] * d_prime[static_cast<size_t>(r - 1)]) *
              b_inv[static_cast<size_t>(r)];
        }
      }
      M(K - 2, col) = d_prime[static_cast<size_t>(n_int - 1)];
      for (int r = n_int - 2; r >= 0; --r) {
        M(r + 1, col) = d_prime[static_cast<size_t>(r)] -
                        c_prime[static_cast<size_t>(r)] * M(r + 2, col);
      }
    }
  }

  void eval(double u, Eigen::VectorXd& p_out, Eigen::VectorXd& dp_out,
            Eigen::VectorXd& ddp_out) const {
    const Eigen::Index K = Y.rows();
    const Eigen::Index D = Y.cols();
    if (u <= s[0]) {
      p_out = Y.row(0).transpose();
      dp_out = M.row(0).transpose();
      const double h = s[1] - s[0];
      const double t = 0.0;
      ddp_out = ((12.0 * t - 6.0) * Y.row(0).transpose() +
                 (6.0 * t - 4.0) * h * M.row(0).transpose() +
                 (-12.0 * t + 6.0) * Y.row(1).transpose() +
                 (6.0 * t - 2.0) * h * M.row(1).transpose()) /
                (h * h);
      return;
    }
    if (u >= s[K - 1]) {
      p_out = Y.row(K - 1).transpose();
      dp_out = M.row(K - 1).transpose();
      const double h = s[K - 1] - s[K - 2];
      const double t = 1.0;
      ddp_out = ((12.0 * t - 6.0) * Y.row(K - 2).transpose() +
                 (6.0 * t - 4.0) * h * M.row(K - 2).transpose() +
                 (-12.0 * t + 6.0) * Y.row(K - 1).transpose() +
                 (6.0 * t - 2.0) * h * M.row(K - 1).transpose()) /
                (h * h);
      return;
    }
    // Binary search for interval [i, i+1]
    Eigen::Index lo = 0;
    Eigen::Index hi = K - 1;
    while (lo + 1 < hi) {
      const Eigen::Index mid = (lo + hi) / 2;
      if (u < s[mid]) hi = mid;
      else lo = mid;
    }
    const Eigen::Index i = lo;
    const double h = s[i + 1] - s[i];
    const double t = (u - s[i]) / h;
    const double t2 = t * t;
    const double t3 = t2 * t;

    const double h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
    const double h10 = t3 - 2.0 * t2 + t;
    const double h01 = -2.0 * t3 + 3.0 * t2;
    const double h11 = t3 - t2;

    const double dh00 = 6.0 * t2 - 6.0 * t;
    const double dh10 = 3.0 * t2 - 4.0 * t + 1.0;
    const double dh01 = -6.0 * t2 + 6.0 * t;
    const double dh11 = 3.0 * t2 - 2.0 * t;

    const double ddh00 = 12.0 * t - 6.0;
    const double ddh10 = 6.0 * t - 4.0;
    const double ddh01 = -12.0 * t + 6.0;
    const double ddh11 = 6.0 * t - 2.0;

    p_out.resize(D);
    dp_out.resize(D);
    ddp_out.resize(D);
    for (Eigen::Index c = 0; c < D; ++c) {
      const double y0 = Y(i, c), y1 = Y(i + 1, c);
      const double hm0 = h * M(i, c), hm1 = h * M(i + 1, c);
      p_out[c] = h00 * y0 + h10 * hm0 + h01 * y1 + h11 * hm1;
      dp_out[c] = (dh00 * y0 + dh10 * hm0 + dh01 * y1 + dh11 * hm1) / h;
      ddp_out[c] = (ddh00 * y0 + ddh10 * hm0 + ddh01 * y1 + ddh11 * hm1) / (h * h);
    }
  }
};

}  // namespace

MultiWaypointC2Result IkPlannerCore::planMultiWaypointC2(
    const Eigen::MatrixXd& waypoints,
    const MultiWaypointC2Config& cfg) {
  MultiWaypointC2Result res;
  const int n = n_ctrl_;
  if (waypoints.rows() < 2 || waypoints.cols() != n || !waypoints.allFinite()) {
    res.reason = "waypoints must be (M>=2, n_ctrl) finite matrix";
    return res;
  }
  if (!std::isfinite(cfg.dt) || cfg.dt <= 0.0 ||
      !std::isfinite(cfg.min_duration_s) || cfg.min_duration_s <= 0.0 ||
      !std::isfinite(cfg.vel_scale) ||
      !std::isfinite(cfg.max_acc) || cfg.max_acc <= 0.0 ||
      !std::isfinite(cfg.max_step_rad) || cfg.max_step_rad <= 0.0 ||
      cfg.max_vel.size() != n || !cfg.max_vel.allFinite() ||
      cfg.max_vel.minCoeff() <= 0.0) {
    res.reason = "invalid MultiWaypointC2Config timing/limit parameters";
    return res;
  }
  if (cfg.has_jerk_cap &&
      (cfg.jerk_cap.size() != n || !cfg.jerk_cap.allFinite() ||
       cfg.jerk_cap.minCoeff() <= 0.0)) {
    res.reason = "invalid jerk_cap";
    return res;
  }

  const Eigen::VectorXd q_start = waypoints.row(0).transpose();
  const Eigen::VectorXd q_end = waypoints.row(waypoints.rows() - 1).transpose();

  // 1. Deduplicate near-stall samples
  std::vector<Eigen::VectorXd> kept;
  kept.reserve(static_cast<size_t>(waypoints.rows()));
  kept.push_back(q_start);
  for (Eigen::Index r = 1; r < waypoints.rows() - 1; ++r) {
    const Eigen::VectorXd pt = waypoints.row(r).transpose();
    if ((pt - kept.back()).norm() >= cfg.min_step_rad) {
      kept.push_back(pt);
    }
  }
  kept.push_back(q_end);

  // 2. RDP simplification
  if (kept.size() >= 3 && cfg.rdp_eps_rad > 0.0) {
    kept = rdpSimplifyNd(kept, cfg.rdp_eps_rad);
    kept.front() = q_start;
    kept.back() = q_end;
  }

  // 3. Optional padded Gaussian smoothing (matches place_teach_flow.py)
  Eigen::MatrixXd poly(static_cast<Eigen::Index>(kept.size()), n);
  for (size_t i = 0; i < kept.size(); ++i) {
    poly.row(static_cast<Eigen::Index>(i)) = kept[i].transpose();
  }
  if (poly.rows() >= 4 && cfg.smooth_sigma > 0.0) {
    const Eigen::Index K = poly.rows();
    Eigen::MatrixXd pad(K + 6, n);
    for (int r = 0; r < 3; ++r) pad.row(r) = poly.row(0);
    pad.block(3, 0, K, n) = poly;
    for (int r = 0; r < 3; ++r) pad.row(3 + K + r) = poly.row(K - 1);
    const Eigen::MatrixXd pad_sm = smoothPathOddReflect(pad, cfg.smooth_sigma);
    poly = pad_sm.block(3, 0, K, n);
    poly.row(0) = q_start.transpose();
    poly.row(K - 1) = q_end.transpose();
  }

  // 4. Deduplicate coincident interior knots after smoothing
  if (poly.rows() >= 3) {
    std::vector<Eigen::VectorXd> dedup;
    dedup.reserve(static_cast<size_t>(poly.rows()));
    dedup.push_back(poly.row(0).transpose());
    for (Eigen::Index r = 1; r < poly.rows() - 1; ++r) {
      const Eigen::VectorXd pt = poly.row(r).transpose();
      if ((pt - dedup.back()).norm() > 1e-7) dedup.push_back(pt);
    }
    const Eigen::VectorXd last_pt = poly.row(poly.rows() - 1).transpose();
    if ((last_pt - dedup.back()).norm() <= 1e-7 && dedup.size() >= 2) {
      dedup.back() = q_end;
    } else {
      dedup.push_back(q_end);
    }
    poly.resize(static_cast<Eigen::Index>(dedup.size()), n);
    for (size_t i = 0; i < dedup.size(); ++i) {
      poly.row(static_cast<Eigen::Index>(i)) = dedup[i].transpose();
    }
    poly.row(0) = q_start.transpose();
    poly.row(poly.rows() - 1) = q_end.transpose();
  }

  const Eigen::Index K = poly.rows();
  res.n_knots = static_cast<int>(K);

  Eigen::VectorXd s_knots = Eigen::VectorXd::Zero(K);
  for (Eigen::Index i = 0; i < K - 1; ++i) {
    s_knots[i + 1] = s_knots[i] + (poly.row(i + 1) - poly.row(i)).norm();
  }
  const double total_len = s_knots[K - 1];
  const double v_scale = std::max(0.1, cfg.vel_scale);
  const Eigen::VectorXd v_lim =
      (cfg.max_vel * v_scale).cwiseMax(1e-4);

  if (total_len <= 1e-6) {
    const int n_pts = std::max(
        2, static_cast<int>(std::ceil(cfg.min_duration_s / cfg.dt)) + 1);
    res.Q = Eigen::MatrixXd(n_pts, n);
    for (int r = 0; r < n_pts; ++r) res.Q.row(r) = q_start.transpose();
    res.V = Eigen::MatrixXd::Zero(n_pts, n);
    res.A = Eigen::MatrixXd::Zero(n_pts, n);
    res.duration_s = (n_pts - 1) * cfg.dt;
    res.ok = true;
    return res;
  }

  const Eigen::VectorXd s_norm = s_knots / total_len;
  bool use_spline = (K >= 3);
  if (use_spline) {
    for (Eigen::Index i = 0; i < K - 1; ++i) {
      if (s_norm[i + 1] - s_norm[i] <= 1e-9) {
        use_spline = false;
        break;
      }
    }
  }

  ClampedCubicSpline spline;
  if (use_spline) spline.fit(s_norm, poly);

  Eigen::VectorXd slope_joint = (q_end - q_start).cwiseAbs();
  if (K >= 2) {
    slope_joint.setZero();
    bool any_nz = false;
    for (Eigen::Index i = 0; i < K - 1; ++i) {
      const double seg_l = s_knots[i + 1] - s_knots[i];
      if (seg_l > 1e-8) {
        any_nz = true;
        const double ds = std::max(seg_l / total_len, 1e-4);
        const Eigen::VectorXd sl =
            (poly.row(i + 1) - poly.row(i)).transpose().cwiseAbs() / ds;
        slope_joint = slope_joint.cwiseMax(sl);
      }
    }
    if (!any_nz) slope_joint = (q_end - q_start).cwiseAbs();
  }

  if (use_spline) {
    const int n_probe = std::max(101, static_cast<int>(4 * K));
    Eigen::VectorXd p_tmp, dp_tmp, ddp_tmp;
    for (int i = 0; i < n_probe; ++i) {
      const double u =
          static_cast<double>(i) / static_cast<double>(n_probe - 1);
      spline.eval(u, p_tmp, dp_tmp, ddp_tmp);
      slope_joint = slope_joint.cwiseMax(dp_tmp.cwiseAbs());
    }
  }

  double dur = cfg.min_duration_s;
  dur = std::max(dur, (kS5VelPeak * slope_joint.array() / v_lim.array()).maxCoeff());
  if (cfg.enforce_limits_gate) {
    dur = std::max(dur, std::sqrt(kS5AccPeak * slope_joint.maxCoeff() / cfg.max_acc));
  }
  if (cfg.has_jerk_cap) {
    const Eigen::VectorXd j_lim = (cfg.jerk_cap * v_scale).cwiseMax(1e-4);
    for (int j = 0; j < n; ++j) {
      dur = std::max(dur, std::cbrt(kS5JerkPeak * slope_joint[j] / j_lim[j]));
    }
  }

  auto eval_at_dur = [&](double T_dur, Eigen::MatrixXd& Q_out,
                         Eigen::MatrixXd& V_out, Eigen::MatrixXd& A_out) {
    const int n_steps = std::max(2, static_cast<int>(std::ceil(T_dur / cfg.dt)) + 1);
    const double T_eval = (cfg.enforce_limits_gate)
                              ? (static_cast<double>(n_steps - 1) * cfg.dt)
                              : T_dur;
    Q_out.resize(n_steps, n);
    V_out.resize(n_steps, n);
    A_out.resize(n_steps, n);
    Eigen::VectorXd p(n), dp(n), ddp(n);
    const Eigen::VectorXd dq_lin = q_end - q_start;
    for (int row = 0; row < n_steps; ++row) {
      const double tau = static_cast<double>(row) / static_cast<double>(n_steps - 1);
      const double u = s5(tau);
      const double ud = s5d(tau) / T_eval;
      const double udd = s5dd(tau) / (T_eval * T_eval);
      if (use_spline) {
        spline.eval(u, p, dp, ddp);
      } else {
        p = q_start + u * dq_lin;
        dp = dq_lin;
        ddp.setZero();
      }
      Q_out.row(row) = p.transpose();
      V_out.row(row) = (dp * ud).transpose();
      A_out.row(row) = (ddp * (ud * ud) + dp * udd).transpose();
    }
    Q_out.row(0) = q_start.transpose();
    Q_out.row(n_steps - 1) = q_end.transpose();
    V_out.row(0).setZero();
    V_out.row(n_steps - 1).setZero();
    A_out.row(0).setZero();
    A_out.row(n_steps - 1).setZero();
  };

  Eigen::MatrixXd Q, V, A;
  eval_at_dur(dur, Q, V, A);
  for (int it = 0; it < std::max(0, cfg.stretch_iters); ++it) {
    if (Q.rows() < 2) break;
    const double actual_dt = dur / static_cast<double>(Q.rows() - 1);
    const double dt_fd = cfg.dt;
    double ratio = 1.0;
    for (int j = 0; j < n; ++j) {
      const double v_fd =
          (Q.col(j).tail(Q.rows() - 1) - Q.col(j).head(Q.rows() - 1))
              .cwiseAbs()
              .maxCoeff() /
          dt_fd;
      const double v_an = V.col(j).cwiseAbs().maxCoeff();
      ratio = std::max(ratio, v_fd / v_lim[j]);
      if (cfg.enforce_limits_gate) {
        ratio = std::max(ratio, v_an / cfg.max_vel[j]);
      } else {
        ratio = std::max(ratio, v_an / v_lim[j]);
      }
    }
    if (cfg.enforce_limits_gate) {
      const double step_pk =
          (Q.bottomRows(Q.rows() - 1) - Q.topRows(Q.rows() - 1))
              .cwiseAbs()
              .maxCoeff();
      if (step_pk > cfg.max_step_rad) {
        ratio = std::max(ratio, step_pk / cfg.max_step_rad);
      }
      const double acc_pk = A.cwiseAbs().maxCoeff();
      if (acc_pk > cfg.max_acc) {
        ratio = std::max(ratio, std::sqrt(acc_pk / cfg.max_acc));
      }
    }
    (void)actual_dt;
    if (ratio <= 1.0 + 1e-6) break;
    dur *= ratio * 1.02;
    eval_at_dur(dur, Q, V, A);
  }

  std::string reason;
  if (cfg.enforce_limits_gate) {
    const Eigen::VectorXd lo = model_.lowerPositionLimit.head(n);
    const Eigen::VectorXd hi = model_.upperPositionLimit.head(n);
    if (!gate_limits(Q, V, A, q_start, lo, hi, cfg.max_vel, cfg.max_acc,
                     cfg.max_step_rad, reason)) {
      res.reason = reason;
      return res;
    }
  }
  if (!gate_clearance(*this, Q, cfg.table, reason)) {
    res.reason = reason;
    return res;
  }

  res.ok = true;
  res.duration_s = (Q.rows() - 1) * cfg.dt;
  res.Q = std::move(Q);
  res.V = std::move(V);
  res.A = std::move(A);
  return res;
}

}  // namespace rebot
