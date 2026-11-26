// rebot cpp_core — smooth trajectory planning (task book 20261124-04 T1).
// See include/smooth_traj_core.hpp for the contract.
#include "smooth_traj_core.hpp"

#include "ik_planner_core.hpp"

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
  const double probe = std::max(cfg.pregrasp_offset_m, 0.065);
  for (double dz = probe; dz >= cfg.min_lift_m - 1e-9;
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
      q_lift = q_c;
      q_lift[0] = qa[0];  // J1 stays locked through the pure-vertical leg
      dz_lift = dz;
      break;
    }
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

  const double t_arm0 = cfg.fold_start_frac * T_lift;
  auto calc_t_j10 = [&](double T_f) {
    return std::max(T_lift, t_arm0 + T_f - T_j1);
  };

  auto gen = [&](double T_f, Eigen::MatrixXd& Q, Eigen::MatrixXd& V,
                 Eigen::MatrixXd& A) {
    const double t_j10 = calc_t_j10(T_f);
    const double T_total = std::max({T_lift, t_arm0 + T_f, t_j10 + T_j1});
    const int rows = int(std::ceil(T_total / cfg.dt)) + 1;
    Q.resize(rows, n);
    V.resize(rows, n);
    A.resize(rows, n);
    for (int k = 0; k < rows; ++k) {
      const double t = std::min(k * cfg.dt, T_total);
      const double ul = std::clamp(t / T_lift, 0.0, 1.0);
      const double uf = std::clamp((t - t_arm0) / T_f, 0.0, 1.0);
      const double uj = std::clamp((t - t_j10) / T_j1, 0.0, 1.0);
      for (int j = 0; j < n; ++j) {
        Q(k, j) = qa[j] + dq_lift[j] * s5(ul) + dq_fold[j] * s5(uf) +
                  dq_j1[j] * s5(uj);
        V(k, j) = dq_lift[j] * s5d(ul) / T_lift +
                  dq_fold[j] * s5d(uf) / T_f + dq_j1[j] * s5d(uj) / T_j1;
        A(k, j) = dq_lift[j] * s5dd(ul) / (T_lift * T_lift) +
                  dq_fold[j] * s5dd(uf) / (T_f * T_f) +
                  dq_j1[j] * s5dd(uj) / (T_j1 * T_j1);
      }
    }
  };

  // Step 3a — stretch T_fold a few times so the overlap peaks stay inside
  // the velocity/acceleration caps before the gates even run.
  Eigen::MatrixXd Q, V, A;
  for (int it = 0;; ++it) {
    gen(T_fold, Q, V, A);
    bool capped = A.cwiseAbs().maxCoeff() <= cfg.max_acc;
    for (int j = 0; capped && j < n; ++j)
      capped = V.col(j).cwiseAbs().maxCoeff() <= cfg.max_vel[j];
    if (capped || it >= cfg.fold_stretch_iters) break;
    T_fold *= cfg.fold_stretch_factor;
  }

  const double t_j10 = calc_t_j10(T_fold);
  res.t_lift = T_lift;
  res.t_arm0 = t_arm0;
  res.t_fold = T_fold;
  res.t_j10 = t_j10;
  res.t_j1 = T_j1;
  res.duration_s = std::max({T_lift, t_arm0 + T_fold, t_j10 + T_j1});

  // Step 3b — three hard gates (Neon #2).
  // Gate 1: pure-vertical lift — every early sample keeps horizontal drift
  // <= drift_xy_m and never dips below z(0) - dip_z_m.
  {
    const Eigen::Vector3d p0 = T_cur.translation();
    const double gate_z = std::min(0.050, cfg.drift_frac * dz_lift);
    for (Eigen::Index r = 0; r < Q.rows(); ++r) {
      const Eigen::Vector3d p = fk(Q.row(r)).block<3, 1>(0, 3);
      const double dz = p[2] - p0[2];
      if (dz < gate_z) {
        const double dxy = std::hypot(p[0] - p0[0], p[1] - p0[1]);
        if (dxy > cfg.drift_xy_m) {
          res.reason = "lift drift " + std::to_string(dxy * 1000.0) +
                       " mm > " +
                       std::to_string(cfg.drift_xy_m * 1000.0) + " mm";
          return res;
        }
        if (dz < -cfg.dip_z_m) {
          res.reason = "lift dips " + std::to_string(-dz * 1000.0) +
                       " mm below start";
          return res;
        }
      }
    }
  }
  if (!gate_limits(Q, V, A, qa, model_.lowerPositionLimit.head(n),
                   model_.upperPositionLimit.head(n), cfg.max_vel,
                   cfg.max_acc, cfg.max_step_rad, reason)) {
    res.reason = reason;
    return res;
  }
  if (!gate_clearance(*this, Q, cfg.table, reason)) {
    res.reason = reason;
    return res;
  }
  res.ok = true;
  res.Q = std::move(Q);
  res.V = std::move(V);
  res.A = std::move(A);
  return res;
}

}  // namespace rebot
