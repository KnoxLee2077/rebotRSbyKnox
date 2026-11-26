// rebot cpp_core — IkPlannerCore implementation (task book 20261124-01 T3).
// Every routine is a line-by-line port of the Python source cited in the
// header; parity is verified by tests/test_cpp_ik_planner_parity.py.
#include "ik_planner_core.hpp"

#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/jacobian.hpp>
#include <pinocchio/algorithm/joint-configuration.hpp>
#include <pinocchio/algorithm/kinematics.hpp>
#include <pinocchio/algorithm/rnea.hpp>
#include <pinocchio/multibody/joint/joint-generic.hpp>
#include <pinocchio/parsers/urdf.hpp>
#include <pinocchio/spatial/explog.hpp>

#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>

namespace rebot {

namespace {
constexpr double kDegPerRad = 180.0 / M_PI;
constexpr double kTwoPi = 2.0 * M_PI;

inline bool finite(double v) { return std::isfinite(v); }
}  // namespace

IkPlannerCore::IkPlannerCore(const std::string& urdf_path,
                             const std::string& ee_frame, int n_ctrl,
                             IkParams params, double margin_rad)
    : n_ctrl_(n_ctrl), params_(params), margin_rad_(margin_rad) {
  pinocchio::urdf::buildModel(urdf_path, model_);
  data_ = pinocchio::Data(model_);
  if (!model_.existFrame(ee_frame))
    throw std::runtime_error("IkPlannerCore: frame '" + ee_frame +
                             "' not in model");
  fid_ = model_.getFrameId(ee_frame);
  if (n_ctrl_ <= 0 || n_ctrl_ > model_.nq)
    throw std::runtime_error("IkPlannerCore: bad n_ctrl");
  dq_buf_ = Eigen::VectorXd::Zero(model_.nv);
  free_idx_.reserve(static_cast<size_t>(model_.nv));
}

void IkPlannerCore::addPayload(const std::string& parent_joint,
                               double mass_kg, const Eigen::Vector3d& com,
                               const Eigen::Vector3d& box_m) {
  if (payload_applied_)
    throw std::runtime_error("IkPlannerCore: payload already applied");
  const pinocchio::JointIndex jid = model_.getJointId(parent_joint);
  if (jid == 0 || jid >= static_cast<pinocchio::JointIndex>(model_.njoints))
    throw std::invalid_argument("IkPlannerCore: unknown payload parent_joint '" +
                                parent_joint + "'");
  if (!std::isfinite(mass_kg) || mass_kg <= 0.0 || mass_kg > 1.0)
    throw std::invalid_argument("IkPlannerCore: payload mass_kg must be in (0, 1]");
  if (!com.allFinite() || com.cwiseAbs().maxCoeff() > 0.3)
    throw std::invalid_argument("IkPlannerCore: payload com must be finite and |x| <= 0.3 m");
  if (!box_m.allFinite() || box_m.minCoeff() <= 0.0)
    throw std::invalid_argument("IkPlannerCore: payload box_m components must be > 0");

  const double a = box_m[0], b = box_m[1], c = box_m[2];
  Eigen::Matrix3d inertia = Eigen::Matrix3d::Zero();
  inertia(0, 0) = (mass_kg / 12.0) * (b * b + c * c);
  inertia(1, 1) = (mass_kg / 12.0) * (a * a + c * c);
  inertia(2, 2) = (mass_kg / 12.0) * (a * a + b * b);
  model_.inertias[jid] =
      model_.inertias[jid] + pinocchio::Inertia(mass_kg, com, inertia);
  data_ = pinocchio::Data(model_);
  payload_applied_ = true;
}

Eigen::VectorXd IkPlannerCore::padQ(const Eigen::VectorXd& q) const {
  // _pad / pad_q_for_model: zeros(nq), first min(q.size, n_ctrl) copied.
  Eigen::VectorXd qq = Eigen::VectorXd::Zero(model_.nq);
  const Eigen::Index m =
      std::min<Eigen::Index>(q.size(), static_cast<Eigen::Index>(n_ctrl_));
  if (m > 0) qq.head(m) = q.head(m);
  return qq;
}

Eigen::VectorXd IkPlannerCore::clampConfig(const Eigen::VectorXd& q) const {
  // _clamp_config: max(q, lo) then min(., hi); non-finite bound = no bound.
  Eigen::VectorXd out = q;
  for (Eigen::Index i = 0; i < q.size(); ++i) {
    const double lo = model_.lowerPositionLimit[i];
    const double hi = model_.upperPositionLimit[i];
    if (finite(lo) && out[i] < lo) out[i] = lo;
    if (finite(hi) && out[i] > hi) out[i] = hi;
  }
  return out;
}

double IkPlannerCore::computeError(const pinocchio::SE3& target,
                                   const Eigen::VectorXd& q,
                                   bool position_only,
                                   Eigen::VectorXd& err_out) {
  // _compute_error: forwardKinematics + updateFramePlacements, then the
  // LOCAL-frame error (3-dim position or 6-dim log6 twist).
  pinocchio::forwardKinematics(model_, data_, q);
  pinocchio::updateFramePlacements(model_, data_);
  const pinocchio::SE3& T_cur = data_.oMf[fid_];
  if (position_only) {
    err_out = T_cur.rotation().transpose() *
              (target.translation() - T_cur.translation());
  } else {
    err_out = pinocchio::log6(T_cur.inverse() * target).toVector();
  }
  return err_out.norm();
}

Eigen::VectorXd IkPlannerCore::dampedStep(const Eigen::VectorXd& q,
                                          const Eigen::MatrixXd& J,
                                          const Eigen::VectorXd& err,
                                          double lam, double step) {
  // _damped_step_with_active_limits: iterate the free-column subset, solving
  // (J_f J_f^T + lam I) x = err on the stack (6x6 ldlt for the 6-dim task;
  // dynamic fallback only for the rare position_only 3-dim case).
  const int nv = model_.nv;
  const int m = static_cast<int>(err.size());
  constexpr double kLimitEps = 1e-10;
  std::vector<char> free(static_cast<size_t>(nv), 1);
  std::vector<char> blocked(static_cast<size_t>(nv), 0);
  Eigen::VectorXd dq = dq_buf_;
  dq.setZero();

  for (int round = 0; round < nv + 1; ++round) {
    free_idx_.clear();
    for (int c = 0; c < nv; ++c)
      if (free[static_cast<size_t>(c)]) free_idx_.push_back(c);
    Eigen::MatrixXd Jf(m, static_cast<Eigen::Index>(free_idx_.size()));
    for (Eigen::Index k = 0; k < static_cast<Eigen::Index>(free_idx_.size());
         ++k)
      Jf.col(k) = J.col(free_idx_[static_cast<size_t>(k)]);
    dq.setZero();
    if (free_idx_.empty()) return dq;

    Eigen::VectorXd x(m);
    if (m == 6) {
      Eigen::Matrix<double, 6, 6> sys =
          Eigen::Matrix<double, 6, 6>::Zero();
      sys.noalias() = Jf * Jf.transpose();
      sys.diagonal().array() += lam;
      x = sys.ldlt().solve(err);
    } else {
      Eigen::MatrixXd sys = Jf * Jf.transpose();
      sys.diagonal().array() += lam;
      x = sys.ldlt().solve(err);
    }
    const Eigen::VectorXd step_v = step * (Jf.transpose() * x);
    for (Eigen::Index k = 0; k < static_cast<Eigen::Index>(free_idx_.size());
         ++k)
      dq[free_idx_[static_cast<size_t>(k)]] = step_v[k];

    bool any = false;
    std::fill(blocked.begin(), blocked.end(), 0);
    for (pinocchio::JointIndex j = 1; j < model_.joints.size(); ++j) {
      const pinocchio::JointModel& joint = model_.joints[j];
      if (joint.nq() != 1 || joint.nv() != 1) continue;
      const int iq = joint.idx_q();
      const int iv = joint.idx_v();
      const double lo = model_.lowerPositionLimit[iq];
      const double hi = model_.upperPositionLimit[iq];
      const bool at_lower = finite(lo) && q[iq] <= lo + kLimitEps;
      const bool at_upper = finite(hi) && q[iq] >= hi - kLimitEps;
      if ((at_lower && dq[iv] < 0.0) || (at_upper && dq[iv] > 0.0))
        blocked[static_cast<size_t>(iv)] = 1;
    }
    for (int c = 0; c < nv; ++c) {
      if (blocked[static_cast<size_t>(c)] && free[static_cast<size_t>(c)]) {
        free[static_cast<size_t>(c)] = 0;
        any = true;
      }
    }
    if (!any) return dq;
  }
  return dq;
}

IkSolveResult IkPlannerCore::solveIkP(const pinocchio::SE3& target,
                                      const Eigen::VectorXd& q_init,
                                      bool position_only,
                                      const IkParams& params) {
  // solve_ik (inverse_kinematics.py:163-265), adaptive lam +
  // 8-halving backtracking line search, controlled_joints = n_ctrl_.
  IkSolveResult res;
  const int n_ctrl = n_ctrl_;
  Eigen::VectorXd q = Eigen::VectorXd::Zero(model_.nq);
  const Eigen::Index n_provided =
      std::min<Eigen::Index>(q_init.size(), n_ctrl);
  if (n_provided > 0) q.head(n_provided) = q_init.head(n_provided);

  Eigen::VectorXd err;
  double prev_err = computeError(target, q, position_only, err);
  if (prev_err < params.tolerance) {
    res.q = q.head(n_ctrl);
    res.success = true;
    res.error = prev_err;
    res.iterations = 0;
    return res;
  }

  for (int it = 0; it < params.max_iter; ++it) {
    pinocchio::computeJointJacobians(model_, data_, q);
    Eigen::MatrixXd J = pinocchio::getFrameJacobian(
        model_, data_, fid_, pinocchio::LOCAL);
    if (position_only) J = J.topRows(3).eval();
    const double lam = params.damping * std::max(1.0, prev_err * 10.0);
    const Eigen::VectorXd dq = dampedStep(q, J, err, lam, params.step_size);

    if (dq.norm() < 1e-12) {
      res.q = q.head(n_ctrl);
      res.success = false;
      res.error = prev_err;
      res.iterations = it;
      return res;
    }

    double alpha = 1.0;
    bool accepted = false;
    for (int k = 0; k < 8; ++k) {
      Eigen::VectorXd q_new =
          clampConfig(pinocchio::integrate(model_, q, alpha * dq));
      Eigen::VectorXd err_new;
      const double new_err = computeError(target, q_new, position_only,
                                          err_new);
      if (new_err < prev_err) {
        q = q_new;
        err = err_new;
        prev_err = new_err;
        accepted = true;
        if (prev_err < params.tolerance) {
          res.q = q.head(n_ctrl);
          res.success = true;
          res.error = prev_err;
          res.iterations = it + 1;
          return res;
        }
        break;
      }
      alpha *= 0.5;
    }
    if (!accepted) {
      res.q = q.head(n_ctrl);
      res.success = false;
      res.error = prev_err;
      res.iterations = it + 1;
      return res;
    }
  }
  res.q = q.head(n_ctrl);
  res.success = prev_err < params.tolerance;
  res.error = prev_err;
  res.iterations = params.max_iter;
  return res;
}

std::optional<Eigen::VectorXd> IkPlannerCore::solveIkChecked(
    const pinocchio::SE3& target, const Eigen::VectorXd& q_seed,
    std::string& reason_out, double margin_rad) {
  // make_controller_ik_check.check: solve_ik then the margin gate.
  const double m = margin_rad >= 0.0 ? margin_rad : margin_rad_;
  IkSolveResult r = solveIk(target, q_seed, false);
  if (!r.success) {
    reason_out = "no_ik";
    return std::nullopt;
  }
  const Eigen::VectorXd& q = r.q;
  for (int i = 0; i < n_ctrl_; ++i) {
    const double lo = model_.lowerPositionLimit[i] + m;
    const double hi = model_.upperPositionLimit[i] - m;
    if (q[i] < lo || q[i] > hi) {
      reason_out = "limit J" + std::to_string(i + 1);
      return std::nullopt;
    }
  }
  reason_out.clear();
  return q;
}

pinocchio::SE3 se3_interp(const pinocchio::SE3& T0, const pinocchio::SE3& T1,
                          double u) {
  return T0 * pinocchio::exp6(pinocchio::log6(T0.inverse() * T1) * u);
}

std::optional<Eigen::MatrixXd> IkPlannerCore::geodesic(
    const pinocchio::SE3& T0, const pinocchio::SE3& T1,
    const Eigen::VectorXd& q_seed, int n_samples,
    std::string& reason_out) {
  // geodesic_q_samples (side_gates.py:86-109): chained IK over the SE3
  // geodesic; identical u grid (raw n_samples in the divisor, like Python).
  const int ns = std::max(2, n_samples);
  Eigen::VectorXd q_curr = q_seed;
  Eigen::MatrixXd out(ns, n_ctrl_);
  for (int i = 0; i < ns; ++i) {
    const double u = static_cast<double>(i) /
                     static_cast<double>(n_samples - 1);
    auto q_sol = solveIkChecked(se3_interp(T0, T1, u), q_curr, reason_out);
    if (!q_sol) return std::nullopt;
    q_curr = *q_sol;
    out.row(i) = q_curr.transpose();
  }
  return out;
}

Eigen::MatrixXd IkPlannerCore::densify(const Eigen::MatrixXd& qs,
                                       double step_rad) const {
  // densify_joint_samples (side_gates.py:112-128).
  if (qs.rows() == 0) return Eigen::MatrixXd(0, n_ctrl_);
  std::vector<Eigen::VectorXd> out;
  out.emplace_back(qs.row(0).transpose());
  for (Eigen::Index i = 1; i < qs.rows(); ++i) {
    const Eigen::VectorXd a = qs.row(i - 1).transpose();
    const Eigen::VectorXd b = qs.row(i).transpose();
    const double d = (b - a).cwiseAbs().maxCoeff();
    const int n = std::max(1, static_cast<int>(std::ceil(d / step_rad)));
    for (int k = 1; k <= n; ++k)
      out.emplace_back(a + (b - a) * (static_cast<double>(k) / n));
  }
  Eigen::MatrixXd res(static_cast<Eigen::Index>(out.size()), n_ctrl_);
  for (Eigen::Index i = 0; i < res.rows(); ++i)
    res.row(i) = out[static_cast<size_t>(i)].transpose();
  return res;
}

Eigen::MatrixXd IkPlannerCore::checkPointsBatch(
    const Eigen::MatrixXd& qs, const Eigen::MatrixXd& finger_pts,
    const Eigen::MatrixXd& housing_pts,
    const std::vector<std::string>& body_frames,
    const std::optional<pinocchio::SE3>& T_he, double tz_a, double tz_b,
    double tz_c) {
  // ArmPlanner.check_points over a batch (arm_planner.py:248-266).
  std::vector<pinocchio::FrameIndex> fids;
  fids.reserve(body_frames.size());
  for (const auto& nm : body_frames)
    if (model_.existFrame(nm)) fids.push_back(model_.getFrameId(nm));
  const auto tz = [tz_a, tz_b, tz_c](double x, double y) {
    return tz_a * x + tz_b * y + tz_c;
  };
  Eigen::MatrixXd out(qs.rows(), 3);
  const double kInf = std::numeric_limits<double>::infinity();
  for (Eigen::Index row = 0; row < qs.rows(); ++row) {
    pinocchio::framesForwardKinematics(model_, data_, padQ(qs.row(row)));
    const pinocchio::SE3& T = data_.oMf[fid_];
    const Eigen::Matrix3d& R = T.rotation();
    const Eigen::Vector3d& p = T.translation();
    double finger = kInf;
    for (Eigen::Index k = 0; k < finger_pts.rows(); ++k) {
      const Eigen::Vector3d w =
          p + R * finger_pts.row(k).transpose();
      finger = std::min(finger, w[2] - tz(w[0], w[1]));
    }
    double body = kInf;
    for (Eigen::Index k = 0; k < housing_pts.rows(); ++k) {
      const Eigen::Vector3d w =
          p + R * housing_pts.row(k).transpose();
      body = std::min(body, w[2] - tz(w[0], w[1]));
    }
    for (const auto f : fids) {
      const Eigen::Vector3d& w = data_.oMf[f].translation();
      body = std::min(body, w[2] - tz(w[0], w[1]));
    }
    double camera = std::numeric_limits<double>::quiet_NaN();
    if (T_he) {
      const Eigen::Vector3d c = (T * (*T_he)).translation();
      camera = c[2] - tz(c[0], c[1]);
    }
    out(row, 0) = finger;
    out(row, 1) = body;
    out(row, 2) = camera;
  }
  return out;
}

Eigen::Matrix4d IkPlannerCore::fk(const Eigen::VectorXd& q) {
  pinocchio::framesForwardKinematics(model_, data_, padQ(q));
  return data_.oMf[fid_].toHomogeneousMatrix();
}

double IkPlannerCore::marginDeg(const Eigen::VectorXd& q) const {
  double best = std::numeric_limits<double>::infinity();
  for (int i = 0; i < n_ctrl_; ++i) {
    const double lo = model_.lowerPositionLimit[i];
    const double hi = model_.upperPositionLimit[i];
    best = std::min(best, std::min(q[i] - lo, hi - q[i]));
  }
  return best * kDegPerRad;
}

double IkPlannerCore::taskSvMin(const Eigen::VectorXd& q) {
  // ArmPlanner.task_sv_min: min sigma of the LOCAL_WORLD_ALIGNED 6-dof task
  // Jacobian (first n columns), position rows scaled /0.30 m.
  Eigen::Matrix<double, 6, Eigen::Dynamic> J6(6, model_.nv);
  pinocchio::computeFrameJacobian(model_, data_, padQ(q), fid_,
                                  pinocchio::LOCAL_WORLD_ALIGNED, J6);
  Eigen::MatrixXd J = J6.leftCols(n_ctrl_);
  J.topRows(3) /= 0.30;
  Eigen::JacobiSVD<Eigen::MatrixXd> svd(J, Eigen::ComputeThinU |
                                             Eigen::ComputeThinV);
  const auto& sv = svd.singularValues();
  return sv.size() ? sv[sv.size() - 1] : 0.0;
}

Eigen::VectorXd IkPlannerCore::wrapJ6(const Eigen::VectorXd& q,
                                      const Eigen::VectorXd& ref) const {
  // ArmPlanner.wrap_j6: the +-2pi representation of J6 closest to ref that
  // stays inside limits.
  Eigen::VectorXd out = q;
  double best = q[5];
  const double lo = model_.lowerPositionLimit[5];
  const double hi = model_.upperPositionLimit[5];
  for (const double k : {-1.0, 1.0}) {
    const double c = q[5] + k * kTwoPi;
    if (c >= lo && c <= hi && std::abs(c - ref[5]) < std::abs(best - ref[5]))
      best = c;
  }
  out[5] = best;
  return out;
}

Eigen::VectorXd IkPlannerCore::gravity(const Eigen::VectorXd& q) {
  return pinocchio::computeGeneralizedGravity(model_, data_, padQ(q))
      .head(n_ctrl_);
}

Eigen::VectorXd IkPlannerCore::rnea(const Eigen::VectorXd& q,
                                    const Eigen::VectorXd& qd,
                                    const Eigen::VectorXd& qdd) {
  Eigen::VectorXd v = Eigen::VectorXd::Zero(model_.nv);
  Eigen::VectorXd a = Eigen::VectorXd::Zero(model_.nv);
  const Eigen::Index m =
      std::min<Eigen::Index>(n_ctrl_, model_.nv);
  if (m > 0) {
    v.head(m) = qd.head(m);
    a.head(m) = qdd.head(m);
  }
  return pinocchio::rnea(model_, data_, padQ(q), v, a).head(n_ctrl_);
}

IkAllResult IkPlannerCore::solveIkAll(
    const pinocchio::SE3& target,
    const std::vector<std::optional<Eigen::VectorXd>>& seeds,
    const Eigen::VectorXd& prefer, double margin_deg, double dedup_tol_deg,
    int extra_seeds, int max_solutions, const IkParams& ik_params) {
  // ArmPlanner.ik_all (arm_planner.py:185-246): caller seeds + the
  // deterministic extra set; per-seed non_finite/clamped/no_converge/
  // fk_mismatch/margin tried records; dedup radius keeps the preferred
  // representative; sv_min scores follow task_sv_min.
  const Eigen::VectorXd lo = model_.lowerPositionLimit.head(n_ctrl_);
  const Eigen::VectorXd hi = model_.upperPositionLimit.head(n_ctrl_);
  const Eigen::VectorXd pref = prefer.head(n_ctrl_);
  IkAllResult res;

  // named seeds: caller seeds then up to extra_seeds deterministic extras.
  struct Named {
    std::string name;
    std::optional<Eigen::VectorXd> q;
  };
  std::vector<Named> named;
  named.reserve(seeds.size() + 3);
  for (size_t i = 0; i < seeds.size(); ++i)
    named.push_back({"seed" + std::to_string(i), seeds[i]});
  {
    // _extra_ik_seeds: mid-range, mirror-j1, bias-j23.
    const Eigen::VectorXd mid = 0.5 * (lo + hi);
    std::vector<std::pair<std::string, Eigen::VectorXd>> extras;
    extras.emplace_back("mid-range", mid);
    {
      Eigen::VectorXd m = mid;
      m[0] = (lo[0] <= -pref[0] && -pref[0] <= hi[0]) ? -pref[0] : mid[0];
      extras.emplace_back("mirror-j1", m);
    }
    {
      Eigen::VectorXd m = mid;
      m[1] = 0.7 * hi[1];
      m[2] = 0.35 * hi[2];
      extras.emplace_back("bias-j23", m);
    }
    const int take = std::max(0, extra_seeds);
    for (int i = 0; i < take && i < static_cast<int>(extras.size()); ++i)
      named.push_back({"extra:" + extras[static_cast<size_t>(i)].first,
                       extras[static_cast<size_t>(i)].second});
  }

  const double dedup_rad = dedup_tol_deg / kDegPerRad;
  std::vector<IkAllSolution> sols;
  for (const auto& ns : named) {
    const std::string& name = ns.name;
    if (!ns.q) continue;  // Python: `if s is None: continue` (no tried row)
    Eigen::VectorXd s = ns.q->head(n_ctrl_);
    if (!s.allFinite()) {
      res.tried.push_back(name + ":non_finite");
      continue;
    }
    Eigen::VectorXd sc = s.cwiseMax(lo).cwiseMin(hi);
    if (!sc.isApprox(s, 0.0)) res.clamped.push_back(name);
    IkSolveResult r = solveIkP(target, sc, false, ik_params);
    if (!r.success) {
      res.tried.push_back(name + ":no_converge");
      continue;
    }
    Eigen::VectorXd q = wrapJ6(r.q, pref);
    pinocchio::framesForwardKinematics(model_, data_, padQ(q));
    const pinocchio::SE3& Tq = data_.oMf[fid_];
    const double pos_err =
        (Tq.translation() - target.translation()).norm();
    double c = ((Tq.rotation().transpose() * target.rotation()).trace() -
                1.0) /
               2.0;
    c = std::max(-1.0, std::min(1.0, c));
    const double rot_err_deg = std::acos(c) * kDegPerRad;
    if (pos_err > 1e-3 || rot_err_deg > 0.5) {
      res.tried.push_back(name + ":fk_mismatch");
      continue;
    }
    const double mg = marginDeg(q);
    if (mg < margin_deg) {
      char buf[96];
      std::snprintf(buf, sizeof(buf), "%s:margin %.1f<%.0fdeg", name.c_str(),
                    mg, margin_deg);
      res.tried.push_back(buf);
      continue;
    }
    IkAllSolution sol;
    sol.q = q;
    sol.seed = name;
    sol.margin_deg = mg;
    sol.sv_min = taskSvMin(q);
    sol.near_singular = sol.sv_min < 0.02;
    sol.dq_prefer = (q - pref).cwiseAbs().maxCoeff();
    sols.push_back(std::move(sol));
    res.tried.push_back(name + ":ok");
  }

  std::stable_sort(sols.begin(), sols.end(),
                   [](const IkAllSolution& a, const IkAllSolution& b) {
                     return a.dq_prefer < b.dq_prefer;
                   });
  std::vector<IkAllSolution> kept;
  kept.reserve(sols.size());
  for (auto& s : sols) {
    bool dup = false;
    for (const auto& k : kept) {
      if ((s.q - k.q).cwiseAbs().maxCoeff() < dedup_rad) {
        dup = true;
        break;
      }
    }
    if (dup) {
      // dedup flag recorded on the dropped entry (Python sets s["dedup"]
      // — the kept list only carries survivors, so callers never see it).
    } else {
      kept.push_back(s);
    }
  }
  res.n_solutions = static_cast<int>(kept.size());
  if (static_cast<int>(kept.size()) > max_solutions)
    kept.resize(static_cast<size_t>(std::max(0, max_solutions)));
  res.kept = std::move(kept);
  return res;
}

}  // namespace rebot
