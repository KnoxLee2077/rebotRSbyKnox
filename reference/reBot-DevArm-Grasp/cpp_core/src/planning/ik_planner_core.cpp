// [领域: planning] Pinocchio+Coal 运动学/逆解、批量候选校验、扫掠走廊审计与碰撞核实现。
// rebot cpp_core — IkPlannerCore implementation (task book 20261124-01 T3).
// Every routine is a line-by-line port of the Python source cited in the
// header; parity is verified by tests/test_cpp_ik_planner_parity.py.
#include "planning/ik_planner_core.hpp"

#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/geometry.hpp>
#include <pinocchio/algorithm/jacobian.hpp>
#include <pinocchio/algorithm/joint-configuration.hpp>
#include <pinocchio/algorithm/kinematics.hpp>
#include <pinocchio/algorithm/rnea.hpp>
#include <pinocchio/collision/collision.hpp>
#include <pinocchio/multibody/joint/joint-generic.hpp>
#include <pinocchio/parsers/urdf.hpp>
#include <pinocchio/spatial/explog.hpp>

#include <coal/collision.h>
#include <coal/collision_data.h>
#include <coal/shape/geometric_shapes.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <unordered_map>

namespace rebot {

namespace {
constexpr double kDegPerRad = 180.0 / M_PI;
constexpr double kTwoPi = 2.0 * M_PI;

inline bool finite(double v) { return std::isfinite(v); }
}  // namespace

IkPlannerCore::IkPlannerCore(const std::string& urdf_path,
                             const std::string& ee_frame, int n_ctrl,
                             IkParams params, double margin_rad)
    : urdf_path_(urdf_path),
      n_ctrl_(n_ctrl),
      params_(params),
      margin_rad_(margin_rad),
      col_gdata_(col_geom_) {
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

std::pair<double, double> IkPlannerCore::eeSpeed(const Eigen::VectorXd& q,
                                                 const Eigen::VectorXd& qd) {
  Eigen::Matrix<double, 6, Eigen::Dynamic> J6(6, model_.nv);
  const Eigen::VectorXd qp = padQ(q);
  Eigen::VectorXd qdp = Eigen::VectorXd::Zero(model_.nv);
  const Eigen::Index m =
      std::min<Eigen::Index>(qd.size(), static_cast<Eigen::Index>(n_ctrl_));
  if (m > 0) qdp.head(m) = qd.head(m);
  pinocchio::computeJointJacobians(model_, data_, qp);
  pinocchio::updateFramePlacements(model_, data_);
  pinocchio::getFrameJacobian(model_, data_, fid_, pinocchio::WORLD, J6);
  const Eigen::Matrix<double, 6, 1> v = J6 * qdp;
  return {v.head<3>().norm(), v.tail<3>().norm()};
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

std::vector<CandEvalOutput> IkPlannerCore::evaluateCandidatesBatch(
    const std::vector<CandEvalInput>& cands,
    const CandEvalConfig& cfg) {
  std::vector<CandEvalOutput> out_vec(cands.size());
  if (cands.empty()) return out_vec;

  const Eigen::Index nc = n_ctrl_;
  if (cfg.q_seed.size() < nc) {
    throw std::invalid_argument("evaluateCandidatesBatch: q_seed length < n_ctrl");
  }
  const Eigen::VectorXd q_seed = cfg.q_seed.head(nc);
  const Eigen::Matrix4d T_start_mat = fk(q_seed);
  const pinocchio::SE3 T_start(T_start_mat.topLeftCorner<3, 3>(),
                               T_start_mat.topRightCorner<3, 1>());

  const Eigen::VectorXd lo = model_.lowerPositionLimit.head(nc);
  const Eigen::VectorXd hi = model_.upperPositionLimit.head(nc);
  const Eigen::VectorXd half_span = 0.5 * (hi - lo);

  auto marginNorm = [&](const Eigen::VectorXd& q) -> double {
    double m = std::numeric_limits<double>::infinity();
    for (Eigen::Index j = 0; j < nc; ++j) {
      const double c = std::min(q[j] - lo[j], hi[j] - q[j]) / half_span[j];
      if (c < m) m = c;
    }
    return m;
  };

  struct MemoEntry {
    bool ok = false;
    Eigen::VectorXd q;
    std::string reason;
  };
  std::unordered_map<std::string, MemoEntry> ik_memo;
  ik_memo.reserve(cands.size() * 8 + 32);

  std::string key_buf;
  key_buf.resize(static_cast<size_t>(16 + nc) * sizeof(double));
  auto cachedIkChecked = [&](const pinocchio::SE3& T, const Eigen::VectorXd& seed,
                             std::string& reason_out) -> std::optional<Eigen::VectorXd> {
    const Eigen::Matrix4d M = T.toHomogeneousMatrix();
    double* dst = reinterpret_cast<double*>(key_buf.data());
    for (int r = 0; r < 4; ++r) {
      for (int col = 0; col < 4; ++col) {
        *dst++ = M(r, col);
      }
    }
    for (Eigen::Index j = 0; j < nc; ++j) {
      *dst++ = seed[j];
    }
    auto it = ik_memo.find(key_buf);
    if (it != ik_memo.end()) {
      reason_out = it->second.reason;
      if (it->second.ok) return it->second.q;
      return std::nullopt;
    }
    std::string r_sol;
    auto q_sol = solveIkChecked(T, seed, r_sol);
    MemoEntry ent;
    ent.ok = q_sol.has_value();
    if (q_sol) ent.q = *q_sol;
    ent.reason = r_sol;
    ik_memo.emplace(key_buf, std::move(ent));
    reason_out = r_sol;
    return q_sol;
  };

  auto allcloseNp = [&](const Eigen::VectorXd& a, const Eigen::VectorXd& b) -> bool {
    for (Eigen::Index j = 0; j < nc; ++j) {
      if (std::abs(a[j] - b[j]) > 1e-9 + 1e-5 * std::abs(b[j])) {
        return false;
      }
    }
    return true;
  };

  auto tryIk = [&](const pinocchio::SE3& T, const Eigen::VectorXd& seed,
                   bool has_prior, const Eigen::VectorXd& prior_q,
                   bool& alt_used_out, std::string& why_out) -> std::optional<Eigen::VectorXd> {
    std::string r1;
    auto q1 = cachedIkChecked(T, seed, r1);
    if (q1) {
      alt_used_out = false;
      why_out.clear();
      return q1;
    }
    if (!has_prior || !cfg.has_j1_needed || prior_q.size() < nc) {
      alt_used_out = false;
      why_out = r1;
      return std::nullopt;
    }
    Eigen::VectorXd alt = prior_q.head(nc);
    alt[0] = cfg.j1_needed_rad;
    if (allcloseNp(alt, seed)) {
      alt_used_out = false;
      why_out = r1;
      return std::nullopt;
    }
    std::string r2;
    auto q2 = cachedIkChecked(T, alt, r2);
    if (q2) {
      alt_used_out = true;
      why_out.clear();
      return q2;
    }
    alt_used_out = false;
    why_out = r1 + "; alt_seed " + r2;
    return std::nullopt;
  };

  auto checkGeodesicCached = [&](const pinocchio::SE3& T0, const pinocchio::SE3& T1,
                                 const Eigen::VectorXd& seed_q, int n_samples) -> bool {
    const int ns = std::max(2, n_samples);
    Eigen::VectorXd q_curr = seed_q.head(nc);
    std::string dummy;
    for (int i = 0; i < ns; ++i) {
      const double u = static_cast<double>(i) / static_cast<double>(n_samples - 1);
      auto q_sol = cachedIkChecked(se3_interp(T0, T1, u), q_curr, dummy);
      if (!q_sol) return false;
      q_curr = *q_sol;
    }
    return true;
  };

  for (size_t idx = 0; idx < cands.size(); ++idx) {
    const CandEvalInput& c = cands[idx];
    CandEvalOutput& res = out_vec[idx];

    const pinocchio::SE3& T_g = c.T_grasp;
    const bool lateral_no_shrink = cfg.side_active && !c.is_top;

    std::optional<Eigen::VectorXd> q_pre;
    pinocchio::SE3 T_pre_used = c.T_pre;
    double off_used = c.pregrasp_offset_m;
    std::string ik_why;

    if (c.is_template && !lateral_no_shrink) {
      double off = c.pregrasp_offset_m;
      while (off >= c.pre_min_m - 1e-9) {
        pinocchio::SE3 T_try = T_g;
        T_try.translation() = T_g.translation() - T_g.rotation().col(0) * off;
        bool alt_here = false;
        std::string why;
        auto q_try = tryIk(T_try, q_seed, c.has_prior_q, c.prior_q, alt_here, why);
        if (ik_why.empty()) ik_why = why;
        if (q_try) {
          q_pre = q_try;
          T_pre_used = T_try;
          off_used = off;
          res.alt_seed = alt_here;
          break;
        }
        off = std::round((off - 0.005) * 1e6) / 1e6;
      }
    } else if (c.has_pre) {
      bool alt_here = false;
      auto q_try = tryIk(T_pre_used, q_seed, c.has_prior_q, c.prior_q, alt_here, ik_why);
      if (q_try) {
        q_pre = q_try;
        off_used = c.pregrasp_offset_m;
        res.alt_seed = alt_here;
      }
    }

    if (!q_pre) {
      res.dead_stage = "pregrasp_ik";
      res.dead_reason = "pregrasp IK failed";
      if (c.is_template) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), " down to %.0f mm offset", c.pre_min_m * 1000.0);
        res.dead_reason += buf;
      }
      if (!ik_why.empty()) {
        res.dead_reason += " (" + ik_why + ")";
      }
      continue;
    }
    res.has_q_pre = true;
    res.q_pre = *q_pre;
    res.T_pre_used = T_pre_used;
    res.pregrasp_offset_used_m = off_used;

    bool alt_g = false;
    std::string why_g;
    auto q_g = tryIk(T_g, *q_pre, c.has_prior_q, c.prior_q, alt_g, why_g);
    if (!q_g) {
      res.dead_stage = "grasp_ik";
      res.dead_reason = "grasp IK failed";
      if (!why_g.empty()) res.dead_reason += " (" + why_g + ")";
      continue;
    }
    res.has_q_g = true;
    res.q_g = *q_g;
    res.alt_seed = res.alt_seed || alt_g;

    pinocchio::SE3 T_m = T_g;
    T_m.translation() = 0.5 * (T_pre_used.translation() + T_g.translation());
    bool alt_m = false;
    std::string why_m;
    auto q_m = tryIk(T_m, *q_pre, c.has_prior_q, c.prior_q, alt_m, why_m);
    if (!q_m) {
      res.dead_stage = "mid_ik";
      res.dead_reason = "midpoint IK failed";
      if (!why_m.empty()) res.dead_reason += " (" + why_m + ")";
      continue;
    }
    res.has_q_m = true;
    res.q_m = *q_m;
    res.alt_seed = res.alt_seed || alt_m;

    if (cfg.check_paths) {
      if (!(cfg.side_active && !c.is_top)) {
        if (!checkGeodesicCached(T_start, T_pre_used, q_seed, cfg.n_path_samples)) {
          res.dead_stage = "path_pre";
          res.dead_reason = "20-pt IK sampling failed on the pregrasp leg";
          continue;
        }
      }
      if (!checkGeodesicCached(T_pre_used, T_g, *q_pre, cfg.n_path_samples)) {
        res.dead_stage = "path_grasp";
        res.dead_reason = "20-pt IK sampling failed on the descent leg";
        continue;
      }
    }

    if (cfg.has_finger_pts && cfg.has_table_plane && cfg.finger_pts.cols() == 3) {
      double f_low = std::numeric_limits<double>::infinity();
      const Eigen::Matrix3d& R = T_g.rotation();
      const Eigen::Vector3d& p = T_g.translation();
      for (Eigen::Index k = 0; k < cfg.finger_pts.rows(); ++k) {
        const Eigen::Vector3d w = p + R * cfg.finger_pts.row(k).transpose();
        const double tz = cfg.tz_a * w[0] + cfg.tz_b * w[1] + cfg.tz_c;
        const double diff = w[2] - tz;
        if (diff < f_low) f_low = diff;
      }
      res.finger_low_m = f_low;
      if (f_low < -1e-6 && !c.is_steepest) {
        res.feasible = false;
        res.dead_stage = "finger_floor";
        char buf[96];
        std::snprintf(buf, sizeof(buf), "finger_low_above_table %.1f mm < 0", f_low * 1000.0);
        res.dead_reason = buf;
        continue;
      }
    }

    res.feasible = true;
    res.margin_min_norm = std::min({marginNorm(*q_pre), marginNorm(*q_m), marginNorm(*q_g)});
    res.sv_min = std::min({taskSvMin(*q_pre), taskSvMin(*q_m), taskSvMin(*q_g)});
  }

  return out_vec;
}

CorridorKinematicsResult IkPlannerCore::auditSweptCorridorKinematics(
    const Eigen::MatrixXd& q_traj,
    const std::vector<CorridorPartSpec>& parts_spec,
    double step_deg,
    double max_swept_disp_m,
    double table_z_m) {
  if (q_traj.rows() == 0 || q_traj.cols() != n_ctrl_ || !q_traj.allFinite()) {
    throw std::invalid_argument("auditSweptCorridorKinematics: q_traj must be finite (N, n_ctrl)");
  }
  const double step_rad = step_deg * (M_PI / 180.0);
  if (!finite(step_rad) || step_rad <= 0.0) {
    throw std::invalid_argument("auditSweptCorridorKinematics: step_deg must be positive");
  }
  if (!finite(max_swept_disp_m) || max_swept_disp_m <= 0.0) {
    throw std::invalid_argument("auditSweptCorridorKinematics: max_swept_disp_m must be positive");
  }

  struct ResolvedPart {
    bool is_joint = false;
    pinocchio::JointIndex jid = 0;
    pinocchio::FrameIndex fid = 0;
    pinocchio::SE3 T_local = pinocchio::SE3::Identity();
    Eigen::Vector3d center_local = Eigen::Vector3d::Zero();
    Eigen::Vector3d size_m = Eigen::Vector3d::Zero();
    Eigen::Matrix<double, 8, 3> corners_local;
  };
  std::vector<ResolvedPart> parts;
  parts.reserve(parts_spec.size());
  for (const auto& sp : parts_spec) {
    ResolvedPart rp;
    if (model_.existJointName(sp.parent_frame)) {
      rp.is_joint = true;
      rp.jid = model_.getJointId(sp.parent_frame);
    } else if (model_.existFrame(sp.parent_frame)) {
      rp.is_joint = false;
      rp.fid = model_.getFrameId(sp.parent_frame);
    } else {
      throw std::invalid_argument("auditSweptCorridorKinematics: unknown parent_frame '" +
                                  sp.parent_frame + "'");
    }
    rp.T_local = sp.T_local;
    rp.center_local = sp.center_local;
    rp.size_m = sp.size_m;
    int row = 0;
    for (int sx : {-1, 1}) {
      for (int sy : {-1, 1}) {
        for (int sz : {-1, 1}) {
          rp.corners_local(row, 0) = sp.center_local[0] + 0.5 * sx * sp.size_m[0];
          rp.corners_local(row, 1) = sp.center_local[1] + 0.5 * sy * sp.size_m[1];
          rp.corners_local(row, 2) = sp.center_local[2] + 0.5 * sz * sp.size_m[2];
          ++row;
        }
      }
    }
    parts.push_back(std::move(rp));
  }

  // Initial densify matching arm_planner.densify_joint_traj(..., step_deg=step_deg, max_subdiv=4096)
  std::vector<Eigen::VectorXd> seq_vec;
  seq_vec.emplace_back(q_traj.row(0).transpose());
  for (Eigen::Index i = 0; i + 1 < q_traj.rows(); ++i) {
    const Eigen::VectorXd qa = q_traj.row(i).transpose();
    const Eigen::VectorXd qb = q_traj.row(i + 1).transpose();
    const double dq = (qb - qa).cwiseAbs().maxCoeff();
    int n = (dq > 0.0) ? static_cast<int>(std::ceil(dq / step_rad)) : 1;
    n = std::min(4096, std::max(1, n));
    for (int k = 1; k <= n; ++k) {
      seq_vec.emplace_back(qa + (qb - qa) * (static_cast<double>(k) / static_cast<double>(n)));
    }
  }

  const size_t np = parts.size();
  struct BoxState {
    Eigen::Matrix3d R;
    Eigen::Vector3d center;
    Eigen::Matrix<double, 8, 3> corners;
  };

  auto computeAllBoxes = [&](const std::vector<Eigen::VectorXd>& seq,
                             std::vector<BoxState>& boxes_out,
                             std::vector<double>& steps_out) {
    const size_t ns = seq.size();
    boxes_out.resize(ns * np);
    steps_out.assign(ns > 1 ? ns - 1 : 0, 0.0);
    for (size_t si = 0; si < ns; ++si) {
      pinocchio::framesForwardKinematics(model_, data_, padQ(seq[si]));
      for (size_t pi = 0; pi < np; ++pi) {
        const ResolvedPart& rp = parts[pi];
        const pinocchio::SE3 T = rp.is_joint ? (data_.oMi[rp.jid] * rp.T_local)
                                             : (data_.oMf[rp.fid] * rp.T_local);
        BoxState& bs = boxes_out[si * np + pi];
        bs.R = T.rotation();
        bs.center = bs.R * rp.center_local + T.translation();
        for (int c = 0; c < 8; ++c) {
          bs.corners.row(c) = (bs.R * rp.corners_local.row(c).transpose() + T.translation()).transpose();
        }
        if (si > 0) {
          const BoxState& prev = boxes_out[(si - 1) * np + pi];
          for (int c = 0; c < 8; ++c) {
            const double d = (bs.corners.row(c) - prev.corners.row(c)).norm();
            if (d > steps_out[si - 1]) steps_out[si - 1] = d;
          }
        }
      }
    }
  };

  std::vector<BoxState> boxes;
  std::vector<double> steps;
  computeAllBoxes(seq_vec, boxes, steps);

  int iterations = 0;
  auto maxStep = [&]() -> double {
    double m = 0.0;
    for (double s : steps) {
      if (s > m) m = s;
    }
    return m;
  };

  while (!steps.empty() && maxStep() > max_swept_disp_m && iterations < 10 && seq_vec.size() < 20000) {
    std::vector<Eigen::VectorXd> next_seq;
    next_seq.reserve(seq_vec.size() * 2);
    next_seq.push_back(seq_vec[0]);
    for (size_t i = 0; i + 1 < seq_vec.size(); ++i) {
      const double ratio = steps[i] / std::max(max_swept_disp_m, 1e-12);
      const int n = std::min(8, std::max(1, static_cast<int>(std::ceil(ratio))));
      for (int k = 1; k <= n; ++k) {
        next_seq.emplace_back(seq_vec[i] + (seq_vec[i + 1] - seq_vec[i]) *
                                               (static_cast<double>(k) / static_cast<double>(n)));
      }
    }
    seq_vec = std::move(next_seq);
    ++iterations;
    computeAllBoxes(seq_vec, boxes, steps);
  }

  CorridorKinematicsResult res;
  const size_t ns = seq_vec.size();
  res.dense_q.resize(static_cast<Eigen::Index>(ns), n_ctrl_);
  for (size_t i = 0; i < ns; ++i) {
    res.dense_q.row(static_cast<Eigen::Index>(i)) = seq_vec[i].transpose();
  }
  res.max_vertex_step = maxStep();
  res.refine_iterations = iterations;
  res.r_mats.resize(ns * np * 9);
  res.centers.resize(ns * np * 3);
  res.sizes.resize(ns * np * 3);
  for (size_t si = 0; si < ns; ++si) {
    for (size_t pi = 0; pi < np; ++pi) {
      const size_t flat_i = si * np + pi;
      const BoxState& bs = boxes[flat_i];
      for (int r = 0; r < 3; ++r) {
        for (int col = 0; col < 3; ++col) {
          res.r_mats[flat_i * 9 + static_cast<size_t>(r * 3 + col)] = bs.R(r, col);
        }
        res.centers[flat_i * 3 + static_cast<size_t>(r)] = bs.center[r];
        res.sizes[flat_i * 3 + static_cast<size_t>(r)] = parts[pi].size_m[r];
      }
      for (int c = 0; c < 8; ++c) {
        const double dz = bs.corners(c, 2) - table_z_m;
        if (dz < res.table_min_z) res.table_min_z = dz;
        if (res.table_hit_sample < 0 && bs.corners(c, 2) < table_z_m) {
          res.table_hit_sample = static_cast<int>(si);
        }
      }
    }
  }
  return res;
}

// ===========================================================================
// N4: Native Pinocchio + Coal collision checking
// ===========================================================================

namespace {

Eigen::Matrix3d rpyToMatrix(const Eigen::Vector3d& rpy) {
  return (Eigen::AngleAxisd(rpy[2], Eigen::Vector3d::UnitZ()) *
          Eigen::AngleAxisd(rpy[1], Eigen::Vector3d::UnitY()) *
          Eigen::AngleAxisd(rpy[0], Eigen::Vector3d::UnitX()))
      .toRotationMatrix();
}

struct GeomAabbCache {
  Eigen::Vector3d center = Eigen::Vector3d::Zero();
  Eigen::Vector3d half = Eigen::Vector3d::Zero();
  bool valid = false;
};

struct PreparedSceneObj {
  std::string name;
  bool is_block = false;
  std::shared_ptr<::coal::CollisionGeometry> geom;
  ::coal::Transform3s tf;
  Eigen::Vector3d w_min = Eigen::Vector3d::Zero();
  Eigen::Vector3d w_max = Eigen::Vector3d::Zero();
  bool aabb_valid = false;
};

inline void computeWorldAabb(const Eigen::Matrix3d& R, const Eigen::Vector3d& t,
                             const GeomAabbCache& loc, Eigen::Vector3d& w_min,
                             Eigen::Vector3d& w_max) {
  const Eigen::Vector3d cw = R * loc.center + t;
  const Eigen::Vector3d ew = R.cwiseAbs() * loc.half;
  w_min = cw - ew;
  w_max = cw + ew;
}

inline bool aabbOverlaps(const Eigen::Vector3d& min1, const Eigen::Vector3d& max1,
                         const Eigen::Vector3d& min2, const Eigen::Vector3d& max2) {
  return (min1[0] <= max2[0] && max1[0] >= min2[0]) &&
         (min1[1] <= max2[1] && max1[1] >= min2[1]) &&
         (min1[2] <= max2[2] && max1[2] >= min2[2]);
}

std::vector<PreparedSceneObj> prepareCollisionScene(
    const std::vector<CollisionSceneObj>& scene) {
  std::vector<PreparedSceneObj> out;
  out.reserve(scene.size());
  for (const auto& obj : scene) {
    PreparedSceneObj p;
    p.name = obj.name;
    p.is_block = (obj.name == "block");
    if (obj.kind == "box") {
      if (!obj.size_m.allFinite() || obj.size_m.minCoeff() <= 0.0) {
        throw std::invalid_argument("scene box '" + obj.name +
                                    "' needs positive finite size_m[3]");
      }
      auto g = std::make_shared<::coal::Box>(
          obj.size_m[0], obj.size_m[1], obj.size_m[2]);
      g->computeLocalAABB();
      p.geom = g;
    } else if (obj.kind == "sphere") {
      if (!std::isfinite(obj.radius) || obj.radius <= 0.0) {
        throw std::invalid_argument("scene sphere '" + obj.name +
                                    "' needs positive finite radius");
      }
      auto g = std::make_shared<::coal::Sphere>(obj.radius);
      g->computeLocalAABB();
      p.geom = g;
    } else {
      throw std::invalid_argument("unsupported collision scene object kind '" +
                                  obj.kind + "' for '" + obj.name + "'");
    }
    p.tf = pinocchio::toCoalTransform3s(obj.pose);
    const auto& loc = p.geom->aabb_local;
    if ((loc.max_.array() >= loc.min_.array()).all() &&
        loc.min_.allFinite() && loc.max_.allFinite()) {
      GeomAabbCache gc;
      gc.center = 0.5 * (loc.min_ + loc.max_);
      gc.half = 0.5 * (loc.max_ - loc.min_);
      gc.valid = true;
      computeWorldAabb(obj.pose.rotation(), obj.pose.translation(), gc,
                       p.w_min, p.w_max);
      p.aabb_valid = true;
    }
    out.push_back(std::move(p));
  }
  return out;
}

void validateBlockMode(const std::string& block_mode) {
  if (block_mode != "none" && block_mode != "no_fingers" &&
      block_mode != "all") {
    throw std::invalid_argument("block_mode must be 'none'|'no_fingers'|'all', got '" +
                                block_mode + "'");
  }
}

void checkCollisionPrepared(
    const pinocchio::Model& model, pinocchio::Data& data,
    const pinocchio::GeometryModel& geom, pinocchio::GeometryData& gdata,
    const std::vector<pinocchio::PairIndex>& active,
    const std::vector<uint8_t>& scene_skip,
    const std::vector<uint8_t>& is_finger,
    const std::vector<GeomAabbCache>& local_aabbs,
    std::vector<Eigen::Vector3d>& w_mins,
    std::vector<Eigen::Vector3d>& w_maxs,
    const Eigen::VectorXd& q_full,
    const std::vector<PreparedSceneObj>& scene,
    const std::string& block_mode,
    std::vector<std::string>& hits_out) {
  hits_out.clear();
  pinocchio::forwardKinematics(model, data, q_full);
  pinocchio::updateFramePlacements(model, data);
  pinocchio::updateGeometryPlacements(model, data, geom, gdata);

  const size_t ngeoms = geom.geometryObjects.size();
  for (size_t i = 0; i < ngeoms; ++i) {
    if (local_aabbs[i].valid) {
      computeWorldAabb(gdata.oMg[i].rotation(), gdata.oMg[i].translation(),
                       local_aabbs[i], w_mins[i], w_maxs[i]);
    }
  }

  const ::coal::CollisionRequest req;
  ::coal::CollisionResult res;
  for (const pinocchio::PairIndex k : active) {
    const pinocchio::CollisionPair& pair = geom.collisionPairs[k];
    if (local_aabbs[pair.first].valid && local_aabbs[pair.second].valid &&
        !aabbOverlaps(w_mins[pair.first], w_maxs[pair.first],
                      w_mins[pair.second], w_maxs[pair.second])) {
      continue;
    }
    res.clear();
    const auto& go1 = geom.geometryObjects[pair.first];
    const auto& go2 = geom.geometryObjects[pair.second];
    if (::coal::collide(go1.geometry.get(),
                        pinocchio::toCoalTransform3s(gdata.oMg[pair.first]),
                        go2.geometry.get(),
                        pinocchio::toCoalTransform3s(gdata.oMg[pair.second]),
                        req, res) > 0) {
      hits_out.push_back(go1.name + "<->" + go2.name);
    }
  }

  const bool skip_block = (block_mode == "none");
  const bool skip_block_fingers = (block_mode == "no_fingers");
  for (const auto& so : scene) {
    if (so.is_block && skip_block) continue;
    for (size_t i = 0; i < ngeoms; ++i) {
      if (scene_skip[i]) continue;
      if (so.is_block && skip_block_fingers && is_finger[i]) continue;
      if (so.aabb_valid && local_aabbs[i].valid &&
          !aabbOverlaps(so.w_min, so.w_max, w_mins[i], w_maxs[i])) {
        continue;
      }
      res.clear();
      const auto& go = geom.geometryObjects[i];
      if (::coal::collide(so.geom.get(), so.tf, go.geometry.get(),
                          pinocchio::toCoalTransform3s(gdata.oMg[i]), req,
                          res) > 0) {
        hits_out.push_back(so.name + "<->" + go.name);
      }
    }
  }
}

std::vector<GeomAabbCache> buildLocalAabbs(
    const pinocchio::GeometryModel& geom) {
  const size_t n = geom.geometryObjects.size();
  std::vector<GeomAabbCache> caches(n);
  for (size_t i = 0; i < n; ++i) {
    const auto& g = geom.geometryObjects[i].geometry;
    if (!g) continue;
    if (!(g->aabb_local.max_.array() >= g->aabb_local.min_.array()).all() ||
        !g->aabb_local.min_.allFinite() || !g->aabb_local.max_.allFinite()) {
      g->computeLocalAABB();
    }
    const auto& loc = g->aabb_local;
    if ((loc.max_.array() >= loc.min_.array()).all() &&
        loc.min_.allFinite() && loc.max_.allFinite()) {
      caches[i].center = 0.5 * (loc.min_ + loc.max_);
      caches[i].half = 0.5 * (loc.max_ - loc.min_);
      caches[i].valid = true;
    }
  }
  return caches;
}

}  // namespace

Eigen::VectorXd IkPlannerCore::padCollisionQ(const Eigen::VectorXd& q) const {
  if (q.size() < n_ctrl_) {
    throw std::invalid_argument("collision q length < n_ctrl");
  }
  Eigen::VectorXd qq = Eigen::VectorXd::Zero(model_.nq);
  qq.head(n_ctrl_) = q.head(n_ctrl_);
  const Eigen::Index rem = model_.nq - n_ctrl_;
  if (rem > 0 && col_gripper_q_.size() > 0) {
    const Eigen::Index ng = std::min(rem, col_gripper_q_.size());
    qq.segment(n_ctrl_, ng) = col_gripper_q_.head(ng);
  }
  return qq;
}

void IkPlannerCore::rebuildCollisionWorkingCaches() {
  col_gdata_ = pinocchio::GeometryData(col_geom_);
  const size_t n = col_geom_.geometryObjects.size();
  col_scene_skip_.assign(n, 0);
  col_is_finger_.assign(n, 0);
  for (size_t i = 0; i < n; ++i) {
    const std::string& nm = col_geom_.geometryObjects[i].name;
    if (nm.rfind("base_link", 0) == 0) col_scene_skip_[i] = 1;
    if (nm.rfind("gripper_left", 0) == 0 || nm.rfind("gripper_right", 0) == 0)
      col_is_finger_[i] = 1;
  }
}

void IkPlannerCore::initCollisionModel(
    const std::vector<std::string>& package_dirs,
    const Eigen::VectorXd& gripper_q,
    const std::optional<CollisionBoxSpec>& camera_bracket) {
  if (!gripper_q.allFinite()) {
    throw std::invalid_argument("initCollisionModel: gripper_q must be finite");
  }
  const Eigen::Index rem = model_.nq - n_ctrl_;
  if (rem > 0 && gripper_q.size() != rem) {
    throw std::invalid_argument("initCollisionModel: gripper_q size mismatch");
  }
  for (Eigen::Index i = 0; i < rem; ++i) {
    const double lo = model_.lowerPositionLimit[n_ctrl_ + i];
    const double hi = model_.upperPositionLimit[n_ctrl_ + i];
    if ((std::isfinite(lo) && gripper_q[i] < lo - 1e-9) ||
        (std::isfinite(hi) && gripper_q[i] > hi + 1e-9)) {
      throw std::invalid_argument("initCollisionModel: gripper_q outside joint limits");
    }
  }

  col_gripper_q_ = gripper_q;
  col_geom_base_ = pinocchio::GeometryModel();
  pinocchio::urdf::buildGeom(model_, urdf_path_, pinocchio::COLLISION,
                             col_geom_base_, package_dirs);
  col_geom_base_.addAllCollisionPairs();

  col_active_base_.clear();
  for (pinocchio::PairIndex k = 0; k < col_geom_base_.collisionPairs.size(); ++k) {
    const auto& pair = col_geom_base_.collisionPairs[k];
    const pinocchio::JointIndex ja =
        col_geom_base_.geometryObjects[pair.first].parentJoint;
    const pinocchio::JointIndex jb =
        col_geom_base_.geometryObjects[pair.second].parentJoint;
    if (model_.parents[jb] == ja || model_.parents[ja] == jb) {
      continue;
    }
    col_active_base_.push_back(k);
  }

  if (camera_bracket.has_value()) {
    const CollisionBoxSpec& sp = *camera_bracket;
    if (!sp.size_m.allFinite() || sp.size_m.minCoeff() <= 0.0 ||
        !sp.xyz_m.allFinite() || !sp.rpy.allFinite()) {
      throw std::invalid_argument(
          "initCollisionModel: camera_bracket needs positive finite size_m[3], xyz_m[3], rpy[3]");
    }
    if (!model_.existFrame("link6")) {
      throw std::runtime_error("initCollisionModel: URDF missing frame 'link6'");
    }
    const pinocchio::FrameIndex fid_l6 = model_.getFrameId("link6");
    const pinocchio::JointIndex jid = model_.frames[fid_l6].parentJoint;
    if (model_.names[jid] != "joint6") {
      throw std::runtime_error(
          "initCollisionModel: link6 parent joint must be joint6, got " +
          model_.names[jid]);
    }
    auto box = std::make_shared<::coal::Box>(
        sp.size_m[0], sp.size_m[1], sp.size_m[2]);
    box->computeLocalAABB();
    pinocchio::GeometryObject go("camera_bracket", jid, fid_l6,
                                pinocchio::SE3(rpyToMatrix(sp.rpy), sp.xyz_m),
                                box);
    const pinocchio::GeomIndex oid = col_geom_base_.addGeometryObject(go);
    const pinocchio::GeomIndex prev_n = col_geom_base_.ngeoms - 1;
    for (pinocchio::GeomIndex k = 0; k < prev_n; ++k) {
      const pinocchio::PairIndex pidx = col_geom_base_.collisionPairs.size();
      col_geom_base_.addCollisionPair(pinocchio::CollisionPair(k, oid));
      const int ja = static_cast<int>(col_geom_base_.geometryObjects[k].parentJoint);
      const int jb = static_cast<int>(jid);
      if (ja == jb || std::abs(ja - jb) <= 1 ||
          static_cast<int>(model_.parents[static_cast<size_t>(jb)]) == ja ||
          static_cast<int>(model_.parents[static_cast<size_t>(ja)]) == jb) {
        continue;
      }
      if (col_geom_base_.collisionPairs.size() > pidx) {
        col_active_base_.push_back(pidx);
      }
    }
    col_missing_geometry_ = false;
  } else {
    col_missing_geometry_ = true;
  }

  col_geom_ = col_geom_base_;
  col_active_ = col_active_base_;
  rebuildCollisionWorkingCaches();
  col_initialized_ = true;
}

int IkPlannerCore::attachHeldObjectBox(
    const Eigen::Vector3d& size_m,
    const pinocchio::SE3& T_obj_in_gripper,
    const std::vector<std::string>& exempt_geom_names) {
  if (!col_initialized_) {
    throw std::runtime_error("attachHeldObjectBox: collision model not initialized");
  }
  if (!size_m.allFinite() || size_m.minCoeff() <= 0.0 ||
      !T_obj_in_gripper.translation().allFinite() ||
      !T_obj_in_gripper.rotation().allFinite()) {
    throw std::invalid_argument("attachHeldObjectBox: non-finite or non-positive geometry");
  }
  const pinocchio::Frame& frame = model_.frames[fid_];
  const pinocchio::JointIndex jid = frame.parentJoint;
  if (model_.names[jid] != "joint6") {
    throw std::runtime_error("attachHeldObjectBox: ee parent joint must be joint6, got " +
                             model_.names[jid]);
  }
  const pinocchio::SE3 placement = frame.placement * T_obj_in_gripper;
  auto geom_exists = [&](const std::string& nm) {
    for (const auto& g : col_geom_.geometryObjects) {
      if (g.name == nm) return true;
    }
    return false;
  };
  std::string name = "held_object";
  if (geom_exists(name)) {
    int suffix = 2;
    while (geom_exists("held_object_" + std::to_string(suffix))) ++suffix;
    name = "held_object_" + std::to_string(suffix);
  }
  auto box = std::make_shared<::coal::Box>(size_m[0], size_m[1], size_m[2]);
  box->computeLocalAABB();
  pinocchio::GeometryObject go(name, jid, fid_, placement, box);
  const pinocchio::GeomIndex oid = col_geom_.addGeometryObject(go);
  const pinocchio::GeomIndex prev_n = col_geom_.ngeoms - 1;
  for (pinocchio::GeomIndex k = 0; k < prev_n; ++k) {
    const pinocchio::PairIndex pidx = col_geom_.collisionPairs.size();
    col_geom_.addCollisionPair(pinocchio::CollisionPair(k, oid));
    const std::string& other = col_geom_.geometryObjects[k].name;
    const bool exempt = std::find(exempt_geom_names.begin(),
                                  exempt_geom_names.end(),
                                  other) != exempt_geom_names.end();
    if (!exempt && col_geom_.collisionPairs.size() > pidx) {
      col_active_.push_back(pidx);
    }
  }
  rebuildCollisionWorkingCaches();
  return static_cast<int>(oid);
}

void IkPlannerCore::clearHeldObjects() {
  if (!col_initialized_) return;
  col_geom_ = col_geom_base_;
  col_active_ = col_active_base_;
  rebuildCollisionWorkingCaches();
}

std::vector<std::string> IkPlannerCore::checkCollisionQ(
    const Eigen::VectorXd& q,
    const std::vector<CollisionSceneObj>& scene,
    const std::string& block_mode) {
  if (!col_initialized_) {
    throw std::runtime_error("checkCollisionQ: collision model not initialized");
  }
  validateBlockMode(block_mode);
  if (!q.allFinite() || q.size() < n_ctrl_) {
    throw std::invalid_argument("checkCollisionQ: q must be finite with len >= n_ctrl");
  }
  const auto prep = prepareCollisionScene(scene);
  const auto loc_aabbs = buildLocalAabbs(col_geom_);
  std::vector<Eigen::Vector3d> w_mins(col_geom_.geometryObjects.size());
  std::vector<Eigen::Vector3d> w_maxs(col_geom_.geometryObjects.size());
  std::vector<std::string> hits;
  checkCollisionPrepared(model_, data_, col_geom_, col_gdata_, col_active_,
                         col_scene_skip_, col_is_finger_, loc_aabbs, w_mins,
                         w_maxs, padCollisionQ(q), prep, block_mode, hits);
  return hits;
}

CollisionTrajResult IkPlannerCore::checkCollisionTrajBatch(
    const Eigen::MatrixXd& pts,
    const std::vector<CollisionSceneObj>& scene,
    const std::string& block_mode,
    double step_deg,
    bool interpolate) {
  if (!col_initialized_) {
    throw std::runtime_error(
        "checkCollisionTrajBatch: collision model not initialized");
  }
  validateBlockMode(block_mode);
  if (pts.rows() == 0 || pts.cols() < n_ctrl_ || !pts.allFinite()) {
    throw std::invalid_argument(
        "collision trajectory must be a finite (N, nq) array");
  }
  if (!std::isfinite(step_deg) || step_deg <= 0.0) {
    throw std::invalid_argument("step_deg must be positive finite");
  }

  const auto prep = prepareCollisionScene(scene);
  const double step_rad = step_deg / kDegPerRad;

  Eigen::MatrixXd work;
  std::vector<int> idxs;
  CollisionTrajResult out;

  if (interpolate) {
    if (pts.rows() == 1) {
      work = pts.leftCols(n_ctrl_);
    } else {
      std::vector<Eigen::VectorXd> dense;
      dense.reserve(static_cast<size_t>(pts.rows()) * 4);
      dense.emplace_back(pts.row(0).head(n_ctrl_).transpose());
      for (Eigen::Index i = 0; i + 1 < pts.rows(); ++i) {
        const Eigen::VectorXd qa = pts.row(i).head(n_ctrl_).transpose();
        const Eigen::VectorXd qb = pts.row(i + 1).head(n_ctrl_).transpose();
        const double dq = (qb - qa).cwiseAbs().maxCoeff();
        int n = (dq > 0.0) ? static_cast<int>(std::ceil(dq / step_rad)) : 1;
        n = std::min(64, std::max(1, n));
        for (int k = 1; k <= n; ++k) {
          dense.emplace_back(
              qa + (qb - qa) * (static_cast<double>(k) / static_cast<double>(n)));
        }
      }
      work.resize(static_cast<Eigen::Index>(dense.size()), n_ctrl_);
      for (size_t i = 0; i < dense.size(); ++i) {
        work.row(static_cast<Eigen::Index>(i)) = dense[i].transpose();
      }
    }
    out.densified = static_cast<int>(work.rows());
    idxs.resize(static_cast<size_t>(work.rows()));
    for (int i = 0; i < static_cast<int>(work.rows()); ++i) idxs[i] = i;
  } else {
    work = pts.leftCols(n_ctrl_);
    idxs.push_back(0);
    for (int i = 1; i < static_cast<int>(work.rows()); ++i) {
      const double dq =
          (work.row(i) - work.row(idxs.back())).cwiseAbs().maxCoeff();
      if (dq >= step_rad || i == static_cast<int>(work.rows()) - 1) {
        idxs.push_back(i);
      }
    }
  }

  out.checked = static_cast<int>(idxs.size());
  const auto loc_aabbs = buildLocalAabbs(col_geom_);
  std::vector<Eigen::Vector3d> w_mins(col_geom_.geometryObjects.size());
  std::vector<Eigen::Vector3d> w_maxs(col_geom_.geometryObjects.size());
  std::vector<std::string> hits;
  for (const int i : idxs) {
    checkCollisionPrepared(model_, data_, col_geom_, col_gdata_, col_active_,
                           col_scene_skip_, col_is_finger_, loc_aabbs, w_mins,
                           w_maxs, padCollisionQ(work.row(i).transpose()), prep,
                           block_mode, hits);
    if (!hits.empty()) {
      out.ok = false;
      out.first_sample = i;
      const size_t keep_n = std::min<size_t>(4, hits.size());
      out.hits.reserve(keep_n);
      for (size_t k = 0; k < keep_n; ++k) {
        out.hits.push_back(hits[k] + " @sample" + std::to_string(i));
      }
      return out;
    }
  }
  out.ok = true;
  return out;
}

}  // namespace rebot
