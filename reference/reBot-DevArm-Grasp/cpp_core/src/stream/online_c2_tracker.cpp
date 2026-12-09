// [领域: stream] 闭式 3 段常数加加速度停距计算与 500 Hz 在线 C2 追踪器实现。
#include "stream/online_c2_tracker.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

#include "stream/teleop_detail.hpp"

namespace rebot {

using teleop_detail::clampd;
using teleop_detail::finite;
using teleop_detail::kNan;
using teleop_detail::kPi;
using teleop_detail::requireFinite;
using teleop_detail::requirePositive;
using teleop_detail::requirePositiveVec;
using teleop_detail::requireVec;

void C2TrackerConfig::validate() const {
  requireVec(joint_lo, "tracker.joint_lo");
  requireVec(joint_hi, "tracker.joint_hi");
  for (int i = 0; i < 6; ++i) {
    if (!(joint_lo[i] < joint_hi[i]))
      throw std::invalid_argument("tracker joint limits must be strictly ordered");
  }
  requireFinite(joint_margin_deg, "tracker.joint_margin_deg");
  if (!(joint_margin_deg >= 0.0 && joint_margin_deg < 30.0))
    throw std::invalid_argument("tracker.joint_margin_deg out of range");
  requirePositive(vel_scale, "tracker.vel_scale");
  requirePositive(max_lead_deg, "tracker.max_lead_deg");
  requirePositive(max_tcp_vel_m_s, "tracker.max_tcp_vel_m_s");
  requirePositiveVec(max_joint_vel, "tracker.max_joint_vel");
  requirePositiveVec(max_joint_acc, "tracker.max_joint_acc");
  requirePositiveVec(max_joint_jerk, "tracker.max_joint_jerk");
}

OnlineC2Tracker::OnlineC2Tracker(const C2TrackerConfig& cfg) : cfg_(cfg) {
  cfg_.validate();
}

void OnlineC2Tracker::reset(const Vec6d& q, const Vec6d& qd, const Vec6d& qdd) {
  q_ = q;
  qd_ = qd;
  qdd_ = qdd;
  q_meas_prev_ = q;
  qd_meas_est_.setZero();
  has_q_meas_prev_ = false;
  last_violations_ = 0;
}

double OnlineC2Tracker::stopDistanceWithJerk(double v, double a, double a_b,
                                             double j_m) {
  // Exact O(1) closed-form 3-phase constant-jerk stopping distance bringing
  // (v, a) smoothly to rest (v = 0, a = 0). Zero time-stepping loop.
  if (a_b <= 0.0 || j_m <= 0.0) return 0.0;
  const double s = (std::abs(v) > 1e-12) ? (v > 0.0 ? 1.0 : -1.0)
                   : (std::abs(a) > 1e-12 ? (a > 0.0 ? 1.0 : -1.0) : 0.0);
  if (s == 0.0) return 0.0;
  double vv = std::abs(v);
  double aa = (std::abs(v) > 1e-12) ? (a * s) : std::abs(a);
  aa = std::max(aa, -a_b);
  double x = 0.0;
  if (aa > 0.0) {
    const double t0 = aa / j_m;
    x += vv * t0 + 0.5 * aa * t0 * t0 - (aa * aa * aa) / (6.0 * j_m * j_m);
    vv += 0.5 * aa * aa / j_m;
    aa = 0.0;
  }
  const double v_min_recover = (aa * aa) / (2.0 * j_m);
  if (vv < v_min_recover) {
    const double disc = std::max(0.0, aa * aa - 2.0 * j_m * vv);
    const double tz = (-aa - std::sqrt(disc)) / j_m;
    x += vv * tz + 0.5 * aa * tz * tz + (j_m * tz * tz * tz) / 6.0;
    return std::max(0.0, x);
  }
  const double v_reach_ab = (2.0 * a_b * a_b - aa * aa) / (2.0 * j_m);
  if (vv >= v_reach_ab) {
    const double t1 = (a_b + aa) / j_m;
    const double v1 = vv + (aa * aa - a_b * a_b) / (2.0 * j_m);
    const double d1 = vv * t1 + 0.5 * aa * t1 * t1 - (j_m * t1 * t1 * t1) / 6.0;
    const double v2 = (a_b * a_b) / (2.0 * j_m);
    const double d2 = (v1 * v1 - v2 * v2) / (2.0 * a_b);
    const double d3 = (a_b * a_b * a_b) / (6.0 * j_m * j_m);
    return std::max(0.0, x + d1 + d2 + d3);
  }
  const double ap = std::sqrt(std::max(0.0, j_m * vv + 0.5 * aa * aa));
  const double t1 = (ap + aa) / j_m;
  const double d1 = vv * t1 + 0.5 * aa * t1 * t1 - (j_m * t1 * t1 * t1) / 6.0;
  const double d3 = (ap * ap * ap) / (6.0 * j_m * j_m);
  return std::max(0.0, x + d1 + d3);
}

double OnlineC2Tracker::safeSpeedEnvelopeWithAccel(double d_rem, double /*v*/,
                                                   double a, double a_b,
                                                   double j_m) {
  if (d_rem <= 0.0 || a_b <= 0.0 || j_m <= 0.0) return 0.0;
  const double a0 = std::max(0.0, a);
  const double tj = a_b / j_m;
  if (a0 == 0.0) {
    if (d_rem >= a_b * tj * tj) {
      const double b = 0.5 * a_b * tj;
      return std::max(0.0, -b + std::sqrt(b * b + 2.0 * a_b * d_rem));
    }
    return std::max(0.0, std::cbrt(j_m * d_rem * d_rem));
  }
  if (stopDistanceWithJerk(0.0, a0, a_b, j_m) >= d_rem) return 0.0;
  const double t0 = a0 / j_m;
  const double v_boost = 0.5 * a0 * a0 / j_m;
  const double d_eff = d_rem + (a0 * a0 * a0) / (6.0 * j_m * j_m);
  const double vz_thresh = a_b * tj;
  const double d_eff_thresh = t0 * vz_thresh + a_b * tj * tj;
  double vz = 0.0;
  if (d_eff >= d_eff_thresh) {
    const double b = a_b * (0.5 * tj + t0);
    vz = -b + std::sqrt(b * b + 2.0 * a_b * d_eff);
  } else {
    const double sj = std::sqrt(j_m);
    const double c2 = t0 * sj;
    const double c0 = std::max(0.0, d_eff * sj);
    double u = std::cbrt(c0);
    for (int it = 0; it < 6; ++it) {
      const double f = u * u * u + c2 * u * u - c0;
      const double fp = 3.0 * u * u + 2.0 * c2 * u;
      if (fp > 1e-18) u = std::max(0.0, u - f / fp);
    }
    vz = u * u;
  }
  return std::max(0.0, vz - v_boost);
}

double OnlineC2Tracker::safeSpeedEnvelope(double d_rem, double a_b, double j_m) {
  return safeSpeedEnvelopeWithAccel(d_rem, 0.0, 0.0, a_b, j_m);
}

Vec6d OnlineC2Tracker::predictStopPoint(const Vec6d& q, const Vec6d& qd,
                                        const Vec6d& qdd) const {
  Vec6d stop = q;
  for (int j = 0; j < 6; ++j) {
    const double ab = 0.85 * cfg_.max_joint_acc[j];
    const double jm = cfg_.max_joint_jerk[j];
    const double d = stopDistanceWithJerk(qd[j], qdd[j], ab, jm);
    const double sgn = (std::abs(qd[j]) > 1e-12) ? (qd[j] > 0.0 ? 1.0 : -1.0)
                       : (std::abs(qdd[j]) > 1e-12 ? (qdd[j] > 0.0 ? 1.0 : -1.0) : 0.0);
    stop[j] += sgn * d;
  }
  return stop;
}

Vec6d OnlineC2Tracker::integrateLimited(const Vec6d& v_des, double dt) const {
  Vec6d q_next;
  for (int j = 0; j < 6; ++j) {
    double a_des = clampd((v_des[j] - qd_[j]) / dt,
                          -cfg_.max_joint_acc[j], cfg_.max_joint_acc[j]);
    const double jerk = clampd((a_des - qdd_[j]) / dt,
                               -cfg_.max_joint_jerk[j], cfg_.max_joint_jerk[j]);
    const double qdd_next = qdd_[j] + jerk * dt;
    const double qd_next = qd_[j] + qdd_[j] * dt + 0.5 * jerk * dt * dt;
    q_next[j] = q_[j] + qd_[j] * dt + 0.5 * qdd_[j] * dt * dt +
                jerk * dt * dt * dt / 6.0;
    (void)qdd_next;
    (void)qd_next;
  }
  return q_next;
}

Vec6d OnlineC2Tracker::step(const Vec6d& q_goal, const Vec6d& qd_goal,
                            double dt, IkPlannerCore& planner,
                            const SafetyGateCore& gate, bool self_col_hit,
                            double max_abs_vel, bool brake_mode,
                            const Vec6d* q_meas) {
  dt = std::max(dt, 1e-6);
  const Vec6d err = q_goal - q_;
  const double margin = cfg_.joint_margin_deg * kPi / 180.0;
  const double tau = std::max(0.06, 4.0 * dt);
  constexpr double kStallEngageLagRad = 5.5 * kPi / 180.0;
  constexpr double kStallHardCapRad = 10.5 * kPi / 180.0;
  const double stall_cap =
      (cfg_.max_lead_deg > 0.0)
          ? std::min(cfg_.max_lead_deg * kPi / 180.0, kStallHardCapRad)
          : kStallHardCapRad;
  if (q_meas != nullptr && q_meas->allFinite()) {
    if (!has_q_meas_prev_) {
      q_meas_prev_ = *q_meas;
      qd_meas_est_.setZero();
      has_q_meas_prev_ = true;
    } else {
      const double alpha_m = clampd(dt / 0.025, 0.01, 1.0);
      for (int j = 0; j < 6; ++j) {
        const double v_inst = ((*q_meas)[j] - q_meas_prev_[j]) / dt;
        qd_meas_est_[j] = (1.0 - alpha_m) * qd_meas_est_[j] + alpha_m * v_inst;
      }
      q_meas_prev_ = *q_meas;
    }
  } else {
    has_q_meas_prev_ = false;
    qd_meas_est_.setZero();
  }

  std::array<double, 6> cap_pos{};
  std::array<double, 6> cap_neg{};
  std::array<double, 6> lo_lim{};
  std::array<double, 6> hi_lim{};
  Vec6d v_base = Vec6d::Zero();
  double scale = 1.0;

  for (int j = 0; j < 6; ++j) {
    const double ab = 0.85 * cfg_.max_joint_acc[j];
    const double jm = cfg_.max_joint_jerk[j];
    double vmax = cfg_.max_joint_vel[j] * cfg_.vel_scale;
    if (max_abs_vel > 0.0) vmax = std::min(vmax, max_abs_vel);

    lo_lim[j] = cfg_.joint_lo[j] + margin;
    hi_lim[j] = cfg_.joint_hi[j] - margin;
    const double d_hi = std::max(0.0, hi_lim[j] - q_[j] - 2e-4);
    const double d_lo = std::max(0.0, q_[j] - lo_lim[j] - 2e-4);
    double c_pos = std::min(
        vmax,
        safeSpeedEnvelopeWithAccel(
            std::max(0.0, d_hi - 2.0 * std::max(0.0, qd_[j]) * dt -
                              std::max(0.0, qdd_[j]) * dt * dt),
            qd_[j], std::max(0.0, qdd_[j]), ab, jm));
    double c_neg = -std::min(
        vmax,
        safeSpeedEnvelopeWithAccel(
            std::max(0.0, d_lo - 2.0 * std::max(0.0, -qd_[j]) * dt -
                              std::max(0.0, -qdd_[j]) * dt * dt),
            -qd_[j], std::max(0.0, -qdd_[j]), ab, jm));
    if (q_meas != nullptr && finite((*q_meas)[j])) {
      const double lag = q_[j] - (*q_meas)[j];
      if (lag > kStallEngageLagRad) {
        const double d_sh = std::max(0.0, (*q_meas)[j] + stall_cap - q_[j] - 2e-4);
        c_pos = std::min(
            c_pos,
            safeSpeedEnvelopeWithAccel(
                std::max(0.0, d_sh - 2.0 * std::max(0.0, qd_[j]) * dt -
                                  std::max(0.0, qdd_[j]) * dt * dt),
                qd_[j], std::max(0.0, qdd_[j]), ab, jm));
      }
      if (lag < -kStallEngageLagRad) {
        const double d_sl = std::max(0.0, q_[j] - ((*q_meas)[j] - stall_cap) - 2e-4);
        c_neg = std::max(
            c_neg,
            -safeSpeedEnvelopeWithAccel(
                std::max(0.0, d_sl - 2.0 * std::max(0.0, -qd_[j]) * dt -
                                  std::max(0.0, -qdd_[j]) * dt * dt),
                -qd_[j], std::max(0.0, -qdd_[j]), ab, jm));
      }
    }

    if (!brake_mode) {
      double ff = 0.0;
      if (qd_goal[j] * err[j] > 0.0) ff = qd_goal[j];
      v_base[j] = err[j] / tau + ff;
      if (err[j] > 1e-10) {
        c_pos = std::min(
            c_pos,
            safeSpeedEnvelopeWithAccel(
                std::max(0.0, err[j] - 2.0 * std::max(0.0, qd_[j]) * dt),
                qd_[j], std::max(0.0, qdd_[j]), ab, jm));
      } else if (err[j] < -1e-10) {
        c_neg = std::max(
            c_neg,
            -safeSpeedEnvelopeWithAccel(
                std::max(0.0, -err[j] - 2.0 * std::max(0.0, -qd_[j]) * dt),
                -qd_[j], std::max(0.0, -qdd_[j]), ab, jm));
      }
      const double dir_cap = v_base[j] >= 0.0 ? c_pos : -c_neg;
      if (std::abs(v_base[j]) > 1e-12)
        scale = std::min(scale, dir_cap / std::abs(v_base[j]));
    }
    cap_pos[j] = std::max(0.0, c_pos);
    cap_neg[j] = std::min(0.0, c_neg);
  }

  Vec6d v_des = Vec6d::Zero();
  if (!brake_mode) {
    scale = clampd(scale, 0.0, 1.0);
    v_des = v_base * scale;
    for (int j = 0; j < 6; ++j)
      v_des[j] = clampd(v_des[j], cap_neg[j], cap_pos[j]);
    // TCP speed is scaled before jerk/acceleration smoothing; never overwrite
    // the actual command velocity discontinuously.
    try {
      const double ee = planner.eeSpeed(q_, v_des).first;
      if (std::isfinite(ee) && ee > cfg_.max_tcp_vel_m_s)
        v_des *= cfg_.max_tcp_vel_m_s / std::max(ee, 1e-12);
    } catch (...) {
      v_des.setZero();
    }
  }

  auto integrate_axis = [&](int j, double vd_j) {
    const double amax = cfg_.max_joint_acc[j];
    const double jmax = cfg_.max_joint_jerk[j];
    const double dv = vd_j - qd_[j];
    double jerk = 0.0;
    if (std::abs(dv) < 1e-13 && std::abs(qdd_[j]) <= jmax * dt) {
      jerk = clampd(-qdd_[j] / dt, -jmax, jmax);
    } else {
      const double s = dv >= 0.0 ? 1.0 : -1.0;
      const double a_dir = s * qdd_[j];
      const double rem_dv = std::abs(dv) - 0.5 * a_dir * dt;
      double a_env_s;
      if (rem_dv <= 0.0) {
        a_env_s = -amax;
      } else {
        const double jdt = jmax * dt;
        a_env_s = std::min(
            amax, -jdt + std::sqrt(jdt * jdt + 2.0 * jmax * rem_dv));
      }
      double a_des = s * a_env_s;
      const double a_lin = clampd(dv / dt, -amax, amax);
      if (s * a_lin < a_env_s && s * a_lin >= -amax) a_des = a_lin;
      jerk = clampd((a_des - qdd_[j]) / dt, -jmax, jmax);
    }
    const double qdd_next = clampd(qdd_[j] + jerk * dt, -amax, amax);
    const double qd_next = qd_[j] + qdd_[j] * dt + 0.5 * jerk * dt * dt;
    const double q_next = q_[j] + qd_[j] * dt + 0.5 * qdd_[j] * dt * dt +
                          (jerk * dt * dt * dt) / 6.0;
    return std::array<double, 3>{q_next, qd_next, qdd_next};
  };

  auto commit_candidate = [&](const Vec6d& vd, bool check_axis_stop) {
    std::array<Vec6d, 3> out{q_, qd_, qdd_};
    for (int j = 0; j < 6; ++j) {
      auto step_j = integrate_axis(j, vd[j]);
      if (check_axis_stop && !brake_mode) {
        const double ab = 0.85 * cfg_.max_joint_acc[j];
        const double jm = cfg_.max_joint_jerk[j];
        const double vn = step_j[1];
        const double an = step_j[2];
        const double sgn = (std::abs(vn) > 1e-12) ? (vn > 0.0 ? 1.0 : -1.0)
                           : (std::abs(an) > 1e-12 ? (an > 0.0 ? 1.0 : -1.0) : 0.0);
        const double qs_j = step_j[0] + sgn * (stopDistanceWithJerk(vn, an, ab, jm) + 0.5 * std::abs(vn) * dt);
        const bool over_goal =
            (err[j] > 0.0 && vn > 0.0 && qs_j > q_goal[j]) ||
            (err[j] < 0.0 && vn < 0.0 && qs_j < q_goal[j]);
        const bool over_lim =
            (vn > 0.0 && qs_j > hi_lim[j]) || (vn < 0.0 && qs_j < lo_lim[j]);
        bool over_stall = false;
        if (q_meas != nullptr && finite((*q_meas)[j])) {
          const double meas_follow_pos = std::max(0.0, qd_meas_est_[j]) * 0.30;
          const double meas_follow_neg = std::max(0.0, -qd_meas_est_[j]) * 0.30;
          if ((vn > 0.0 && qs_j > (*q_meas)[j] + stall_cap + meas_follow_pos) ||
              (vn < 0.0 && qs_j < (*q_meas)[j] - stall_cap - meas_follow_neg)) {
            over_stall = true;
          }
        }
        if (over_goal || over_lim || over_stall) step_j = integrate_axis(j, 0.0);
      }
      out[0][j] = step_j[0];
      out[1][j] = step_j[1];
      out[2][j] = step_j[2];
    }
    return out;
  };

  auto validate_candidate = [&](const std::array<Vec6d, 3>& cand,
                                uint32_t* viol_out) {
    double clear_next = -1.0, clear_stop = -1.0;
    double tilt_next = kNan, tilt_stop = kNan;
    const uint32_t vn = gate.checkViolations(cand[0], planner, self_col_hit, &clear_next, &tilt_next);
    const Vec6d qs = predictStopPoint(cand[0], cand[1], cand[2]) + 0.5 * dt * cand[1];
    const uint32_t vs = gate.checkViolations(qs, planner, self_col_hit, &clear_stop, &tilt_stop);
    *viol_out = vn | vs;
    if (!vn && !vs) return true;
    double clear_before = -1.0, tilt_before = kNan;
    (void)gate.checkViolations(q_, planner, self_col_hit, &clear_before, &tilt_before);
    const bool next_ok =
        !vn || gate.softEscapeAllowed(vn, clear_before, clear_next, tilt_before, tilt_next, 1e-11);
    const bool stop_ok = !vs || (
        gate.softEscapeAllowed(vs, clear_before, clear_stop, tilt_before, tilt_stop, 1e-11) &&
        ((vs & (TV_Z_FLOOR | TV_CAMERA_FLOOR | TV_CAMERA_BOX_FLOOR)) == 0 ||
         clear_stop >= clear_next - 1e-9) &&
        ((vs & TV_TILT) == 0 || !finite(tilt_next) ||
         (finite(tilt_stop) && tilt_stop <= tilt_next + 1e-6)));
    return next_ok && stop_ok;
  };

  uint32_t viol = 0;
  auto cand = commit_candidate(v_des, !brake_mode);
  if (!validate_candidate(cand, &viol)) {
    if (!brake_mode) {
      bool rescued = false;
      if ((viol & TV_HARD_BITS) == 0) {
        for (double alpha : {0.5, 0.25}) {
          auto scaled = commit_candidate(v_des * alpha, true);
          uint32_t v_sc = 0;
          if (validate_candidate(scaled, &v_sc)) {
            cand = scaled;
            viol = v_sc;
            rescued = true;
            break;
          }
        }
        if (!rescued) {
          Vec6d vd_safe = Vec6d::Zero();
          std::array<Vec6d, 3> accepted_c = cand;
          uint32_t v_accepted = viol;
          bool any_added = false;
          for (int j : {2, 3, 4, 5, 0, 1}) {
            if (std::abs(v_des[j]) <= 1e-12) continue;
            Vec6d vd_try = vd_safe;
            vd_try[j] = v_des[j];
            auto c_try = commit_candidate(vd_try, true);
            uint32_t v_try = 0;
            if (validate_candidate(c_try, &v_try)) {
              vd_safe = vd_try;
              accepted_c = c_try;
              v_accepted = v_try;
              any_added = true;
            }
          }
          if (any_added) {
            cand = accepted_c;
            viol = v_accepted;
            rescued = true;
          }
        }
      }
      if (!rescued) {
        cand = commit_candidate(Vec6d::Zero(), false);
        uint32_t viol_stop = 0;
        if (!validate_candidate(cand, &viol_stop)) {
          // Already inside a doomed state or braking past soft floor: keep pure
          // jerk-limited braking and surface the violation bits.
          viol |= viol_stop;
        } else {
          viol = viol_stop;
        }
      }
    }
  }
  last_violations_ = viol;
  q_ = cand[0];
  qd_ = cand[1];
  qdd_ = cand[2];
  return q_;
}

}  // namespace rebot
