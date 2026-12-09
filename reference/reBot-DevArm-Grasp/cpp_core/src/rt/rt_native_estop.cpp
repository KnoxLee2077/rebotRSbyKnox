// [领域: rt] 原生零 GIL 急停状态机（ES_IDLE -> PENDING -> FREEZE -> HOLD -> RETRACE -> DONE/FAILED）。
#include "rt/rt_loop_core.hpp"
#include "rt/rt_detail.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace rebot {

// ===========================================================================
// N3: Zero-GIL Native E-Stop & Teach Engines
// ===========================================================================

void RtLoopCore::on_native_estop_triggered() {
  const int ts = teach_state_.load();
  if (ts == TEACH_SOFTEN || ts == TEACH_ACTIVE) {
    tl_pend_stiffen_.store(true);
    estop_after_teach_.store(true);
  } else {
    int exp_idle = ES_IDLE;
    es_state_.compare_exchange_strong(exp_idle, ES_PENDING);
  }
}

bool RtLoopCore::native_teach_wants_arm() const {
  if (teach_state_.load() != TEACH_OFF) return true;
  return tl_pend_begin_.load();
}

void RtLoopCore::push_es_ring(double now, const double* q_src) {
  const size_t cap = es_ring_.size();
  es_ring_[es_ring_head_] = {};
  es_ring_[es_ring_head_].t = now;
  for (int i = 0; i < cfg_.n; ++i) {
    es_ring_[es_ring_head_].q[i] = q_src[i];
    es_last_sent_[i] = q_src[i];
  }
  es_ring_head_ = (es_ring_head_ + 1) % cap;
  if (es_ring_count_ < cap) ++es_ring_count_;
  es_has_last_sent_ = true;
}

void RtLoopCore::forget_native_velocity() {
  if (running_.load()) {
    es_ring_reset_req_.store(true);
    return;
  }
  es_ring_head_ = 0;
  es_ring_count_ = 0;
  es_has_last_sent_ = false;
}

void RtLoopCore::load_estop_retrace(const Eigen::MatrixXd& Q, bool ok) {
  es_plan_ok_.store(ok);
  if (ok && Q.rows() >= 1 && Q.cols() >= cfg_.n) {
    const int slot = 1 - es_retrace_wr_;
    es_retrace_bufs_[slot] = Q.leftCols(cfg_.n);
    es_retrace_idx_.store(slot, std::memory_order_release);
    es_retrace_wr_ = slot;
  }
  es_plan_ready_.store(true, std::memory_order_release);
}

void RtLoopCore::release_native_estop() {
  Eigen::VectorXd q_end = es_q_end_;
  if (q_end.size() != cfg_.n) q_end = es_q_hold_;
  double q_buf[6]{};
  for (int i = 0; i < cfg_.n; ++i) q_buf[i] = q_end[i];
  double zeros[6] = {};
  // Respect SeqLock single-writer contract: write through cmd slots.
  shared_.cmd[CH_Q_TARGET].write(q_buf, true);
  shared_.cmd[CH_QD_TARGET].write(zeros, true);
  if (!running_.load()) {
    shared_.consume();
    es_ring_head_ = 0;
    es_ring_count_ = 0;
    es_has_last_sent_ = false;
    push_es_ring(mono_s(), q_buf);
  } else {
    es_ring_reset_req_.store(true);
  }
  es_plan_ready_.store(false);
  es_plan_ok_.store(false);
  es_paused_.store(false);
  es_force_finish_.store(false);
  es_ts_ = 0.0;
  es_scale_ = 1.0;
  es_last_tick_ = -1.0;
  es_state_.store(ES_IDLE);
  estop_active_.store(false);
  estop_latched_.store(false);
}

double RtLoopCore::estop_progress() const {
  const int st = es_state_.load();
  if (st == ES_DONE) return 1.0;
  const int idx = es_retrace_idx_.load(std::memory_order_acquire);
  if (idx < 0 || es_retrace_bufs_[idx].rows() < 2) return 0.0;
  const double dur =
      double(es_retrace_bufs_[idx].rows() - 1) * es_cfg_active_.retrace_dt;
  return std::min(1.0, es_ts_ / std::max(dur, 1e-9));
}

void RtLoopCore::tick_native_estop(double now, double q_meas[6], bool meas_ok) {
  const int n = cfg_.n;
  record_q_meas(now, q_meas, meas_ok);
  shared_.consume();

  int st = es_state_.load();
  if (es_force_finish_.exchange(false) && st != ES_IDLE && st != ES_DONE) {
    es_q_end_ = (es_q_out_.size() == n) ? es_q_out_ : es_q_hold_;
    es_q_hold_ = es_q_end_;
    st = ES_DONE;
    es_state_.store(ES_DONE);
    RtEvent ev{};
    ev.type = EV_ESTOP_DONE;
    ev.t = now;
    for (int i = 0; i < n; ++i) ev.v[i] = es_q_end_[i];
    events_.push(ev);
  }

  if (st == ES_PENDING) {
    double q_fallback[6]{};
    {
      uint64_t ep, src;
      bool en;
      shared_.state[CH_Q_TARGET].read(q_fallback, &ep, &en, &src);
    }
    const bool from_teach = estop_after_teach_.exchange(false);
    Eigen::VectorXd q0 = Eigen::VectorXd::Zero(n);
    Eigen::VectorXd v0 = Eigen::VectorXd::Zero(n);
    if (from_teach) {
      // 示教刚化交接而来：清空速度估计环，避免示教拖动历史速度把冻结目标推离当前保持位
      forget_native_velocity();
      for (int i = 0; i < n; ++i) q0[i] = q_fallback[i];
    } else {
      for (int i = 0; i < n; ++i)
        q0[i] = es_has_last_sent_ ? es_last_sent_[i] : q_fallback[i];
      if (es_ring_count_ >= 2) {
        const size_t cap = es_ring_.size();
        const size_t newest_idx = (es_ring_head_ + cap - 1) % cap;
        const double t1 = es_ring_[newest_idx].t;
        Eigen::VectorXd q1(n), qa(n);
        for (int i = 0; i < n; ++i) q1[i] = es_ring_[newest_idx].q[i];
        double ta = t1;
        for (size_t k = 0; k < es_ring_count_; ++k) {
          const size_t idx = (es_ring_head_ + cap - 1 - k) % cap;
          ta = es_ring_[idx].t;
          for (int i = 0; i < n; ++i) qa[i] = es_ring_[idx].q[i];
          if (t1 - ta >= 0.03) break;
        }
        if (t1 - ta > 1e-3) v0 = (q1 - qa) / (t1 - ta);
      }
    }
    const double vmax = v0.cwiseAbs().maxCoeff();
    const double Tr =
        (vmax < 0.02)
            ? 0.0
            : std::min(es_cfg_active_.freeze_max_ramp_s,
                       vmax / std::max(es_cfg_active_.freeze_decel_rad_s2,
                                       1e-6));
    es_q0_ = q0;
    es_v0_ = v0;
    es_T_ramp_ = Tr;
    es_t0_ = now;
    es_q_hold_ = q0 + 0.5 * v0 * Tr;
    stream_.clear();
    st = ES_FREEZE;
    es_state_.store(ES_FREEZE);

    RtEvent ev{};
    ev.type = EV_ESTOP_FROZEN;
    ev.t = now;
    for (int i = 0; i < n; ++i) ev.v[i] = es_q_hold_[i];
    ev.v[6] = Tr;
    ev.v[7] = vmax;
    events_.push(ev);
  }

  Eigen::VectorXd q = Eigen::VectorXd::Zero(n);
  Eigen::VectorXd qd = Eigen::VectorXd::Zero(n);
  Eigen::VectorXd qdd = Eigen::VectorXd::Zero(n);
  bool have_qd = false;
  bool have_qdd = false;

  if (st == ES_FREEZE) {
    const double tau = now - es_t0_;
    if (es_T_ramp_ <= 0.0 || tau >= es_T_ramp_) {
      q = es_q_hold_;
      st = ES_HOLD;
      es_state_.store(ES_HOLD);
    } else {
      const double s = tau / es_T_ramp_;
      const double s2 = s * s;
      const double s3 = s2 * s;
      q = es_q0_ + es_v0_ * es_T_ramp_ * (s - s3 + 0.5 * s2 * s2);
      qd = es_v0_ * (1.0 - 3.0 * s2 + 2.0 * s3);
      qdd = (es_v0_ / es_T_ramp_) * (-6.0 * s + 6.0 * s2);
      have_qd = true;
      have_qdd = true;
    }
  } else if (st == ES_HOLD) {
    q = es_q_hold_;
    if (es_cfg_active_.hold_only) {
      // recovery_mode="hold_only": never wait for a retrace plan — finish
      // the e-stop holding the freeze pose (release_native_estop exits).
      es_q_end_ = es_q_hold_;
      st = ES_DONE;
      es_state_.store(ES_DONE);
      RtEvent ev{};
      ev.type = EV_ESTOP_DONE;
      ev.t = now;
      for (int i = 0; i < n; ++i) ev.v[i] = es_q_end_[i];
      events_.push(ev);
    } else if (es_plan_ready_.load(std::memory_order_acquire)) {
      if (!es_plan_ok_.load()) {
        es_state_.store(ES_FAILED);
        es_q_end_ = es_q_hold_;
      } else {
        es_state_.store(ES_RETRACE);
        es_ts_ = 0.0;
        es_scale_ = 1.0;
        es_last_tick_ = now;
      }
    }
  } else if (st == ES_RETRACE) {
    const double dt_step =
        (es_last_tick_ < 0.0)
            ? 0.0
            : std::clamp(now - es_last_tick_, 0.0, 0.02);
    es_last_tick_ = now;
    if (es_paused_.load()) {
      es_scale_ = std::max(
          0.0, es_scale_ - dt_step / std::max(es_cfg_active_.pause_ramp_s, 1e-6));
    } else {
      es_scale_ = std::min(
          1.0,
          es_scale_ + dt_step / std::max(es_cfg_active_.resume_ramp_s, 1e-6));
    }
    es_ts_ += dt_step * es_scale_;
    const int ridx = es_retrace_idx_.load(std::memory_order_acquire);
    if (ridx < 0 || es_retrace_bufs_[ridx].rows() < 1) {
      q = es_q_hold_;
      es_q_end_ = q;
      es_state_.store(ES_DONE);
    } else {
      const Eigen::MatrixXd& Q = es_retrace_bufs_[ridx];
      const double x = es_ts_ / es_cfg_active_.retrace_dt;
      const Eigen::Index i = static_cast<Eigen::Index>(x);
      if (i >= Q.rows() - 1) {
        q = Q.row(Q.rows() - 1).transpose();
        es_q_end_ = q;
        es_state_.store(ES_DONE);
        RtEvent ev{};
        ev.type = EV_ESTOP_DONE;
        ev.t = now;
        for (int j = 0; j < n; ++j) ev.v[j] = es_q_end_[j];
        events_.push(ev);
      } else {
        const double f = x - double(i);
        q = Q.row(i).transpose() + f * (Q.row(i + 1) - Q.row(i)).transpose();
        qd = ((Q.row(i + 1) - Q.row(i)).transpose() /
              es_cfg_active_.retrace_dt) *
             es_scale_;
        have_qd = true;
      }
    }
  } else {
    q = (es_q_end_.size() == n &&
         (st == ES_DONE || st == ES_FAILED))
            ? es_q_end_
            : es_q_hold_;
  }

  es_q_out_ = q;
  es_qd_out_ = have_qd ? Eigen::VectorXd(qd.cwiseMax(-1.0).cwiseMin(1.0))
                       : Eigen::VectorXd::Zero(n);
  es_qdd_out_ = have_qdd ? qdd : Eigen::VectorXd::Zero(n);

  for (int i = 0; i < n; ++i) {
    native_trace_q_[i] = es_q_out_[i];
    native_trace_qd_[i] = es_qd_out_[i];
  }
  native_trace_active_ = true;

  // _send_arm_estop: optional inertia FF, ZERO friction FF, rated kp/kd
  Eigen::VectorXd tau_extra = Eigen::VectorXd::Zero(n);
  if (cfg_.iner_on && have_qdd) {
    tau_extra = inertia_extra(es_qd_out_, es_qdd_out_, q_meas, meas_ok,
                              es_q_out_.data());
  }
  tau_extra0_ = tau_extra[0];

  const double f = fade_.load();
  if (cfg_.mode_mit) {
    double kp[6], kd[6];
    {
      double buf[6];
      uint64_t ep, src;
      bool en;
      shared_.state[CH_MIT_KP].read(buf, &ep, &en, &src);
      std::memcpy(kp, buf, sizeof(kp));
      shared_.state[CH_MIT_KD].read(buf, &ep, &en, &src);
      std::memcpy(kd, buf, sizeof(kd));
    }
    Eigen::VectorXd tau_ff = Eigen::VectorXd::Zero(n);
    if (cfg_.use_gravity_ff) {
      double qsrc[6];
      if (meas_ok)
        std::memcpy(qsrc, q_meas, sizeof(qsrc));
      else
        for (int i = 0; i < n; ++i) qsrc[i] = es_q_out_[i];
      bool ok = true;
      for (int i = 0; i < n; ++i) ok &= std::isfinite(qsrc[i]);
      if (ok) compute_gravity(qsrc, tau_ff.data());
    }
    const Eigen::VectorXd tau_tot = (tau_ff + tau_extra).eval() * f;
    if (sink_) {
      for (int i = 0; i < n; ++i) {
        sink_->send_mit(i, float(es_q_out_[i]), float(es_qd_out_[i]),
                        float(kp[i] * f), float(kd[i] * f),
                        float(tau_tot[i]));
      }
      send_count_.fetch_add(n);
    }
  } else {
    double vlim[6];
    {
      double buf[6];
      uint64_t ep, src;
      bool en_ov, en_pv;
      shared_.state[CH_VLIM].read(buf, &ep, &en_ov, &src);
      if (en_ov) {
        std::memcpy(vlim, buf, sizeof(vlim));
      } else {
        shared_.state[CH_PV_VLIM].read(buf, &ep, &en_pv, &src);
        std::memcpy(vlim, buf, sizeof(vlim));
      }
    }
    if (sink_) {
      for (int i = 0; i < n; ++i)
        sink_->send_pos_vel(i, float(es_q_out_[i]), float(vlim[i]));
      send_count_.fetch_add(n);
    }
  }

  RtEvent g{};
  g.type = EV_GRIPPER_TICK;
  g.t = now;
  g.v[0] = cfg_.dt;
  {
    const uint64_t s = grip_seq_.load(std::memory_order_relaxed) + 1;
    grip_slot_ = g;
    grip_seq_.store(s, std::memory_order_release);
  }
}

void RtLoopCore::es_maybe_swap_cfg() {
  const uint64_t s0 = es_cfg_seq_.load(std::memory_order_acquire);
  if (s0 == es_cfg_applied_seq_ || (s0 & 1)) return;
  es_cfg_active_ = es_cfg_pending_;
  if (es_cfg_seq_.load(std::memory_order_acquire) != s0) return;  // torn
  es_cfg_applied_seq_ = s0;
}

void RtLoopCore::configure_native_estop(
    const RtLoopConfig::RtEstopConfig& cfg) {
  // ES_IDLE-only (20261209-03 T1): retuning mid-freeze/retrace would corrupt
  // es_T_ramp_/es_ts_ bookkeeping; stage updates between e-stops instead.
  if (es_state_.load(std::memory_order_acquire) != ES_IDLE) {
    throw std::logic_error(
        "configure_native_estop: only allowed while estop engine is ES_IDLE");
  }
  if (!std::isfinite(cfg.freeze_decel_rad_s2) || cfg.freeze_decel_rad_s2 <= 0.0 ||
      !std::isfinite(cfg.freeze_max_ramp_s) || cfg.freeze_max_ramp_s < 0.0 ||
      !std::isfinite(cfg.pause_ramp_s) || cfg.pause_ramp_s <= 0.0 ||
      !std::isfinite(cfg.resume_ramp_s) || cfg.resume_ramp_s <= 0.0 ||
      !std::isfinite(cfg.retrace_dt) || cfg.retrace_dt <= 0.0) {
    throw std::invalid_argument(
        "configure_native_estop: non-finite or non-positive ramp params");
  }
  es_cfg_seq_.fetch_add(1, std::memory_order_relaxed);  // odd: write in progress
  es_cfg_pending_ = cfg;
  es_cfg_seq_.fetch_add(1, std::memory_order_release);  // even: committed
}

RtLoopConfig::RtEstopConfig RtLoopCore::native_estop_config() const {
  for (;;) {
    const uint64_t s0 = es_cfg_seq_.load(std::memory_order_acquire);
    if (s0 & 1) continue;  // writer mid-update (cannot happen under the GIL)
    const RtLoopConfig::RtEstopConfig c = es_cfg_pending_;
    if (es_cfg_seq_.load(std::memory_order_acquire) == s0) return c;
  }
}

}  // namespace rebot
