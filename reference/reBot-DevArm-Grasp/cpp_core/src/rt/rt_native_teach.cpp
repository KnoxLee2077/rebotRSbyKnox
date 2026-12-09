// [领域: rt] 原生零 GIL 柔顺示教锁状态机（TEACH_OFF -> SOFTEN -> ACTIVE -> STIFFEN，含 8 类安全门禁）。
#include "rt/rt_loop_core.hpp"
#include "rt/rt_detail.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace rebot {

void RtLoopCore::tl_maybe_swap_cfg() {
  // RT thread only: stage tl_cfg_pending_ -> tl_active_cfg_ while TEACH_OFF.
  if (teach_state_.load(std::memory_order_acquire) != TEACH_OFF) return;
  const uint64_t s0 = tl_cfg_seq_.load(std::memory_order_acquire);
  if (s0 == tl_cfg_applied_seq_ || (s0 & 1)) return;  // none / write in progress
  tl_active_cfg_ = tl_cfg_pending_;
  if (tl_cfg_seq_.load(std::memory_order_acquire) != s0) return;  // torn
  tl_cfg_applied_seq_ = s0;
}

void RtLoopCore::configure_native_teach(const RtTeachConfig& cfg) {
  // 20261209-03 T1: allowed while the loop is running. The cfg is staged in
  // tl_cfg_pending_ under the tl_cfg_seq_ seqlock; the RT thread swaps it
  // into tl_active_cfg_ at the next TEACH_OFF boundary (mid-session edits
  // therefore apply to the NEXT session, never torn into a live one).
  const int n = cfg_.n;
  if (cfg.n != n || cfg.hold_kp.size() != n || cfg.hold_kd.size() != n ||
      cfg.comp_kp.size() != n || cfg.comp_kd.size() != n ||
      cfg.tau_scale.size() != n) {
    throw std::invalid_argument("configure_native_teach: vector size != n");
  }
  if (!cfg.hold_kp.allFinite() || !cfg.hold_kd.allFinite() ||
      !cfg.comp_kp.allFinite() || !cfg.comp_kd.allFinite() ||
      !cfg.tau_scale.allFinite()) {
    throw std::invalid_argument("configure_native_teach: non-finite gains");
  }
  if ((cfg.joint_lo.size() != 0 && cfg.joint_lo.size() != n) ||
      (cfg.joint_hi.size() != 0 && cfg.joint_hi.size() != n)) {
    throw std::invalid_argument("configure_native_teach: limit vector size != n");
  }
  if (!std::isfinite(cfg.transition_duration) || cfg.transition_duration <= 0.0 ||
      !std::isfinite(cfg.vel_filter_tau) || cfg.vel_filter_tau <= 0.0) {
    throw std::invalid_argument("configure_native_teach: non-positive durations");
  }
  // AGENTS.md §4 red line: gravity joints (J2=1, J3=2, J5=4) cannot run kp <= 0
  for (int j : {1, 2, 4}) {
    if (j < n) {
      if (cfg.hold_kp[j] <= 0.0) {
        throw std::invalid_argument(
            "configure_native_teach: hold_kp must be > 0 on gravity joint");
      }
      if (cfg.mask[size_t(j)] && cfg.comp_kp[j] <= 0.0) {
        throw std::invalid_argument(
            "configure_native_teach: gravity joints J2/J3/J5 forbid comp_kp <= 0");
      }
    }
  }
  RtTeachConfig nc = cfg;
  if (nc.joint_lo.size() == 0) nc.joint_lo = cfg_.lo;
  if (nc.joint_hi.size() == 0) nc.joint_hi = cfg_.hi;
  tl_cfg_seq_.fetch_add(1, std::memory_order_relaxed);  // odd
  tl_cfg_pending_ = nc;
  tl_cfg_seq_.fetch_add(1, std::memory_order_release);  // even: committed
  tl_configured_.store(true, std::memory_order_release);
}

bool RtLoopCore::native_teach_begin() {
  if (!tl_configured_.load(std::memory_order_acquire) ||
      teach_state_.load() != TEACH_OFF) return false;
  tl_pend_begin_.store(true);
  return true;
}

void RtLoopCore::native_teach_stiffen() {
  const int st = teach_state_.load();
  if (st == TEACH_SOFTEN || st == TEACH_ACTIVE) {
    tl_pend_stiffen_.store(true);
  }
}

int RtLoopCore::native_teach_finish() {
  if (teach_state_.load() != TEACH_ACTIVE) return 1;
  if (tl_following_.load()) return 2;
  tl_pend_finish_.store(true);
  return 0;
}

void RtLoopCore::native_teach_abort(int code) {
  const int st = teach_state_.load();
  if (st == TEACH_SOFTEN || st == TEACH_ACTIVE) {
    tl_pend_abort_code_.store(code == 0 ? 1 : code);
  }
}

std::optional<Eigen::VectorXd> RtLoopCore::teach_q_taught() const {
  if (!tl_has_q_taught_) return std::nullopt;
  return tl_q_taught_;
}

std::optional<Eigen::VectorXd> RtLoopCore::teach_q_stiff() const {
  if (!tl_has_q_stiff_) return std::nullopt;
  return tl_q_stiff_;
}

void RtLoopCore::tick_native_teach(double now) {
  const int n = cfg_.n;
  if (!tl_configured_.load(std::memory_order_acquire) ||
      tl_active_cfg_.hold_kp.size() != n) {
    tl_pend_begin_.store(false);
    teach_state_.store(TEACH_OFF);
    teach_active_.store(false);
    return;
  }

  stream_.clear();
  if (sink_) sink_->poll_feedback();

  RtMotorState snaps[6];
  bool snap_valid[6]{};
  bool all_snaps = true;
  for (int i = 0; i < n; ++i) {
    snap_valid[i] = sink_ && sink_->get_state(i, snaps[i]);
    if (snap_valid[i] && std::isfinite(snaps[i].pos)) {
      q_meas_[i] = double(snaps[i].pos);
      v_meas_[i] = snaps[i].vel;
      tau_meas_[i] = snaps[i].torq;
      meas_ok_[i] = true;
    } else {
      meas_ok_[i] = false;
      all_snaps = false;
    }
  }
  record_q_meas(now, q_meas_, all_snaps);
  ++tl_tick_index_;

  constexpr double kPosLimRad = 3.0 * M_PI;
  constexpr float kTempWarnC = 70.0f;
  constexpr double kMaxStepRad = 10.0 * M_PI / 180.0;
  constexpr double kFrozenS = 0.15;
  constexpr double kDeepCheckTolRad = 3.0 * M_PI / 180.0;
  constexpr double kMeasSpeedMaxRadS = 45.0 * M_PI / 180.0;

  // 故障门禁优先级高于控制律（缺反馈/越界/固件状态异常/卡死冻结/大步跳变/超速/SDO失配任一触发即安全撤出）
  int fault_code = 0;
  Eigen::VectorXd q_meas_vec = Eigen::VectorXd::Zero(n);
  if (!all_snaps) {
    fault_code = 2;
  } else {
    for (int i = 0; i < n; ++i) {
      const double pos = double(snaps[i].pos);
      if (!std::isfinite(pos) || std::abs(pos) > kPosLimRad) {
        fault_code = 3;
        break;
      }
      if (snaps[i].status_code != 0) {
        fault_code = 4;
        break;
      }
      if (!std::isfinite(snaps[i].t_mos) || snaps[i].t_mos >= kTempWarnC) {
        tl_temp_warn_.store(true);
      }
      q_meas_vec[i] = pos;
    }
  }
  if (fault_code == 0) {
    if (tl_has_prev_snap_ && q_meas_vec == tl_prev_snap_q_) {
      if (tl_bit_frozen_since_ < 0.0) {
        tl_bit_frozen_since_ = now;
      } else if (now - tl_bit_frozen_since_ > kFrozenS) {
        fault_code = 5;
      }
    } else {
      tl_bit_frozen_since_ = -1.0;
    }
    tl_prev_snap_q_ = q_meas_vec;
    tl_has_prev_snap_ = true;
  }
  if (fault_code == 0 && tl_has_last_valid_) {
    const double step = (q_meas_vec - tl_last_valid_q_).cwiseAbs().maxCoeff();
    if (step > kMaxStepRad) fault_code = 6;
  }
  if (fault_code == 0 && tl_has_last_valid_ && tl_last_tick_t_ >= 0.0) {
    const double dt_meas = now - tl_last_tick_t_;
    if (dt_meas >= 0.01) {
      const double spd =
          (q_meas_vec - tl_last_valid_q_).cwiseAbs().maxCoeff() / dt_meas;
      if (spd > kMeasSpeedMaxRadS) fault_code = 7;
    }
  }
  if (fault_code == 0 && tl_active_cfg_.deep_check_period_ticks > 0 &&
      (tl_tick_index_ % tl_active_cfg_.deep_check_period_ticks) == 0) {
    const int j = (tl_tick_index_ / tl_active_cfg_.deep_check_period_ticks) % n;
    float sdo_v = 0.0f;
    if (!sink_ || !sink_->sdo_pos_f32(j, sdo_v) || !std::isfinite(sdo_v) ||
        std::abs(double(sdo_v) - q_meas_vec[j]) > kDeepCheckTolRad) {
      fault_code = 8;
    }
  }

  auto enter_stiffen = [&](int code, const Eigen::VectorXd* q_ok) {
    const int cur = teach_state_.load();
    if (cur == TEACH_STIFFEN || cur == TEACH_OFF) return;
    tl_pend_finish_.store(false);
    if (q_ok != nullptr) {
      tl_q_freeze_ = *q_ok;
    } else if (tl_has_last_valid_) {
      tl_q_freeze_ = tl_last_valid_q_;
    } else {
      tl_q_freeze_ = tl_q_hold_;
    }
    if (tl_active_cfg_.always_follow) {
      tl_q_freeze_[0] = std::clamp(
          tl_q_freeze_[0], tl_active_cfg_.joint_lo[0], tl_active_cfg_.joint_hi[0]);
    }
    tl_kp_trig_ = tl_kp_now_;
    tl_kd_trig_ = tl_kd_now_;
    tl_integral_freeze_ = tl_integral_;
    tl_t_stiffen_ = now;
    teach_state_.store(TEACH_STIFFEN);
    if (code != 0) {
      tl_abort_code_.store(code);
      RtEvent ev{};
      ev.type = EV_TEACH_EVENT;
      ev.t = now;
      ev.v[0] = 4.0;
      ev.v[1] = double(code);
      events_.push(ev);
    }
  };

  if (fault_code != 0) {
    const int cur = teach_state_.load();
    if (cur == TEACH_SOFTEN || cur == TEACH_ACTIVE) {
      enter_stiffen(fault_code, nullptr);
    }
  } else {
    tl_last_valid_q_ = q_meas_vec;
    tl_has_last_valid_ = true;
    tl_last_tick_t_ = now;

    const bool p_begin = tl_pend_begin_.exchange(false);
    const int p_abort = tl_pend_abort_code_.exchange(0);
    const bool p_stiffen = tl_pend_stiffen_.exchange(false);
    const bool p_finish = tl_pend_finish_.load();

    if (p_begin && teach_state_.load() == TEACH_OFF) {
      teach_state_.store(TEACH_SOFTEN);
      teach_active_.store(true);
      tl_t_begin_ = now;
      tl_q_hold_ = q_meas_vec;
      tl_masked_hold_ = q_meas_vec;
      tl_q_freeze_ = q_meas_vec;
      tl_kp_now_ = tl_active_cfg_.hold_kp;
      tl_kd_now_ = tl_active_cfg_.hold_kd;
      tl_kp_trig_ = tl_active_cfg_.hold_kp;
      tl_kd_trig_ = tl_active_cfg_.hold_kd;
      tl_integral_ = Eigen::VectorXd::Zero(n);
      tl_integral_freeze_ = Eigen::VectorXd::Zero(n);
      tl_q_target_ = q_meas_vec;
      if (tl_active_cfg_.always_follow) {
        tl_q_target_[0] = std::clamp(
            tl_q_target_[0], tl_active_cfg_.joint_lo[0], tl_active_cfg_.joint_hi[0]);
      }
      tl_following_.store(tl_active_cfg_.always_follow);
      tl_quiet_since_ = -1.0;
      tl_has_q_prev_ = false;
      tl_sample_t_prev_ = -1.0;
      tl_qd_filt_ = Eigen::VectorXd::Zero(n);
      tl_overspeed_since_ = -1.0;
      tl_temp_warn_.store(false);
      tl_limit_warn_.store(false);
      tl_abort_code_.store(0);
      tl_has_q_taught_ = false;
      tl_has_q_stiff_ = false;
    }

    if ((p_abort != 0 || p_stiffen) &&
        (teach_state_.load() == TEACH_SOFTEN ||
         teach_state_.load() == TEACH_ACTIVE)) {
      enter_stiffen(p_abort, &q_meas_vec);
    }

    if (p_finish) {
      if (teach_state_.load() == TEACH_ACTIVE && !tl_following_.load()) {
        tl_pend_finish_.store(false);
        tl_q_taught_ = q_meas_vec;
        tl_has_q_taught_ = true;
        RtEvent ev{};
        ev.type = EV_TEACH_EVENT;
        ev.t = now;
        ev.v[0] = 3.0;
        for (int i = 0; i < n; ++i) ev.v[1 + i] = q_meas_vec[i];
        events_.push(ev);
        enter_stiffen(0, &q_meas_vec);
      } else if (teach_state_.load() == TEACH_OFF) {
        tl_pend_finish_.store(false);
      }
    }
  }

  auto smoothstep = [](double elapsed, double dur) {
    const double r = std::clamp(elapsed / std::max(dur, 1e-6), 0.0, 1.0);
    return r * r * (3.0 - 2.0 * r);
  };

  const int st = teach_state_.load();
  Eigen::VectorXd q_cmd = Eigen::VectorXd::Zero(n);
  Eigen::VectorXd kp_cmd = tl_active_cfg_.hold_kp;
  Eigen::VectorXd kd_cmd = tl_active_cfg_.hold_kd;
  Eigen::VectorXd tau_cmd = Eigen::VectorXd::Zero(n);
  bool send_frame = true;

  if (st == TEACH_OFF) {
    send_frame = false;
    q_cmd = tl_has_last_valid_ ? tl_last_valid_q_ : tl_q_freeze_;
  } else if (st == TEACH_STIFFEN) {
    const double blend = smoothstep(now - tl_t_stiffen_, tl_active_cfg_.transition_duration);
    kp_cmd = tl_kp_trig_ + blend * (tl_active_cfg_.hold_kp - tl_kp_trig_);
    kd_cmd = tl_kd_trig_ + blend * (tl_active_cfg_.hold_kd - tl_kd_trig_);
    const Eigen::VectorXd& q_tau = (fault_code == 0) ? q_meas_vec : tl_q_freeze_;
    const Eigen::VectorXd g_raw = planner_.gravity(q_tau);
    tau_cmd = g_raw.array() *
              (1.0 + (1.0 - blend) * (tl_active_cfg_.tau_scale.array() - 1.0));
    tau_cmd += tl_integral_freeze_ * (1.0 - blend);
    q_cmd = tl_q_freeze_;
    if (blend >= 1.0) {
      teach_state_.store(TEACH_OFF);
      teach_active_.store(false);
      shared_.consume();
      shared_.publish(CH_Q_TARGET, tl_q_freeze_.data());
      double zeros[6] = {};
      shared_.publish(CH_QD_TARGET, zeros);
      tl_q_stiff_ = (fault_code == 0)
                        ? q_meas_vec
                        : (tl_has_last_valid_ ? tl_last_valid_q_ : tl_q_freeze_);
      tl_has_q_stiff_ = true;
      RtEvent ev{};
      ev.type = EV_TEACH_EVENT;
      ev.t = now;
      ev.v[0] = 2.0;
      for (int i = 0; i < n; ++i) ev.v[1 + i] = tl_q_freeze_[i];
      events_.push(ev);
    }
  } else if (fault_code != 0) {
    // Fallback hold when invalid feedback occurs without active transition
    q_cmd = tl_q_freeze_;
  } else {
    // Velocity estimation (exact port of TeachLock._estimate_joint_velocity)
    double sample_dt = cfg_.dt;
    if (!tl_has_q_prev_ || tl_sample_t_prev_ < 0.0) {
      tl_q_prev_ = q_meas_vec;
      tl_sample_t_prev_ = now;
      tl_qd_filt_.setZero();
      tl_has_q_prev_ = true;
    } else {
      sample_dt = now - tl_sample_t_prev_;
      const Eigen::VectorXd q_prev = tl_q_prev_;
      tl_q_prev_ = q_meas_vec;
      tl_sample_t_prev_ = now;
      if (sample_dt <= 0.0 || sample_dt > tl_active_cfg_.max_valid_sample_dt) {
        tl_qd_filt_.setZero();
        sample_dt = cfg_.dt;
      } else {
        const Eigen::VectorXd qd_raw = (q_meas_vec - q_prev) / sample_dt;
        const double alpha =
            1.0 - std::exp(-sample_dt / std::max(tl_active_cfg_.vel_filter_tau, 1e-6));
        tl_qd_filt_ += alpha * (qd_raw - tl_qd_filt_);
      }
    }

    auto check_active_guardrails = [&]() -> int {
      const double vmax = tl_qd_filt_.cwiseAbs().maxCoeff();
      if (vmax > tl_active_cfg_.overspeed_rad_s) {
        if (tl_overspeed_since_ < 0.0) {
          tl_overspeed_since_ = now;
        } else if (now - tl_overspeed_since_ >= tl_active_cfg_.overspeed_sustain_s) {
          return 9;
        }
      } else {
        tl_overspeed_since_ = -1.0;
      }
      constexpr double kNearLimRad = 5.0 * M_PI / 180.0;
      bool near_lim = false;
      for (int i = 0; i < n; ++i) {
        if (q_meas_vec[i] - tl_active_cfg_.joint_lo[i] < kNearLimRad ||
            tl_active_cfg_.joint_hi[i] - q_meas_vec[i] < kNearLimRad) {
          near_lim = true;
          break;
        }
      }
      tl_limit_warn_.store(near_lim);
      return 0;
    };

    if (st == TEACH_SOFTEN) {
      const double blend =
          smoothstep(std::max(0.0, now - tl_t_begin_), tl_active_cfg_.transition_duration);
      for (int i = 0; i < n; ++i) {
        const bool m = tl_active_cfg_.mask[size_t(i)];
        kp_cmd[i] = m ? (tl_active_cfg_.hold_kp[i] +
                         blend * (tl_active_cfg_.comp_kp[i] - tl_active_cfg_.hold_kp[i]))
                      : tl_active_cfg_.hold_kp[i];
        kd_cmd[i] = m ? (tl_active_cfg_.hold_kd[i] +
                         blend * (tl_active_cfg_.comp_kd[i] - tl_active_cfg_.hold_kd[i]))
                      : tl_active_cfg_.hold_kd[i];
        q_cmd[i] =
            m ? (tl_q_hold_[i] + blend * (q_meas_vec[i] - tl_q_hold_[i]))
              : tl_q_hold_[i];
      }
      const Eigen::VectorXd g_raw = planner_.gravity(q_meas_vec);
      tau_cmd =
          g_raw.array() * (1.0 + blend * (tl_active_cfg_.tau_scale.array() - 1.0));
      tl_q_target_ = q_meas_vec;
      if (tl_active_cfg_.always_follow) {
        tl_q_target_[0] = std::clamp(
            tl_q_target_[0], tl_active_cfg_.joint_lo[0], tl_active_cfg_.joint_hi[0]);
        q_cmd[0] =
            std::clamp(q_cmd[0], tl_active_cfg_.joint_lo[0], tl_active_cfg_.joint_hi[0]);
      }
      tl_integral_.setZero();
      tl_following_.store(tl_active_cfg_.always_follow);
      tl_quiet_since_ = -1.0;
      if (blend >= 1.0) {
        teach_state_.store(TEACH_ACTIVE);
        RtEvent ev{};
        ev.type = EV_TEACH_EVENT;
        ev.t = now;
        ev.v[0] = 1.0;
        events_.push(ev);
      }
      const int g_code = check_active_guardrails();
      if (g_code != 0) enter_stiffen(g_code, &q_meas_vec);
    } else {
      // TEACH_ACTIVE
      const auto [lin_spd, ang_spd] = planner_.eeSpeed(q_meas_vec, tl_qd_filt_);
      bool following = tl_following_.load();
      if (tl_active_cfg_.always_follow) {
        following = true;
        tl_quiet_since_ = -1.0;
        tl_q_target_ = q_meas_vec;
        tl_q_target_[0] = std::clamp(
            tl_q_target_[0], tl_active_cfg_.joint_lo[0], tl_active_cfg_.joint_hi[0]);
        tl_integral_.setZero();
      } else {
        const bool release =
            (lin_spd > tl_active_cfg_.lin_release || ang_spd > tl_active_cfg_.ang_release);
        const bool quiet =
            (lin_spd < tl_active_cfg_.lin_lock && ang_spd < tl_active_cfg_.ang_lock);
        if (!following && release) {
          following = true;
          tl_quiet_since_ = -1.0;
          tl_q_target_ = q_meas_vec;
          tl_integral_.setZero();
        }
        if (following) {
          tl_q_target_ = q_meas_vec;
          tl_integral_.setZero();
          if (quiet) {
            if (tl_quiet_since_ < 0.0) {
              tl_quiet_since_ = now;
            } else if (now - tl_quiet_since_ >= tl_active_cfg_.lock_settle_s) {
              following = false;
              tl_quiet_since_ = -1.0;
              tl_q_target_ = q_meas_vec;
            }
          } else {
            tl_quiet_since_ = -1.0;
          }
        }
      }
      tl_following_.store(following);

      for (int i = 0; i < n; ++i) {
        const bool m = tl_active_cfg_.mask[size_t(i)];
        kp_cmd[i] = m ? tl_active_cfg_.comp_kp[i] : tl_active_cfg_.hold_kp[i];
        kd_cmd[i] = m ? tl_active_cfg_.comp_kd[i] : tl_active_cfg_.hold_kd[i];
        q_cmd[i] = m ? tl_q_target_[i] : tl_masked_hold_[i];
      }
      const Eigen::VectorXd g_raw = planner_.gravity(q_meas_vec);
      tau_cmd = g_raw.array() * tl_active_cfg_.tau_scale.array();
      if (!following) {
        const double int_dt =
            std::clamp(sample_dt, 0.0, tl_active_cfg_.integral_clamp_dt);
        tl_integral_ += tl_active_cfg_.ki * (tl_q_target_ - q_meas_vec) * int_dt;
        tl_integral_ = tl_integral_.cwiseMax(-tl_active_cfg_.integral_limit)
                           .cwiseMin(tl_active_cfg_.integral_limit);
      }
      tau_cmd += tl_integral_;
      const int g_code = check_active_guardrails();
      if (g_code != 0) enter_stiffen(g_code, &q_meas_vec);
    }
  }

  tl_kp_now_ = kp_cmd;
  tl_kd_now_ = kd_cmd;
  tl_last_cmd_ = q_cmd;
  for (int i = 0; i < n; ++i) {
    native_trace_q_[i] = q_cmd[i];
    native_trace_qd_[i] = 0.0;
  }
  native_trace_active_ = true;

  if (send_frame && sink_) {
    for (int i = 0; i < n; ++i) {
      sink_->send_mit(i, float(q_cmd[i]), 0.0f, float(kp_cmd[i]),
                      float(kd_cmd[i]), float(tau_cmd[i]));
    }
    send_count_.fetch_add(n);
  }

  if (!estop_latched_.load() && all_snaps && fault_code == 0) {
    push_es_ring(now, q_meas_vec.data());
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

}  // namespace rebot
