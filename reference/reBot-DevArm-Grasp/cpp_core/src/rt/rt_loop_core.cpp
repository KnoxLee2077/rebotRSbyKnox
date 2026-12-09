// [领域: rt] 500 Hz 实时主环核心调度、前馈/摩擦/惯性计算及限位失控监测实现。
// RtLoopCore implementation (task book 20261124-01 T6).
// Every normal-branch tick is a line-by-line port of
// grasp_driver._loop_cb_impl + _send_arm_frame + _j1_friction_extra +
// _compute_inertia_extra + _monitor_tick + SetpointStream.tick +
// deadline_control_loop. See rt_loop_core.hpp for the rules.
#include "rt/rt_loop_core.hpp"
#include "teleop/teleop_core.hpp"
#include "rt/rt_detail.hpp"
#include <sched.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstring>
#include <ctime>
#include <limits>
#include <stdexcept>
#include <unordered_map>

#include <pybind11/eigen.h>
#include <pybind11/stl.h>

namespace py = pybind11;

namespace rebot {

// ===========================================================================
// RtLoopCore
// ===========================================================================
RtLoopCore::RtLoopCore(const std::string& urdf_path,
                       const std::string& ee_frame, int n_ctrl,
                       const RtLoopConfig& cfg)
    : cfg_(cfg),
      urdf_path_(urdf_path),
      ee_frame_(ee_frame),
      planner_(urdf_path, ee_frame, n_ctrl, IkParams{}, 0.0) {
  if (cfg_.lo.size() != cfg_.n || cfg_.hi.size() != cfg_.n)
    throw std::runtime_error("RtLoopCore: lo/hi limit vectors must be n");
  if (cfg_.iner_tau_clip.size() != cfg_.n)
    throw std::runtime_error("RtLoopCore: iner_tau_clip must be n");
  mon_viol0_ = Eigen::VectorXd::Zero(cfg_.n);
  const int n = cfg_.n;
  es_q0_ = Eigen::VectorXd::Zero(n);
  es_v0_ = Eigen::VectorXd::Zero(n);
  es_q_hold_ = Eigen::VectorXd::Zero(n);
  es_q_end_ = Eigen::VectorXd::Zero(n);
  es_q_out_ = Eigen::VectorXd::Zero(n);
  es_qd_out_ = Eigen::VectorXd::Zero(n);
  es_qdd_out_ = Eigen::VectorXd::Zero(n);
  tl_q_hold_ = Eigen::VectorXd::Zero(n);
  tl_masked_hold_ = Eigen::VectorXd::Zero(n);
  tl_q_freeze_ = Eigen::VectorXd::Zero(n);
  tl_kp_trig_ = Eigen::VectorXd::Zero(n);
  tl_kd_trig_ = Eigen::VectorXd::Zero(n);
  tl_kp_now_ = Eigen::VectorXd::Zero(n);
  tl_kd_now_ = Eigen::VectorXd::Zero(n);
  tl_integral_freeze_ = Eigen::VectorXd::Zero(n);
  tl_integral_ = Eigen::VectorXd::Zero(n);
  tl_q_target_ = Eigen::VectorXd::Zero(n);
  tl_last_valid_q_ = Eigen::VectorXd::Zero(n);
  tl_prev_snap_q_ = Eigen::VectorXd::Zero(n);
  tl_q_prev_ = Eigen::VectorXd::Zero(n);
  tl_qd_filt_ = Eigen::VectorXd::Zero(n);
  tl_q_taught_ = Eigen::VectorXd::Zero(n);
  tl_q_stiff_ = Eigen::VectorXd::Zero(n);
  tl_last_cmd_ = Eigen::VectorXd::Zero(n);
  es_cfg_active_ = cfg_.estop;
  es_cfg_pending_ = cfg_.estop;
}

RtLoopCore::~RtLoopCore() {
  py::gil_scoped_acquire g;
  owned_cb_ = py::object();
  gripper_cb_ = py::object();
}

void RtLoopCore::notify_estop() {
  fade_.store(1.0);
  estop_active_.store(true);
  estop_latched_.store(true);
  if (cfg_.native_owned_branch) on_native_estop_triggered();
  if (auto* c = teleop_core_ptr_.load(std::memory_order_acquire))
    c->requestEstop();
}


void RtLoopCore::teleop_validate_config(
    const TeleopCoreConfig& cfg, const std::string& urdf_path,
    const std::string& ee_frame,
    const std::vector<std::string>& package_dirs) {
  TeleopCore::validateCollisionSetup(cfg, urdf_path, ee_frame, package_dirs);
}

void RtLoopCore::teleop_configure(
    const TeleopCoreConfig& cfg,
    const std::vector<std::string>& package_dirs) {
  if (teleop_core_owner_)
    throw std::logic_error("RtLoopCore teleop core is already configured");
  auto core = std::make_unique<TeleopCore>(cfg, planner_, urdf_path_, ee_frame_,
                                           package_dirs);
  TeleopCore* raw = core.get();
  teleop_core_owner_ = std::move(core);
  teleop_core_ptr_.store(raw, std::memory_order_release);
  teleop_enabled_.store(false, std::memory_order_release);
}

bool RtLoopCore::teleop_owning() const {
  if (TeleopCore* c = teleop_core_ptr_.load(std::memory_order_acquire)) {
    return c->isOwningCommand();
  }
  return false;
}

void RtLoopCore::teleop_set_enabled(bool enabled) {
  if (!enabled) {
    // Clear any stale or queued RtStream trajectory and sync last teleop qCmd
    // to CH_Q_TARGET BEFORE releasing command ownership ONLY when TeleopCore
    // has actually initialized a valid command (arm_applied_ && !DISARMED).
    // If arm() was cancelled before tick500Hz processed CMD_ARM, never publish
    // TeleopCore's zero-initialized q_cmd_ onto CH_Q_TARGET (AGENTS §4).
    stream_.clear();
    if (TeleopCore* c = teleop_core_ptr_.load(std::memory_order_acquire)) {
      if (c->isOwningCommand()) {
        if (c->hasValidCmd() && c->state() != TELEOP_DISARMED) {
          Vec6d qc = c->qCmd();
          if (qc.allFinite()) {
            shared_.publish(CH_Q_TARGET, qc.data());
            double z[6]{};
            shared_.publish(CH_QD_TARGET, z);
          }
        } else if (!c->hasValidCmd()) {
          c->cancelUnappliedArm();
        }
      }
    }
  }
  teleop_enabled_.store(enabled, std::memory_order_release);
}

void RtLoopCore::teleop_push_leader_sample(
    const std::array<double, 7>& raw_deg, double t_mono, bool ok,
    int err_code) {
  TeleopCore* c = teleop_core_ptr_.load(std::memory_order_acquire);
  if (!c) throw std::logic_error("teleop core is not configured");
  c->pushLeaderSample(raw_deg, t_mono, ok, err_code);
}

void RtLoopCore::teleop_push_joint_target(const Eigen::VectorXd& q_goal,
                                          const Eigen::VectorXd& qd_goal,
                                          double t_mono, bool ok) {
  TeleopCore* c = teleop_core_ptr_.load(std::memory_order_acquire);
  if (!c) throw std::logic_error("teleop core is not configured");
  Vec6d q = Vec6d::Zero(), qd = Vec6d::Zero();
  for (int i = 0; i < 6; ++i) {
    if (i < q_goal.size()) q[i] = q_goal[i];
    if (i < qd_goal.size()) qd[i] = qd_goal[i];
  }
  c->pushJointTarget(q, qd, t_mono, ok);
}

void RtLoopCore::teleop_arm() { if (auto* c = teleop_core_ptr_.load()) c->requestArm(); }
void RtLoopCore::teleop_arm_with_seed(const Vec6d& q0) {
  if (auto* c = teleop_core_ptr_.load()) c->requestArmWithSeed(q0);
}
void RtLoopCore::teleop_start_align() { if (auto* c = teleop_core_ptr_.load()) c->requestStartAlign(); }
void RtLoopCore::teleop_cancel_align() { if (auto* c = teleop_core_ptr_.load()) c->requestCancelAlign(); }
void RtLoopCore::teleop_freeze() { if (auto* c = teleop_core_ptr_.load()) c->requestFreeze(); }
void RtLoopCore::teleop_disarm() { if (auto* c = teleop_core_ptr_.load()) c->requestDisarm(); }
void RtLoopCore::teleop_clear_estop() { if (auto* c = teleop_core_ptr_.load()) c->requestClearEstop(); }
void RtLoopCore::teleop_estop() { if (auto* c = teleop_core_ptr_.load()) c->requestEstop(); }
void RtLoopCore::teleop_set_precision(bool enabled) { if (auto* c = teleop_core_ptr_.load()) c->requestPrecision(enabled); }
void RtLoopCore::teleop_set_clutch(bool engaged) { if (auto* c = teleop_core_ptr_.load()) c->requestClutch(engaged); }
void RtLoopCore::teleop_engage_relative() { if (auto* c = teleop_core_ptr_.load()) c->requestEngageRelative(); }

BridgeStepResult RtLoopCore::teleop_step_bridge_pure(
    const std::array<double, 7>& leader_deg, const Eigen::VectorXd& q_follower,
    double now) {
  TeleopCore* c = teleop_core_ptr_.load(std::memory_order_acquire);
  if (!c) throw std::logic_error("teleop core is not configured");
  Vec6d q = Vec6d::Zero();
  for (int i = 0; i < 6 && i < q_follower.size(); ++i) q[i] = q_follower[i];
  return c->stepBridgePure(leader_deg, q, now);
}

void RtLoopCore::teleop_publish_snapshot(const BridgeStepResult& out,
                                         const double q_meas[6], bool meas_ok) {
  TeleopSnapshotSlot tmp;
  TeleopCore* c = teleop_core_ptr_.load(std::memory_order_acquire);
  if (!c) return;
  tmp.state = out.state;
  tmp.violations = out.violations;
  for (int i = 0; i < 6; ++i) {
    tmp.q_cmd[i] = out.q_cmd[i];
    tmp.qd_cmd[i] = c->qdCmd()[i];
    tmp.qdd_cmd[i] = c->qddCmd()[i];
    tmp.q_meas[i] = meas_ok ? q_meas[i] : std::numeric_limits<double>::quiet_NaN();
  }
  tmp.grip_target = out.grip_rad;
  tmp.leader_t_mono = c->leaderTmono();
  tmp.align_err_deg = out.align_err_deg;
  tmp.recording_allowed = out.recording_allowed;
  tmp.precision = c->precisionMode();
  tmp.align_active = c->alignActive();
  tmp.reason_code = out.reason_code;
  tmp.clutch_braking = c->clutchBraking();
  tmp.clutch_engaged = c->clutchEngaged();
  tmp.clutch_offset_active = c->clutchOffsetActive();
  const Vec6d coff = c->clutchOffset();
  for (int i = 0; i < 6; ++i) tmp.clutch_offset_rad[i] = coff[i];
  tmp.clutch_pause_start_t = c->clutchPauseStartT();
  teleop_snap_.seq.fetch_add(1, std::memory_order_acq_rel);
  teleop_snap_.state = tmp.state;
  teleop_snap_.violations = tmp.violations;
  for (int i = 0; i < 6; ++i) {
    teleop_snap_.q_cmd[i] = tmp.q_cmd[i];
    teleop_snap_.qd_cmd[i] = tmp.qd_cmd[i];
    teleop_snap_.qdd_cmd[i] = tmp.qdd_cmd[i];
    teleop_snap_.q_meas[i] = tmp.q_meas[i];
  }
  teleop_snap_.grip_target = tmp.grip_target;
  teleop_snap_.leader_t_mono = tmp.leader_t_mono;
  teleop_snap_.align_err_deg = tmp.align_err_deg;
  teleop_snap_.recording_allowed = tmp.recording_allowed;
  teleop_snap_.precision = tmp.precision;
  teleop_snap_.align_active = tmp.align_active;
  teleop_snap_.reason_code = tmp.reason_code;
  teleop_snap_.clutch_braking = tmp.clutch_braking;
  teleop_snap_.clutch_engaged = tmp.clutch_engaged;
  teleop_snap_.clutch_offset_active = tmp.clutch_offset_active;
  for (int i = 0; i < 6; ++i) teleop_snap_.clutch_offset_rad[i] = tmp.clutch_offset_rad[i];
  teleop_snap_.clutch_pause_start_t = tmp.clutch_pause_start_t;
  teleop_snap_.seq.fetch_add(1, std::memory_order_release);
}

bool RtLoopCore::teleop_snapshot(TeleopSnapshotSlot& out) const {
  for (uint32_t spins = 0;; ++spins) {
    const uint64_t s0 = teleop_snap_.seq.load(std::memory_order_acquire);
    if (s0 & 1) {
      if (spins > (1u << 16)) return false;
      continue;
    }
    out.state = teleop_snap_.state;
    out.violations = teleop_snap_.violations;
    for (int i = 0; i < 6; ++i) {
      out.q_cmd[i] = teleop_snap_.q_cmd[i];
      out.qd_cmd[i] = teleop_snap_.qd_cmd[i];
      out.qdd_cmd[i] = teleop_snap_.qdd_cmd[i];
      out.q_meas[i] = teleop_snap_.q_meas[i];
    }
    out.grip_target = teleop_snap_.grip_target;
    out.leader_t_mono = teleop_snap_.leader_t_mono;
    out.align_err_deg = teleop_snap_.align_err_deg;
    out.recording_allowed = teleop_snap_.recording_allowed;
    out.precision = teleop_snap_.precision;
    out.align_active = teleop_snap_.align_active;
    out.reason_code = teleop_snap_.reason_code;
    out.clutch_braking = teleop_snap_.clutch_braking;
    out.clutch_engaged = teleop_snap_.clutch_engaged;
    out.clutch_offset_active = teleop_snap_.clutch_offset_active;
    for (int i = 0; i < 6; ++i) out.clutch_offset_rad[i] = teleop_snap_.clutch_offset_rad[i];
    out.clutch_pause_start_t = teleop_snap_.clutch_pause_start_t;
    if (teleop_snap_.seq.load(std::memory_order_acquire) == s0) return true;
    if (spins > (1u << 12)) std::this_thread::yield();
  }
}

void RtLoopCore::add_payload(const std::string& parent_joint, double mass_kg,
                             const Eigen::Vector3d& com,
                             const Eigen::Vector3d& box_m) {
  if (running_.load())
    throw std::logic_error("RtLoopCore: add_payload while control loop is running");
  planner_.addPayload(parent_joint, mass_kg, com, box_m);
}

void RtLoopCore::mon_fire_push(int joint, double viol_deg, double meas_deg,
                               double err_deg, int kind, double t) {
  // Restore rated kp/kd/tau immediately on monitor-triggered e-stop.
  fade_.store(1.0);
  RtEvent e{};
  e.type = EV_MONITOR_FIRE;
  e.t = t;
  e.v[0] = double(joint);
  e.v[1] = viol_deg;
  e.v[2] = meas_deg;
  e.v[3] = err_deg;
  e.v[4] = double(kind);
  events_.push(e);
  // Same-tick native e-stop: latch + freeze begin this tick instead of
  // waiting for the python bridge to pop EV_MONITOR_FIRE and call
  // es.trigger() -> rt.notify_estop() (20261209-03 T1). The event is still
  // pushed so the bridge logs/plans the recovery; the second notify_estop
  // the bridge issues is idempotent (latched/fade already set).
  if (cfg_.native_owned_branch) notify_estop();
}

void RtLoopCore::record_q_meas(double now, const double q_meas[6],
                               bool meas_ok) {
  const uint64_t head = q_hist_head_.load(std::memory_order_relaxed);
  QHistSlot& s = q_hist_[head % kQHistCap];
  bool finite = meas_ok;
  double qv[6];
  for (int i = 0; i < 6; ++i) {
    finite = finite && std::isfinite(q_meas[i]);
    qv[i] = meas_ok ? q_meas[i] : std::numeric_limits<double>::quiet_NaN();
  }
  s.seq.fetch_add(1, std::memory_order_acq_rel);  // odd: write in progress
  s.t_mono = now;
  for (int i = 0; i < 6; ++i) s.q[i] = qv[i];
  s.valid = meas_ok && finite;
  s.seq.fetch_add(1, std::memory_order_release);  // even: committed
  q_hist_head_.store(head + 1, std::memory_order_release);
}

static bool read_qhist_slot(const RtLoopCore::QHistSlot& s, double& t,
                            double q[6], bool& valid) {
  for (uint32_t spins = 0;; ++spins) {
    const uint64_t s0 = s.seq.load(std::memory_order_acquire);
    if (s0 & 1) {
      if (spins > (1u << 20)) return false;
      continue;
    }
    t = s.t_mono;
    for (int i = 0; i < 6; ++i) q[i] = s.q[i];
    valid = s.valid;
    if (s.seq.load(std::memory_order_acquire) == s0) return true;
    if (spins > (1u << 16)) std::this_thread::yield();
  }
}

bool RtLoopCore::lookup_q_meas(double t_mono, Eigen::VectorXd& q_out) const {
  if (!std::isfinite(t_mono)) return false;
  const uint64_t head = q_hist_head_.load(std::memory_order_acquire);
  const size_t count = size_t(std::min<uint64_t>(head, uint64_t(kQHistCap)));
  if (count == 0) return false;
  const size_t oldest = size_t((head - count) % kQHistCap);

  auto read_logical = [&](size_t k, double& t, double q[6],
                          bool& valid) -> bool {
    const size_t idx = (oldest + k) % kQHistCap;
    return read_qhist_slot(q_hist_[idx], t, q, valid);
  };

  // Timestamps are appended monotonically, so the logical ring order is
  // binary-searchable. lower_bound finds the first frame at or after the
  // query; exact hits are measurements, otherwise the neighbouring frames
  // must bracket the query without extrapolation.
  size_t lo = 0, hi = count;
  double qt[6];
  bool qv = false;
  while (lo < hi) {
    const size_t mid = (lo + hi) / 2;
    double tm = 0.0;
    if (!read_logical(mid, tm, qt, qv)) return false;
    if (tm < t_mono)
      lo = mid + 1;
    else
      hi = mid;
  }
  if (lo >= count) return false;  // newer than the newest frame
  double t1 = 0.0;
  double q1[6];
  bool v1 = false;
  if (!read_logical(lo, t1, q1, v1)) return false;

  q_out.resize(6);
  if (t1 == t_mono) {
    if (!v1) return false;
    for (int i = 0; i < 6; ++i) {
      if (!std::isfinite(q1[i])) return false;
      q_out[i] = q1[i];
    }
    return true;
  }
  if (lo == 0) return false;  // older than the oldest retained frame

  double t0 = 0.0;
  double q0[6];
  bool v0 = false;
  if (!read_logical(lo - 1, t0, q0, v0)) return false;
  if (!v0 || !v1) return false;
  const double span = t1 - t0;
  if (!(span > 0.0) || span > 0.020 + 1e-9) return false;
  const double a = (t_mono - t0) / span;
  for (int i = 0; i < 6; ++i) {
    if (!std::isfinite(q0[i]) || !std::isfinite(q1[i])) return false;
    q_out[i] = q0[i] + a * (q1[i] - q0[i]);
  }
  return true;
}

void RtLoopCore::compute_gravity(const double* q_src, double* tau_out) {
  Eigen::VectorXd q = Eigen::Map<const Eigen::VectorXd>(q_src, cfg_.n);
  Eigen::VectorXd g = planner_.gravity(q);  // returns head(n_ctrl_)
  for (int i = 0; i < cfg_.n; ++i) tau_out[i] = g[i];
}

double RtLoopCore::axis_friction(int j, double now,
                                 const RtStream::Desc& sd, double qd_cmd,
                                 double q_cmd_j, const double q_meas[6],
                                 bool meas_ok, bool* latched) {
  // grasp_driver._j1_friction_extra generalised per axis (20261124-04 T2):
  // same stream-active/qd!=0 gates, same measured-ahead-of-command latch,
  // plus the tail-window linear fade. latch_fade_s == 0.0 with
  // latch_min_prog == 0.5 reproduces the original single-tick hard cut.
  *latched = false;
  const RtLoopConfig::RtAxisFriction& ax = cfg_.fric_axes[j];
  if (!cfg_.fric_on || !ax.enabled || sd.buf < 0 || qd_cmd == 0.0)
    return 0.0;
  double w = 1.0;
  if (ax.overshoot_rad > 0.0) {
    if (fric_latched_gen_[j] == int64_t(sd.gen)) {
      // latched earlier this gen: hard cut (fade<=0) or linear fade-out
      // that started at full weight when the latch fired.
      w = ax.latch_fade_s <= 0.0
              ? 0.0
              : std::clamp(1.0 - (now - fric_latch_t0_[j]) /
                                   ax.latch_fade_s,
                           0.0, 1.0);
      if (w <= 0.0) {
        *latched = true;
        return 0.0;
      }
    } else {
      const double prog = stream_.index(now) /
                          double(std::max(sd.n_rows - 1, 1));
      if (prog >= ax.latch_min_prog) {
        if (!meas_ok) {
          // feedback lost: no latch, no synthesised pose — keep FF as-is.
        } else {
          const double lag_rad =
              (q_cmd_j - q_meas[j]) * (qd_cmd > 0.0 ? 1.0 : -1.0);
          if (lag_rad < -ax.overshoot_rad) {
            fric_latched_gen_[j] = int64_t(sd.gen);
            fric_latch_t0_[j] = now;
            w = ax.latch_fade_s <= 0.0 ? 0.0 : 1.0;
            if (w <= 0.0) {
              *latched = true;
              return 0.0;
            }
          }
        }
      }
    }
  }
  const double fc = qd_cmd > 0.0 ? ax.fc_pos : ax.fc_neg;
  double raw = ax.scale * fc * std::tanh(qd_cmd / ax.vs);
  raw = std::clamp(raw, -ax.fs, ax.fs);
  return raw * w;
}

Eigen::VectorXd RtLoopCore::inertia_extra(const Eigen::VectorXd& qd_cmd,
                                          const Eigen::VectorXd& a_cmd,
                                          const double q_meas[6],
                                          bool meas_ok,
                                          const double q_cmd[6]) {
  const int n = cfg_.n;
  Eigen::VectorXd out = Eigen::VectorXd::Zero(n);
  if (!cfg_.iner_on || a_cmd.size() < n || !a_cmd.allFinite() ||
      a_cmd.cwiseAbs().maxCoeff() < 1e-6)
    return out;
  Eigen::VectorXd q_ref(n);
  if (meas_ok) {
    for (int i = 0; i < n; ++i) q_ref[i] = q_meas[i];
  } else {
    for (int i = 0; i < n; ++i) q_ref[i] = q_cmd[i];
    if (!q_ref.allFinite()) return out;
  }
  const double v_clip =
      (std::isfinite(cfg_.vel_ff_max) && cfg_.vel_ff_max > 0.0)
          ? cfg_.vel_ff_max
          : 1.5;
  Eigen::VectorXd v = Eigen::VectorXd::Zero(n);
  if (qd_cmd.size() >= n && qd_cmd.allFinite())
    v = qd_cmd.head(n).cwiseMax(-v_clip).cwiseMin(v_clip);
  Eigen::VectorXd a_c =
      a_cmd.cwiseMax(-cfg_.iner_acc_clip).cwiseMin(cfg_.iner_acc_clip);
  Eigen::VectorXd tau = planner_.rnea(q_ref, v, a_c) - planner_.gravity(q_ref);
  tau *= cfg_.iner_scale;
  for (int i = 0; i < n; ++i)
    out[i] = std::clamp(tau[i], -cfg_.iner_tau_clip[i], cfg_.iner_tau_clip[i]);
  return out;
}

void RtLoopCore::monitor_tick(double now, const RtStream::Desc& sd,
                              const double q_meas[6], bool meas_ok) {
  // grasp_driver._monitor_tick — deliberately tolerant, one shot per gen.
  if (!estop_attached_.load() || !cfg_.mon_enabled ||
      estop_latched_.load()) {
    mon_bad_since_ = -1.0;
    return;
  }
  if (sd.buf >= 0) {
    mon_active_until_ = now + cfg_.mon_active_tail_s;
  } else if (now > mon_active_until_) {
    mon_bad_since_ = -1.0;
    return;
  }
  if (!meas_ok) return;  // 缺失反馈保持“未知”，绝不将 0.0 作为实测位姿参与限位/追踪判断（AGENTS §4）

  Eigen::VectorXd qm = Eigen::Map<const Eigen::VectorXd>(q_meas, cfg_.n);
  Eigen::VectorXd viol =
      ((cfg_.lo - qm).cwiseMax(qm - cfg_.hi)).cwiseMax(0.0);
  if (int64_t(sd.gen) != mon_gen_) {
    mon_gen_ = int64_t(sd.gen);
    mon_viol0_ = viol;
    mon_have_done_ = false;
    mon_bad_since_ = -1.0;
  }
  if ((mon_have_done_ && mon_done_gen_ == mon_gen_) || mon_fired_) return;

  double qc_buf[6];
  {
    uint64_t ep, src;
    bool en;
    if (!shared_.state[CH_Q_TARGET].read(qc_buf, &ep, &en, &src)) return;
  }
  Eigen::VectorXd qc = Eigen::Map<const Eigen::VectorXd>(qc_buf, cfg_.n);
  Eigen::VectorXd vc =
      ((cfg_.lo - qc).cwiseMax(qc - cfg_.hi)).cwiseMax(0.0);
  Eigen::VectorXd err = (qc - qm).cwiseAbs();
  const double two = 2.0 * M_PI / 180.0;
  bool any_runaway = false;
  int j_run = -1;
  double v_run = -1.0;
  for (int i = 0; i < cfg_.n; ++i) {
    if (viol[i] > cfg_.mon_limit_overshoot_rad &&
        viol[i] > mon_viol0_[i] + two && viol[i] > vc[i] + two &&
        viol[i] > v_run) {
      any_runaway = true;
      j_run = i;
      v_run = viol[i];
    }
  }
  const double max_err = err.maxCoeff();
  if (any_runaway) {
    mon_fired_ = true;
    mon_done_gen_ = mon_gen_;
    mon_have_done_ = true;
    mon_bad_since_ = -1.0;
    mon_fire_push(j_run, v_run * 180.0 / M_PI, qm[j_run] * 180.0 / M_PI,
                  0.0, 0, wall_s());
    mon_fired_ = false;
  } else if (max_err > cfg_.mon_track_err_rad) {
    if (mon_bad_since_ < 0.0) {
      mon_bad_since_ = now;
    } else if (now - mon_bad_since_ >= cfg_.mon_track_hold_s) {
      int j_err;
      err.maxCoeff(&j_err);
      mon_fired_ = true;
      mon_done_gen_ = mon_gen_;
      mon_have_done_ = true;
      mon_bad_since_ = -1.0;
      mon_fire_push(j_err, 0.0, 0.0, err[j_err] * 180.0 / M_PI, 1,
                    wall_s());
      mon_fired_ = false;
    }
  } else {
    mon_bad_since_ = -1.0;
  }
}

void RtLoopCore::tick_normal(double now, double q_meas[6], bool meas_ok) {
  const int n = cfg_.n;
  record_q_meas(now, q_meas, meas_ok);
  RtStream::Desc sd;
  if (!stream_.read_desc(sd)) sd.buf = -1;

  // ---- consume python writes + E6 external-write drop --------------------
  const uint64_t mask = shared_.consume();
  if (sd.buf >= 0 && (mask & (1ull << CH_Q_TARGET)) &&
      stream_.last_q_valid_.load()) {
    double st_q[6], last[6];
    uint64_t ep, src;
    bool en;
    shared_.state[CH_Q_TARGET].read(st_q, &ep, &en, &src);
    stream_.last_q_.read(last);
    double mx = 0.0;
    for (int i = 0; i < n; ++i)
      mx = std::max(mx, std::abs(st_q[i] - last[i]));
    if (mx > 1e-9) {
      stream_.clear();  // drops the stream: gen++, last_q=None
      double z[6] = {};
      shared_.publish(CH_QD_TARGET, z);
      if (!stream_.read_desc(sd)) sd.buf = -1;
    }
  }

  // Timed atomic hot swap: checked after the E6 external-write drop and
  // before evaluating this tick so the first post-boundary command comes
  // from the new generation with zero position/velocity/acceleration jump.
  stream_.try_promote_pending(now, sd);

  // ---- SetpointStream.tick equivalent ------------------------------------
  Eigen::VectorXd q_cmd(n), qd_cmd(n), a_cmd(n);
  {
    double buf[6];
    uint64_t ep, src;
    bool en;
    shared_.state[CH_Q_TARGET].read(buf, &ep, &en, &src);
    for (int i = 0; i < n; ++i) q_cmd[i] = buf[i];
    shared_.state[CH_QD_TARGET].read(buf, &ep, &en, &src);
    for (int i = 0; i < n; ++i) qd_cmd[i] = buf[i];
  }
  a_cmd.setZero();
  bool stream_active = sd.buf >= 0;
  TeleopCore* teleop = teleop_enabled_.load(std::memory_order_acquire)
      ? teleop_core_ptr_.load(std::memory_order_acquire) : nullptr;
  if (teleop != nullptr && !teleop->isOwningCommand()) teleop = nullptr;
  if (teleop != nullptr) {
    BridgeStepResult tout = teleop->tick500Hz(now, cfg_.dt, q_meas, meas_ok);
    if (teleop->hasValidCmd()) {
      if (sd.buf >= 0) {
        stream_.done_gen_.store(int64_t(sd.gen));
        stream_.clear();
      }
      for (int i = 0; i < n; ++i) {
        q_cmd[i] = tout.q_cmd[i];
        qd_cmd[i] = teleop->qdCmd()[i];
        a_cmd[i] = teleop->qddCmd()[i];
      }
      shared_.publish(CH_Q_TARGET, q_cmd.data());
      shared_.publish(CH_QD_TARGET, qd_cmd.data());
      stream_active = false;
    }
    teleop_publish_snapshot(tout, q_meas, meas_ok);
    prev_teleop_owned_ = teleop->isOwningCommand() && teleop->hasValidCmd();
  } else {
    if (prev_teleop_owned_) {
      prev_teleop_owned_ = false;
      if (sd.buf >= 0) {
        stream_.done_gen_.store(int64_t(sd.gen));
        stream_.clear();
        stream_active = false;
      }
      qd_cmd.setZero();
      a_cmd.setZero();
      shared_.publish(CH_QD_TARGET, qd_cmd.data());
    }
    if (stream_active) {
    Eigen::VectorXd qs(6), qds(6);
    bool finished = false;
    if (stream_.eval(sd, now, qs, qds, finished)) {
      for (int i = 0; i < n; ++i) q_cmd[i] = qs[i];
      shared_.publish(CH_Q_TARGET, q_cmd.data());
      if (finished) {
        for (int i = 0; i < n; ++i) qd_cmd[i] = 0.0;
        shared_.publish(CH_QD_TARGET, qd_cmd.data());
        a_cmd.setZero();
        stream_.done_gen_.store(int64_t(sd.gen));
        stream_.clear();
        stream_active = false;
      } else {
        for (int i = 0; i < n; ++i)
          qd_cmd[i] = std::clamp(cfg_.vel_ff_gain * qds[i],
                                 -cfg_.vel_ff_max, cfg_.vel_ff_max);
        shared_.publish(CH_QD_TARGET, qd_cmd.data());
        stream_.eval_acc(sd, now, a_cmd);
        double lq[6];
        for (int i = 0; i < n; ++i) lq[i] = q_cmd[i];
        {
          std::lock_guard<RtStream::SpinLock> g(stream_.wr_lock_);
          stream_.last_q_.write(lq, true);
          stream_.last_q_valid_.store(true);
          double a_buf[6];
          for (int i = 0; i < n; ++i) a_buf[i] = a_cmd[i];
          stream_.last_qdd_.write(a_buf, true);
        }
      }
    }
    }
  }

  // ---- feed-forward extras -----------------------------------------------
  Eigen::VectorXd tau_extra = Eigen::VectorXd::Zero(n);
  const bool switches_on = cfg_.fric_on || cfg_.iner_on;
  if (switches_on) {
    bool latched = false;
    if (cfg_.fric_on) {
      for (int j = 0; j < n; ++j)
        tau_extra[j] = axis_friction(j, now, sd, qd_cmd[j], q_cmd[j],
                                     q_meas, meas_ok, &latched);
    }
    if (cfg_.iner_on)
      tau_extra += inertia_extra(qd_cmd, a_cmd, q_meas, meas_ok,
                                 q_cmd.data());
  }
  tau_extra0_ = tau_extra[0];

  // ---- frame --------------------------------------------------------------
  const double f = fade_.load();
  if (cfg_.mode_mit) {
    // adopted kp/kd (mode_mit writes went through cmd -> state)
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
      // Missing-feedback red line (AGENTS §4): NEVER block the 500 Hz loop on
      // a 1000 ms SDO call and NEVER fall back to 0.0 to compute gravity —
      // use measured q when valid, else last valid commanded q_cmd.
      double qsrc[6];
      if (meas_ok)
        std::memcpy(qsrc, q_meas, sizeof(qsrc));
      else
        for (int i = 0; i < n; ++i) qsrc[i] = q_cmd[i];
      bool ok = true;
      for (int i = 0; i < n; ++i) ok &= std::isfinite(qsrc[i]);
      if (ok) compute_gravity(qsrc, tau_ff.data());
    }
    // safe_exit hold fade: scales kp, kd, and tau simultaneously at send
    // so rated kp0/kd0 remain intact in the shared channels and can be
    // snapped back to 1.0 on e-stop without waiting for Python.
    const Eigen::VectorXd tau_total =
        (tau_ff + tau_extra).eval() * f;
    for (int i = 0; i < n; ++i) {
      sink_->send_mit(i, float(q_cmd[i]), float(qd_cmd[i]),
                      float(kp[i] * f), float(kd[i] * f),
                      float(tau_total[i]));
    }
  } else {
    // posvel: vlim = override (enabled flag) else pv_vlim adopted.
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
    for (int i = 0; i < n; ++i)
      sink_->send_pos_vel(i, float(q_cmd[i]), float(vlim[i]));
  }
  send_count_.fetch_add(n);

  monitor_tick(now, sd, q_meas, meas_ok);
}

void RtLoopCore::tick(double now) {
  const int n = cfg_.n;
  double cb_ms = 0.0;
  tau_extra0_ = 0.0;  // python clears _tau_ff_extra at the top of every tick
  native_trace_active_ = false;

  // measured feedback for trace + monitor: read the cached states once.
  auto read_meas = [&]() {
    bool all_ok = true;
    for (int i = 0; i < n; ++i) {
      RtMotorState st;
      meas_ok_[i] = sink_ && sink_->get_state(i, st) &&
                    std::isfinite(st.pos);
      if (meas_ok_[i]) {
        q_meas_[i] = double(st.pos);
        v_meas_[i] = st.vel;
        tau_meas_[i] = st.torq;
      } else {
        all_ok = false;
      }
    }
    return all_ok;
  };

  if (cfg_.native_owned_branch) {
    tl_maybe_swap_cfg();
    es_maybe_swap_cfg();
    if (es_ring_reset_req_.exchange(false)) {
      es_ring_head_ = 0;
      es_ring_count_ = 0;
      es_has_last_sent_ = false;
    }
    if (estop_latched_.load() &&
        (teach_state_.load() == TEACH_SOFTEN ||
         teach_state_.load() == TEACH_ACTIVE)) {
      tl_pend_stiffen_.store(true);
      estop_after_teach_.store(true);
    }
    // 必须先于 estop_active_ 处理示教分支：示教中按急停时先完成 STIFFEN 刚化交接再转 ES_PENDING，防止半空骤切刚度掉臂
    if (native_teach_wants_arm()) {
      const double t0 = mono_s();
      tick_native_teach(now);
      cb_ms = (mono_s() - t0) * 1e3;
    } else if (estop_active_.load()) {
      const double t0 = mono_s();
      if (es_state_.load() == ES_IDLE) {
        int exp_idle = ES_IDLE;
        es_state_.compare_exchange_strong(exp_idle, ES_PENDING);
      }
      if (sink_) sink_->poll_feedback();
      const bool meas_ok = read_meas();
      tick_native_estop(now, q_meas_, meas_ok);
      cb_ms = (mono_s() - t0) * 1e3;
    } else {
      const double t0 = mono_s();
      const bool sdk_path = !(cfg_.fric_on || cfg_.iner_on);
      if (sink_) {
        if (sdk_path)
          sink_->request_feedback();
        else
          sink_->poll_feedback();
      }
      const bool meas_ok = read_meas();
      tick_normal(now, q_meas_, meas_ok);
      cb_ms = (mono_s() - t0) * 1e3;
      {
        double q_buf[6];
        uint64_t ep, src;
        bool en;
        shared_.state[CH_Q_TARGET].read(q_buf, &ep, &en, &src);
        push_es_ring(now, q_buf);
        if (estop_attached_.load()) {
          RtEvent e{};
          e.type = EV_ES_RECORD;
          e.t = now;
          for (int i = 0; i < 6; ++i) e.v[i] = q_buf[i];
          events_.push(e);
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
  } else {
    const bool owned = estop_active_.load() || teach_active_.load();
    if (owned) {
      // legacy estop/teach path: blocking GIL acquire per task book 2a.
      const double t0 = mono_s();
      {
        py::gil_scoped_acquire gil;
        gil_acquires_.fetch_add(1, std::memory_order_relaxed);
        if (!owned_cb_.is_none()) owned_cb_(now, cfg_.dt);
      }
      cb_ms = (mono_s() - t0) * 1e3;
      (void)read_meas();
    } else {
      const double t0 = mono_s();
      // drain-only poll once per tick (the _send_arm_frame poll=True
      // equivalent); the SDK path does explicit requests inside the
      // frame computation.
      const bool sdk_path = !(cfg_.fric_on || cfg_.iner_on);
      if (sink_) {
        if (sdk_path)
          sink_->request_feedback();
        else
          sink_->poll_feedback();
      }
      const bool meas_ok = read_meas();
      tick_normal(now, q_meas_, meas_ok);
      cb_ms = (mono_s() - t0) * 1e3;
      // es.record(q_cmd, t) — only when an estop is attached (python:
      // `if es is not None: es.record(...)`). Batched through the bridge.
      if (estop_attached_.load()) {
        double q_buf[6];
        {
          uint64_t ep, src;
          bool en;
          shared_.state[CH_Q_TARGET].read(q_buf, &ep, &en, &src);
        }
        RtEvent e{};
        e.type = EV_ES_RECORD;
        e.t = now;
        for (int i = 0; i < 6; ++i) e.v[i] = q_buf[i];
        events_.push(e);
      }
      // gripper tick: latest-wins signal for the python bridge.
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
  }

  if (trace_.enabled()) {
    double q_buf[6], qd_buf[6];
    if (native_trace_active_) {
      for (int i = 0; i < 6; ++i) {
        q_buf[i] = native_trace_q_[i];
        qd_buf[i] = native_trace_qd_[i];
      }
    } else {
      uint64_t ep, src;
      bool en;
      shared_.state[CH_Q_TARGET].read(q_buf, &ep, &en, &src);
      shared_.state[CH_QD_TARGET].read(qd_buf, &ep, &en, &src);
    }
    float qm[6], vm[6], tm[6];
    for (int i = 0; i < 6; ++i) {
      qm[i] = float(q_meas_[i]);
      vm[i] = v_meas_[i];
      tm[i] = tau_meas_[i];
    }
    // post-tick gen (python reads st_stream.gen at record time)
    RtStream::Desc sd_now;
    int64_t gen_now = -1;
    if (stream_.read_desc(sd_now)) gen_now = int64_t(sd_now.gen);
    double gpos, gtgt;
    int gstate;
    bool gvalid;
    trace_.grip_snapshot(gpos, gtgt, gstate, gvalid);
    (void)gvalid;  // grip_valid_ already gates the write in trace_.tick
    trace_.tick(now, gen_now, float(cb_ms), q_buf, qd_buf, meas_ok_, qm,
                vm, tm, tau_extra0_, gpos, gtgt, gstate);
  }
}

void RtLoopCore::run_loop() {
  running_.store(true);
  stop_.store(false);
  if (cfg_.rt_priority > 0) {
    sched_param sp{cfg_.rt_priority};
    const int rc = sched_setscheduler(0, SCHED_FIFO, &sp);
    rt_sched_applied_.store(rc == 0);
    rt_sched_errno_.store(rc == 0 ? 0 : errno);
  } else {
    rt_sched_applied_.store(false);
    rt_sched_errno_.store(0);
  }
  const double dt = cfg_.dt;
  double t_next = mono_s();
  while (!stop_.load(std::memory_order_acquire) &&
         ext_running_.load(std::memory_order_acquire)) {
    const double t_start = mono_s();
    try {
      tick(t_start);
    } catch (...) {
      // python loop re-raises when still running — same here: stop only
      // when a stop was requested; otherwise let it propagate out of the
      // thread so the python caller sees it.
      if (!stop_.load()) {
        running_.store(false);
        throw;
      }
    }
    ticks_.fetch_add(1);
    t_next += dt;
    const double now = mono_s();
    if (now - t_next > 3.0 * dt) {
      t_next = now;
      st_overruns_.fetch_add(1);
    }
    const double rem = t_next - now;
    if (rem > 0.0) sleep_until(t_next);
  }
  running_.store(false);
}


bool RtLoopCore::stop_and_join() {
  stop_.store(true);
  // wait until the loop observes the flag (<= 10 ticks / 50 ms min)
  const double deadline = mono_s() + std::max(10.0 * cfg_.dt, 0.05);
  while (running_.load() && mono_s() < deadline)
    std::this_thread::sleep_for(std::chrono::microseconds(200));
  return !running_.load();
}


void RtLoopCore::step_once_for_test(double now) {
  if (running_.load()) {
    throw std::logic_error("step_once_for_test cannot run during run_loop()");
  }
  if (!sink_) {
    throw std::logic_error("step_once_for_test requires set_sink()");
  }
  tick(now);
}

}  // namespace rebot
