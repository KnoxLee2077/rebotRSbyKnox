// [领域: rt] 500 Hz 实时控制主环 RtLoopCore（正常轨迹/原生 N3 急停/原生 N3 示教/遥操作仲裁）。
// 契约：正常路径与 native_owned_branch=true 零 GIL、零阻塞锁；QHistSlot 保留 512 槽 (~1.024s)，valid==false 绝不补零；
// 为兼容旧版 Python owned_cb_/gripper_cb_ 回调暂保留 <pybind11/pybind11.h>，三个 rt 子头已完全无 pybind11。
// RtLoopCore — the C++ 500 Hz control loop (task book 20261124-01 T6).
//
// One tick is a line-by-line port of
// drivers/robot/grasp_driver.py::_loop_cb_impl's NORMAL branch plus the
// control-law bodies it calls:
//   consume() -> E6 external-write drop -> SetpointStream C1-Hermite eval
//   -> J1 Coulomb friction FF (with the decel-half overshoot latch)
//   -> RNEA inertia FF -> MIT/POS_VEL frame -> safety monitor -> trace.
//
// Hard rules honoured here:
//   * the RT thread never takes a mutex and never touches the GIL on the
//     normal path. Python callbacks (estop/teach branch, gripper_tick,
//     es.record) are marshalled: estop/teach ticks take the GIL
//     BLOCKING and run the whole Python tick; per-tick python work that
//     is not on the arm-frame path (gripper tick, es.record) goes to the
//     lock-free event queue a Python bridge thread drains.
//   * missing feedback stays "unknown": has_value==0 or non-finite
//     positions are never synthesised into 0.0. The gravity FF falls
//     back to the last commanded configuration (same as _send_arm_frame).
//   * set_hold_fade scales kp, kd, and tau simultaneously at the send site
//     (safe_exit does not touch _mit_kp/_mit_kd in cpp mode; rated kp0/kd0
//     stay in the shared channels so notify_estop/monitor restore 1.0
//     instantaneously); rated kp0/kd0 are adopted from the shared state
//     (mode_mit writes).
#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <Eigen/Dense>
#include <optional>
// Note: pybind11.h remains here solely for RtLoopCore::owned_cb_ and
// gripper_cb_; rt_{motor_sink,stream_trace,native_types}.hpp are pybind11-free.
#include <pybind11/pybind11.h>

#include "common/seqlock_vec.hpp"
#include "planning/ik_planner_core.hpp"
#include "rt/rt_motor_sink.hpp"
#include "rt/rt_native_types.hpp"
#include "rt/rt_stream_trace.hpp"

namespace rebot {

using Vec6d = Eigen::Matrix<double, 6, 1>;
class TeleopCore;
struct TeleopCoreConfig;
struct BridgeStepResult;

class RtLoopCore {
 public:
  RtLoopCore(const std::string& urdf_path, const std::string& ee_frame,
             int n_ctrl, const RtLoopConfig& cfg);
  ~RtLoopCore();

  RtSharedState& shared() { return shared_; }
  RtStream& stream() { return stream_; }
  RtMotionTrace& trace() { return trace_; }
  IkPlannerCore& planner() { return planner_; }

  void set_sink(std::shared_ptr<MotorSink> sink) { sink_ = sink; }
  std::shared_ptr<MotorSink> sink() const { return sink_; }

  // --- mode flags (atomic; the python bridge pushes state changes) ---
  void set_estop_active(bool v) { estop_active_.store(v); }
  void set_teach_active(bool v) { teach_active_.store(v); }
  void set_estop_latched(bool v) { estop_latched_.store(v); }
  void set_estop_attached(bool v) { estop_attached_.store(v); }
  void set_external_running(bool v) { ext_running_.store(v); }
  // safe_exit hold fade: scales kp, kd, and tau simultaneously in C++
  // so rated kp0/kd0 stay intact in _mit_kp/_mit_kd and notify_estop /
  // monitor_tick can snap fade back to 1.0 on the exact same tick.
  void set_hold_fade(double f) { fade_.store(f); }
  double hold_fade() const { return fade_.load(); }
  // estop.trigger() hook — clears the fade same-tick (task book T7 / Hotfix).
  void notify_estop();

  // --- N3 zero-GIL native estop / teach controls -------------------------
  bool native_owned_branch() const { return cfg_.native_owned_branch; }
  uint64_t gil_acquires() const { return gil_acquires_.load(); }
  bool rt_sched_applied() const { return rt_sched_applied_.load(); }
  int rt_sched_errno() const { return rt_sched_errno_.load(); }

  void load_estop_retrace(const Eigen::MatrixXd& Q, bool ok);
  void set_estop_paused(bool paused) { es_paused_.store(paused); }
  void force_finish_estop() { es_force_finish_.store(true); }
  void release_native_estop();
  void forget_native_velocity();

  int estop_state() const { return es_state_.load(); }
  bool estop_paused() const { return es_paused_.load(); }
  Eigen::VectorXd estop_q_hold() const { return es_q_hold_; }
  Eigen::VectorXd estop_q_out() const { return es_q_out_; }
  Eigen::VectorXd estop_qd_out() const { return es_qd_out_; }
  Eigen::VectorXd estop_qdd_out() const { return es_qdd_out_; }
  Eigen::VectorXd estop_q_end() const { return es_q_end_; }
  Eigen::VectorXd estop_v0() const { return es_v0_; }
  double estop_T_ramp() const { return es_T_ramp_; }
  double estop_progress() const;

  void configure_native_teach(const RtTeachConfig& cfg);  // 线程安全 seqlock 写入；RT 仅在 TEACH_OFF 边界整表换入
  // Stages a native estop config update (seqlock; applied on the RT thread).
  // Fixes the latent decel mismatch: without this the engine always used the
  // RtLoopConfig construction-time defaults.
  void configure_native_estop(const RtLoopConfig::RtEstopConfig& cfg);  // 仅 ES_IDLE 状态允许调用，否则抛 logic_error
  // Latest staged estop cfg (python-thread seqlock read; never torn).
  RtLoopConfig::RtEstopConfig native_estop_config() const;
  bool native_teach_begin();
  void native_teach_stiffen();
  int native_teach_finish();  // 0=accepted, 1=inactive, 2=not_locked
  void native_teach_abort(int code = 1);
  int teach_state() const { return teach_state_.load(); }
  bool teach_following() const { return tl_following_.load(); }
  bool teach_temp_warn() const { return tl_temp_warn_.load(); }
  bool teach_limit_warn() const { return tl_limit_warn_.load(); }
  int teach_abort_code() const { return tl_abort_code_.load(); }
  std::optional<Eigen::VectorXd> teach_q_taught() const;
  std::optional<Eigen::VectorXd> teach_q_stiff() const;
  Eigen::VectorXd teach_q_freeze() const { return tl_q_freeze_; }
  Eigen::VectorXd teach_last_cmd() const { return tl_last_cmd_; }

  // Deterministic offline tick step (refuses while run_loop() is active).
  void step_once_for_test(double now);

  // --- python callbacks (registered once, called under GIL) ---
  // owned-branch tick: the python estop/teach branch (full python tick).
  void set_owned_branch_cb(pybind11::object cb) { owned_cb_ = cb; }
  // python-side gripper tick — pushed to the bridge every tick.
  void set_gripper_cb(pybind11::object cb) { gripper_cb_ = cb; }

  // --- loop control ---
  // Runs the absolute-deadline loop on the calling thread; the pybind
  // wrapper releases the GIL for the whole run.
  void run_loop();
  bool stop_and_join();
  bool is_running() const { return running_.load(); }
  void request_stop() { stop_.store(true); }

  // --- stats (deadline loop parity) ---
  const std::atomic<uint64_t>& stat_overruns() const { return st_overruns_; }
  uint64_t ticks() const { return ticks_.load(); }
  // SPSC event queue for the python bridge.
  bool pop_event(RtEvent& e) { return events_.pop(e); }
  uint64_t events_dropped() const { return events_.dropped(); }
  // Monitor event: the C++ monitor fired (bridge calls es.trigger).
  void mon_fire_push(int joint, double viol_deg, double meas_deg,
                     double err_deg, int kind, double t);
  // Latest-wins gripper-tick slot for the python bridge. Returns the new
  // seq (or keeps last_seen) — the bridge calls gripper_tick(v[0]).
  bool poll_grip(RtEvent& out, uint64_t& last_seen) const {
    const uint64_t s0 = grip_seq_.load(std::memory_order_acquire);
    if (s0 == last_seen) return false;
    RtEvent tmp = grip_slot_;
    const uint64_t s1 = grip_seq_.load(std::memory_order_acquire);
    if (s0 != s1) return false;  // torn — next poll
    out = tmp;
    last_seen = s0;
    return true;
  }

  // Lock-free measured-position history written by the 500 Hz RT thread.
  // 512 slots span ~1.024 s at the nominal 2 ms tick. The seqlock protocol
  // is the same as the stream descriptor: odd while writing, even once the
  // complete slot is committed. `valid == false` means feedback was missing
  // or non-finite on that tick; lookup never treats it as a zero pose.
  struct QHistSlot {
    std::atomic<uint64_t> seq{0};
    double t_mono{0.0};
    double q[6]{};
    bool valid{false};
  };
  static constexpr size_t kQHistCap = 512;

  // Interpolated measured configuration at t_mono. Returns false when the
  // time is outside the retained window, either bracketing frame is invalid,
  // the frame spacing exceeds 20 ms, or the data are non-finite. Never
  // extrapolates and never synthesises 0.0 for missing feedback.
  bool lookup_q_meas(double t_mono, Eigen::VectorXd& q_out) const;

  // Model services for the startup model check + tests.
  void add_payload(const std::string& parent_joint, double mass_kg,
                   const Eigen::Vector3d& com, const Eigen::Vector3d& box_m);
  bool payload_applied() const { return planner_.payloadApplied(); }
  Eigen::VectorXd gravity(const Eigen::VectorXd& q) {
    return planner_.gravity(q);
  }
  Eigen::VectorXd rnea(const Eigen::VectorXd& q, const Eigen::VectorXd& qd,
                       const Eigen::VectorXd& qdd) {
    return planner_.rnea(q, qd, qdd);
  }
  int n() const { return cfg_.n; }

  // --- 20261208-02 native target-stream/teleop arbitration ---------------
  struct TeleopSnapshotSlot {
    std::atomic<uint64_t> seq{0};
    int state{0};
    uint32_t violations{0};
    double q_cmd[6]{};
    double qd_cmd[6]{};
    double qdd_cmd[6]{};
    double q_meas[6]{};
    double grip_target{0.0};
    double leader_t_mono{0.0};
    double align_err_deg{0.0};
    bool recording_allowed{false};
    bool precision{false};
    bool align_active{false};
    int reason_code{0};
    // 20261209-01 T1: clutch key state for UI + episode notes.
    bool clutch_braking{false};
    bool clutch_engaged{false};
    bool clutch_offset_active{false};
    double clutch_offset_rad[6]{};
    double clutch_pause_start_t{-1.0};
  };
  static void teleop_validate_config(
      const TeleopCoreConfig& cfg, const std::string& urdf_path,
      const std::string& ee_frame,
      const std::vector<std::string>& package_dirs);
  void teleop_configure(const TeleopCoreConfig& cfg,
                        const std::vector<std::string>& package_dirs);
  bool teleop_configured() const {
    return teleop_core_ptr_.load(std::memory_order_acquire) != nullptr;
  }
  void teleop_set_enabled(bool enabled);
  bool teleop_enabled() const { return teleop_enabled_.load(std::memory_order_acquire); }
  bool teleop_owning() const;
  void teleop_push_leader_sample(const std::array<double, 7>& raw_deg,
                                 double t_mono, bool ok, int err_code);
  void teleop_push_joint_target(const Eigen::VectorXd& q_goal,
                                const Eigen::VectorXd& qd_goal,
                                double t_mono, bool ok);
  void teleop_arm();
  void teleop_arm_with_seed(const Vec6d& q0);
  void teleop_start_align();
  void teleop_cancel_align();
  void teleop_freeze();
  void teleop_disarm();
  void teleop_clear_estop();
  void teleop_estop();
  void teleop_set_precision(bool enabled);
  void teleop_set_clutch(bool engaged);
  void teleop_engage_relative();
  BridgeStepResult teleop_step_bridge_pure(const std::array<double, 7>& leader_deg,
                                           const Eigen::VectorXd& q_follower,
                                           double now);
  bool teleop_snapshot(TeleopSnapshotSlot& out) const;

 private:
  void tick(double now);
  void tick_normal(double now, double q_meas[6], bool meas_ok);
  void on_native_estop_triggered();
  bool native_teach_wants_arm() const;
  void push_es_ring(double now, const double* q_src);
  void tick_native_estop(double now, double q_meas[6], bool meas_ok);
  void tick_native_teach(double now);
  // Zero-lock double-buffer swaps (seqlock); called at the top of tick() in
  // native mode. Teach cfg only swaps while TEACH_OFF so a running session
  // keeps a coherent tl_active_cfg_ snapshot; estop cfg swaps any tick.
  void tl_maybe_swap_cfg();
  void es_maybe_swap_cfg();
  void record_q_meas(double now, const double q_meas[6], bool meas_ok);
  void monitor_tick(double now, const RtStream::Desc& sd,
                    const double q_meas[6], bool meas_ok);
  void teleop_publish_snapshot(const BridgeStepResult& out,
                               const double q_meas[6], bool meas_ok);
  void compute_gravity(const double* q_src, double* tau_out);
  double axis_friction(int j, double now, const RtStream::Desc& sd,
                       double qd_cmd, double q_cmd_j,
                       const double q_meas[6], bool meas_ok,
                       bool* latched);
  Eigen::VectorXd inertia_extra(const Eigen::VectorXd& qd_cmd,
                                const Eigen::VectorXd& a_cmd,
                                const double q_meas[6], bool meas_ok,
                                const double q_cmd[6]);

  RtLoopConfig cfg_;
  std::string urdf_path_;
  std::string ee_frame_;
  std::unique_ptr<TeleopCore> teleop_core_owner_;
  std::atomic<TeleopCore*> teleop_core_ptr_{nullptr};
  std::atomic<bool> teleop_enabled_{false};
  bool prev_teleop_owned_{false};
  TeleopSnapshotSlot teleop_snap_;
  RtSharedState shared_;
  RtStream stream_;
  RtMotionTrace trace_;
  IkPlannerCore planner_;
  std::shared_ptr<MotorSink> sink_;

  std::atomic<bool> estop_active_{false}, teach_active_{false};
  std::atomic<bool> estop_latched_{false}, estop_attached_{false};
  std::atomic<bool> ext_running_{true};
  std::atomic<double> fade_{1.0};
  std::atomic<bool> stop_{false}, running_{false};
  std::atomic<uint64_t> st_overruns_{0}, ticks_{0};
  std::atomic<uint64_t> send_count_{0};

  pybind11::object owned_cb_;     // called WITH GIL on estop/teach ticks
  pybind11::object gripper_cb_;   // marshalled to the bridge
  SpscQueue<8192> events_;
  RtEvent grip_slot_{};           // latest-wins gripper tick payload
  std::atomic<uint64_t> grip_seq_{0};

  // monitor state (mirror of python _mon_*)
  int64_t mon_gen_ = -1;
  Eigen::VectorXd mon_viol0_;
  int64_t mon_done_gen_ = -1;
  bool mon_have_done_ = false;
  double mon_bad_since_ = -1.0;    // <0: none
  double mon_active_until_ = 0.0;
  bool mon_fired_ = false;

  // per-axis friction overshoot latch (gen + latch time for the linear
  // tail-window fade; -1 = not latched)
  std::array<int64_t, 6> fric_latched_gen_{-1, -1, -1, -1, -1, -1};
  std::array<double, 6> fric_latch_t0_{};

  // measured-position ring (RT writer, lock-free readers)
  QHistSlot q_hist_[kQHistCap];
  std::atomic<uint64_t> q_hist_head_{0};

  // measured cache + the per-tick J1 feedforward (trace column
  // tau_ff_extra_0)
  double q_meas_[6]{};
  float v_meas_[6]{}, tau_meas_[6]{};
  bool meas_ok_[6]{};
  double tau_extra0_ = 0.0;

  // SCHED_FIFO & GIL counters
  std::atomic<uint64_t> gil_acquires_{0};
  std::atomic<bool> rt_sched_applied_{false};
  std::atomic<int> rt_sched_errno_{0};

  // N3 Native E-stop engine state
  struct EsRingSlot {
    double t = 0.0;
    double q[6]{};
  };
  std::array<EsRingSlot, 64> es_ring_{};
  size_t es_ring_head_ = 0;
  size_t es_ring_count_ = 0;
  double es_last_sent_[6]{};
  bool es_has_last_sent_ = false;
  std::atomic<bool> es_ring_reset_req_{false};
  std::atomic<bool> estop_after_teach_{false};

  std::atomic<int> es_state_{ES_IDLE};
  std::atomic<bool> es_plan_ready_{false};
  std::atomic<bool> es_plan_ok_{false};
  std::atomic<bool> es_paused_{false};
  std::atomic<bool> es_force_finish_{false};
  Eigen::MatrixXd es_retrace_bufs_[2];
  std::atomic<int> es_retrace_idx_{-1};
  int es_retrace_wr_ = 0;

  Eigen::VectorXd es_q0_, es_v0_, es_q_hold_, es_q_end_;
  Eigen::VectorXd es_q_out_, es_qd_out_, es_qdd_out_;
  double es_t0_ = 0.0, es_T_ramp_ = 0.0;
  double es_ts_ = 0.0, es_scale_ = 1.0, es_last_tick_ = -1.0;

  // N3 Native Teach engine state — zero-lock double-buffered config:
  // configure_native_teach (python thread) writes tl_cfg_pending_ inside a
  // seqlock (odd = write in progress); the RT thread snapshots it into
  // tl_active_cfg_ at a TEACH_OFF boundary, so tick_native_teach only ever
  // reads one consistent copy. Same pattern for the estop ramp params.
  RtTeachConfig tl_cfg_pending_;
  RtTeachConfig tl_active_cfg_;
  std::atomic<uint64_t> tl_cfg_seq_{0};
  uint64_t tl_cfg_applied_seq_ = 0;
  RtLoopConfig::RtEstopConfig es_cfg_pending_;
  RtLoopConfig::RtEstopConfig es_cfg_active_;
  std::atomic<uint64_t> es_cfg_seq_{0};
  uint64_t es_cfg_applied_seq_ = 0;
  std::atomic<bool> tl_configured_{false};
  std::atomic<int> teach_state_{TEACH_OFF};
  std::atomic<bool> tl_pend_begin_{false};
  std::atomic<bool> tl_pend_stiffen_{false};
  std::atomic<bool> tl_pend_finish_{false};
  std::atomic<int> tl_pend_abort_code_{0};
  std::atomic<bool> tl_following_{false};
  std::atomic<bool> tl_temp_warn_{false};
  std::atomic<bool> tl_limit_warn_{false};
  std::atomic<int> tl_abort_code_{0};

  double tl_t_begin_ = 0.0, tl_t_stiffen_ = 0.0;
  Eigen::VectorXd tl_q_hold_, tl_masked_hold_, tl_q_freeze_;
  Eigen::VectorXd tl_kp_trig_, tl_kd_trig_, tl_kp_now_, tl_kd_now_;
  Eigen::VectorXd tl_integral_freeze_, tl_integral_, tl_q_target_;
  Eigen::VectorXd tl_last_valid_q_, tl_prev_snap_q_, tl_q_prev_, tl_qd_filt_;
  Eigen::VectorXd tl_q_taught_, tl_q_stiff_, tl_last_cmd_;
  bool tl_has_last_valid_ = false, tl_has_prev_snap_ = false, tl_has_q_prev_ = false;
  bool tl_has_q_taught_ = false, tl_has_q_stiff_ = false;
  double tl_sample_t_prev_ = -1.0, tl_last_tick_t_ = -1.0;
  double tl_bit_frozen_since_ = -1.0, tl_overspeed_since_ = -1.0;
  double tl_quiet_since_ = -1.0;
  int tl_tick_index_ = 0;

  // Actual commanded target per tick (used by trace when native estop/teach active)
  double native_trace_q_[6]{};
  double native_trace_qd_[6]{};
  bool native_trace_active_ = false;
};

}  // namespace rebot
