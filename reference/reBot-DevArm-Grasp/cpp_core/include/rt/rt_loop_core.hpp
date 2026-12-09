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
#include <pybind11/pybind11.h>

#include "planning/ik_planner_core.hpp"
#include "common/seqlock_vec.hpp"

namespace rebot {

using Vec6d = Eigen::Matrix<double, 6, 1>;
class TeleopCore;
struct TeleopCoreConfig;
struct BridgeStepResult;

// ---------------------------------------------------------------------------
// motor sink abstraction
// ---------------------------------------------------------------------------

struct RtMotorState {
  bool has_value{false};
  float pos{0}, vel{0}, torq{0};
  uint8_t status_code{0};
  float t_mos{0.0f};
};

// What the loop needs from the CAN layer. `i` is the joint index
// (0..n_arm-1); the gripper stays on the Python side in Phase 2a.
class MotorSink {
 public:
  virtual ~MotorSink() = default;
  virtual void poll_feedback() = 0;      // drain the CAN rx queue, no sends
  virtual void request_feedback() = 0;   // 6 explicit request frames + drain
                                           // (upstream get_positions parity)
  // Cached snapshot read (never bus traffic). false => snapshot missing.
  virtual bool get_state(int i, RtMotorState& out) = 0;
  // get_positions parity: the robstride SDO position fallback. Returns
  // false when unsupported / call failed.
  virtual bool sdo_pos_f32(int i, float& out) { (void)i; (void)out; return false; }
  virtual void send_mit(int i, float pos, float vel, float kp, float kd,
                        float tau) = 0;
  virtual void send_pos_vel(int i, float pos, float vlim) = 0;
};

// --- real ABI --------------------------------------------------------------
// Mirror of third_party/motorbridge MotorState (ABI 0.5.6): plain-C layout.
struct AbiMotorState {
  int32_t has_value;
  uint8_t can_id;
  uint32_t arbitration_id;
  uint8_t status_code;
  float pos, vel, torq, t_mos, t_rotor;
};

// The subset of motor_abi.h the loop calls, indirected so the real lib and
// MockMotorAbi fill the SAME table (offline tests exercise the real
// no-GIL call path).
struct AbiFnTable {
  const char* (*motor_abi_version)(void);
  int32_t (*motor_controller_poll_feedback_once)(void* ctrl);
  int32_t (*motor_handle_request_feedback)(void* h);
  int32_t (*motor_handle_get_state)(void* h, AbiMotorState* out);
  int32_t (*motor_handle_send_mit)(void* h, float pos, float vel, float kp,
                                   float kd, float tau);
  int32_t (*motor_handle_send_pos_vel)(void* h, float pos, float vlim);
  int32_t (*motor_handle_robstride_get_param_f32)(void* h, uint16_t param,
                                                  uint32_t timeout_ms,
                                                  float* out_value);
};

// dlopen(so_path or "libmotor_abi.so", RTLD_NOW | RTLD_NOLOAD -> RTLD_LOCAL)
// + dlsym. Asserts the ABI version matches `expect_version` when non-empty.
bool load_abi_fn_table(AbiFnTable& out, const std::string& expect_version,
                       std::string& err, const std::string& so_path = "");

// Real sink: per-vendor controller pointers + n_arm handle pointers + a
// fn table. Pointers come from the live Python motorbridge objects
// (motor._ptr, controller._ptr). Non-owning. ``controllers`` is the
// deduplicated vendor set — ``JointGroup._poll_feedback`` polls each
// vendor's ctrl once per tick.
class AbiMotorSink : public MotorSink {
 public:
  AbiMotorSink(const AbiFnTable& table, std::vector<void*> controllers,
               std::vector<void*> handles);
  void poll_feedback() override;
  void request_feedback() override;
  bool get_state(int i, RtMotorState& out) override;
  bool sdo_pos_f32(int i, float& out) override;
  void send_mit(int i, float pos, float vel, float kp, float kd,
                float tau) override;
  void send_pos_vel(int i, float pos, float vlim) override;

 private:
  AbiFnTable t_;
  std::vector<void*> ctrls_;
  std::vector<void*> h_;
};

// --- mock ------------------------------------------------------------------
// Fills the same AbiFnTable; handles/controller are pointers to its own
// structs. Records every sent frame; lets tests inject 2nd-order motor
// response, fault status and has_value==0. Offline only — uses a mutex.
struct MockMotorState {
  AbiMotorState st{};
  double sim_pos{0}, sim_vel{0};   // 2nd-order plant state
  int fault{0};                    // status_code to report
};

struct MockSentFrame {
  int kind;        // 0=mit, 1=pos_vel
  float pos, vel, kp, kd, tau, vlim;
  double t;        // clock_gettime(CLOCK_MONOTONIC)
};

class MockMotorAbi {
 public:
  explicit MockMotorAbi(int n_arm = 6);
  ~MockMotorAbi();

  void* controller() { return &ctrl_token_; }
  void* handle(int i) { return &motors_.at(i); }
  const AbiFnTable& table() const { return table_; }

  // ---- test instrumentation ----
  void set_state(int i, double pos, double vel, double torq, bool has_value);
  void set_fault(int i, int status_code);
  void set_t_mos(int i, float t_mos);
  void set_sdo_override(int i, bool enabled, float val);
  void set_freeze_plant(bool freeze);
  void set_plant(int i, double stiffness, double damping, double mass);
  void tick_plant(double dt);              // integrate the 2nd-order plant
  int sent_count(int i) const;
  MockSentFrame sent_at(int i, int k) const;
  double sent_time(int i, int k) const;
  int poll_count() const;
  int request_count() const;
  void clear_frames();

 private:
  int ctrl_token_ = 0;      // address doubles as the controller token
  std::vector<MockMotorState> motors_;
  AbiFnTable table_{};
  struct Impl;             // frames + plant params behind a mutex
  std::unique_ptr<Impl> impl_;
};

// --- python callback sink --------------------------------------------------
// For legacy offline stubs whose "motors" are Python objects without a
// native _ptr. Every call acquires the GIL — used only where no real ABI
// exists (not the hardware path, which always takes AbiMotorSink).
class PyCallbackMotorSink : public MotorSink {
 public:
  // poll_obj: object with _poll_feedback() (the JointGroup).
  // motors: list of objects with get_state()/send_mit()/send_pos_vel().
  PyCallbackMotorSink(pybind11::object poll_obj,
                      std::vector<pybind11::object> motors);
  ~PyCallbackMotorSink() override;
  void poll_feedback() override;
  void request_feedback() override;
  bool get_state(int i, RtMotorState& out) override;
  void send_mit(int i, float pos, float vel, float kp, float kd,
                float tau) override;
  void send_pos_vel(int i, float pos, float vlim) override;

 private:
  pybind11::object poll_obj_;
  std::vector<pybind11::object> motors_;
};

// ---------------------------------------------------------------------------
// RtStream — lock-free SetpointStream mirror
// ---------------------------------------------------------------------------
// Python's SetpointStream.load() is called by the send thread; the control
// thread evals every tick. Here the stream lives in a ring of K buffers
// behind a seqlock descriptor: the single writer (Python facade) fills a
// free buffer then publishes {buf_idx, gen, t0, dt, n_rows}; the RT reader
// snapshots the descriptor and evals the published buffer. A buffer is
// only recycled K loads later — orders of magnitude longer than a tick.
struct RtStreamBuf {
  Eigen::MatrixXd Q, V, A;  // (rows, 6)
};

class RtStream {
 public:
  static constexpr int kBufs = 6;
  static constexpr int kMaxRows = 16384;

  // Write-side arbitration: descriptor/buffer slots are read lock-free,
  // but the RT thread (E6 drop / done clear / last_q) and the Python
  // facade (load/clear/cut) BOTH publish. This is a bounded spin, not a
  // mutex — the holder only copies POD fields (~ns) and never sleeps
  // inside, so a waiter can't deadlock and waits a bounded time.
  struct SpinLock {
    std::atomic_flag f = ATOMIC_FLAG_INIT;
    void lock() {
      while (f.test_and_set(std::memory_order_acquire)) {
      }
    }
    void unlock() { f.clear(std::memory_order_release); }
  };
  SpinLock wr_lock_;

  struct Desc {
    std::atomic<uint64_t> seq{0};
    int buf{-1};            // -1: idle (python _Q is None)
    uint64_t gen{0};
    double t0{0}, dt{0.01};
    int n_rows{0};
    void publish(int b, uint64_t g, double t, double d, int n) {
      seq.fetch_add(1, std::memory_order_acq_rel);
      buf = b; gen = g; t0 = t; dt = d; n_rows = n;
      seq.fetch_add(1, std::memory_order_release);
    }
    bool read(Desc& s) const {
      for (uint32_t spins = 0;; ++spins) {
        const uint64_t s0 = seq.load(std::memory_order_acquire);
        if (s0 & 1) {
          if (spins > (1u << 20)) return false;
          continue;
        }
        s.buf = buf; s.gen = gen; s.t0 = t0; s.dt = dt; s.n_rows = n_rows;
        if (seq.load(std::memory_order_acquire) == s0) {
          s.seq.store(s0, std::memory_order_relaxed);
          return true;
        }
        if (spins > (1u << 16)) std::this_thread::yield();
      }
    }
  };

  // Scheduled atomic replacement for desc_. The writer fills one free
  // stream buffer, publishes this seqlock descriptor, then arms the fast
  // atomic gate. The RT thread is the only promoter: at t_swap it republishes
  // desc_ with t0 == t_swap so position/velocity/acceleration are continuous
  // across the boundary with no extra control tick.
  struct PendingDesc {
    std::atomic<uint64_t> seq{0};
    int buf{-1};
    uint64_t gen{0};
    uint64_t expected_gen{0};
    double t_swap{0.0};
    double dt{0.01};
    int n_rows{0};
    double max_late_s{0.015};

    void publish(int b, uint64_t g, uint64_t eg, double ts, double d,
                 int n, double max_late) {
      seq.fetch_add(1, std::memory_order_acq_rel);
      buf = b; gen = g; expected_gen = eg; t_swap = ts; dt = d; n_rows = n;
      max_late_s = max_late;
      seq.fetch_add(1, std::memory_order_release);
    }
    void clear() { publish(-1, 0, 0, 0.0, 0.01, 0, 0.015); }
    bool read(PendingDesc& s) const {
      for (uint32_t spins = 0;; ++spins) {
        const uint64_t s0 = seq.load(std::memory_order_acquire);
        if (s0 & 1) {
          if (spins > (1u << 20)) return false;
          continue;
        }
        s.buf = buf; s.gen = gen; s.expected_gen = expected_gen;
        s.t_swap = t_swap; s.dt = dt; s.n_rows = n_rows;
        s.max_late_s = max_late_s;
        if (seq.load(std::memory_order_acquire) == s0) {
          s.seq.store(s0, std::memory_order_relaxed);
          return true;
        }
        if (spins > (1u << 16)) std::this_thread::yield();
      }
    }
  };

  Desc desc_;
  RtStreamBuf bufs_[kBufs];
  int wr_ = 0;              // next free buffer (writer only)
  uint64_t gen_seed_ = 0;   // monotonic allocation seed (wr_lock_ side)
  PendingDesc pending_;
  std::atomic<bool> pending_armed_{false};
  std::atomic<uint64_t> swap_applied_{0};
  std::atomic<uint64_t> swap_missed_{0};
  std::atomic<int64_t> done_gen_{-1};
  SeqSlot last_q_;          // valid flag mirrors python last_q is not None
  std::atomic<bool> last_q_valid_{false};
  SeqSlot last_qdd_;        // always written (zeros when cleared)
  // wait_gen_end wake channel: notified (never held) by the RT thread /
  // python writer whenever gen changes. wait_cv_ is only ever notified,
  // never waited on, by the RT thread.
  std::mutex wait_mu_;
  std::condition_variable wait_cv_;

  uint64_t gen() const {
    Desc s;
    return read_desc(s) ? s.gen : 0;
  }
  bool active() const {
    Desc s;
    return read_desc(s) && s.buf >= 0;
  }
  double index(double now) const {
    Desc s;
    if (!read_desc(s) || s.buf < 0) return -1.0;
    const double u = (now - s.t0) / s.dt;
    const double mx = double(s.n_rows - 1);
    return u < 0.0 ? 0.0 : (u > mx ? mx : u);
  }
  double end_time() const {
    Desc s;
    if (!read_desc(s) || s.buf < 0) return 0.0;
    return s.t0 + (s.n_rows - 1) * s.dt;
  }
  int n_intervals() const {
    Desc s;
    return (read_desc(s) && s.buf >= 0) ? s.n_rows - 1 : -1;
  }

  bool read_desc(Desc& s) const { return desc_.read(s); }
  const RtStreamBuf* cur(const Desc& s) const {
    return s.buf >= 0 ? &bufs_[s.buf] : nullptr;
  }

  // Writer side (Python thread via facade; single writer).
  void load(const Eigen::MatrixXd& Q, const Eigen::MatrixXd& V,
            const Eigen::MatrixXd& A, double dt, double t0);
  void clear();
  // cut(now, stop_s): eval + stop_profile + load — same semantics as the
  // python method (also a writer-side call).
  void cut(double now, double stop_s);

  // Analytic state of the currently published stream at t_query. Returns
  // false without extrapolating past the final row.
  bool eval_state_at(double t_query, Eigen::VectorXd& q,
                     Eigen::VectorXd& qd, Eigen::VectorXd& qdd,
                     uint64_t& gen_out) const;

  // Writer-side timed hot swap. The pending stream starts at t_swap (its
  // first row is the exact boundary state of the old stream) and is promoted
  // by the RT thread only while the expected generation is still active.
  // Returns the new generation, or -1 when validation fails.
  int64_t schedule_swap(const Eigen::MatrixXd& Q, const Eigen::MatrixXd& V,
                        const Eigen::MatrixXd& A, double dt, double t_swap,
                        uint64_t expected_gen, double max_late_s = 0.015);
  void cancel_pending();

  // RT-side promotion/drop hook. `sd` is the already-snapshotted active
  // descriptor and is updated in-place when a pending stream is promoted.
  bool try_promote_pending(double now, Desc& sd);

  // RT-side eval. finished=true when u >= n-1 (python eval semantics).
  bool eval(const Desc& s, double now, Eigen::Ref<Eigen::VectorXd> q,
            Eigen::Ref<Eigen::VectorXd> qd, bool& finished,
            double* u_out = nullptr) const;
  bool eval_acc(const Desc& s, double now,
                Eigen::Ref<Eigen::VectorXd> a) const;
  bool wait_gen_end(uint64_t g, double timeout_s);
};

// ---------------------------------------------------------------------------
// RtMotionTrace — same 36-column layout as utils/motion_trace.py
// ---------------------------------------------------------------------------
class RtMotionTrace {
 public:
  void enable(size_t capacity);          // python facade: capacity_s*500
  void disable() { enabled_ = false; }
  bool enabled() const { return enabled_; }
  size_t size() const { return n_written_; }
  void tick(double t, int64_t gen, float cb_ms, const double* q_cmd,
            const double* qd_cmd, const bool* st_ok, const float* q_meas,
            const float* v_meas, const float* tau_meas, double tau_ff0,
            double grip_pos, double grip_target, int grip_state);
  void set_grip(double pos, double target, int state) {
    grip_pos_ = pos; grip_target_ = target; grip_state_ = state;
    grip_valid_ = true;
  }
  void grip_snapshot(double& pos, double& target, int& state,
                     bool& valid) const {
    pos = grip_pos_; target = grip_target_; state = grip_state_;
    valid = grip_valid_;
  }
  void mark(std::string label, std::string meta_json, double t_wall);
  // dump -> npz-compatible arrays the python facade writes.
  bool dump_arrays(std::vector<double>& t_out,
                   Eigen::MatrixXf& data_out) const;
  const std::vector<std::tuple<size_t, double, double, std::string,
                               std::string>>& marks() const {
    return marks_;
  }

 private:
  bool enabled_ = false;
  size_t cap_ = 0, idx_ = 0, n_written_ = 0;
  std::vector<double> t_;
  Eigen::MatrixXf data_;                 // (cap, 2+5n+1+3)
  std::vector<std::tuple<size_t, double, double, std::string, std::string>>
      marks_;
  mutable std::mutex marks_mu_;          // mark() is off-thread
  double grip_pos_{0}, grip_target_{0};
  int grip_state_{-1};
  bool grip_valid_{false};
};

// ---------------------------------------------------------------------------
// events: RT -> python bridge (SPSC lock-free ring)
// ---------------------------------------------------------------------------
enum RtEventType : int {
  EV_MONITOR_FIRE = 0,   // payload: joint, viol_deg, meas_deg, err_deg, kind
  EV_ES_RECORD = 1,      // payload: t + 6 cmd values
  EV_GRIPPER_TICK = 2,   // latest-wins slot, payload: dt
  EV_ESTOP_FROZEN = 3,   // native estop freeze captured: v[0..5]=q_hold, v[6]=Tr, v[7]=vmax
  EV_ESTOP_DONE = 4,     // native estop finished retrace: v[0..5]=q_end
  EV_TEACH_EVENT = 5,    // v[0]=code (1=active, 2=stiffen_done, 3=finish, 4=abort), v[1..6]=q
};

struct RtEvent {
  int type;
  double t;
  double v[8];
};

template <int CAP>
class SpscQueue {
 public:
  bool push(const RtEvent& e) {
    const size_t h = head_.load(std::memory_order_relaxed);
    const size_t nx = (h + 1) % CAP;
    if (nx == tail_.load(std::memory_order_acquire)) {
      ++dropped_;
      return false;
    }
    buf_[h] = e;
    head_.store(nx, std::memory_order_release);
    return true;
  }
  bool pop(RtEvent& e) {
    const size_t t = tail_.load(std::memory_order_relaxed);
    if (t == head_.load(std::memory_order_acquire)) return false;
    e = buf_[t];
    tail_.store((t + 1) % CAP, std::memory_order_release);
    return true;
  }
  uint64_t dropped() const { return dropped_.load(); }

 private:
  std::atomic<size_t> head_{0}, tail_{0};
  std::array<RtEvent, CAP> buf_{};
  std::atomic<uint64_t> dropped_{0};
};

// ---------------------------------------------------------------------------
// config + core
// ---------------------------------------------------------------------------
struct RtLoopConfig {
  int n = 6;
  double dt = 0.002;
  int rt_priority = 0;
  bool mode_mit = true;            // false => posvel
  bool use_gravity_ff = true;
  double vel_ff_gain = 1.0, vel_ff_max = 1.5;
  // python path switch: fric/iner off => the upstream SDK _loop_cb
  // behaviour (explicit request frames + pos-or-0.0 gravity base).
  bool fric_on = false;
  // 20261124-04 T2: per-axis Coulomb feedforward. J2..J6 default to
  // enabled:false / all-zero (never engage); the legacy flat J1 dict maps
  // to fric_axes[0] unchanged. latch_min_prog/latch_fade_s keep the J1
  // baseline (0.50 / 0.0 = the original single-tick hard latch).
  struct RtAxisFriction {
    bool enabled = false;
    double fc_pos = 0.0, fc_neg = 0.0, fs = 0.0, vs = 1.0, scale = 1.0;
    double overshoot_rad = -1.0;   // <0: overshoot latch disabled
    double latch_min_prog = 0.5;   // latch evaluation window start
    double latch_fade_s = 0.0;     // 0 => original one-tick hard cut
  };
  std::array<RtAxisFriction, 6> fric_axes{};
  bool iner_on = false;
  double iner_scale = 1, iner_acc_clip = 4;
  Eigen::VectorXd iner_tau_clip;   // n
  bool mon_enabled = true;
  double mon_track_err_rad = 0.2094, mon_track_hold_s = 0.25;
  double mon_limit_overshoot_rad = 0.0698, mon_active_tail_s = 0.6;
  Eigen::VectorXd lo, hi;          // joint limits (n)
  // N3: zero-GIL native estop/teach engine switch (default OFF).
  bool native_owned_branch = false;
  struct RtEstopConfig {
    double freeze_decel_rad_s2 = 20.0;
    double freeze_max_ramp_s = 0.08;
    double pause_ramp_s = 0.15;
    double resume_ramp_s = 0.5;
    double retrace_dt = 0.01;
    // recovery_mode="hold_only": after FREEZE -> HOLD go straight to ES_DONE
    // (hold the freeze pose until released); no retrace plan is awaited.
    bool hold_only = false;
  } estop;
};

struct RtTeachConfig {
  int n = 6;
  Eigen::VectorXd hold_kp;
  Eigen::VectorXd hold_kd;
  Eigen::VectorXd comp_kp;
  Eigen::VectorXd comp_kd;
  std::array<bool, 6> mask{true, true, true, true, true, true};
  Eigen::VectorXd tau_scale;
  Eigen::VectorXd joint_lo;
  Eigen::VectorXd joint_hi;
  double ki = 1.0;
  double integral_limit = 0.3;
  double transition_duration = 0.5;
  double lin_release = 0.04;
  double ang_release = 0.08;
  double lin_lock = 0.02;
  double ang_lock = 0.04;
  double lock_settle_s = 0.15;
  double vel_filter_tau = 0.03;
  double max_valid_sample_dt = 0.1;
  double integral_clamp_dt = 0.02;
  double overspeed_rad_s = 2.0943951023931953;  // 120 deg/s
  double overspeed_sustain_s = 0.05;
  bool always_follow = false;
  int deep_check_period_ticks = 0;  // <=0 disables SDO check
};

enum NativeEstopState : int {
  ES_IDLE = 0,
  ES_PENDING = 1,
  ES_FREEZE = 2,
  ES_HOLD = 3,
  ES_RETRACE = 4,
  ES_DONE = 5,
  ES_FAILED = 6,
};

enum NativeTeachState : int {
  TEACH_OFF = 0,
  TEACH_SOFTEN = 1,
  TEACH_ACTIVE = 2,
  TEACH_STIFFEN = 3,
};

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

  void configure_native_teach(const RtTeachConfig& cfg);
  // Stages a native estop config update (seqlock; applied on the RT thread).
  // Fixes the latent decel mismatch: without this the engine always used the
  // RtLoopConfig construction-time defaults.
  void configure_native_estop(const RtLoopConfig::RtEstopConfig& cfg);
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
