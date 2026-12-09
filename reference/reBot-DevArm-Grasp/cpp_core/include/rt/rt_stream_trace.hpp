// [领域: rt] 无锁轨迹流环 RtStream、36 列录波环 RtMotionTrace 与单生产者单消费者事件队列 SpscQueue（零 pybind11 依赖）。
// 契约：RtStream buf==-1 表示空流、PendingDesc::max_late_s 单位 s（默认 0.015）；RT 线程绝不在 wait_mu_ 等锁，仅做无阻塞唤醒。
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <tuple>
#include <vector>

#include <Eigen/Dense>

#include "common/seqlock_vec.hpp"

namespace rebot {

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

}  // namespace rebot
