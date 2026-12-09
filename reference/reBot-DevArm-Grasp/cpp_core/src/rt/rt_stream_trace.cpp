// [领域: rt] RtStream 无锁多缓冲热换流与 RtMotionTrace 36 列录波环实现（零 pybind11 依赖）。
#include "rt/rt_stream_trace.hpp"
#include "rt/rt_detail.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace rebot {

// ===========================================================================
// RtStream
// ===========================================================================
void RtStream::load(const Eigen::MatrixXd& Q, const Eigen::MatrixXd& V,
                    const Eigen::MatrixXd& A, double dt, double t0) {
  if (Q.rows() < 2 || Q.rows() > kMaxRows || Q.cols() != 6)
    throw std::runtime_error("RtStream.load: bad Q shape");
  wr_lock_.lock();
  // A normal load supersedes any timed replacement. Disarm it before buffer
  // selection so a stale pending stream can never be revived after clear(),
  // cut(), estop/E6 drops, or an ordinary planner load.
  pending_armed_.store(false, std::memory_order_release);
  pending_.clear();
  Desc s;
  const bool have_desc = read_desc(s);
  PendingDesc pend;
  const int pend_buf = (pending_.read(pend) ? pend.buf : -1);
  int b = wr_ % kBufs;
  for (int k = 0; k < kBufs; ++k) {
    const int cand = (wr_ + k) % kBufs;
    if ((!have_desc || cand != s.buf) && cand != pend_buf) {
      b = cand;
      break;
    }
  }
  wr_ = b + 1;
  bufs_[b].Q = Q;
  bufs_[b].V = V;
  bufs_[b].A = A;
  const uint64_t cur_gen = have_desc ? s.gen : 0;
  if (gen_seed_ < cur_gen) gen_seed_ = cur_gen;
  const uint64_t gen = ++gen_seed_;
  desc_.publish(b, gen, t0, dt, int(Q.rows()));
  wr_lock_.unlock();
  wait_cv_.notify_all();
}

void RtStream::clear() {
  wr_lock_.lock();
  pending_armed_.store(false, std::memory_order_release);
  pending_.clear();
  Desc s;
  const uint64_t cur_gen = read_desc(s) ? s.gen : 0;
  if (gen_seed_ < cur_gen) gen_seed_ = cur_gen;
  const uint64_t gen = ++gen_seed_;
  desc_.publish(-1, gen, 0.0, 0.01, 0);
  last_q_valid_.store(false);
  double z[6] = {};
  last_qdd_.write(z, true);
  wr_lock_.unlock();
  wait_cv_.notify_all();
}

bool RtStream::eval(const Desc& s, double now,
                    Eigen::Ref<Eigen::VectorXd> q,
                    Eigen::Ref<Eigen::VectorXd> qd, bool& finished,
                    double* u_out) const {
  const RtStreamBuf* B = cur(s);
  if (!B) return false;
  const int n = s.n_rows;
  const double u = (now - s.t0) / s.dt;
  if (u_out) *u_out = u;
  finished = false;
  if (u <= 0.0) {
    q = B->Q.row(0);
    qd = (u > -1e-9) ? Eigen::VectorXd(B->V.row(0))
                     : Eigen::VectorXd::Zero(6);
    return true;
  }
  if (u >= n - 1) {
    q = B->Q.row(n - 1);
    qd.setZero();
    finished = true;
    return true;
  }
  const int i = int(u);
  const double f = u - i, f2 = f * f, f3 = f2 * f, dt = s.dt;
  const Eigen::RowVectorXd& q0 = B->Q.row(i);
  const Eigen::RowVectorXd& q1 = B->Q.row(i + 1);
  const Eigen::RowVectorXd& v0 = B->V.row(i);
  const Eigen::RowVectorXd& v1 = B->V.row(i + 1);
  q = ((2 * f3 - 3 * f2 + 1) * q0 + (f3 - 2 * f2 + f) * dt * v0 +
       (-2 * f3 + 3 * f2) * q1 + (f3 - f2) * dt * v1)
          .transpose();
  qd = ((6 * f2 - 6 * f) / dt * q0 + (3 * f2 - 4 * f + 1) * v0 +
        (-6 * f2 + 6 * f) / dt * q1 + (3 * f2 - 2 * f) * v1)
           .transpose();
  return true;
}

bool RtStream::eval_acc(const Desc& s, double now,
                        Eigen::Ref<Eigen::VectorXd> a) const {
  const RtStreamBuf* B = cur(s);
  if (!B) {
    a.setZero();
    return false;
  }
  const int n = s.n_rows;
  const double u = (now - s.t0) / s.dt;
  if (u <= 0.0 || u >= n - 1) {
    a.setZero();
    return true;
  }
  const int i = int(u);
  const double f = u - i;
  a = ((1.0 - f) * B->A.row(i) + f * B->A.row(i + 1)).transpose();
  return true;
}

bool RtStream::eval_state_at(double t_query, Eigen::VectorXd& q,
                             Eigen::VectorXd& qd, Eigen::VectorXd& qdd,
                             uint64_t& gen_out) const {
  if (!std::isfinite(t_query)) return false;
  Desc s;
  if (!read_desc(s) || s.buf < 0 || s.n_rows < 2) return false;
  const double end = s.t0 + double(s.n_rows - 1) * s.dt;
  if (t_query >= end) return false;  // no end-effector extrapolation
  q.resize(6);
  qd.resize(6);
  qdd.resize(6);
  bool finished = false;
  if (!eval(s, t_query, q, qd, finished) || finished) return false;
  if (!eval_acc(s, t_query, qdd)) return false;
  if (!q.allFinite() || !qd.allFinite() || !qdd.allFinite()) return false;
  gen_out = s.gen;
  return true;
}

static inline bool same_pending_desc(const RtStream::PendingDesc& a,
                                     const RtStream::PendingDesc& b) {
  return a.buf == b.buf && a.gen == b.gen &&
         a.expected_gen == b.expected_gen && a.t_swap == b.t_swap &&
         a.dt == b.dt && a.n_rows == b.n_rows &&
         a.max_late_s == b.max_late_s;
}

int64_t RtStream::schedule_swap(const Eigen::MatrixXd& Q,
                                const Eigen::MatrixXd& V,
                                const Eigen::MatrixXd& A, double dt,
                                double t_swap, uint64_t expected_gen,
                                double max_late_s) {
  const auto bad_shape = [&]() {
    return Q.rows() < 2 || Q.rows() > kMaxRows || Q.cols() != 6 ||
           V.rows() != Q.rows() || V.cols() != 6 ||
           A.rows() != Q.rows() || A.cols() != 6;
  };
  if (bad_shape() || !Q.allFinite() || !V.allFinite() || !A.allFinite() ||
      !std::isfinite(dt) || dt <= 0.0 || !std::isfinite(t_swap) ||
      !std::isfinite(max_late_s) || max_late_s < 0.0)
    return -1;

  wr_lock_.lock();
  int64_t out = -1;
  Desc cur;
  PendingDesc old_pend;
  const bool pend_read = pending_.read(old_pend);
  if (!pending_armed_.load(std::memory_order_acquire) && read_desc(cur) &&
      cur.buf >= 0 && cur.gen == expected_gen) {
    const int pend_buf = (pend_read ? old_pend.buf : -1);
    int b = -1;
    for (int k = 0; k < kBufs; ++k) {
      const int cand = (wr_ + k) % kBufs;
      if (cand != cur.buf && cand != pend_buf) {
        b = cand;
        break;
      }
    }
    if (b >= 0) {
      wr_ = b + 1;
      bufs_[b].Q = Q;
      bufs_[b].V = V;
      bufs_[b].A = A;
      if (gen_seed_ < cur.gen) gen_seed_ = cur.gen;
      const uint64_t new_gen = ++gen_seed_;
      pending_.publish(b, new_gen, expected_gen, t_swap, dt, int(Q.rows()),
                       max_late_s);
      pending_armed_.store(true, std::memory_order_release);
      out = int64_t(new_gen);
    }
  }
  wr_lock_.unlock();
  return out;
}

void RtStream::cancel_pending() {
  wr_lock_.lock();
  pending_armed_.store(false, std::memory_order_release);
  pending_.clear();
  wr_lock_.unlock();
}

bool RtStream::try_promote_pending(double now, Desc& sd) {
  if (!pending_armed_.load(std::memory_order_acquire)) return false;
  PendingDesc p0;
  if (!pending_.read(p0) || p0.buf < 0) return false;

  const bool stale_gen = sd.buf < 0 || sd.gen != p0.expected_gen;
  const bool too_late = now > p0.t_swap + p0.max_late_s;
  if (stale_gen || too_late) {
    wr_lock_.lock();
    if (pending_armed_.load(std::memory_order_acquire)) {
      PendingDesc p;
      if (pending_.read(p) && same_pending_desc(p, p0)) {
        pending_armed_.store(false, std::memory_order_release);
        pending_.clear();
        swap_missed_.fetch_add(1, std::memory_order_relaxed);
      }
    }
    wr_lock_.unlock();
    return false;
  }
  if (now < p0.t_swap) return false;

  bool promoted = false;
  wr_lock_.lock();
  if (pending_armed_.load(std::memory_order_acquire)) {
    PendingDesc p;
    Desc cur;
    if (pending_.read(p) && read_desc(cur) && same_pending_desc(p, p0) &&
        cur.buf >= 0 && cur.gen == p.expected_gen && now >= p.t_swap &&
        now <= p.t_swap + p.max_late_s) {
      desc_.publish(p.buf, p.gen, p.t_swap, p.dt, p.n_rows);
      pending_armed_.store(false, std::memory_order_release);
      pending_.clear();
      swap_applied_.fetch_add(1, std::memory_order_relaxed);
      Desc published;
      if (read_desc(published)) {
        sd.buf = published.buf;
        sd.gen = published.gen;
        sd.t0 = published.t0;
        sd.dt = published.dt;
        sd.n_rows = published.n_rows;
      }
      promoted = true;
    } else if (pending_.read(p) && same_pending_desc(p, p0) &&
               (!read_desc(cur) || cur.buf < 0 || cur.gen != p.expected_gen ||
                now > p.t_swap + p.max_late_s)) {
      // The active generation disappeared or the lateness budget expired
      // while waiting for the write-side spinlock. Drop fail-safe; the old
      // trajectory (if any) continues to its normal end.
      pending_armed_.store(false, std::memory_order_release);
      pending_.clear();
      swap_missed_.fetch_add(1, std::memory_order_relaxed);
    }
  }
  wr_lock_.unlock();
  if (promoted) wait_cv_.notify_all();
  return promoted;
}

void RtStream::cut(double now, double stop_s) {
  Desc s;
  if (!read_desc(s) || s.buf < 0) return;
  Eigen::VectorXd q(6), qd(6);
  bool done = false;
  if (!eval(s, now, q, qd, done)) return;
  const int n_rows_req =
      (done || stop_s <= 0.0) ? 2 : std::max(2, int(std::ceil(stop_s / s.dt)) + 1);
  Eigen::MatrixXd Q(n_rows_req, 6), V(n_rows_req, 6), A;
  if (done || stop_s <= 0.0) {
    Q.row(0) = Q.row(1) = q.transpose();
    V.setZero();
  } else {
    // stop_profile: Q = q + v*T*(s - s^3 + 0.5 s^4); V = v*(1-3s^2+2s^3)
    const double T = stop_s;
    for (int k = 0; k < n_rows_req; ++k) {
      const double x = double(k) / double(n_rows_req - 1);
      Q.row(k) = (q.transpose() +
                  qd.transpose() * T * (x - x * x * x + 0.5 * x * x * x * x));
      V.row(k) = qd.transpose() * (1.0 - 3 * x * x + 2 * x * x * x);
    }
  }
  // load() parity: A = gradient(V, dt); rest_ends=False => only A[-1]=0.
  A = Eigen::MatrixXd::Zero(n_rows_req, 6);
  for (int k = 0; k < n_rows_req; ++k) {
    if (k == 0)
      A.row(0) = (V.row(1) - V.row(0)) / s.dt;
    else if (k == n_rows_req - 1)
      A.row(k) = (V.row(k) - V.row(k - 1)) / s.dt;
    else
      A.row(k) = (V.row(k + 1) - V.row(k - 1)) / (2 * s.dt);
  }
  A.row(n_rows_req - 1).setZero();
  load(Q, V, A, s.dt, now);
}

bool RtStream::wait_gen_end(uint64_t g, double timeout_s) {
  const double deadline = mono_s() + timeout_s;
  std::unique_lock<std::mutex> lk(wait_mu_);
  while (gen() == g) {
    const double rem = deadline - mono_s();
    if (rem <= 0.0) return false;
    wait_cv_.wait_for(lk, std::chrono::duration<double>(rem));
  }
  return true;
}

// ===========================================================================
// RtMotionTrace
// ===========================================================================
void RtMotionTrace::enable(size_t capacity) {
  const size_t cols = 2 + 5 * 6 + 1 + 3;  // n=6 fixed layout
  cap_ = std::max<size_t>(64, capacity);
  t_.assign(cap_, std::nan(""));
  data_ = Eigen::MatrixXf::Constant(cap_, cols,
                                    std::numeric_limits<float>::quiet_NaN());
  idx_ = 0;
  n_written_ = 0;
  enabled_ = true;
}

void RtMotionTrace::tick(double t, int64_t gen, float cb_ms,
                         const double* q_cmd, const double* qd_cmd,
                         const bool* st_ok, const float* q_meas,
                         const float* v_meas, const float* tau_meas,
                         double tau_ff0, double grip_pos,
                         double grip_target, int grip_state) {
  if (!enabled_) return;
  const size_t i = idx_;
  t_[i] = t;
  int c = 0;
  data_(i, c++) = float(gen);
  data_(i, c++) = cb_ms;
  for (int j = 0; j < 6; ++j) data_(i, c++) = float(q_cmd[j]);
  for (int j = 0; j < 6; ++j) data_(i, c++) = float(qd_cmd[j]);
  for (int j = 0; j < 6; ++j)
    data_(i, c++) = st_ok[j] ? q_meas[j] : std::numeric_limits<float>::quiet_NaN();
  for (int j = 0; j < 6; ++j)
    data_(i, c++) = st_ok[j] ? v_meas[j] : std::numeric_limits<float>::quiet_NaN();
  for (int j = 0; j < 6; ++j)
    data_(i, c++) = st_ok[j] ? tau_meas[j] : std::numeric_limits<float>::quiet_NaN();
  data_(i, c++) = float(tau_ff0);
  if (grip_valid_) {
    data_(i, c++) = float(grip_pos);
    data_(i, c++) = float(grip_target);
    data_(i, c++) = float(grip_state);
  } else {
    data_(i, c++) = std::numeric_limits<float>::quiet_NaN();
    data_(i, c++) = std::numeric_limits<float>::quiet_NaN();
    data_(i, c++) = std::numeric_limits<float>::quiet_NaN();
  }
  idx_ = (i + 1) % cap_;
  ++n_written_;
}

void RtMotionTrace::mark(std::string label, std::string meta_json,
                         double t_wall) {
  std::lock_guard<std::mutex> g(marks_mu_);
  marks_.emplace_back(n_written_, mono_s(), t_wall, std::move(label),
                      std::move(meta_json));
}

bool RtMotionTrace::dump_arrays(std::vector<double>& t_out,
                                Eigen::MatrixXf& data_out) const {
  const size_t n = std::min(n_written_, cap_);
  if (n == 0) return false;
  t_out.resize(n);
  data_out.resize(n, data_.cols());
  if (n_written_ <= cap_) {
    std::copy(t_.begin(), t_.begin() + n, t_out.begin());
    data_out = data_.topRows(n);
  } else {
    const size_t k = idx_;
    for (size_t r = 0; r < n; ++r) {
      const size_t src = (k + r) % cap_;
      t_out[r] = t_[src];
      data_out.row(r) = data_.row(src);
    }
  }
  return true;
}

}  // namespace rebot
