// RtLoopCore implementation (task book 20261124-01 T6).
// Every normal-branch tick is a line-by-line port of
// grasp_driver._loop_cb_impl + _send_arm_frame + _j1_friction_extra +
// _compute_inertia_extra + _monitor_tick + SetpointStream.tick +
// deadline_control_loop. See rt_loop_core.hpp for the rules.
#include "rt/rt_loop_core.hpp"
#include "teleop/teleop_core.hpp"

#include <dlfcn.h>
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

// CLOCK_MONOTONIC == CPython perf_counter on Linux.
static inline double mono_s() {
  timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return double(ts.tv_sec) + double(ts.tv_nsec) * 1e-9;
}
static inline double wall_s() {
  timespec ts;
  clock_gettime(CLOCK_REALTIME, &ts);
  return double(ts.tv_sec) + double(ts.tv_nsec) * 1e-9;
}
static inline void sleep_until(double t_abs) {
  timespec ts{time_t(t_abs), long((t_abs - std::floor(t_abs)) * 1e9)};
  clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr);
}

// ===========================================================================
// AbiMotorSink
// ===========================================================================
bool load_abi_fn_table(AbiFnTable& out, const std::string& expect_version,
                       std::string& err, const std::string& so_path) {
  // The python motorbridge already loaded the DSO into this process —
  // RTLD_NOLOAD reuses that handle (no duplicate initialisation).
  void* so = nullptr;
  if (!so_path.empty()) {
    so = dlopen(so_path.c_str(), RTLD_NOW | RTLD_NOLOAD);
    if (!so) so = dlopen(so_path.c_str(), RTLD_NOW | RTLD_LOCAL);
  }
  if (!so) {
    so = dlopen("libmotor_abi.so", RTLD_NOW | RTLD_NOLOAD);
    if (!so) so = dlopen("libmotor_abi.so", RTLD_NOW | RTLD_LOCAL);
  }
  if (!so) {
    const char* dlerr = dlerror();
    err = std::string("dlopen libmotor_abi.so") +
          (so_path.empty() ? "" : (" (" + so_path + ")")) +
          " failed: " + (dlerr ? dlerr : "unknown");
    return false;
  }
  auto sym = [&](const char* n) -> void* {
    dlerror();
    void* p = dlsym(so, n);
    const char* e = dlerror();
    if (e) {
      err = std::string("dlsym ") + n + ": " + e;
      return nullptr;
    }
    return p;
  };
  out.motor_abi_version =
      reinterpret_cast<decltype(out.motor_abi_version)>(sym("motor_abi_version"));
  out.motor_controller_poll_feedback_once = reinterpret_cast<decltype(
      out.motor_controller_poll_feedback_once)>(
      sym("motor_controller_poll_feedback_once"));
  out.motor_handle_request_feedback = reinterpret_cast<decltype(
      out.motor_handle_request_feedback)>(sym("motor_handle_request_feedback"));
  out.motor_handle_get_state = reinterpret_cast<decltype(
      out.motor_handle_get_state)>(sym("motor_handle_get_state"));
  out.motor_handle_send_mit = reinterpret_cast<decltype(
      out.motor_handle_send_mit)>(sym("motor_handle_send_mit"));
  out.motor_handle_send_pos_vel = reinterpret_cast<decltype(
      out.motor_handle_send_pos_vel)>(sym("motor_handle_send_pos_vel"));
  out.motor_handle_robstride_get_param_f32 = reinterpret_cast<decltype(
      out.motor_handle_robstride_get_param_f32)>(
      sym("motor_handle_robstride_get_param_f32"));
  if (!out.motor_abi_version || !out.motor_controller_poll_feedback_once ||
      !out.motor_handle_request_feedback || !out.motor_handle_get_state ||
      !out.motor_handle_send_mit || !out.motor_handle_send_pos_vel ||
      !out.motor_handle_robstride_get_param_f32) {
    if (err.empty()) err = "incomplete motor ABI symbols";
    return false;
  }
  if (!expect_version.empty()) {
    const char* v = out.motor_abi_version();
    if (!v || std::string(v) != expect_version) {
      err = std::string("motor ABI version mismatch: got ") +
            (v ? v : "?") + ", expected " + expect_version;
      return false;
    }
  }
  return true;
}

AbiMotorSink::AbiMotorSink(const AbiFnTable& table,
                           std::vector<void*> controllers,
                           std::vector<void*> handles)
    : t_(table), ctrls_(std::move(controllers)), h_(std::move(handles)) {}

void AbiMotorSink::poll_feedback() {
  for (void* c : ctrls_) (void)t_.motor_controller_poll_feedback_once(c);
}

void AbiMotorSink::request_feedback() {
  for (void* h : h_) (void)t_.motor_handle_request_feedback(h);
  poll_feedback();
}

bool AbiMotorSink::get_state(int i, RtMotorState& out) {
  AbiMotorState st;
  if (t_.motor_handle_get_state(h_.at(size_t(i)), &st) != 0 || !st.has_value)
    return false;
  out.has_value = true;
  out.pos = st.pos;
  out.vel = st.vel;
  out.torq = st.torq;
  out.status_code = st.status_code;
  out.t_mos = st.t_mos;
  return true;
}

bool AbiMotorSink::sdo_pos_f32(int i, float& out) {
  return t_.motor_handle_robstride_get_param_f32(h_.at(size_t(i)), 0x7019,
                                                 1000, &out) == 0;
}

void AbiMotorSink::send_mit(int i, float pos, float vel, float kp, float kd,
                            float tau) {
  (void)t_.motor_handle_send_mit(h_.at(size_t(i)), pos, vel, kp, kd, tau);
}

void AbiMotorSink::send_pos_vel(int i, float pos, float vlim) {
  (void)t_.motor_handle_send_pos_vel(h_.at(size_t(i)), pos, vlim);
}

// ===========================================================================
// MockMotorAbi — same AbiFnTable, offline only
// ===========================================================================
struct MockMotorAbi::Impl {
  std::mutex mu;
  std::vector<std::vector<MockSentFrame>> frames;
  std::vector<std::array<double, 3>> plant;  // stiffness, damping, mass
  std::vector<bool> sdo_override;
  std::vector<float> sdo_val;
  bool freeze_plant = false;
  uint64_t polls = 0, requests = 0;
};

namespace {
std::mutex g_mock_reg_mu;
std::unordered_map<void*, MockMotorAbi*>* g_mock_reg() {
  static auto* m = new std::unordered_map<void*, MockMotorAbi*>();
  return m;
}
}  // namespace

MockMotorAbi::MockMotorAbi(int n_arm) : impl_(new Impl) {
  motors_.resize(size_t(n_arm));
  impl_->frames.resize(size_t(n_arm));
  impl_->plant.resize(size_t(n_arm), {9.0, 0.8, 0.05});
  impl_->sdo_override.resize(size_t(n_arm), false);
  impl_->sdo_val.resize(size_t(n_arm), 0.0f);
  for (int i = 0; i < n_arm; ++i) {
    auto& m = motors_[size_t(i)];
    m.st.has_value = 1;
    m.st.can_id = uint8_t(i + 1);
    // Each handle token doubles as a registered key into the mock.
    {
      std::lock_guard<std::mutex> g(g_mock_reg_mu);
      (*g_mock_reg())[&m] = this;
    }
  }
  {
    std::lock_guard<std::mutex> g(g_mock_reg_mu);
    (*g_mock_reg())[&ctrl_token_] = this;
  }
  table_.motor_abi_version = []() -> const char* { return "0.5.6-mock"; };
  table_.motor_controller_poll_feedback_once = [](void* ctrl) -> int32_t {
    std::lock_guard<std::mutex> g(g_mock_reg_mu);
    auto it = g_mock_reg()->find(ctrl);
    if (it == g_mock_reg()->end()) return -1;
    it->second->impl_->polls++;
    return 0;
  };
  table_.motor_handle_request_feedback = [](void* h) -> int32_t {
    std::lock_guard<std::mutex> g(g_mock_reg_mu);
    auto it = g_mock_reg()->find(h);
    if (it == g_mock_reg()->end()) return -1;
    it->second->impl_->requests++;
    return 0;
  };
  table_.motor_handle_get_state = [](void* h, AbiMotorState* out) -> int32_t {
    std::lock_guard<std::mutex> g(g_mock_reg_mu);
    auto it = g_mock_reg()->find(h);
    if (it == g_mock_reg()->end()) return -1;
    *out = static_cast<MockMotorState*>(h)->st;
    return 0;
  };
  table_.motor_handle_send_mit = [](void* h, float pos, float vel, float kp,
                                    float kd, float tau) -> int32_t {
    std::lock_guard<std::mutex> g(g_mock_reg_mu);
    auto it = g_mock_reg()->find(h);
    if (it == g_mock_reg()->end()) return -1;
    MockMotorAbi* self = it->second;
    auto* mot = static_cast<MockMotorState*>(h);
    const int idx = int(mot - self->motors_.data());
    self->impl_->frames[size_t(idx)].push_back(
        {0, pos, vel, kp, kd, tau, 0.0f, mono_s()});
    // 2nd-order plant input: the MIT torque is stiffness/damping PD + ff.
    if (!self->impl_->freeze_plant) {
      auto& pl = self->impl_->plant[size_t(idx)];
      const double u = double(kp) * (pos - mot->sim_pos) +
                       double(kd) * (vel - mot->sim_vel) + double(tau);
      mot->sim_vel += (u / std::max(pl[2], 1e-6)) * 0.002;  // ~500 Hz step
      mot->sim_pos += mot->sim_vel * 0.002;
      mot->st.pos = float(mot->sim_pos);
      mot->st.vel = float(mot->sim_vel);
      mot->st.torq = float(u);
    }
    return 0;
  };
  table_.motor_handle_send_pos_vel = [](void* h, float pos,
                                        float vlim) -> int32_t {
    std::lock_guard<std::mutex> g(g_mock_reg_mu);
    auto it = g_mock_reg()->find(h);
    if (it == g_mock_reg()->end()) return -1;
    MockMotorAbi* self = it->second;
    auto* mot = static_cast<MockMotorState*>(h);
    const int idx = int(mot - self->motors_.data());
    self->impl_->frames[size_t(idx)].push_back(
        {1, pos, 0.0f, 0.0f, 0.0f, 0.0f, vlim, mono_s()});
    return 0;
  };
  table_.motor_handle_robstride_get_param_f32 =
      [](void* h, uint16_t param, uint32_t /*timeout_ms*/,
         float* out) -> int32_t {
    if (param != 0x7019) return -1;
    std::lock_guard<std::mutex> g(g_mock_reg_mu);
    auto it = g_mock_reg()->find(h);
    if (it == g_mock_reg()->end()) return -1;
    MockMotorAbi* self = it->second;
    auto* mot = static_cast<MockMotorState*>(h);
    const size_t idx = size_t(mot - self->motors_.data());
    if (idx < self->impl_->sdo_override.size() &&
        self->impl_->sdo_override[idx]) {
      *out = self->impl_->sdo_val[idx];
      return 0;
    }
    *out = mot->st.pos;
    return 0;
  };
}

void MockMotorAbi::set_state(int i, double pos, double vel, double torq,
                             bool has_value) {
  std::lock_guard<std::mutex> g(impl_->mu);
  auto& m = motors_.at(size_t(i));
  m.st.has_value = has_value ? 1 : 0;
  m.st.pos = float(pos);
  m.st.vel = float(vel);
  m.st.torq = float(torq);
  m.sim_pos = pos;
  m.sim_vel = vel;
}

void MockMotorAbi::set_fault(int i, int status_code) {
  std::lock_guard<std::mutex> g(impl_->mu);
  motors_.at(size_t(i)).st.status_code = uint8_t(status_code);
}

void MockMotorAbi::set_t_mos(int i, float t_mos) {
  std::lock_guard<std::mutex> g(impl_->mu);
  motors_.at(size_t(i)).st.t_mos = t_mos;
}

void MockMotorAbi::set_sdo_override(int i, bool enabled, float val) {
  std::lock_guard<std::mutex> g(impl_->mu);
  impl_->sdo_override.at(size_t(i)) = enabled;
  impl_->sdo_val.at(size_t(i)) = val;
}

void MockMotorAbi::set_freeze_plant(bool freeze) {
  std::lock_guard<std::mutex> g(impl_->mu);
  impl_->freeze_plant = freeze;
}

void MockMotorAbi::set_plant(int i, double stiffness, double damping,
                             double mass) {
  std::lock_guard<std::mutex> g(impl_->mu);
  impl_->plant.at(size_t(i)) = {stiffness, damping, mass};
}

void MockMotorAbi::tick_plant(double /*dt*/) { /* integrated in send_mit */ }

int MockMotorAbi::sent_count(int i) const {
  std::lock_guard<std::mutex> g(impl_->mu);
  return int(impl_->frames.at(size_t(i)).size());
}

MockSentFrame MockMotorAbi::sent_at(int i, int k) const {
  std::lock_guard<std::mutex> g(impl_->mu);
  return impl_->frames.at(size_t(i)).at(size_t(k));
}

double MockMotorAbi::sent_time(int i, int k) const {
  std::lock_guard<std::mutex> g(impl_->mu);
  return impl_->frames.at(size_t(i)).at(size_t(k)).t;
}

int MockMotorAbi::poll_count() const {
  std::lock_guard<std::mutex> g(impl_->mu);
  return int(impl_->polls);
}

int MockMotorAbi::request_count() const {
  std::lock_guard<std::mutex> g(impl_->mu);
  return int(impl_->requests);
}

void MockMotorAbi::clear_frames() {
  std::lock_guard<std::mutex> g(impl_->mu);
  for (auto& v : impl_->frames) v.clear();
}

// ===========================================================================
// PyCallbackMotorSink — legacy python stubs (GIL per call)
// ===========================================================================
PyCallbackMotorSink::PyCallbackMotorSink(pybind11::object poll_obj,
                                         std::vector<pybind11::object> motors)
    : poll_obj_(std::move(poll_obj)), motors_(std::move(motors)) {}

PyCallbackMotorSink::~PyCallbackMotorSink() {
  py::gil_scoped_acquire g;
  poll_obj_ = py::object();
  motors_.clear();
}

void PyCallbackMotorSink::poll_feedback() {
  py::gil_scoped_acquire g;
  if (!poll_obj_.is_none()) poll_obj_.attr("_poll_feedback")();
}

void PyCallbackMotorSink::request_feedback() {
  py::gil_scoped_acquire g;
  for (auto& m : motors_) m.attr("request_feedback")();
  if (!poll_obj_.is_none()) poll_obj_.attr("_poll_feedback")();
}

bool PyCallbackMotorSink::get_state(int i, RtMotorState& out) {
  py::gil_scoped_acquire g;
  py::object st = motors_.at(size_t(i)).attr("get_state")();
  if (st.is_none()) return false;
  out.has_value = true;
  out.pos = py::cast<float>(st.attr("pos"));
  out.vel = py::cast<float>(st.attr("vel"));
  out.torq = py::cast<float>(st.attr("torq"));
  return true;
}

void PyCallbackMotorSink::send_mit(int i, float pos, float vel, float kp,
                                   float kd, float tau) {
  py::gil_scoped_acquire g;
  motors_.at(size_t(i)).attr("send_mit")(pos, vel, kp, kd, tau);
}

void PyCallbackMotorSink::send_pos_vel(int i, float pos, float vlim) {
  py::gil_scoped_acquire g;
  motors_.at(size_t(i)).attr("send_pos_vel")(pos, vlim);
}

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
  if (!meas_ok) return;  // missing snapshot = unknown; never compute on 0.0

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

MockMotorAbi::~MockMotorAbi() {
  // Deregister every handle this mock published: the sink-side lambdas
  // look handles up in g_mock_reg — a stale entry would hand a dangling
  // MockMotorAbi* to any core that outlives the mock (20261209-03 T1).
  std::lock_guard<std::mutex> g(g_mock_reg_mu);
  auto* m = g_mock_reg();
  for (auto& mot : motors_) m->erase(&mot);
  m->erase(&ctrl_token_);
}

bool RtLoopCore::stop_and_join() {
  stop_.store(true);
  // wait until the loop observes the flag (<= 10 ticks / 50 ms min)
  const double deadline = mono_s() + std::max(10.0 * cfg_.dt, 0.05);
  while (running_.load() && mono_s() < deadline)
    std::this_thread::sleep_for(std::chrono::microseconds(200));
  return !running_.load();
}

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

void RtLoopCore::tl_maybe_swap_cfg() {
  // RT thread only: stage tl_cfg_pending_ -> tl_active_cfg_ while TEACH_OFF.
  if (teach_state_.load(std::memory_order_acquire) != TEACH_OFF) return;
  const uint64_t s0 = tl_cfg_seq_.load(std::memory_order_acquire);
  if (s0 == tl_cfg_applied_seq_ || (s0 & 1)) return;  // none / write in progress
  tl_active_cfg_ = tl_cfg_pending_;
  if (tl_cfg_seq_.load(std::memory_order_acquire) != s0) return;  // torn
  tl_cfg_applied_seq_ = s0;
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
