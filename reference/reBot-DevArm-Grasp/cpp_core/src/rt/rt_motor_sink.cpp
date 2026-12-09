// [领域: rt] 实机 ABI 动态加载电机 Sink 与离线 MockMotorAbi 二阶仿真桩实现（零 pybind11 依赖）。
#include "rt/rt_motor_sink.hpp"
#include "rt/rt_detail.hpp"

#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

namespace rebot {

// ===========================================================================
// AbiMotorSink
// ===========================================================================
bool load_abi_fn_table(AbiFnTable& out, const std::string& expect_version,
                       std::string& err, const std::string& so_path) {
  // Python 侧 motorbridge 通常已将 DSO 载入进程；优先 RTLD_NOLOAD 复用同一句柄，避免重复全局状态初始化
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

MockMotorAbi::~MockMotorAbi() {
  // Deregister every handle this mock published: the sink-side lambdas
  // look handles up in g_mock_reg — a stale entry would hand a dangling
  // MockMotorAbi* to any core that outlives the mock (20261209-03 T1).
  std::lock_guard<std::mutex> g(g_mock_reg_mu);
  auto* m = g_mock_reg();
  for (auto& mot : motors_) m->erase(&mot);
  m->erase(&ctrl_token_);
}

}  // namespace rebot
