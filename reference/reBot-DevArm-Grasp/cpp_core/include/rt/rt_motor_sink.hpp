// [领域: rt] 电机驱动抽象接口（MotorSink / AbiMotorSink / MockMotorAbi，零 pybind11 依赖）。
// 契约：has_value==0 或非有限位置必须按“反馈缺失”上报（false），严禁伪造 0.0 rad；
// AbiMotorSink 仅借用实机非持有指针，MockMotorAbi 析构时统一注销 g_mock_reg 全局句柄防悬空 UAF。
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace rebot {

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

}  // namespace rebot
