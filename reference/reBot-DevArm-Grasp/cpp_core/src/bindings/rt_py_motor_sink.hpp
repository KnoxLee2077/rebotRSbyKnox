// [领域: bindings] 仅离线旧桩用的 Python 回调电机 Sink；每次读取/下发均取 GIL，实机禁用（实机固定走 AbiMotorSink）。
#pragma once

#include <utility>
#include <vector>
#include <pybind11/pybind11.h>
#include "rt/rt_motor_sink.hpp"

namespace rebot {

// --- python callback sink --------------------------------------------------
// For legacy offline stubs whose "motors" are Python objects without a
// native _ptr. Every call acquires the GIL — used only where no real ABI
// exists (not the hardware path, which always takes AbiMotorSink).
class PyCallbackMotorSink : public MotorSink {
 public:
  // poll_obj: object with _poll_feedback() (the JointGroup).
  // motors: list of objects with get_state()/send_mit()/send_pos_vel().
  PyCallbackMotorSink(pybind11::object poll_obj,
                      std::vector<pybind11::object> motors)
      : poll_obj_(std::move(poll_obj)), motors_(std::move(motors)) {}
  ~PyCallbackMotorSink() override {
    pybind11::gil_scoped_acquire g;
    poll_obj_ = pybind11::object();
    motors_.clear();
  }
  void poll_feedback() override {
    pybind11::gil_scoped_acquire g;
    if (!poll_obj_.is_none()) poll_obj_.attr("_poll_feedback")();
  }
  void request_feedback() override {
    pybind11::gil_scoped_acquire g;
    for (auto& m : motors_) m.attr("request_feedback")();
    if (!poll_obj_.is_none()) poll_obj_.attr("_poll_feedback")();
  }
  bool get_state(int i, RtMotorState& out) override {
    pybind11::gil_scoped_acquire g;
    pybind11::object st = motors_.at(size_t(i)).attr("get_state")();
    if (st.is_none()) return false;
    out.has_value = true;
    out.pos = pybind11::cast<float>(st.attr("pos"));
    out.vel = pybind11::cast<float>(st.attr("vel"));
    out.torq = pybind11::cast<float>(st.attr("torq"));
    return true;
  }
  void send_mit(int i, float pos, float vel, float kp, float kd,
                float tau) override {
    pybind11::gil_scoped_acquire g;
    motors_.at(size_t(i)).attr("send_mit")(pos, vel, kp, kd, tau);
  }
  void send_pos_vel(int i, float pos, float vlim) override {
    pybind11::gil_scoped_acquire g;
    motors_.at(size_t(i)).attr("send_pos_vel")(pos, vlim);
  }

 private:
  pybind11::object poll_obj_;
  std::vector<pybind11::object> motors_;
};

}  // namespace rebot
