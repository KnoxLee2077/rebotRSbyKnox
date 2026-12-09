// [领域: bindings] RtSharedState、MotorSink/MockMotorAbi/PyCallbackMotorSink 与 RtLoopCore 绑定（含原生 N3 解析）。
// rebot cpp_core — real-time loop/shared-state bindings (split from
// bindings.cpp, task book 20261125-04 T1). Move-only: the binding bodies are
// the original ones.
#include "bindings/bindings_common.hpp"
#include "bindings/rt_py_motor_sink.hpp"
#include "rt/rt_loop_core.hpp"
#include "common/seqlock_vec.hpp"

namespace {

// Shared estop-subdict parser (ctor cfg["estop"] + configure_native_estop):
// only overrides keys present in `ed` — 20261209-03 T1.
void parse_rt_estop_config(const py::dict& ed,
                           rebot::RtLoopConfig::RtEstopConfig& dst) {
  if (ed.contains("freeze_decel_rad_s2"))
    dst.freeze_decel_rad_s2 = py::cast<double>(ed["freeze_decel_rad_s2"]);
  if (ed.contains("freeze_max_ramp_s"))
    dst.freeze_max_ramp_s = py::cast<double>(ed["freeze_max_ramp_s"]);
  if (ed.contains("pause_ramp_s"))
    dst.pause_ramp_s = py::cast<double>(ed["pause_ramp_s"]);
  if (ed.contains("resume_ramp_s"))
    dst.resume_ramp_s = py::cast<double>(ed["resume_ramp_s"]);
  if (ed.contains("retrace_dt"))
    dst.retrace_dt = py::cast<double>(ed["retrace_dt"]);
  if (ed.contains("hold_only"))
    dst.hold_only = py::cast<bool>(ed["hold_only"]);
}

inline std::string resolve_motorbridge_so_path(const std::string& explicit_path) {
  if (!explicit_path.empty()) return explicit_path;
  try {
    py::object abi_cls = py::module_::import("motorbridge.abi").attr("Abi");
    py::object abi_inst = abi_cls();
    py::object lib_obj = abi_inst.attr("lib");
    if (py::hasattr(lib_obj, "_name")) {
      py::object name_obj = lib_obj.attr("_name");
      if (!name_obj.is_none()) return py::cast<std::string>(name_obj);
    }
  } catch (const std::exception&) {
  }
  return "";
}

}  // namespace

void register_rt(py::module_& m) {
  // ---------------------------------------------------------------------
  // T5: single-writer SeqLock shared 6-vectors.
  // ---------------------------------------------------------------------
  py::class_<rebot::RtSharedState>(m, "RtSharedState")
      .def(py::init<>())
      .def_static("channel_names", [] {
        py::list out;
        for (int c = 0; c < rebot::CH_COUNT; ++c)
          out.append(rebot::rt_channel_name(c));
        return out;
      })
      // Python commit: exactly 6 finite doubles, or None (disable flag —
      // the proxy layer only uses None for vlim_override). On any
      // validation failure the previous committed value is kept.
      .def("commit",
           [](rebot::RtSharedState& self, const std::string& name,
              py::object value) {
             const int ch = rebot::rt_channel_index(name);
             if (ch < 0) throw py::value_error("unknown channel " + name);
             if (value.is_none()) {
               double zeros[6] = {};
               self.cmd[ch].write(zeros, false);
               return;
             }
             Eigen::VectorXd v;
             try {
               v = py::cast<Eigen::VectorXd>(value);
             } catch (const py::cast_error&) {
               throw py::value_error(
                   "shared vec6 commit needs a 6-element numeric sequence "
                   "or None");
             }
             if (v.size() != 6)
               throw py::value_error("shared vec6 must have exactly 6 "
                                     "elements, got " +
                                     std::to_string(v.size()));
             if (!v.allFinite())
               throw py::value_error("shared vec6 rejected NaN/inf; "
                                     "previous value kept");
             self.cmd[ch].write(v.data(), true);
           })
      // Raw slot reads -> (values | None, epoch). `read` implements the
      // Python rule (pending cmd while unadopted, else live state).
      .def("read_cmd",
           [](rebot::RtSharedState& self, const std::string& name) {
             const int ch = rebot::rt_channel_index(name);
             if (ch < 0) throw py::value_error("unknown channel " + name);
             double buf[6];
             uint64_t ep;
             bool en;
             if (!self.cmd[ch].read(buf, &ep, &en))
               throw py::value_error("torn cmd slot " + name);
             Eigen::VectorXd v = Eigen::Map<Eigen::VectorXd>(buf, 6);
             return py::make_tuple(en ? py::cast(v) : py::none(), ep);
           })
      .def("read_state",
           [](rebot::RtSharedState& self, const std::string& name) {
             const int ch = rebot::rt_channel_index(name);
             if (ch < 0) throw py::value_error("unknown channel " + name);
             double buf[6];
             uint64_t ep, src;
             bool en;
             if (!self.state[ch].read(buf, &ep, &en, &src))
               throw py::value_error("torn state slot " + name);
             Eigen::VectorXd v = Eigen::Map<Eigen::VectorXd>(buf, 6);
             return py::make_tuple(en ? py::cast(v) : py::none(), ep, src);
           })
      .def("read",
           [](rebot::RtSharedState& self, const std::string& name) {
             const int ch = rebot::rt_channel_index(name);
             if (ch < 0) throw py::value_error("unknown channel " + name);
             double cb[6], sb[6];
             uint64_t cep = 0, sep = 0, ssrc = 0;
             bool cen = true, sen = true;
             const bool cok = self.cmd[ch].read(cb, &cep, &cen);
             const bool sok = self.state[ch].read(sb, &sep, &sen, &ssrc);
             if (cok && cep != ssrc) {  // pending python commit
               Eigen::VectorXd v = Eigen::Map<Eigen::VectorXd>(cb, 6);
               return py::make_tuple(cen ? py::cast(v) : py::none(), cep);
             }
             if (sok) {
               Eigen::VectorXd v = Eigen::Map<Eigen::VectorXd>(sb, 6);
               return py::make_tuple(sen ? py::cast(v) : py::none(), sep);
             }
             if (cok) {  // state never written (loop not started)
               Eigen::VectorXd v = Eigen::Map<Eigen::VectorXd>(cb, 6);
               return py::make_tuple(cen ? py::cast(v) : py::none(), cep);
             }
             throw py::value_error("unreadable channel " + name);
           })
      .def("epoch",
           [](rebot::RtSharedState& self, const std::string& name) {
             const int ch = rebot::rt_channel_index(name);
             if (ch < 0) throw py::value_error("unknown channel " + name);
             double buf[6];
             uint64_t ep = 0;
             self.cmd[ch].read(buf, &ep);
             return ep;
           })
      // RT side: adopt pending cmd commits -> {channel: True} changed.
      .def("consume",
           [](rebot::RtSharedState& self) {
             const uint64_t mask = self.consume();
             py::dict out;
             for (int c = 0; c < rebot::CH_COUNT; ++c)
               if (mask & (1ull << c))
                 out[rebot::rt_channel_name(c)] = true;
             return out;
           })
      .def("publish",
           [](rebot::RtSharedState& self, const std::string& name,
              const Eigen::VectorXd& v) {
             const int ch = rebot::rt_channel_index(name);
             if (ch < 0) throw py::value_error("unknown channel " + name);
             if (v.size() != 6 || !v.allFinite())
               throw py::value_error("publish needs 6 finite values");
             self.publish(ch, v.data());
           })
      .def("sync_baseline", &rebot::RtSharedState::sync_baseline);

  // ---------------------------------------------------------------------
  // T6: RtLoopCore — C++ 500 Hz loop + ABI sink + mock + python sink.
  // ---------------------------------------------------------------------
  m.def(
      "probe_motor_abi",
      [](const std::string& expect_version, const std::string& so_path) {
        const std::string resolved = resolve_motorbridge_so_path(so_path);
        rebot::AbiFnTable t;
        std::string err;
        if (!rebot::load_abi_fn_table(t, expect_version, err, resolved))
          throw py::value_error(err);
        const char* v = t.motor_abi_version ? t.motor_abi_version() : "";
        return py::make_tuple(resolved, std::string(v ? v : ""));
      },
      py::arg("expect_version") = "0.5.6", py::arg("so_path") = "");

  py::class_<rebot::MotorSink, std::shared_ptr<rebot::MotorSink>>(m,
                                                                "MotorSink");

  py::class_<rebot::AbiMotorSink, rebot::MotorSink,
             std::shared_ptr<rebot::AbiMotorSink>>(m, "AbiMotorSink")
      // ctrl_ptrs/handle_ptrs: raw integer pointers from the live
      // motorbridge objects (controller._ptr per unique vendor,
      // motor._ptr per arm joint).
      .def(py::init([](const std::vector<uintptr_t>& ctrl_ptrs,
                       const std::vector<uintptr_t>& handle_ptrs,
                       const std::string& expect_version,
                       const std::string& so_path) {
             const std::string resolved = resolve_motorbridge_so_path(so_path);
             rebot::AbiFnTable t;
             std::string err;
             if (!rebot::load_abi_fn_table(t, expect_version, err, resolved))
               throw py::value_error(err);
             std::vector<void*> c, h;
             c.reserve(ctrl_ptrs.size());
             h.reserve(handle_ptrs.size());
             for (uintptr_t p : ctrl_ptrs)
               c.push_back(reinterpret_cast<void*>(p));
             for (uintptr_t p : handle_ptrs)
               h.push_back(reinterpret_cast<void*>(p));
             return std::make_shared<rebot::AbiMotorSink>(t, std::move(c),
                                                        std::move(h));
           }),
           py::arg("controller_ptrs"), py::arg("handle_ptrs"),
           py::arg("expect_version") = "0.5.6", py::arg("so_path") = "");

  py::class_<rebot::MockMotorAbi, std::shared_ptr<rebot::MockMotorAbi>>(
      m, "MockMotorAbi")
      .def(py::init<int>(), py::arg("n_arm") = 6)
      .def("make_sink",
           [](rebot::MockMotorAbi& self) {
             std::vector<void*> h;
             for (int i = 0; i < 6; ++i) h.push_back(self.handle(i));
             return std::make_shared<rebot::AbiMotorSink>(
                 self.table(), std::vector<void*>{self.controller()},
                 std::move(h));
           })
      .def("set_state", &rebot::MockMotorAbi::set_state, py::arg("i"),
           py::arg("pos"), py::arg("vel"), py::arg("torq"),
           py::arg("has_value") = true)
      .def("set_fault", &rebot::MockMotorAbi::set_fault)
      .def("set_t_mos", &rebot::MockMotorAbi::set_t_mos)
      .def("set_sdo_override", &rebot::MockMotorAbi::set_sdo_override)
      .def("set_freeze_plant", &rebot::MockMotorAbi::set_freeze_plant)
      .def("set_plant", &rebot::MockMotorAbi::set_plant)
      .def("tick_plant", &rebot::MockMotorAbi::tick_plant)
      .def("sent_count", &rebot::MockMotorAbi::sent_count)
      .def("sent_frame",
           [](rebot::MockMotorAbi& self, int i, int k) {
             const rebot::MockSentFrame f = self.sent_at(i, k);
             return py::dict(py::arg("kind") = f.kind, py::arg("pos") = f.pos,
                             py::arg("vel") = f.vel, py::arg("kp") = f.kp,
                             py::arg("kd") = f.kd, py::arg("tau") = f.tau,
                             py::arg("vlim") = f.vlim, py::arg("t") = f.t);
           })
      .def("sent_time", &rebot::MockMotorAbi::sent_time)
      .def("poll_count", &rebot::MockMotorAbi::poll_count)
      .def("request_count", &rebot::MockMotorAbi::request_count)
      .def("clear_frames", &rebot::MockMotorAbi::clear_frames);

  py::class_<rebot::PyCallbackMotorSink, rebot::MotorSink,
             std::shared_ptr<rebot::PyCallbackMotorSink>>(m,
                                                        "PyCallbackMotorSink")
      .def(py::init<py::object, std::vector<py::object>>(),
           py::arg("poll_obj"), py::arg("motors"));

  py::class_<rebot::RtLoopCore, std::shared_ptr<rebot::RtLoopCore>>(
      m, "RtLoopCore")
      .def(py::init([](const std::string& urdf_path,
                       const std::string& ee_frame, int n_ctrl,
                       const py::dict& d) {
             rebot::RtLoopConfig c;
             auto num = [&](const char* k, double& dst) {
               if (d.contains(k)) dst = py::cast<double>(d[k]);
             };
             auto flag = [&](const char* k, bool& dst) {
               if (d.contains(k)) dst = py::cast<bool>(d[k]);
             };
             num("dt", c.dt);
             if (d.contains("rt_priority"))
               c.rt_priority = py::cast<int>(d["rt_priority"]);
             if (d.contains("mode"))
               c.mode_mit = py::cast<std::string>(d["mode"]) == "mit";
             flag("use_gravity_ff", c.use_gravity_ff);
             num("vel_ff_gain", c.vel_ff_gain);
             num("vel_ff_max", c.vel_ff_max);
             if (d.contains("n")) c.n = py::cast<int>(d["n"]);
             if (d.contains("friction")) {
               const py::dict f = py::cast<py::dict>(d["friction"]);
               auto parse_ax = [](const py::dict& a,
                                  rebot::RtLoopConfig::RtAxisFriction& ax) {
                 if (a.contains("enabled"))
                   ax.enabled = py::cast<bool>(a["enabled"]);
                 if (a.contains("fc_pos"))
                   ax.fc_pos = py::cast<double>(a["fc_pos"]);
                 if (a.contains("fc_neg"))
                   ax.fc_neg = py::cast<double>(a["fc_neg"]);
                 if (a.contains("fs_max"))
                   ax.fs = py::cast<double>(a["fs_max"]);
                 if (a.contains("v_s"))
                   ax.vs = py::cast<double>(a["v_s"]);
                 if (a.contains("scale"))
                   ax.scale = py::cast<double>(a["scale"]);
                 if (a.contains("overshoot_rad") &&
                     !a["overshoot_rad"].is_none())
                   ax.overshoot_rad = py::cast<double>(a["overshoot_rad"]);
                 if (a.contains("latch_min_prog"))
                   ax.latch_min_prog =
                       py::cast<double>(a["latch_min_prog"]);
                 if (a.contains("latch_fade_s"))
                   ax.latch_fade_s = py::cast<double>(a["latch_fade_s"]);
               };
               if (f.contains("enabled"))
                 c.fric_on = py::cast<bool>(f["enabled"]);
               if (f.contains("axes")) {
                 // 20261124-04 T2: 6-axis list — per-axis dicts.
                 const py::list axs = py::cast<py::list>(f["axes"]);
                 for (size_t i = 0;
                      i < axs.size() && i < c.fric_axes.size(); ++i)
                   parse_ax(py::cast<py::dict>(axs[i]), c.fric_axes[i]);
               } else {
                 // legacy flat J1 dict maps to fric_axes[0] unchanged.
                 parse_ax(f, c.fric_axes[0]);
               }
             }
             if (d.contains("inertia")) {
               const py::dict f = py::cast<py::dict>(d["inertia"]);
               if (f.contains("enabled")) c.iner_on = py::cast<bool>(f["enabled"]);
               if (f.contains("scale")) c.iner_scale = py::cast<double>(f["scale"]);
               if (f.contains("acc_clip"))
                 c.iner_acc_clip = py::cast<double>(f["acc_clip"]);
               if (f.contains("tau_clip"))
                 c.iner_tau_clip = py::cast<Eigen::VectorXd>(f["tau_clip"]);
             }
             if (d.contains("monitor")) {
               const py::dict f = py::cast<py::dict>(d["monitor"]);
               if (f.contains("enabled")) c.mon_enabled = py::cast<bool>(f["enabled"]);
               if (f.contains("track_err_rad"))
                 c.mon_track_err_rad = py::cast<double>(f["track_err_rad"]);
               if (f.contains("track_hold_s"))
                 c.mon_track_hold_s = py::cast<double>(f["track_hold_s"]);
               if (f.contains("limit_overshoot_rad"))
                 c.mon_limit_overshoot_rad =
                     py::cast<double>(f["limit_overshoot_rad"]);
               if (f.contains("active_tail_s"))
                 c.mon_active_tail_s = py::cast<double>(f["active_tail_s"]);
             }
             if (d.contains("lo")) c.lo = py::cast<Eigen::VectorXd>(d["lo"]);
             if (d.contains("hi")) c.hi = py::cast<Eigen::VectorXd>(d["hi"]);
             if (d.contains("native_owned_branch"))
               c.native_owned_branch =
                   py::cast<bool>(d["native_owned_branch"]);
             if (d.contains("estop") && !d["estop"].is_none()) {
               const py::dict ed = py::cast<py::dict>(d["estop"]);
               parse_rt_estop_config(ed, c.estop);
             }
             if (c.iner_tau_clip.size() == 0)
               c.iner_tau_clip = Eigen::VectorXd::Constant(c.n, 1.5);
             return std::make_shared<rebot::RtLoopCore>(urdf_path, ee_frame,
                                                      n_ctrl, c);
           }),
           py::arg("urdf_path"), py::arg("ee_frame") = "gripper_end",
           py::arg("n_ctrl") = 6, py::arg("config") = py::dict())
      .def("add_payload", &rebot::RtLoopCore::add_payload,
           py::arg("parent_joint"), py::arg("mass_kg"), py::arg("com"),
           py::arg("box"))
      .def_property_readonly("payload_applied",
                             &rebot::RtLoopCore::payload_applied)
      .def_property_readonly(
          "shared",
          [](rebot::RtLoopCore& self) -> rebot::RtSharedState& {
            return self.shared();
          },
          py::return_value_policy::reference_internal)
      .def("set_sink", &rebot::RtLoopCore::set_sink)
      .def("set_owned_branch_cb", &rebot::RtLoopCore::set_owned_branch_cb)
      .def("set_gripper_cb", &rebot::RtLoopCore::set_gripper_cb)
      .def("set_estop_active", &rebot::RtLoopCore::set_estop_active)
      .def("set_teach_active", &rebot::RtLoopCore::set_teach_active)
      .def("set_estop_latched", &rebot::RtLoopCore::set_estop_latched)
      .def("set_estop_attached", &rebot::RtLoopCore::set_estop_attached)
      .def("set_external_running",
           &rebot::RtLoopCore::set_external_running)
      .def("set_hold_fade", &rebot::RtLoopCore::set_hold_fade)
      .def("hold_fade", &rebot::RtLoopCore::hold_fade)
      .def("notify_estop", &rebot::RtLoopCore::notify_estop)
      .def("run_loop",
           [](rebot::RtLoopCore& self) {
             py::gil_scoped_release g;
             self.run_loop();
           })
      .def("request_stop", &rebot::RtLoopCore::request_stop)
      .def("stop_and_join",
           [](rebot::RtLoopCore& self) {
             py::gil_scoped_release g;
             return self.stop_and_join();
           })
      .def_property_readonly("is_running", &rebot::RtLoopCore::is_running)
      .def("ticks", &rebot::RtLoopCore::ticks)
      .def_property_readonly(
          "overruns",
          [](const rebot::RtLoopCore& self) {
            return self.stat_overruns().load();
          })
      // --- stream facade -------------------------------------------------
      .def("stream_load",
           [](rebot::RtLoopCore& self, const Eigen::MatrixXd& Q,
              const Eigen::MatrixXd& V, const Eigen::MatrixXd& A, double dt,
              double t0) {
             self.stream().load(Q, V, A, dt, t0);
             return self.stream().gen();
           })
      .def("stream_clear", [](rebot::RtLoopCore& self) {
        self.stream().clear();
      })
      .def("stream_cut",
           [](rebot::RtLoopCore& self, double now, double stop_s) {
             self.stream().cut(now, stop_s);
           })
      .def("stream_eval",
           [](rebot::RtLoopCore& self, double now) {
             rebot::RtStream::Desc sd;
             if (!self.stream().read_desc(sd)) return py::object(py::none());
             Eigen::VectorXd q(6), qd(6);
             bool fin = false;
             double u = 0.0;
             if (!self.stream().eval(sd, now, q, qd, fin, &u))
               return py::object(py::none());
             return py::object(py::make_tuple(q, qd, fin, u));
           })
      .def("stream_eval_acc",
           [](rebot::RtLoopCore& self, double now) {
             rebot::RtStream::Desc sd;
             Eigen::VectorXd a(6);
             a.setZero();
             if (self.stream().read_desc(sd))
               self.stream().eval_acc(sd, now, a);
             return a;
           })
      .def("stream_index",
           [](rebot::RtLoopCore& self, double now) {
             return self.stream().index(now);
           })
      .def("stream_end_time",
           [](rebot::RtLoopCore& self) { return self.stream().end_time(); })
      .def("stream_gen",
           [](rebot::RtLoopCore& self) { return self.stream().gen(); })
      .def("stream_done_gen",
           [](rebot::RtLoopCore& self) {
             return self.stream().done_gen_.load();
           })
      .def("stream_active",
           [](rebot::RtLoopCore& self) { return self.stream().active(); })
      .def("stream_eval_state_at",
           [](rebot::RtLoopCore& self, double t_query) {
             Eigen::VectorXd q, qd, qdd;
             uint64_t gen = 0;
             if (!self.stream().eval_state_at(t_query, q, qd, qdd, gen))
               return py::object(py::none());
             return py::object(py::make_tuple(q, qd, qdd, gen));
           })
      .def("stream_schedule_swap",
           [](rebot::RtLoopCore& self, const Eigen::MatrixXd& Q,
              const Eigen::MatrixXd& V, const Eigen::MatrixXd& A, double dt,
              double t_swap, uint64_t expected_gen, double max_late_s) {
             return self.stream().schedule_swap(Q, V, A, dt, t_swap,
                                                expected_gen, max_late_s);
           },
           py::arg("Q"), py::arg("V"), py::arg("A"), py::arg("dt"),
           py::arg("t_swap"), py::arg("expected_gen"),
           py::arg("max_late_s") = 0.015)
      .def("stream_cancel_pending",
           [](rebot::RtLoopCore& self) { self.stream().cancel_pending(); })
      .def("stream_swap_stats",
           [](rebot::RtLoopCore& self) {
             return py::make_tuple(self.stream().swap_applied_.load(),
                                   self.stream().swap_missed_.load());
           })
      .def("stream_wait_gen_end",
           [](rebot::RtLoopCore& self, uint64_t gen, double timeout) {
             py::gil_scoped_release g;
             return self.stream().wait_gen_end(gen, timeout);
           })
      .def("stream_last_q",
           [](rebot::RtLoopCore& self) {
             if (!self.stream().last_q_valid_.load())
               return py::object(py::none());
             double buf[6];
             if (!self.stream().last_q_.read(buf))
               return py::object(py::none());
             Eigen::VectorXd v = Eigen::Map<Eigen::VectorXd>(buf, 6);
             return py::object(py::cast(v));
           })
      .def("stream_last_qdd",
           [](rebot::RtLoopCore& self) {
             double buf[6] = {};
             self.stream().last_qdd_.read(buf);
             return Eigen::Map<Eigen::VectorXd>(buf, 6);
           })
      .def("lookup_q_meas",
           [](rebot::RtLoopCore& self, double t_mono) {
             Eigen::VectorXd q;
             if (!self.lookup_q_meas(t_mono, q))
               return py::object(py::none());
             return py::object(py::cast(q));
           },
           py::arg("t_mono"))
      // --- events / grip bridge ------------------------------------------
      .def("pop_event",
           [](rebot::RtLoopCore& self) {
             rebot::RtEvent e;
             if (!self.pop_event(e)) return py::object(py::none());
             py::list v;
             for (double x : e.v) v.append(x);
             return py::object(py::dict(py::arg("type") = e.type,
                                        py::arg("t") = e.t,
                                        py::arg("v") = v));
           })
      .def("events_dropped", &rebot::RtLoopCore::events_dropped)
      .def("grip_poll",
           [](rebot::RtLoopCore& self, uint64_t last_seen) {
             rebot::RtEvent e;
             uint64_t ls = last_seen;
             if (self.poll_grip(e, ls))
               return py::object(py::make_tuple(ls, py::cast(e.v[0])));
             return py::object(py::make_tuple(ls, py::none()));
           })
      // --- motion trace ----------------------------------------------------
      .def("trace_enable",
           [](rebot::RtLoopCore& self, size_t capacity) {
             self.trace().enable(capacity);
           })
      .def("trace_disable",
           [](rebot::RtLoopCore& self) { self.trace().disable(); })
      .def("trace_mark",
           [](rebot::RtLoopCore& self, const std::string& label,
              const std::string& meta_json, double t_wall) {
             self.trace().mark(label, meta_json, t_wall);
           })
      .def("set_grip",
           [](rebot::RtLoopCore& self, double pos, double target,
              int state) { self.trace().set_grip(pos, target, state); })
      .def("trace_dump",
           [](rebot::RtLoopCore& self) {
             std::vector<double> t;
             Eigen::MatrixXf d;
             if (!self.trace().dump_arrays(t, d))
               return py::object(py::none());
             py::list marks;
             for (const auto& mk : self.trace().marks())
               marks.append(py::make_tuple(
                   std::get<0>(mk), std::get<1>(mk), std::get<2>(mk),
                   std::get<3>(mk), std::get<4>(mk)));
             return py::object(
                 py::make_tuple(py::cast(t), py::cast(d), marks));
           })
      // --- model services (startup gate + tests) ---------------------------
      .def("n", &rebot::RtLoopCore::n)
      .def("gravity", &rebot::RtLoopCore::gravity, py::arg("q"))
      .def("rnea", &rebot::RtLoopCore::rnea, py::arg("q"), py::arg("qd"),
           py::arg("qdd"))
      // --- N3 zero-GIL native estop / teach & SCHED_FIFO diagnostics -------
      .def_property_readonly("native_owned_branch",
                             &rebot::RtLoopCore::native_owned_branch)
      .def("gil_acquires", &rebot::RtLoopCore::gil_acquires)
      .def_property_readonly("rt_sched_applied",
                             &rebot::RtLoopCore::rt_sched_applied)
      .def_property_readonly("rt_sched_errno",
                             &rebot::RtLoopCore::rt_sched_errno)
      .def("load_estop_retrace", &rebot::RtLoopCore::load_estop_retrace,
           py::arg("Q"), py::arg("ok") = true)
      .def("set_estop_paused", &rebot::RtLoopCore::set_estop_paused,
           py::arg("paused"))
      .def("force_finish_estop", &rebot::RtLoopCore::force_finish_estop)
      .def("release_native_estop", &rebot::RtLoopCore::release_native_estop)
      .def("forget_native_velocity",
           &rebot::RtLoopCore::forget_native_velocity)
      .def("native_estop_status",
           [](const rebot::RtLoopCore& self) {
             return py::dict(
                 py::arg("state") = self.estop_state(),
                 py::arg("paused") = self.estop_paused(),
                 py::arg("q_hold") = self.estop_q_hold(),
                 py::arg("q_out") = self.estop_q_out(),
                 py::arg("qd_out") = self.estop_qd_out(),
                 py::arg("qdd_out") = self.estop_qdd_out(),
                 py::arg("q_end") = self.estop_q_end(),
                 py::arg("v0") = self.estop_v0(),
                 py::arg("T_ramp") = self.estop_T_ramp(),
                 py::arg("progress") = self.estop_progress());
           })
      // 20261209-03 T1: explicit YAML estop passthrough — fixes the latent
      // 20.0 rad/s^2 / 0.08 s C++ default vs estop.freeze_* yaml mismatch.
      // Missing keys keep the currently staged values; ES_IDLE-only inside.
      .def(
          "configure_native_estop",
          [](rebot::RtLoopCore& self, const py::dict& d) {
            rebot::RtLoopConfig::RtEstopConfig ec = self.native_estop_config();
            parse_rt_estop_config(d, ec);
            self.configure_native_estop(ec);
          },
          py::arg("cfg"))
      .def(
          "configure_native_teach",
          [](rebot::RtLoopCore& self, const py::dict& d) {
            rebot::RtTeachConfig tc;
            tc.n = self.n();
            tc.hold_kp = py::cast<Eigen::VectorXd>(d["hold_kp"]);
            tc.hold_kd = py::cast<Eigen::VectorXd>(d["hold_kd"]);
            tc.comp_kp = py::cast<Eigen::VectorXd>(d["comp_kp"]);
            tc.comp_kd = py::cast<Eigen::VectorXd>(d["comp_kd"]);
            if (d.contains("mask")) {
              const auto mk = py::cast<std::vector<bool>>(d["mask"]);
              if (mk.size() != size_t(tc.n))
                throw py::value_error("mask length must be n");
              for (size_t i = 0; i < mk.size() && i < 6; ++i)
                tc.mask[i] = mk[i];
            }
            tc.tau_scale = d.contains("tau_scale")
                               ? py::cast<Eigen::VectorXd>(d["tau_scale"])
                               : Eigen::VectorXd::Ones(tc.n);
            if (d.contains("joint_lo") && !d["joint_lo"].is_none())
              tc.joint_lo = py::cast<Eigen::VectorXd>(d["joint_lo"]);
            if (d.contains("joint_hi") && !d["joint_hi"].is_none())
              tc.joint_hi = py::cast<Eigen::VectorXd>(d["joint_hi"]);
            if (d.contains("ki")) tc.ki = py::cast<double>(d["ki"]);
            if (d.contains("integral_limit"))
              tc.integral_limit = py::cast<double>(d["integral_limit"]);
            if (d.contains("transition_duration"))
              tc.transition_duration =
                  py::cast<double>(d["transition_duration"]);
            if (d.contains("lin_release"))
              tc.lin_release = py::cast<double>(d["lin_release"]);
            if (d.contains("ang_release"))
              tc.ang_release = py::cast<double>(d["ang_release"]);
            if (d.contains("lin_lock"))
              tc.lin_lock = py::cast<double>(d["lin_lock"]);
            if (d.contains("ang_lock"))
              tc.ang_lock = py::cast<double>(d["ang_lock"]);
            if (d.contains("lock_settle_s"))
              tc.lock_settle_s = py::cast<double>(d["lock_settle_s"]);
            if (d.contains("vel_filter_tau"))
              tc.vel_filter_tau = py::cast<double>(d["vel_filter_tau"]);
            if (d.contains("max_valid_sample_dt"))
              tc.max_valid_sample_dt =
                  py::cast<double>(d["max_valid_sample_dt"]);
            if (d.contains("integral_clamp_dt"))
              tc.integral_clamp_dt = py::cast<double>(d["integral_clamp_dt"]);
            if (d.contains("overspeed_rad_s"))
              tc.overspeed_rad_s = py::cast<double>(d["overspeed_rad_s"]);
            if (d.contains("overspeed_sustain_s"))
              tc.overspeed_sustain_s =
                  py::cast<double>(d["overspeed_sustain_s"]);
            if (d.contains("always_follow"))
              tc.always_follow = py::cast<bool>(d["always_follow"]);
            if (d.contains("deep_check_period_ticks"))
              tc.deep_check_period_ticks =
                  py::cast<int>(d["deep_check_period_ticks"]);
            self.configure_native_teach(tc);
          },
          py::arg("cfg"))
      .def("native_teach_begin", &rebot::RtLoopCore::native_teach_begin)
      .def("native_teach_stiffen", &rebot::RtLoopCore::native_teach_stiffen)
      .def("native_teach_finish", &rebot::RtLoopCore::native_teach_finish)
      .def("native_teach_abort", &rebot::RtLoopCore::native_teach_abort,
           py::arg("code") = 1)
      .def("native_teach_status",
           [](const rebot::RtLoopCore& self) {
             const auto qt = self.teach_q_taught();
             const auto qs = self.teach_q_stiff();
             return py::dict(
                 py::arg("state") = self.teach_state(),
                 py::arg("following") = self.teach_following(),
                 py::arg("temp_warn") = self.teach_temp_warn(),
                 py::arg("limit_warn") = self.teach_limit_warn(),
                 py::arg("abort_code") = self.teach_abort_code(),
                 py::arg("q_taught") =
                     qt ? py::cast(*qt) : py::object(py::none()),
                 py::arg("q_stiff") =
                     qs ? py::cast(*qs) : py::object(py::none()),
                 py::arg("q_freeze") = self.teach_q_freeze(),
                 py::arg("last_cmd") = self.teach_last_cmd());
           })
      .def(
          "step_once_for_test",
          [](rebot::RtLoopCore& self, double now) {
            py::gil_scoped_release g;
            self.step_once_for_test(now);
          },
          py::arg("now"));
}
