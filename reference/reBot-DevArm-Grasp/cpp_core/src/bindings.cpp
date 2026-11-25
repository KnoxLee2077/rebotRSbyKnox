// rebot cpp_core — pybind11 bindings (task book 20261124-01 T3/T6).
// _rebot_cpp_core.__build_info__ records the pinned toolchain.
#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <optional>

#include "ik_planner_core.hpp"
#include "rt_loop_core.hpp"
#include "seqlock_vec.hpp"
#include "smooth_traj_core.hpp"

namespace py = pybind11;
using rebot::IkAllSolution;
using rebot::IkParams;
using rebot::IkPlannerCore;
using rebot::IkSolveResult;
using rebot::se3_interp;

namespace {

pinocchio::SE3 to_se3(const Eigen::Matrix4d& T) {
  return pinocchio::SE3(T.block<3, 3>(0, 0), T.block<3, 1>(0, 3));
}

py::object none_or_mat(const std::optional<Eigen::MatrixXd>& m_out) {
  if (!m_out) return py::none();
  return py::cast(*m_out);
}

py::object none_or_vec(const std::optional<Eigen::VectorXd>& v) {
  if (!v) return py::none();
  return py::cast(*v);
}

std::string resolve_motorbridge_so_path(const std::string& explicit_path) {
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

PYBIND11_MODULE(_rebot_cpp_core, m) {
  m.doc() = "rebot cpp_core: C++ planner/RT cores (task book 20261124-01)";

  m.attr("__build_info__") = py::dict(
      py::arg("compiler") = REBOT_CPP_COMPILER,
      py::arg("cxx_std") = "c++20",
      py::arg("build_type") = REBOT_CPP_BUILD_TYPE,
      py::arg("pybind11") = REBOT_CPP_PYBIND11_VERSION,
      py::arg("pinocchio") = REBOT_CPP_PINOCCHIO_VERSION,
      py::arg("eigen") = REBOT_CPP_EIGEN_VERSION,
      py::arg("motor_abi_target") = "0.5.6");

  py::class_<IkPlannerCore>(m, "IkPlannerCore")
      .def(py::init([](const std::string& urdf_path,
                       const std::string& ee_frame, int n_ctrl,
                       const py::dict& params, double margin_rad) {
             IkParams p;
             if (params.contains("max_iter"))
               p.max_iter = py::cast<int>(params["max_iter"]);
             if (params.contains("tolerance"))
               p.tolerance = py::cast<double>(params["tolerance"]);
             if (params.contains("step_size"))
               p.step_size = py::cast<double>(params["step_size"]);
             if (params.contains("damping"))
               p.damping = py::cast<double>(params["damping"]);
             return std::make_unique<IkPlannerCore>(urdf_path, ee_frame,
                                                  n_ctrl, p, margin_rad);
           }),
           py::arg("urdf_path"), py::arg("ee_frame") = "gripper_end",
           py::arg("n_ctrl") = 6, py::arg("params") = py::dict(),
           py::arg("margin_rad") = 0.0)
      .def_property_readonly("nq", &IkPlannerCore::nq)
      .def_property_readonly("nv", &IkPlannerCore::nv)
      .def_property_readonly("n_ctrl", &IkPlannerCore::n_ctrl)
      .def_property_readonly("lo", &IkPlannerCore::lowerLimit)
      .def_property_readonly("hi", &IkPlannerCore::upperLimit)
      .def_property("margin_rad", &IkPlannerCore::margin_rad,
                    &IkPlannerCore::set_margin_rad)
      // raw solve_ik -> dict(q, success, error, iterations)
      .def(
          "solve_ik",
          [](IkPlannerCore& self, const Eigen::Matrix4d& T,
             const Eigen::VectorXd& q_init, bool position_only) {
            IkSolveResult r = self.solveIk(to_se3(T), q_init, position_only);
            return py::dict(py::arg("q") = r.q,
                            py::arg("success") = r.success,
                            py::arg("error") = r.error,
                            py::arg("iterations") = r.iterations);
          },
          py::arg("T"), py::arg("q_init"), py::arg("position_only") = false)
      // make_controller_ik_check.check -> (q | None, last_reason)
      .def(
          "solve_ik_checked",
          [](IkPlannerCore& self, const Eigen::Matrix4d& T,
             const Eigen::VectorXd& q_seed, py::object margin) {
            std::string reason;
            const double m_rad =
                margin.is_none() ? -1.0 : py::cast<double>(margin);
            auto q =
                self.solveIkChecked(to_se3(T), q_seed, reason, m_rad);
            return py::make_tuple(none_or_vec(q), reason);
          },
          py::arg("T"), py::arg("q_seed"),
          py::arg("margin_rad") = py::none())
      // geodesic_q_samples -> ((n,6) ndarray | None, last_reason)
      .def(
          "geodesic",
          [](IkPlannerCore& self, const Eigen::Matrix4d& T0,
             const Eigen::Matrix4d& T1, const Eigen::VectorXd& q_seed,
             int n_samples) {
            std::string reason;
            auto out =
                self.geodesic(to_se3(T0), to_se3(T1), q_seed, n_samples,
                              reason);
            return py::make_tuple(none_or_mat(out), reason);
          },
          py::arg("T0"), py::arg("T1"), py::arg("q_seed"),
          py::arg("n_samples") = 20)
      .def("densify", &IkPlannerCore::densify, py::arg("qs"),
           py::arg("step_rad"))
      // check_points_batch: constant/planar table only (z = a*x+b*y+c);
      // returns (m,3) [finger, body, camera] — camera NaN without T_he.
      .def(
          "check_points_batch",
          [](IkPlannerCore& self, const Eigen::MatrixXd& qs,
             const Eigen::MatrixXd& finger_pts,
             const Eigen::MatrixXd& housing_pts,
             const std::vector<std::string>& body_frames,
             py::object T_he, const py::tuple& table) {
            std::optional<pinocchio::SE3> the;
            if (!T_he.is_none()) the = to_se3(py::cast<Eigen::Matrix4d>(T_he));
            const std::string kind = py::cast<std::string>(table[0]);
            double a = 0.0, b = 0.0, c = 0.0;
            if (kind == "const") {
              c = py::cast<double>(table[1]);
            } else if (kind == "plane") {
              const Eigen::Vector3d n = py::cast<Eigen::Vector3d>(table[1]);
              const double d = py::cast<double>(table[2]);
              // z = -(nx*x + ny*y + d) / nz  (plane_height_at)
              a = -n[0] / n[2];
              b = -n[1] / n[2];
              c = -d / n[2];
            } else {
              throw py::value_error("table kind must be 'const' or 'plane'");
            }
            return self.checkPointsBatch(qs, finger_pts, housing_pts,
                                         body_frames, the, a, b, c);
          },
          py::arg("qs"), py::arg("finger_pts"), py::arg("housing_pts"),
          py::arg("body_frames"), py::arg("T_he"), py::arg("table"))
      // ArmPlanner.ik_all -> dict(solutions=[{q,seed,margin_deg,sv_min,
      //   near_singular,dq_prefer}], info={tried,clamped,n_attempts,
      //   n_solutions})
      .def(
          "solve_ik_all",
          [](IkPlannerCore& self, const Eigen::Matrix4d& T,
             const py::list& seeds, const Eigen::VectorXd& prefer,
             double margin_deg, double dedup_tol_deg, int extra_seeds,
             int max_solutions, py::object params_obj) {
            std::vector<std::optional<Eigen::VectorXd>> sd;
            sd.reserve(seeds.size());
            for (const auto& it : seeds) {
              if (it.is_none())
                sd.emplace_back(std::nullopt);
              else
                sd.emplace_back(py::cast<Eigen::VectorXd>(it));
            }
            IkParams p = self.params();
            if (!params_obj.is_none()) {
              const py::dict pd = py::cast<py::dict>(params_obj);
              if (pd.contains("max_iter"))
                p.max_iter = py::cast<int>(pd["max_iter"]);
              if (pd.contains("tolerance"))
                p.tolerance = py::cast<double>(pd["tolerance"]);
              if (pd.contains("step_size"))
                p.step_size = py::cast<double>(pd["step_size"]);
              if (pd.contains("damping"))
                p.damping = py::cast<double>(pd["damping"]);
            }
            auto r = self.solveIkAll(to_se3(T), sd, prefer, margin_deg,
                                     dedup_tol_deg, extra_seeds,
                                     max_solutions, p);
            py::list out;
            for (const auto& s : r.kept)
              out.append(py::dict(
                  py::arg("q") = s.q, py::arg("seed") = s.seed,
                  py::arg("margin_deg") = s.margin_deg,
                  py::arg("sv_min") = s.sv_min,
                  py::arg("near_singular") = s.near_singular,
                  py::arg("dq_prefer") = s.dq_prefer));
            return py::make_tuple(
                out, py::dict(py::arg("tried") = r.tried,
                              py::arg("clamped") = r.clamped,
                              py::arg("n_attempts") = r.tried.size(),
                              py::arg("n_solutions") = r.n_solutions));
          },
          py::arg("T"), py::arg("seeds"), py::arg("prefer"),
          py::arg("margin_deg") = 10.0, py::arg("dedup_tol_deg") = 2.0,
          py::arg("extra_seeds") = 3, py::arg("max_solutions") = 8,
          py::arg("ik_params") = py::none())
      .def("fk", &IkPlannerCore::fk, py::arg("q"))
      .def("margin_deg", &IkPlannerCore::marginDeg, py::arg("q"))
      .def("task_sv_min", &IkPlannerCore::taskSvMin, py::arg("q"))
      .def("wrap_j6", &IkPlannerCore::wrapJ6, py::arg("q"), py::arg("ref"))
      .def("gravity", &IkPlannerCore::gravity, py::arg("q"))
      .def("rnea", &IkPlannerCore::rnea, py::arg("q"), py::arg("qd"),
           py::arg("qdd"))
      // 20261124-04 T1 — native closed-form (Q,V,A) planners. cfg is a
      // dict; see utils/grasp_flow._cpp_traj_cfg for the keys.
      .def(
          "plan_phase_sync_ptp",
          [](IkPlannerCore& self, const Eigen::Matrix4d& T,
             const Eigen::VectorXd& qa, const Eigen::VectorXd& q_seed,
             const py::dict& d) {
            rebot::PtpPlanConfig c;
            auto& t = c.table;
            auto num = [&](const char* k, double& dst) {
              if (d.contains(k)) dst = py::cast<double>(d[k]);
            };
            auto vec = [&](const char* k, Eigen::VectorXd& dst) {
              if (d.contains(k) && !d[k].is_none())
                dst = py::cast<Eigen::VectorXd>(d[k]);
            };
            num("nominal_s", c.nominal_s);
            num("dt", c.dt);
            vec("max_vel", c.max_vel);
            num("max_acc", c.max_acc);
            num("max_step_rad", c.max_step_rad);
            if (d.contains("has_jerk_cap"))
              c.has_jerk_cap = py::cast<bool>(d["has_jerk_cap"]);
            vec("jerk_cap", c.jerk_cap);
            if (d.contains("phase_sync"))
              c.phase_sync = py::cast<bool>(d["phase_sync"]);
            vec("v_escape", c.v_escape);
            num("min_phase_deg", c.min_phase_deg);
            num("min_phase_dur_s", c.min_phase_dur_s);
            num("phase_acc_cap", c.phase_acc_cap);
            num("short_min_dur_s", c.short_min_dur_s);
            num("max_line_dev_m", c.max_line_dev_m);
            if (d.contains("check_clearance"))
              t.check_clearance = py::cast<bool>(d["check_clearance"]);
            const Eigen::Vector3d tz =
                d.contains("tz") ? py::cast<Eigen::Vector3d>(d["tz"])
                                 : Eigen::Vector3d(0.0, 0.0, 0.0);
            t.tz_a = tz[0];
            t.tz_b = tz[1];
            t.tz_c = tz[2];
            if (d.contains("finger_pts"))
              t.finger_pts = py::cast<Eigen::MatrixXd>(d["finger_pts"]);
            if (d.contains("housing_pts"))
              t.housing_pts = py::cast<Eigen::MatrixXd>(d["housing_pts"]);
            if (d.contains("body_frames"))
              t.body_frames =
                  py::cast<std::vector<std::string>>(d["body_frames"]);
            if (d.contains("T_he") && !d["T_he"].is_none())
              t.T_he = to_se3(py::cast<Eigen::Matrix4d>(d["T_he"]));
            num("finger_clearance_m", t.finger_clearance_m);
            num("body_clearance_m", t.body_clearance_m);
            if (c.max_vel.size() != qa.size())
              throw py::value_error("max_vel must be n_ctrl");
            if (c.v_escape.size() != qa.size())
              c.v_escape = Eigen::VectorXd::Zero(qa.size());
            auto r = self.planPhaseSyncPtp(to_se3(T), qa, q_seed, c);
            return py::dict(
                py::arg("ok") = r.ok,
                py::arg("used_phase_sync") = r.used_phase_sync,
                py::arg("reason") = r.reason,
                py::arg("duration_s") = r.duration_s,
                py::arg("T_axes") = r.T_axes, py::arg("Q") = r.Q,
                py::arg("V") = r.V, py::arg("A") = r.A);
          },
          py::arg("T_goal"), py::arg("qa"), py::arg("q_seed"),
          py::arg("cfg") = py::dict())
      .def(
          "plan_blended_lift_return",
          [](IkPlannerCore& self, const Eigen::Matrix4d& T,
             const Eigen::VectorXd& qa, const Eigen::VectorXd& q_seed,
             const py::dict& d) {
            rebot::LiftReturnConfig c;
            auto& t = c.table;
            auto num = [&](const char* k, double& dst) {
              if (d.contains(k)) dst = py::cast<double>(d[k]);
            };
            num("dt", c.dt);
            if (d.contains("max_vel"))
              c.max_vel = py::cast<Eigen::VectorXd>(d["max_vel"]);
            num("max_acc", c.max_acc);
            num("max_step_rad", c.max_step_rad);
            num("pregrasp_offset_m", c.pregrasp_offset_m);
            num("min_lift_m", c.min_lift_m);
            num("t_lift_min_s", c.t_lift_min_s);
            num("fold_start_frac", c.fold_start_frac);
            num("j1_v_escape", c.j1_v_escape);
            num("j1_min_dur_s", c.j1_min_dur_s);
            num("j1_min_phase_deg", c.j1_min_phase_deg);
            num("j1_phase_acc_cap", c.j1_phase_acc_cap);
            num("j1_short_min_dur_s", c.j1_short_min_dur_s);
            num("drift_xy_m", c.drift_xy_m);
            num("dip_z_m", c.dip_z_m);
            num("drift_frac", c.drift_frac);
            if (d.contains("check_clearance"))
              t.check_clearance = py::cast<bool>(d["check_clearance"]);
            const Eigen::Vector3d tz =
                d.contains("tz") ? py::cast<Eigen::Vector3d>(d["tz"])
                                 : Eigen::Vector3d(0.0, 0.0, 0.0);
            t.tz_a = tz[0];
            t.tz_b = tz[1];
            t.tz_c = tz[2];
            if (d.contains("finger_pts"))
              t.finger_pts = py::cast<Eigen::MatrixXd>(d["finger_pts"]);
            if (d.contains("housing_pts"))
              t.housing_pts = py::cast<Eigen::MatrixXd>(d["housing_pts"]);
            if (d.contains("body_frames"))
              t.body_frames =
                  py::cast<std::vector<std::string>>(d["body_frames"]);
            if (d.contains("T_he") && !d["T_he"].is_none())
              t.T_he = to_se3(py::cast<Eigen::Matrix4d>(d["T_he"]));
            num("finger_clearance_m", t.finger_clearance_m);
            num("body_clearance_m", t.body_clearance_m);
            if (c.max_vel.size() != qa.size())
              throw py::value_error("max_vel must be n_ctrl");
            auto r = self.planBlendedLiftReturn(to_se3(T), qa, q_seed, c);
            return py::dict(
                py::arg("ok") = r.ok, py::arg("reason") = r.reason,
                py::arg("duration_s") = r.duration_s,
                py::arg("dz_lift_m") = r.dz_lift_m,
                py::arg("t_lift") = r.t_lift, py::arg("t_arm0") = r.t_arm0,
                py::arg("t_fold") = r.t_fold, py::arg("t_j10") = r.t_j10,
                py::arg("t_j1") = r.t_j1, py::arg("q_lift") = r.q_lift,
                py::arg("q_ready") = r.q_ready, py::arg("Q") = r.Q,
                py::arg("V") = r.V, py::arg("A") = r.A);
          },
          py::arg("T_ready"), py::arg("qa"), py::arg("q_seed"),
          py::arg("cfg") = py::dict());

  m.def("se3_interp",
        [](const Eigen::Matrix4d& T0, const Eigen::Matrix4d& T1, double u) {
          return se3_interp(to_se3(T0), to_se3(T1), u)
              .toHomogeneousMatrix();
        });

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
             if (c.iner_tau_clip.size() == 0)
               c.iner_tau_clip = Eigen::VectorXd::Constant(c.n, 1.5);
             return std::make_shared<rebot::RtLoopCore>(urdf_path, ee_frame,
                                                      n_ctrl, c);
           }),
           py::arg("urdf_path"), py::arg("ee_frame") = "gripper_end",
           py::arg("n_ctrl") = 6, py::arg("config") = py::dict())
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
           py::arg("qdd"));
}
