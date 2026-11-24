// rebot cpp_core — pybind11 bindings (task book 20261124-01 T3/T6).
// _rebot_cpp_core.__build_info__ records the pinned toolchain.
#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <optional>

#include "ik_planner_core.hpp"
#include "seqlock_vec.hpp"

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
           py::arg("qdd"));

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
}
