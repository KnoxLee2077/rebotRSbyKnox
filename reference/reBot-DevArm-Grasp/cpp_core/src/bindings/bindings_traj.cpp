// [领域: bindings] 五次相移/耦合抬升/C2 重规划/多航点样条经 ReopenedClass<IkPlannerCore> 的绑定。
// rebot cpp_core — native smooth-trajectory planner bindings (split from
// bindings.cpp, task book 20261125-04 T1). Move-only: the binding bodies are
// the original ones; ReopenedClass only re-opens the already registered
// IkPlannerCore type because pybind11 class_ cannot span translation units.
#include "bindings/bindings_common.hpp"
#include "bindings/bindings_se3.hpp"
#include "planning/ik_planner_core.hpp"
#include "planning/smooth_traj_core.hpp"

#include <cmath>

using rebot::IkPlannerCore;
using rebot_bindings_detail::to_se3;

void register_traj(py::module_& m) {
  rebot_bindings_detail::ReopenedClass<IkPlannerCore> ik(
      m.attr("IkPlannerCore"));
  ik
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
            auto guarded_num = [&](const char* k, double& dst) {
              if (!d.contains(k)) return;
              py::object obj = d[k];
              if (py::isinstance<py::bool_>(obj))
                throw py::value_error(std::string(k) + " must be a number");
              dst = py::cast<double>(obj);
            };
            if (d.contains("overlap_stretch_iters")) {
              py::object obj = d["overlap_stretch_iters"];
              if (py::isinstance<py::bool_>(obj))
                throw py::value_error("overlap_stretch_iters must be an int");
              c.overlap_stretch_iters = py::cast<int>(obj);
            }
            guarded_num("max_lift_j2_inc_deg", c.max_lift_j2_inc_deg);
            guarded_num("max_lift_j3_inc_deg", c.max_lift_j3_inc_deg);
            guarded_num("sing_min_lift_m", c.sing_min_lift_m);
            if (c.overlap_stretch_iters < 0)
              throw py::value_error("overlap_stretch_iters must be >= 0");
            if (!std::isfinite(c.max_lift_j2_inc_deg) ||
                c.max_lift_j2_inc_deg < 0.0)
              throw py::value_error("max_lift_j2_inc_deg must be finite and >= 0");
            if (!std::isfinite(c.max_lift_j3_inc_deg) ||
                c.max_lift_j3_inc_deg < 0.0)
              throw py::value_error("max_lift_j3_inc_deg must be finite and >= 0");
            if (!std::isfinite(c.sing_min_lift_m) ||
                c.sing_min_lift_m < 0.020)
              throw py::value_error("sing_min_lift_m must be finite and >= 0.020");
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
          py::arg("cfg") = py::dict())
      .def(
          "plan_c2_retarget",
          [](IkPlannerCore& self, const Eigen::Matrix4d& T_pre,
             const Eigen::Matrix4d& T_grasp, const Eigen::VectorXd& q0,
             const Eigen::VectorXd& v0, const Eigen::VectorXd& a0,
             const py::dict& d) {
            rebot::C2RetargetConfig c;
            auto& t = c.table;
            auto num = [&](const char* k, double& dst) {
              if (d.contains(k)) dst = py::cast<double>(d[k]);
            };
            auto vec = [&](const char* k, Eigen::VectorXd& dst) {
              if (d.contains(k) && !d[k].is_none())
                dst = py::cast<Eigen::VectorXd>(d[k]);
            };
            num("dt", c.dt);
            vec("max_vel", c.max_vel);
            num("max_acc", c.max_acc);
            vec("max_acc_vec", c.max_acc_vec);
            num("hard_max_acc", c.hard_max_acc);
            num("max_step_rad", c.max_step_rad);
            if (d.contains("has_jerk_cap"))
              c.has_jerk_cap = py::cast<bool>(d["has_jerk_cap"]);
            vec("jerk_cap", c.jerk_cap);
            num("beta_pass", c.beta_pass);
            num("t1_min_s", c.t1_min_s);
            num("t2_min_s", c.t2_min_s);
            num("max_line_dev_m", c.max_line_dev_m);
            num("max_backup_m", c.max_backup_m);
            if (d.contains("stretch_iters"))
              c.stretch_iters = py::cast<int>(d["stretch_iters"]);
            num("stretch_factor", c.stretch_factor);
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
            if (c.max_vel.size() != q0.size())
              throw py::value_error("max_vel must be n_ctrl");
            if (c.max_acc_vec.size() != 0 &&
                c.max_acc_vec.size() != q0.size())
              throw py::value_error("max_acc_vec must be n_ctrl");
            auto r = self.planC2Retarget(to_se3(T_pre), to_se3(T_grasp),
                                         q0, v0, a0, c);
            return py::dict(
                py::arg("ok") = r.ok, py::arg("reason") = r.reason,
                py::arg("duration_s") = r.duration_s,
                py::arg("t1_s") = r.t1_s, py::arg("t2_s") = r.t2_s,
                py::arg("beta_used") = r.beta_used,
                py::arg("idx_pre") = r.idx_pre,
                py::arg("q_pre") = r.q_pre,
                py::arg("q_grasp") = r.q_grasp,
                py::arg("Q") = r.Q, py::arg("V") = r.V,
                py::arg("A") = r.A);
          },
          py::arg("T_pre"), py::arg("T_grasp"), py::arg("q0"),
          py::arg("v0"), py::arg("a0"), py::arg("cfg") = py::dict())
      .def(
          "plan_multi_waypoint_c2",
          [](IkPlannerCore& self, const Eigen::MatrixXd& waypoints,
             const py::dict& d) {
            rebot::MultiWaypointC2Config c;
            auto& t = c.table;
            auto num = [&](const char* k, double& dst) {
              if (d.contains(k) && !d[k].is_none()) dst = py::cast<double>(d[k]);
            };
            auto vec = [&](const char* k, Eigen::VectorXd& dst) {
              if (d.contains(k) && !d[k].is_none())
                dst = py::cast<Eigen::VectorXd>(d[k]);
            };
            num("dt", c.dt);
            vec("max_vel", c.max_vel);
            num("max_acc", c.max_acc);
            num("max_step_rad", c.max_step_rad);
            if (d.contains("has_jerk_cap"))
              c.has_jerk_cap = py::cast<bool>(d["has_jerk_cap"]);
            vec("jerk_cap", c.jerk_cap);
            num("vel_scale", c.vel_scale);
            num("min_step_rad", c.min_step_rad);
            num("rdp_eps_rad", c.rdp_eps_rad);
            num("smooth_sigma", c.smooth_sigma);
            num("min_duration_s", c.min_duration_s);
            if (d.contains("stretch_iters"))
              c.stretch_iters = py::cast<int>(d["stretch_iters"]);
            if (d.contains("enforce_limits_gate"))
              c.enforce_limits_gate = py::cast<bool>(d["enforce_limits_gate"]);
            if (d.contains("check_clearance"))
              t.check_clearance = py::cast<bool>(d["check_clearance"]);
            const Eigen::Vector3d tz =
                (d.contains("tz") && !d["tz"].is_none())
                    ? py::cast<Eigen::Vector3d>(d["tz"])
                    : Eigen::Vector3d(0.0, 0.0, 0.0);
            t.tz_a = tz[0];
            t.tz_b = tz[1];
            t.tz_c = tz[2];
            if (d.contains("finger_pts") && !d["finger_pts"].is_none())
              t.finger_pts = py::cast<Eigen::MatrixXd>(d["finger_pts"]);
            if (d.contains("housing_pts") && !d["housing_pts"].is_none())
              t.housing_pts = py::cast<Eigen::MatrixXd>(d["housing_pts"]);
            if (d.contains("body_frames") && !d["body_frames"].is_none())
              t.body_frames =
                  py::cast<std::vector<std::string>>(d["body_frames"]);
            if (d.contains("T_he") && !d["T_he"].is_none())
              t.T_he = to_se3(py::cast<Eigen::Matrix4d>(d["T_he"]));
            num("finger_clearance_m", t.finger_clearance_m);
            num("body_clearance_m", t.body_clearance_m);
            if (c.max_vel.size() != self.n_ctrl())
              throw py::value_error("max_vel must be n_ctrl");

            rebot::MultiWaypointC2Result r;
            {
              py::gil_scoped_release nogil;
              r = self.planMultiWaypointC2(waypoints, c);
            }
            return py::dict(
                py::arg("ok") = r.ok, py::arg("reason") = r.reason,
                py::arg("duration_s") = r.duration_s,
                py::arg("n_knots") = r.n_knots, py::arg("Q") = r.Q,
                py::arg("V") = r.V, py::arg("A") = r.A);
          },
          py::arg("waypoints"), py::arg("cfg") = py::dict());

}
