// [领域: bindings] 遥操作/目标流配置注入（fail-closed 校验）及 ReopenedClass<RtLoopCore> 扩展绑定。
// rebot cpp_core — native target-stream / teleoperation bindings (split from
// bindings_rt.cpp). Move-only: re-opens RtLoopCore via ReopenedClass.
#include "bindings/bindings_common.hpp"
#include "rt/rt_loop_core.hpp"
#include "teleop/teleop_core.hpp"

#include <array>
#include <string>
#include <vector>

namespace {

rebot::Vec6d vec6_required(const py::dict& d, const char* key) {
  if (!d.contains(key))
    throw py::value_error(std::string("teleop cfg missing ") + key);
  const Eigen::VectorXd v = py::cast<Eigen::VectorXd>(d[key]);
  if (v.size() != 6)
    throw py::value_error(std::string(key) + " must have 6 entries");
  rebot::Vec6d out;
  for (int i = 0; i < 6; ++i) out[i] = v[i];
  return out;
}

rebot::Vec3d vec3_required(const py::dict& d, const char* key) {
  if (!d.contains(key))
    throw py::value_error(std::string("teleop cfg missing ") + key);
  const Eigen::VectorXd v = py::cast<Eigen::VectorXd>(d[key]);
  if (v.size() != 3)
    throw py::value_error(std::string(key) + " must have 3 entries");
  return rebot::Vec3d(v[0], v[1], v[2]);
}

double scalar_required(const py::dict& d, const char* key) {
  if (!d.contains(key))
    throw py::value_error(std::string("teleop cfg missing ") + key);
  return py::cast<double>(d[key]);
}

Eigen::Matrix4d mat4_required(const py::dict& d, const char* key) {
  if (!d.contains(key))
    throw py::value_error(std::string("teleop cfg missing ") + key);
  const Eigen::MatrixXd m = py::cast<Eigen::MatrixXd>(d[key]);
  if (m.rows() != 4 || m.cols() != 4)
    throw py::value_error(std::string(key) + " must be 4x4");
  return m;
}

rebot::TeleopCoreConfig parse_teleop_core_config(const py::dict& d) {
  rebot::TeleopCoreConfig c;
  c.safety.joint_lo = vec6_required(d, "joint_lo");
  c.safety.joint_hi = vec6_required(d, "joint_hi");
  c.safety.joint_margin_deg = scalar_required(d, "joint_margin_deg");
  c.safety.table_z_m = scalar_required(d, "table_z_m");
  c.safety.floor_extra_margin_m = scalar_required(d, "floor_extra_margin_m");
  c.safety.camera_min_z_m = scalar_required(d, "camera_min_z_m");
  c.safety.max_tilt_deg = scalar_required(d, "max_tilt_deg");
  c.safety.fingertip_beyond_tcp_m =
      scalar_required(d, "fingertip_beyond_tcp_m");
  c.safety.finger_half_thickness_m =
      scalar_required(d, "finger_half_thickness_m");
  c.safety.palm_half_z_m = scalar_required(d, "palm_half_z_m");
  c.safety.palm_back_x_m = scalar_required(d, "palm_back_x_m");
  c.safety.T_hand_eye = mat4_required(d, "T_hand_eye");
  c.safety.T_he_comp = mat4_required(d, "T_he_comp");
  c.safety.cam_box_size_m = vec3_required(d, "cam_box_size_m");
  c.safety.cam_box_offset_m = vec3_required(d, "cam_box_offset_m");
  if (!d.contains("wall_slide_mode"))
    throw py::value_error("teleop cfg missing wall_slide_mode");
  c.safety.wall_slide_mode = py::cast<bool>(d["wall_slide_mode"]) ? 1 : 0;

  if (!d.contains("joint_map"))
    throw py::value_error("teleop cfg missing joint_map");
  const py::list joints = py::cast<py::list>(d["joint_map"]);
  if (joints.size() != 7)
    throw py::value_error("joint_map must have exactly 7 entries");
  for (size_t i = 0; i < 7; ++i) {
    const py::dict e = py::cast<py::dict>(joints[i]);
    rebot::JointMapEntry x;
    x.leader_id = py::cast<int>(e["leader_id"]);
    x.direction = py::cast<double>(e["direction"]);
    x.scale = py::cast<double>(e["scale"]);
    x.leader_zero_deg = py::cast<double>(e["leader_zero_deg"]);
    x.follower_zero_rad = py::cast<double>(e["follower_zero_rad"]);
    const auto lr = py::cast<std::vector<double>>(e["leader_range_deg"]);
    const auto fl = py::cast<std::vector<double>>(e["follower_limit_rad"]);
    if (lr.size() != 2 || fl.size() != 2)
      throw py::value_error("joint map range/limit entries must be pairs");
    x.leader_range_deg = {lr[0], lr[1]};
    x.follower_limit_rad = {fl[0], fl[1]};
    if (e.contains("leader_closed_deg") && !e["leader_closed_deg"].is_none())
      x.leader_closed_deg = py::cast<double>(e["leader_closed_deg"]);
    if (e.contains("leader_open_deg") && !e["leader_open_deg"].is_none())
      x.leader_open_deg = py::cast<double>(e["leader_open_deg"]);
    c.joints[i] = x;
  }

  c.poll_hz = scalar_required(d, "poll_hz");
  c.vel_scale = scalar_required(d, "vel_scale");
  c.engage_tol_deg = scalar_required(d, "engage_tol_deg");
  c.align_vel_rad_s = scalar_required(d, "align_vel_rad_s");
  c.disconnect_timeout_s = scalar_required(d, "disconnect_timeout_s");
  c.self_collision_check_hz = scalar_required(d, "self_collision_check_hz");
  c.gripper_leader_open_ratio = scalar_required(d, "gripper_leader_open_ratio");
  c.gripper_open_max_rad = scalar_required(d, "gripper_open_max_rad");
  c.leader_filter_alpha = scalar_required(d, "leader_filter_alpha");
  c.leader_deadzone_deg = scalar_required(d, "leader_deadzone_deg");
  if (!d.contains("soft_deadzone_enabled"))
    throw py::value_error("teleop cfg missing soft_deadzone_enabled");
  c.soft_deadzone_enabled = py::cast<bool>(d["soft_deadzone_enabled"]) ? 1 : 0;
  c.leader_one_euro_min_cutoff =
      scalar_required(d, "leader_one_euro_min_cutoff");
  c.leader_one_euro_beta = scalar_required(d, "leader_one_euro_beta");
  c.hover_lock_arm_deg = scalar_required(d, "hover_lock_arm_deg");
  c.hover_lock_wrist_deg = scalar_required(d, "hover_lock_wrist_deg");
  c.hover_lock_hold_s = scalar_required(d, "hover_lock_hold_s");
  c.pinch_hold_s = scalar_required(d, "pinch_hold_s");
  c.pinch_trigger_deg_s = scalar_required(d, "pinch_trigger_deg_s");
  c.pinch_release_ramp_s = scalar_required(d, "pinch_release_ramp_s");
  c.precision_scale = scalar_required(d, "precision_scale");
  c.max_lead_deg = scalar_required(d, "max_lead_deg");
  c.max_tcp_vel_m_s = scalar_required(d, "max_tcp_vel_m_s");
  c.clutch_max_offset_rad = vec6_required(d, "clutch_max_offset_rad");
  c.max_joint_vel = vec6_required(d, "max_joint_vel");
  c.max_joint_acc = vec6_required(d, "max_joint_acc");
  c.max_joint_jerk = vec6_required(d, "max_joint_jerk");
  if (d.contains("collision_gripper_q")) {
    const auto g = py::cast<std::vector<double>>(d["collision_gripper_q"]);
    if (g.size() != 2)
      throw py::value_error("collision_gripper_q must be a pair");
    c.collision_gripper_q = {g[0], g[1]};
  }
  if (d.contains("camera_bracket") && !d["camera_bracket"].is_none()) {
    const py::dict b = py::cast<py::dict>(d["camera_bracket"]);
    c.collision_camera_bracket_enabled = 1;
    c.collision_camera_bracket_size_m = vec3_required(b, "size_m");
    c.collision_camera_bracket_xyz_m = vec3_required(b, "xyz_m");
    c.collision_camera_bracket_rpy = vec3_required(b, "rpy");
  }
  c.validate();
  return c;
}

py::dict bridge_result_dict(const rebot::BridgeStepResult& r) {
  return py::dict(py::arg("state") = r.state,
                  py::arg("q_cmd") = r.q_cmd,
                  py::arg("qd_target") = r.qd_target,
                  py::arg("grip_rad") = r.grip_rad,
                  py::arg("align_err_deg") = r.align_err_deg,
                  py::arg("recording_allowed") = r.recording_allowed,
                  py::arg("violations") = r.violations,
                  py::arg("reason_code") = r.reason_code);
}

}  // namespace

void register_teleop(py::module_& m) {
  rebot_bindings_detail::ReopenedClass<rebot::RtLoopCore> rt(
      m.attr("RtLoopCore"));
  rt
      // --- 20261208-02 native target-stream/teleop core -------------------
      .def_static(
          "teleop_validate_config",
          [](const py::dict& cfg, const std::string& urdf_path,
             const std::string& ee_frame,
             const std::vector<std::string>& package_dirs) {
            rebot::TeleopCoreConfig c = parse_teleop_core_config(cfg);
            py::gil_scoped_release g;
            rebot::RtLoopCore::teleop_validate_config(c, urdf_path, ee_frame,
                                                      package_dirs);
          },
          py::arg("config"), py::arg("urdf_path"), py::arg("ee_frame"),
          py::arg("package_dirs"))
      .def("teleop_configure",
           [](rebot::RtLoopCore& self, const py::dict& cfg,
              const std::vector<std::string>& package_dirs) {
             rebot::TeleopCoreConfig c = parse_teleop_core_config(cfg);
             py::gil_scoped_release g;
             self.teleop_configure(c, package_dirs);
           },
           py::arg("config"), py::arg("package_dirs"))
      .def_property_readonly("teleop_configured",
                             &rebot::RtLoopCore::teleop_configured)
      .def("teleop_set_enabled", &rebot::RtLoopCore::teleop_set_enabled,
           py::arg("enabled"))
      .def_property_readonly("teleop_enabled",
                             &rebot::RtLoopCore::teleop_enabled)
      .def_property_readonly("teleop_owning", &rebot::RtLoopCore::teleop_owning)
      .def("teleop_push_leader_sample",
           [](rebot::RtLoopCore& self, const std::vector<double>& raw_deg,
              double t_mono, bool ok, int err_code) {
             if (raw_deg.size() != 7)
               throw py::value_error("leader sample must have 7 angles");
             std::array<double, 7> a{};
             for (size_t i = 0; i < 7; ++i) a[i] = raw_deg[i];
             self.teleop_push_leader_sample(a, t_mono, ok, err_code);
           },
           py::arg("raw_deg"), py::arg("t_mono"), py::arg("ok") = true,
           py::arg("err_code") = 0)
      .def("teleop_push_joint_target",
           &rebot::RtLoopCore::teleop_push_joint_target, py::arg("q_goal"),
           py::arg("qd_goal"), py::arg("t_mono"), py::arg("ok") = true)
      .def("teleop_arm",
           [](rebot::RtLoopCore& self, py::object q0) {
             if (q0.is_none()) {
               self.teleop_arm();
               return;
             }
             const Eigen::VectorXd v = py::cast<Eigen::VectorXd>(q0);
             if (v.size() != 6 || !v.allFinite())
               throw py::value_error("teleop_arm q0 must have 6 finite entries");
             rebot::Vec6d q;
             for (int i = 0; i < 6; ++i) q[i] = v[i];
             self.teleop_arm_with_seed(q);
           },
           py::arg("q0") = py::none())
      .def("teleop_start_align", &rebot::RtLoopCore::teleop_start_align)
      .def("teleop_cancel_align", &rebot::RtLoopCore::teleop_cancel_align)
      .def("teleop_freeze", &rebot::RtLoopCore::teleop_freeze)
      .def("teleop_disarm", &rebot::RtLoopCore::teleop_disarm)
      .def("teleop_clear_estop", &rebot::RtLoopCore::teleop_clear_estop)
      .def("teleop_estop", &rebot::RtLoopCore::teleop_estop)
      .def("teleop_set_precision", &rebot::RtLoopCore::teleop_set_precision,
           py::arg("enabled"))
      .def("teleop_set_clutch", &rebot::RtLoopCore::teleop_set_clutch,
           py::arg("engaged"))
      .def("teleop_engage_relative", &rebot::RtLoopCore::teleop_engage_relative)
      .def("teleop_step_bridge_pure",
           [](rebot::RtLoopCore& self, const std::vector<double>& leader_deg,
              const Eigen::VectorXd& q_follower, double now) {
             if (leader_deg.size() != 7)
               throw py::value_error("leader sample must have 7 angles");
             std::array<double, 7> a{};
             for (size_t i = 0; i < 7; ++i) a[i] = leader_deg[i];
             return bridge_result_dict(
                 self.teleop_step_bridge_pure(a, q_follower, now));
           },
           py::arg("leader_deg"), py::arg("q_follower"), py::arg("now"))
      .def("teleop_snapshot",
           [](const rebot::RtLoopCore& self) {
             rebot::RtLoopCore::TeleopSnapshotSlot s;
             if (!self.teleop_snapshot(s)) return py::object(py::none());
             auto arr6 = [](const double* x) {
               Eigen::VectorXd v(6);
               for (int i = 0; i < 6; ++i) v[i] = x[i];
               return v;
             };
             return py::object(py::dict(
                 py::arg("state") = s.state,
                 py::arg("violations") = s.violations,
                 py::arg("q_cmd") = arr6(s.q_cmd),
                 py::arg("qd_cmd") = arr6(s.qd_cmd),
                 py::arg("qdd_cmd") = arr6(s.qdd_cmd),
                 py::arg("q_meas") = arr6(s.q_meas),
                 py::arg("grip_target") = s.grip_target,
                 py::arg("leader_t_mono") = s.leader_t_mono,
                 py::arg("align_err_deg") = s.align_err_deg,
                 py::arg("recording_allowed") = s.recording_allowed,
                 py::arg("precision") = s.precision,
                 py::arg("align_active") = s.align_active,
                 py::arg("reason_code") = s.reason_code,
                 py::arg("clutch_braking") = s.clutch_braking,
                 py::arg("clutch_engaged") = s.clutch_engaged,
                 py::arg("clutch_offset_active") = s.clutch_offset_active,
                 py::arg("clutch_offset_rad") = arr6(s.clutch_offset_rad),
                 py::arg("clutch_pause_start_t") = s.clutch_pause_start_t));
           })
      .def_static("teleop_state_name", &rebot::teleopStateName,
                  py::arg("state"))
      .def_static("teleop_violation_names", &rebot::teleopViolationNames,
                  py::arg("bits"));
}
