// [领域: bindings] IkPlannerCore 主规划器、IK/碰撞检查及 se3_interp 的 pybind11 绑定。
// rebot cpp_core — planner bindings (split from bindings.cpp, task book
// 20261125-04 T1). Move-only: the binding bodies are the original ones.
#include "bindings/bindings_common.hpp"
#include "bindings/bindings_se3.hpp"
#include "planning/ik_planner_core.hpp"
#include <pybind11/numpy.h>

#include <cstring>
#include <optional>

using rebot::CollisionBoxSpec;
using rebot::CollisionSceneObj;
using rebot::CollisionTrajResult;
using rebot::IkAllSolution;
using rebot::IkParams;
using rebot::IkPlannerCore;
using rebot::IkSolveResult;
using rebot::se3_interp;
using rebot_bindings_detail::to_se3;

namespace {

inline py::object none_or_mat(const std::optional<Eigen::MatrixXd>& m_out) {
  if (!m_out) return py::none();
  return py::cast(*m_out);
}

inline py::object none_or_vec(const std::optional<Eigen::VectorXd>& v) {
  if (!v) return py::none();
  return py::cast(*v);
}

std::vector<CollisionSceneObj> parse_scene_objs(const py::sequence& seq) {
  std::vector<CollisionSceneObj> out;
  out.reserve(seq.size());
  for (const auto& item : seq) {
    const py::dict d = py::cast<py::dict>(item);
    CollisionSceneObj o;
    o.name = py::cast<std::string>(d["name"]);
    o.kind = py::cast<std::string>(d["kind"]);
    o.pose = to_se3(py::cast<Eigen::Matrix4d>(d["T"]));
    if (o.kind == "box") {
      o.size_m = py::cast<Eigen::Vector3d>(d["size_m"]);
    } else if (o.kind == "sphere") {
      o.radius = py::cast<double>(d["radius"]);
    }
    out.push_back(std::move(o));
  }
  return out;
}

}  // namespace

void register_planner(py::module_& m) {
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
      .def("add_payload", &IkPlannerCore::addPayload,
           py::arg("parent_joint"), py::arg("mass_kg"), py::arg("com"),
           py::arg("box"))
      .def_property_readonly("payload_applied", &IkPlannerCore::payloadApplied)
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
      // N4: Pinocchio+Coal native collision checking
      .def_property_readonly("collision_ready",
                             &IkPlannerCore::collisionReady)
      .def_property_readonly("collision_missing_geometry",
                             &IkPlannerCore::collisionMissingGeometry)
      .def(
          "init_collision_model",
          [](IkPlannerCore& self, const std::vector<std::string>& package_dirs,
             const Eigen::VectorXd& gripper_q, py::object camera_bracket) {
            std::optional<CollisionBoxSpec> spec;
            if (!camera_bracket.is_none()) {
              const py::dict d = py::cast<py::dict>(camera_bracket);
              CollisionBoxSpec sp;
              sp.size_m = py::cast<Eigen::Vector3d>(d["size_m"]);
              sp.xyz_m = py::cast<Eigen::Vector3d>(d["xyz_m"]);
              if (d.contains("rpy") && !d["rpy"].is_none()) {
                sp.rpy = py::cast<Eigen::Vector3d>(d["rpy"]);
              }
              spec = sp;
            }
            py::gil_scoped_release nogil;
            self.initCollisionModel(package_dirs, gripper_q, spec);
          },
          py::arg("package_dirs") = std::vector<std::string>(),
          py::arg("gripper_q") = Eigen::Vector2d(0.04, 0.04),
          py::arg("camera_bracket") = py::none())
      .def(
          "attach_held_object_box",
          [](IkPlannerCore& self, const Eigen::Vector3d& size_m,
             const Eigen::Matrix4d& T_obj_in_gripper,
             const std::vector<std::string>& exempt_geom_names) {
            return self.attachHeldObjectBox(size_m, to_se3(T_obj_in_gripper),
                                            exempt_geom_names);
          },
          py::arg("size_m"), py::arg("T_obj_in_gripper"),
          py::arg("exempt_geom_names") =
              std::vector<std::string>{"gripper_left_0", "gripper_right_0"})
      .def("clear_held_objects", &IkPlannerCore::clearHeldObjects)
      .def(
          "check_collision_q",
          [](IkPlannerCore& self, const Eigen::VectorXd& q,
             const py::sequence& scene_py, const std::string& block_mode) {
            const auto scene = parse_scene_objs(scene_py);
            py::gil_scoped_release nogil;
            return self.checkCollisionQ(q, scene, block_mode);
          },
          py::arg("q"), py::arg("scene") = py::tuple(),
          py::arg("block_mode") = "none")
      .def(
          "check_collision_traj_batch",
          [](IkPlannerCore& self, const Eigen::MatrixXd& pts,
             const py::sequence& scene_py, const std::string& block_mode,
             double step_deg, bool interpolate) {
            const auto scene = parse_scene_objs(scene_py);
            CollisionTrajResult r;
            {
              py::gil_scoped_release nogil;
              r = self.checkCollisionTrajBatch(pts, scene, block_mode,
                                               step_deg, interpolate);
            }
            py::dict info;
            info["checked"] = r.checked;
            info["hits"] = r.hits;
            if (interpolate) info["densified"] = r.densified;
            if (!r.ok && r.first_sample >= 0) {
              info["first_sample"] = r.first_sample;
            }
            return py::make_tuple(r.ok, std::move(info));
          },
          py::arg("pts"), py::arg("scene") = py::tuple(),
          py::arg("block_mode") = "none", py::arg("step_deg") = 1.0,
          py::arg("interpolate") = false)
      // 20261130-03 T5: batch candidate validation + swept corridor FK
      .def(
          "evaluate_candidates_batch",
          [](IkPlannerCore& self, const py::list& cands_py, const py::dict& cfg_py) {
            rebot::CandEvalConfig cfg;
            cfg.q_seed = py::cast<Eigen::VectorXd>(cfg_py["q_seed"]);
            if (cfg_py.contains("j1_needed_rad") && !cfg_py["j1_needed_rad"].is_none()) {
              cfg.has_j1_needed = true;
              cfg.j1_needed_rad = py::cast<double>(cfg_py["j1_needed_rad"]);
            }
            if (cfg_py.contains("side_active"))
              cfg.side_active = py::cast<bool>(cfg_py["side_active"]);
            if (cfg_py.contains("check_paths"))
              cfg.check_paths = py::cast<bool>(cfg_py["check_paths"]);
            if (cfg_py.contains("n_path_samples"))
              cfg.n_path_samples = py::cast<int>(cfg_py["n_path_samples"]);
            if (cfg_py.contains("finger_pts") && !cfg_py["finger_pts"].is_none()) {
              cfg.finger_pts = py::cast<Eigen::MatrixXd>(cfg_py["finger_pts"]);
              cfg.has_finger_pts = cfg.finger_pts.rows() > 0;
            }
            if (cfg_py.contains("table_plane") && !cfg_py["table_plane"].is_none()) {
              const py::tuple tbl = py::cast<py::tuple>(cfg_py["table_plane"]);
              const std::string kind = py::cast<std::string>(tbl[0]);
              cfg.has_table_plane = true;
              if (kind == "const") {
                cfg.tz_c = py::cast<double>(tbl[1]);
              } else if (kind == "plane") {
                const Eigen::Vector3d n = py::cast<Eigen::Vector3d>(tbl[1]);
                const double d = py::cast<double>(tbl[2]);
                cfg.tz_a = -n[0] / n[2];
                cfg.tz_b = -n[1] / n[2];
                cfg.tz_c = -d / n[2];
              } else {
                throw py::value_error("table_plane kind must be 'const' or 'plane'");
              }
            }

            std::vector<rebot::CandEvalInput> cands;
            cands.reserve(cands_py.size());
            for (const auto& item : cands_py) {
              const py::dict d = py::cast<py::dict>(item);
              rebot::CandEvalInput ci;
              ci.T_grasp = to_se3(py::cast<Eigen::Matrix4d>(d["T_grasp"]));
              if (d.contains("T_pre") && !d["T_pre"].is_none()) {
                ci.has_pre = true;
                ci.T_pre = to_se3(py::cast<Eigen::Matrix4d>(d["T_pre"]));
              }
              if (d.contains("is_template")) ci.is_template = py::cast<bool>(d["is_template"]);
              if (d.contains("is_top")) ci.is_top = py::cast<bool>(d["is_top"]);
              if (d.contains("is_steepest")) ci.is_steepest = py::cast<bool>(d["is_steepest"]);
              if (d.contains("pregrasp_offset_m"))
                ci.pregrasp_offset_m = py::cast<double>(d["pregrasp_offset_m"]);
              if (d.contains("pre_min_m"))
                ci.pre_min_m = py::cast<double>(d["pre_min_m"]);
              if (d.contains("prior_q") && !d["prior_q"].is_none()) {
                ci.has_prior_q = true;
                ci.prior_q = py::cast<Eigen::VectorXd>(d["prior_q"]);
              }
              cands.push_back(std::move(ci));
            }

            std::vector<rebot::CandEvalOutput> res_vec;
            {
              py::gil_scoped_release nogil;
              res_vec = self.evaluateCandidatesBatch(cands, cfg);
            }

            py::list out;
            for (const auto& r : res_vec) {
              py::dict d;
              d["feasible"] = r.feasible;
              d["dead_stage"] = r.dead_stage.empty() ? py::object(py::none()) : py::str(r.dead_stage);
              d["dead_reason"] = r.dead_reason;
              d["alt_seed"] = r.alt_seed;
              d["pregrasp_offset_used_m"] = r.pregrasp_offset_used_m;
              d["T_pre_used"] = r.T_pre_used.toHomogeneousMatrix();
              d["q_pre"] = r.has_q_pre ? py::cast(r.q_pre) : py::object(py::none());
              d["q_g"] = r.has_q_g ? py::cast(r.q_g) : py::object(py::none());
              d["q_m"] = r.has_q_m ? py::cast(r.q_m) : py::object(py::none());
              d["margin_min_norm"] = r.margin_min_norm;
              d["sv_min"] = r.sv_min;
              d["finger_low_m"] = r.finger_low_m;
              out.append(std::move(d));
            }
            return out;
          },
          py::arg("cands"), py::arg("cfg"))
      .def(
          "audit_swept_corridor_kinematics",
          [](IkPlannerCore& self, const Eigen::MatrixXd& q_traj,
             const py::list& parts_py, double step_deg,
             double max_swept_disp_m, double table_z_m) {
            std::vector<rebot::CorridorPartSpec> parts;
            parts.reserve(parts_py.size());
            for (const auto& item : parts_py) {
              const py::dict d = py::cast<py::dict>(item);
              rebot::CorridorPartSpec sp;
              sp.parent_frame = py::cast<std::string>(d["parent_frame"]);
              sp.T_local = to_se3(py::cast<Eigen::Matrix4d>(d["T_local"]));
              sp.center_local = py::cast<Eigen::Vector3d>(d["center_local"]);
              sp.size_m = py::cast<Eigen::Vector3d>(d["size_m"]);
              parts.push_back(std::move(sp));
            }

            rebot::CorridorKinematicsResult res;
            {
              py::gil_scoped_release nogil;
              res = self.auditSweptCorridorKinematics(
                  q_traj, parts, step_deg, max_swept_disp_m, table_z_m);
            }

            const py::ssize_t m_boxes = static_cast<py::ssize_t>(res.centers.size() / 3);
            py::array_t<double> r_mats({m_boxes, static_cast<py::ssize_t>(3), static_cast<py::ssize_t>(3)});
            py::array_t<double> centers({m_boxes, static_cast<py::ssize_t>(3)});
            py::array_t<double> sizes({m_boxes, static_cast<py::ssize_t>(3)});
            if (m_boxes > 0) {
              std::memcpy(r_mats.mutable_data(), res.r_mats.data(),
                          res.r_mats.size() * sizeof(double));
              std::memcpy(centers.mutable_data(), res.centers.data(),
                          res.centers.size() * sizeof(double));
              std::memcpy(sizes.mutable_data(), res.sizes.data(),
                          res.sizes.size() * sizeof(double));
            }

            py::dict out;
            out["dense_q"] = res.dense_q;
            out["max_vertex_step"] = res.max_vertex_step;
            out["refine_iterations"] = res.refine_iterations;
            out["r_mats"] = r_mats;
            out["centers"] = centers;
            out["sizes"] = sizes;
            out["table_hit_sample"] = res.table_hit_sample;
            out["table_min_z"] = res.table_min_z;
            return out;
          },
          py::arg("q_traj"), py::arg("parts_spec"), py::arg("step_deg") = 2.0,
          py::arg("max_swept_disp_m") = 0.01, py::arg("table_z_m") = 0.0)
;

  m.def("se3_interp",
        [](const Eigen::Matrix4d& T0, const Eigen::Matrix4d& T1, double u) {
          return se3_interp(to_se3(T0), to_se3(T1), u)
              .toHomogeneousMatrix();
        });

}
