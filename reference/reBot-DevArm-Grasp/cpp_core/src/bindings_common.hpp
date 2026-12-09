// Shared helpers for the split _rebot_cpp_core binding translation units.
// Task book 20261125-04 T1 — move-only bindings split; no behaviour change.
#pragma once

#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <optional>
#include <string>
#include <utility>

#include "ik_planner_core.hpp"
#include "rt_loop_core.hpp"
#include "seqlock_vec.hpp"
#include "smooth_traj_core.hpp"

namespace py = pybind11;

void register_planner(py::module_& m);
void register_rt(py::module_& m);
void register_traj(py::module_& m);
void register_vision(py::module_& m);
void register_spatial3d(py::module_& m);
void register_geometry3d(py::module_& m);

namespace rebot_bindings_detail {

inline pinocchio::SE3 to_se3(const Eigen::Matrix4d& T) {
  return pinocchio::SE3(T.block<3, 3>(0, 0), T.block<3, 1>(0, 3));
}

inline py::object none_or_mat(const std::optional<Eigen::MatrixXd>& m_out) {
  if (!m_out) return py::none();
  return py::cast(*m_out);
}

inline py::object none_or_vec(const std::optional<Eigen::VectorXd>& v) {
  if (!v) return py::none();
  return py::cast(*v);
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

// pybind11 3.1 does not expose a public "reopen class_" API. class_::def is
// itself a thin wrapper around cpp_function(name, is_method, sibling) plus
// detail::add_class_method; ReopenedClass reproduces exactly those steps so
// translation units can add methods to a class registered by another TU.
template <typename T>
class ReopenedClass {
 public:
  explicit ReopenedClass(py::object cls) : cls_(std::move(cls)) {}

  template <typename Func, typename... Extra>
  ReopenedClass& def(const char* name, Func&& f, const Extra&... extra) {
    py::cpp_function cf(
        py::method_adaptor<T>(std::forward<Func>(f)), py::name(name),
        py::is_method(cls_), py::sibling(py::getattr(cls_, name, py::none())),
        extra...);
    py::detail::add_class_method(cls_, name, cf);
    return *this;
  }

 private:
  py::object cls_;
};

}  // namespace rebot_bindings_detail
