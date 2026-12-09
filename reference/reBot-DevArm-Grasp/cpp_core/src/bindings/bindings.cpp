// [领域: bindings] _rebot_cpp_core 模块入口（仅导出 __build_info__ 并按领域顺序注册 7 个子绑定单元）。
// rebot cpp_core — pybind11 module root (task book 20261124-01 T3/T6,
// split by modules in 20261125-04 T1).
// _rebot_cpp_core.__build_info__ records the pinned toolchain.
#include "bindings/bindings_common.hpp"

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

  register_planner(m);
  register_rt(m);
  register_teleop(m);
  register_traj(m);
  register_vision(m);
  register_spatial3d(m);
  register_geometry3d(m);
}
