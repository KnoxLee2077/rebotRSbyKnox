// [领域: bindings] pybind11 分拆绑定单元共享头（保持不含 Pinocchio/RtLoopCore/TeleopCore 重头以防编译连坐）。
// 机制：ReopenedClass<T> 允许跨编译单元向同一 C++ 类追加方法、静态方法与只读属性。
// Shared helpers for the split _rebot_cpp_core binding translation units.
// Kept free of heavy core headers (Pinocchio / RtLoopCore / TeleopCore) so
// unrelated binding TUs (vision, spatial3d, geometry3d) compile independently.
#pragma once

#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <string>
#include <type_traits>
#include <utility>

namespace py = pybind11;

void register_planner(py::module_& m);
void register_rt(py::module_& m);
void register_teleop(py::module_& m);
void register_traj(py::module_& m);
void register_vision(py::module_& m);
void register_spatial3d(py::module_& m);
void register_geometry3d(py::module_& m);

namespace rebot_bindings_detail {

// pybind11 3.1 does not expose a public "reopen class_" API. class_::def is
// itself a thin wrapper around cpp_function(name, is_method, sibling) plus
// detail::add_class_method; ReopenedClass reproduces exactly those steps so
// translation units can add methods/properties/statics to a class registered
// by another TU.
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

  template <typename Func, typename... Extra>
  ReopenedClass& def_static(const char* name, Func&& f,
                            const Extra&... extra) {
    static_assert(
        !std::is_member_function_pointer<std::decay_t<Func>>::value,
        "def_static(...) called with a non-static member function pointer");
    py::cpp_function cf(
        std::forward<Func>(f), py::name(name), py::scope(cls_),
        py::sibling(py::getattr(cls_, name, py::none())), extra...);
    auto cf_name = cf.name();
    cls_.attr(std::move(cf_name)) = py::staticmethod(std::move(cf));
    return *this;
  }

  template <typename Getter, typename... Extra>
  ReopenedClass& def_property_readonly(const char* name, const Getter& fget,
                                       const Extra&... extra) {
    py::cpp_function cf(py::method_adaptor<T>(fget), py::is_method(cls_),
                        py::return_value_policy::reference_internal, extra...);
    py::object doc = py::getattr(cf, "__doc__", py::none());
    if (doc.is_none()) doc = py::str("");
    auto prop = py::handle(reinterpret_cast<PyObject*>(&PyProperty_Type));
    cls_.attr(name) = prop(cf, py::none(), py::none(), doc);
    return *this;
  }

 private:
  py::object cls_;
};

}  // namespace rebot_bindings_detail
