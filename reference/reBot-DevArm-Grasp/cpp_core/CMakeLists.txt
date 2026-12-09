# rebot cpp_core (task book 20261124-01): IkPlannerCore + RtLoopCore.
# Build (taskbook acceptance command):
#   cmake -S cpp_core -B cpp_core/build -G Ninja \
#     -DCMAKE_CXX_COMPILER=$HOME/miniforge3/envs/rebot-ros/bin/g++ \
#     -DPython3_EXECUTABLE=$HOME/miniforge3/envs/rebot/bin/python
#   cmake --build cpp_core/build -j
cmake_minimum_required(VERSION 3.20)
project(rebot_cpp_core CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# The rebot conda env (pinocchio 4.1.0 + pybind11 3.1.0) is derived from the
# Python3_EXECUTABLE the taskbook pins, so the extension and the interpreter
# always come from the same prefix.
get_filename_component(_py_dir "${Python3_EXECUTABLE}" DIRECTORY)
get_filename_component(REBOT_ENV_PREFIX "${_py_dir}/.." ABSOLUTE)
list(PREPEND CMAKE_PREFIX_PATH "${REBOT_ENV_PREFIX}")

find_package(pinocchio CONFIG REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)

# pybind11 comes from the pinned pip install, not any bundled copy.
execute_process(
  COMMAND "${Python3_EXECUTABLE}" -c
          "import pybind11,sys; sys.stdout.write(pybind11.get_cmake_dir())"
  OUTPUT_VARIABLE PYBIND11_CMAKE_DIR
  OUTPUT_STRIP_TRAILING_WHITESPACE
  COMMAND_ERROR_IS_FATAL ANY)
list(PREPEND CMAKE_PREFIX_PATH "${PYBIND11_CMAKE_DIR}")
find_package(pybind11 CONFIG REQUIRED)
if(NOT pybind11_VERSION VERSION_EQUAL "3.1.0")
  message(FATAL_ERROR
    "pybind11 must be exactly 3.1.0 (environment.yml pin); got "
    "${pybind11_VERSION} from ${PYBIND11_CMAKE_DIR}")
endif()

pybind11_add_module(_rebot_cpp_core
  src/bindings/bindings.cpp
  src/bindings/bindings_planner.cpp
  src/bindings/bindings_rt.cpp
  src/bindings/bindings_teleop.cpp
  src/bindings/bindings_traj.cpp
  src/bindings/bindings_vision.cpp
  src/bindings/bindings_spatial3d.cpp
  src/bindings/bindings_geometry3d.cpp
  src/planning/ik_planner_core.cpp
  src/planning/smooth_traj_core.cpp
  src/stream/safety_gate_core.cpp
  src/stream/self_collision_guard.cpp
  src/stream/online_c2_tracker.cpp
  src/teleop/teleop_core.cpp
  src/rt/rt_motor_sink.cpp
  src/rt/rt_stream_trace.cpp
  src/rt/rt_native_estop.cpp
  src/rt/rt_native_teach.cpp
  src/rt/rt_loop_core.cpp
  src/perception/vision_cloud_core.cpp
  src/perception/spatial_3d_core.cpp
  src/perception/geometry_3d_core.cpp
)
target_include_directories(_rebot_cpp_core PRIVATE include src)
target_link_libraries(_rebot_cpp_core PRIVATE
  pinocchio::pinocchio
  pinocchio::pinocchio_parsers
  ${CMAKE_DL_LIBS}
)
target_compile_options(_rebot_cpp_core PRIVATE -O3 -Wall)

# Version stamp for __build_info__ (asserted by the parity test).
target_compile_definitions(_rebot_cpp_core PRIVATE
  REBOT_CPP_COMPILER="${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}"
  REBOT_CPP_BUILD_TYPE="$<CONFIG>"
  REBOT_CPP_PYBIND11_VERSION="${pybind11_VERSION}"
  REBOT_CPP_PINOCCHIO_VERSION="${pinocchio_VERSION}"
  REBOT_CPP_EIGEN_VERSION="${Eigen3_VERSION}"
)

# The .so lands next to __init__.py so `import cpp_core._rebot_cpp_core`
# resolves directly from the repo checkout; RPATH keeps pinocchio/Eigen
# linked against the rebot env at runtime (no LD_LIBRARY_PATH needed).
set_target_properties(_rebot_cpp_core PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  BUILD_RPATH "${REBOT_ENV_PREFIX}/lib"
  INSTALL_RPATH "${REBOT_ENV_PREFIX}/lib"
)
