cmake_minimum_required(VERSION 3.16)
project(ReBotDM_Legacy LANGUAGES CXX)

if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
  message(FATAL_ERROR "The original driver requires Linux termios and linux/serial.h.")
endif()
if(NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  message(FATAL_ERROR "The header compatibility option requires GCC or Clang.")
endif()

add_executable(DM_Linux_Drive ../reference/DM_Motor_Control/test_damiao.cpp)
target_compile_features(DM_Linux_Drive PRIVATE cxx_std_17)
# Upstream SerialPort.h uses std::array without including <array> itself.
# Pre-include required standard headers while preserving the upstream snapshot.
target_compile_options(DM_Linux_Drive PRIVATE
  "-include${CMAKE_CURRENT_SOURCE_DIR}/required_headers.hpp")
