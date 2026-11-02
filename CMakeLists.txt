cmake_minimum_required(VERSION 3.16)
project(ReBotRS VERSION 0.2.0 LANGUAGES CXX)

if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
  message(FATAL_ERROR "Build ReBotRS on Linux, Jetson Linux, or Ubuntu in WSL.")
endif()

option(REBOTRS_CHECK_ONLY "Compile C++ objects without linking the Rust ABI or running hardware" OFF)
option(MOTORBRIDGE_CPP_BUILD_EXAMPLES "Compile upstream hardware examples (never run automatically)" OFF)
if(REBOTRS_CHECK_ONLY AND MOTORBRIDGE_CPP_BUILD_EXAMPLES)
  message(FATAL_ERROR "CHECK_ONLY requires MOTORBRIDGE_CPP_BUILD_EXAMPLES=OFF")
endif()
set(MOTORBRIDGE_ABI_LIBRARY
    "${CMAKE_CURRENT_SOURCE_DIR}/build/rust/release/libmotor_abi.so"
    CACHE FILEPATH "MotorBridge ABI built for this machine")
add_subdirectory(third_party/motorbridge/bindings/cpp)

if(REBOTRS_CHECK_ONLY)
  add_library(rebotrs_cpp_check OBJECT src/sdk_info.cpp
    third_party/motorbridge/bindings/cpp/examples/robstride_wrapper_demo.cpp)
  target_link_libraries(rebotrs_cpp_check PRIVATE motorbridge::cpp)
  target_compile_options(rebotrs_cpp_check PRIVATE -Wall -Wextra -Wpedantic)
  message(STATUS "Compile check only: no ABI linkage, executable, or hardware validation.")
  return()
endif()

if(NOT EXISTS "${MOTORBRIDGE_ABI_LIBRARY}")
  message(FATAL_ERROR "MotorBridge ABI missing. Run bash scripts/build_linux.sh; for offline C++ compilation use bash scripts/check_cpp_linux.sh")
endif()
add_library(rebotrs_abi SHARED IMPORTED)
set_target_properties(rebotrs_abi PROPERTIES IMPORTED_LOCATION "${MOTORBRIDGE_ABI_LIBRARY}")
add_executable(rebotrs_sdk_info src/sdk_info.cpp)
target_link_libraries(rebotrs_sdk_info PRIVATE motorbridge::cpp rebotrs_abi)
target_compile_features(rebotrs_sdk_info PRIVATE cxx_std_17)
target_compile_options(rebotrs_sdk_info PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(rebotrs_sdk_info PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
  INSTALL_RPATH "$ORIGIN/../lib")
include(CTest)
if(BUILD_TESTING)
  add_test(NAME sdk_metadata COMMAND rebotrs_sdk_info)
endif()
install(TARGETS rebotrs_sdk_info RUNTIME DESTINATION bin)
install(FILES "${MOTORBRIDGE_ABI_LIBRARY}" DESTINATION lib)
