cmake_minimum_required(VERSION 3.16)
project(ReBotDM VERSION 0.1.0 LANGUAGES CXX)

if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
  message(FATAL_ERROR "Build ReBotDM on Linux, Jetson Linux, or Ubuntu in WSL.")
endif()

set(MOTORBRIDGE_ABI_LIBRARY
    "${CMAKE_CURRENT_SOURCE_DIR}/build/rust/release/libmotor_abi.so"
    CACHE FILEPATH "MotorBridge ABI built for this machine")
if(NOT EXISTS "${MOTORBRIDGE_ABI_LIBRARY}")
  message(FATAL_ERROR "MotorBridge ABI is missing. Run: bash scripts/build_linux.sh")
endif()

option(MOTORBRIDGE_CPP_BUILD_EXAMPLES "Compile upstream hardware examples (never run automatically)" OFF)
add_subdirectory(third_party/motorbridge/bindings/cpp)

add_library(rebotdm_abi SHARED IMPORTED)
set_target_properties(rebotdm_abi PROPERTIES IMPORTED_LOCATION "${MOTORBRIDGE_ABI_LIBRARY}")

add_executable(rebotdm_sdk_info src/sdk_info.cpp)
target_link_libraries(rebotdm_sdk_info PRIVATE motorbridge::cpp rebotdm_abi)
target_compile_features(rebotdm_sdk_info PRIVATE cxx_std_17)
target_compile_options(rebotdm_sdk_info PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(rebotdm_sdk_info PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
  INSTALL_RPATH "$ORIGIN/../lib")

include(CTest)
if(BUILD_TESTING)
  add_test(NAME sdk_metadata COMMAND rebotdm_sdk_info)
endif()

install(TARGETS rebotdm_sdk_info RUNTIME DESTINATION bin)
install(FILES "${MOTORBRIDGE_ABI_LIBRARY}" DESTINATION lib)
