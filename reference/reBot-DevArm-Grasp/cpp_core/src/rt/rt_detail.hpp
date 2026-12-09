// [领域: rt（内部）] src/rt/*.cpp 共享的单调钟与壁钟内联辅助（CLOCK_MONOTONIC 对齐 Python time.perf_counter）。
#pragma once

#include <cmath>
#include <ctime>

namespace rebot {

// CLOCK_MONOTONIC == CPython perf_counter on Linux.
static inline double mono_s() {
  timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return double(ts.tv_sec) + double(ts.tv_nsec) * 1e-9;
}
static inline double wall_s() {
  timespec ts;
  clock_gettime(CLOCK_REALTIME, &ts);
  return double(ts.tv_sec) + double(ts.tv_nsec) * 1e-9;
}
static inline void sleep_until(double t_abs) {
  timespec ts{time_t(t_abs), long((t_abs - std::floor(t_abs)) * 1e9)};
  clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr);
}

}  // namespace rebot
