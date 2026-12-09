// [领域: stream] 无锁采样槽 AtomicSampleSlot 与低频独立异步自碰撞检测线程（period = 1/max(check_hz, 0.1) s）。
// 契约：RT 线程仅原子读取 hit() / targetHit()，绝不阻塞；hit_ 初始值为 true（未完成首轮碰撞检查前强制 fail-closed）。
// Lock-free atomic sample slot and async self-collision guard thread.
// Split from teleop_core.hpp (move-only).
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include <Eigen/Dense>

#include "planning/ik_planner_core.hpp"

namespace rebot {

using Vec6d = Eigen::Matrix<double, 6, 1>;

template <typename T>
struct AtomicSampleSlot {
  std::atomic<uint64_t> seq{0};
  T value{};

  void write(const T& v) {
    seq.fetch_add(1, std::memory_order_acq_rel);
    value = v;
    seq.fetch_add(1, std::memory_order_release);
  }
  bool read(T& out) const {
    for (uint32_t spins = 0;; ++spins) {
      const uint64_t s0 = seq.load(std::memory_order_acquire);
      if (s0 == 0) return false;
      if (s0 & 1) {
        if (spins > (1u << 16)) return false;
        continue;
      }
      out = value;
      if (seq.load(std::memory_order_acquire) == s0) return true;
      if (spins > (1u << 12)) std::this_thread::yield();
    }
  }
};

class SelfCollisionGuard {
 public:
  SelfCollisionGuard(const std::string& urdf_path, const std::string& ee_frame,
                     int n_ctrl, const std::vector<std::string>& package_dirs,
                     const Eigen::VectorXd& gripper_q,
                     const std::optional<CollisionBoxSpec>& camera_bracket,
                     double check_hz);
  ~SelfCollisionGuard();
  void publishProbe(const Vec6d& q);
  void publishTargetProbe(const Vec6d& q);
  bool hit() const { return hit_.load(std::memory_order_acquire); }
  bool targetHit() const { return target_hit_.load(std::memory_order_acquire); }
  uint64_t checks() const { return checks_.load(std::memory_order_relaxed); }
  uint64_t targetChecks() const { return target_checks_.load(std::memory_order_relaxed); }
  uint64_t generation() const { return generation_.load(std::memory_order_acquire); }
  void stop();

 private:
  void run();
  std::unique_ptr<IkPlannerCore> planner_;
  AtomicSampleSlot<Vec6d> probe_;
  AtomicSampleSlot<Vec6d> target_probe_;
  std::atomic<bool> hit_{true};  // 初始 true：未完成首轮碰撞检查前强制 fail-closed（AGENTS §8）
  std::atomic<bool> target_hit_{false};
  std::atomic<uint64_t> generation_{0};
  std::atomic<uint64_t> checks_{0};
  std::atomic<uint64_t> target_checks_{0};
  std::atomic<bool> stop_{false};
  std::mutex cv_mu_;
  std::condition_variable cv_;
  std::thread th_;
  double period_s_ = 0.1;
  AtomicSampleSlot<Vec6d> last_checked_slot_;
  AtomicSampleSlot<Vec6d> last_target_checked_slot_;
  std::atomic<uint64_t> wake_seq_{0};
};

}  // namespace rebot
