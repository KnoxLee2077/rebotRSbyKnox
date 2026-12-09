// [领域: stream] 低频独立自碰撞后台检测线程与原子探针实现（初始 hit=true fail-closed）。
#include "stream/self_collision_guard.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

#include "stream/teleop_detail.hpp"

namespace rebot {

using teleop_detail::kPi;

SelfCollisionGuard::SelfCollisionGuard(
    const std::string& urdf_path, const std::string& ee_frame, int n_ctrl,
    const std::vector<std::string>& package_dirs,
    const Eigen::VectorXd& gripper_q,
    const std::optional<CollisionBoxSpec>& camera_bracket, double check_hz)
    : period_s_(1.0 / std::max(check_hz, 0.1)) {
  planner_ = std::make_unique<IkPlannerCore>(urdf_path, ee_frame, n_ctrl,
                                             IkParams{}, 0.0);
  planner_->initCollisionModel(package_dirs, gripper_q, camera_bracket);
  if (!planner_->collisionReady()) {
    throw std::runtime_error(
        "teleop cpp collision model unavailable (fail-closed)");
  }
  th_ = std::thread([this] { run(); });
}

SelfCollisionGuard::~SelfCollisionGuard() { stop(); }

void SelfCollisionGuard::stop() {
  stop_.store(true, std::memory_order_release);
  cv_.notify_all();
  if (th_.joinable()) th_.join();
}

void SelfCollisionGuard::publishProbe(const Vec6d& q) {
  probe_.write(q);
  if (checks_.load(std::memory_order_acquire) == 0) {
    wake_seq_.fetch_add(1, std::memory_order_acq_rel);
    cv_.notify_one();
    return;
  }
  Vec6d checked;
  if (hit_.load(std::memory_order_acquire) && last_checked_slot_.read(checked)) {
    double mx = 0.0;
    for (int i = 0; i < 6; ++i) mx = std::max(mx, std::abs(q[i] - checked[i]));
    if (mx > 0.5 * kPi / 180.0) {
      wake_seq_.fetch_add(1, std::memory_order_acq_rel);
      cv_.notify_one();
    }
  }
}

void SelfCollisionGuard::publishTargetProbe(const Vec6d& q) {
  target_probe_.write(q);
  if (target_checks_.load(std::memory_order_acquire) == 0) {
    wake_seq_.fetch_add(1, std::memory_order_acq_rel);
    cv_.notify_one();
    return;
  }
  Vec6d checked;
  if (last_target_checked_slot_.read(checked)) {
    double mx = 0.0;
    for (int i = 0; i < 6; ++i) mx = std::max(mx, std::abs(q[i] - checked[i]));
    if (mx > 0.5 * kPi / 180.0) {
      wake_seq_.fetch_add(1, std::memory_order_acq_rel);
      cv_.notify_one();
    }
  }
}

void SelfCollisionGuard::run() {
  uint64_t seen_wake = wake_seq_.load(std::memory_order_acquire);
  while (!stop_.load(std::memory_order_acquire)) {
    Vec6d q;
    if (probe_.read(q)) {
      bool h = true;
      try {
        h = !planner_->checkCollisionQ(q, {}, "none").empty();
      } catch (...) {
        // 碰撞检查异常按“命中碰撞”处理（fail-closed）
        h = true;
      }
      hit_.store(h, std::memory_order_release);
      last_checked_slot_.write(q);
      generation_.fetch_add(1, std::memory_order_acq_rel);
      checks_.fetch_add(1, std::memory_order_relaxed);
    }
    Vec6d qt;
    if (target_probe_.read(qt)) {
      bool ht = true;
      try {
        ht = !planner_->checkCollisionQ(qt, {}, "none").empty();
      } catch (...) {
        ht = true;
      }
      target_hit_.store(ht, std::memory_order_release);
      last_target_checked_slot_.write(qt);
      target_checks_.fetch_add(1, std::memory_order_relaxed);
    }
    seen_wake = wake_seq_.load(std::memory_order_acquire);
    std::unique_lock<std::mutex> lk(cv_mu_);
    cv_.wait_for(lk, std::chrono::duration<double>(period_s_), [this, seen_wake] {
      return stop_.load(std::memory_order_acquire) ||
             wake_seq_.load(std::memory_order_acquire) != seen_wake;
    });
  }
}

}  // namespace rebot
