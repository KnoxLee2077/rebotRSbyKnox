// [领域: common] 有界确定性线程池（上限 clamp(hw/2, 2, 8) 核，防止感知算子饿死 500 Hz RT 环）。
// 契约：小粒度任务（< min_grain）直接在调用线程串行执行以消除唤醒抖动；工作线程异常会捕获并重抛回调用线程。
// rebot cpp_core — deterministic bounded worker pool (task book 20261208-03 T0).
//
// Replaces the retired rayon-based Rust pool: a tiny dependency-free C++20
// work queue whose concurrency is hard-capped so the 500 Hz RtLoopCore
// threads are never starved. Workers are spawned lazily on first use and
// joined at module unload; parallel_for below min_grain runs inline on the
// calling thread to keep small kernels allocation/jitter-free.
#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace rebot {

class BoundedWorkerPool {
 public:
  static BoundedWorkerPool& instance() {
    static BoundedWorkerPool pool;
    return pool;
  }

  int numThreads() const { return static_cast<int>(workers_.size()) + 1; }

  // Runs fn(i) for i in [0, n) partitioned across the pool + calling thread.
  // Any worker exception is captured and rethrown on the calling thread —
  // never swallowed while the GIL is released.
  template <typename Fn>
  void parallelFor(std::size_t n, std::size_t min_grain, Fn&& fn) {
    const std::size_t min_g = std::max<std::size_t>(min_grain, 1);
    const std::size_t max_chunks = static_cast<std::size_t>(numThreads()) * 4;
    const std::size_t n_chunks =
        std::min<std::size_t>((n + min_g - 1) / min_g, max_chunks);
    if (n_chunks <= 1) {
      for (std::size_t i = 0; i < n; ++i) fn(i);
      return;
    }
    // Recompute the chunk size so the capped chunk count still covers all of
    // [0, n); using min_grain here would silently drop the tail (20261208-03a).
    const std::size_t chunk_size = (n + n_chunks - 1) / n_chunks;

    std::atomic<std::size_t> next{0};
    std::atomic<bool> failed{false};
    std::exception_ptr first_err;
    std::mutex err_mu;
    std::atomic<int> remaining{0};
    bool done = false;
    std::mutex done_mu;
    std::condition_variable done_cv;

    auto body = [&]() {
      for (;;) {
        const std::size_t c = next.fetch_add(1, std::memory_order_relaxed);
        if (c >= n_chunks || failed.load(std::memory_order_relaxed)) break;
        const std::size_t lo = c * chunk_size;
        if (lo >= n) break;
        const std::size_t hi = std::min(n, lo + chunk_size);
        try {
          for (std::size_t i = lo; i < hi; ++i) fn(i);
        } catch (...) {
          {
            std::lock_guard<std::mutex> lk(err_mu);
            if (!first_err) first_err = std::current_exception();
          }
          failed.store(true, std::memory_order_relaxed);
          break;
        }
      }
      if (remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        std::lock_guard<std::mutex> lk(done_mu);
        done = true;
        done_cv.notify_all();
      }
    };

    const int n_workers = static_cast<int>(workers_.size());
    const int dispatch = std::min<int>(n_workers, static_cast<int>(n_chunks) - 1);
    remaining.store(dispatch + 1, std::memory_order_relaxed);
    {
      std::lock_guard<std::mutex> lk(mu_);
      for (int i = 0; i < dispatch; ++i) pending_.push_back(body);
    }
    cv_.notify_all();
    body();  // calling thread participates
    {
      std::unique_lock<std::mutex> lk(done_mu);
      done_cv.wait(lk, [&] { return done; });
    }
    if (first_err) std::rethrow_exception(first_err);
  }

 private:
  BoundedWorkerPool() {
    const unsigned hw = std::thread::hardware_concurrency();
    const unsigned want = std::clamp(hw / 2, 2u, 8u);
    workers_.reserve(want > 0 ? want - 1 : 0);
    for (unsigned i = 0; i + 1 < want; ++i) {
      workers_.emplace_back([this] { workerLoop(); });
    }
  }
  ~BoundedWorkerPool() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stopping_ = true;
    }
    cv_.notify_all();
    for (auto& w : workers_) {
      if (w.joinable()) w.join();
    }
  }
  BoundedWorkerPool(const BoundedWorkerPool&) = delete;
  BoundedWorkerPool& operator=(const BoundedWorkerPool&) = delete;

  void workerLoop() {
    for (;;) {
      std::function<void()> task;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return stopping_ || !pending_.empty(); });
        if (stopping_) return;
        task = std::move(pending_.front());
        pending_.pop_front();
      }
      task();
    }
  }

  std::vector<std::thread> workers_;
  std::deque<std::function<void()>> pending_;
  std::mutex mu_;
  std::condition_variable cv_;
  bool stopping_ = false;
};

template <typename Fn>
inline void parallel_for(std::size_t n, std::size_t min_grain, Fn&& fn) {
  if (n == 0) return;
  if (n < std::max<std::size_t>(min_grain, 1)) {
    for (std::size_t i = 0; i < n; ++i) fn(i);
    return;
  }
  BoundedWorkerPool::instance().parallelFor(n, min_grain, std::forward<Fn>(fn));
}

}  // namespace rebot
