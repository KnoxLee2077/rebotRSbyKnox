// [领域: common] 无锁单写者 SeqLock 6 维共享通道（RtChannel / SeqSlot / RtSharedState）。
// 线程与实时契约：Python/控制配置侧经每通道锁串行写 `cmd`，500 Hz RT 线程每拍调用
// `consume()`（零互斥、零堆分配）同步并发布 `state`；支持读写无撕裂与写后立即读回。
// Single-writer SeqLock shared 6-vectors — 20261124-01 T5.
//
// Every shared quantity lives in TWO slots:
//   cmd   — written ONLY by Python (multiple Python writers are serialised
//           by a per-channel lock in utils/rt_state_proxy.py). Carries an
//           epoch so the RT thread can tell "a new Python commit arrived".
//   state — written ONLY by the RT thread; Python reads it lock-free.
//
// The RT thread calls consume() at tick start (no mutex, no allocation).
// For each channel whose cmd epoch moved it applies the epoch semantics
// (the caller performs E6: drop the stream, zero qd) and publishes the
// adopted value to `state`.
//
// Python reads: the pending cmd value while it is newer than what the RT
// thread adopted (read-your-own-write), the live state value otherwise.
#pragma once

#include <atomic>
#include <cstdint>
#include <cstring>
#include <string>
#include <thread>

namespace rebot {

// RT 共享 6 通道枚举：q_target [rad], qd_target [rad/s], vlim [rad/s](enabled=false 等价 None),
// mit_kp [Nm/rad], mit_kd [Nm*s/rad], pv_vlim [rad/s]。
enum RtChannel : int {
  CH_Q_TARGET = 0,
  CH_QD_TARGET,
  CH_VLIM,
  CH_MIT_KP,
  CH_MIT_KD,
  CH_PV_VLIM,
  CH_COUNT
};

inline const char* rt_channel_name(int ch) {
  static const char* names[] = {"q_target", "qd_target", "vlim",
                                "mit_kp",   "mit_kd",    "pv_vlim"};
  return (ch >= 0 && ch < CH_COUNT) ? names[ch] : "?";
}

inline int rt_channel_index(const std::string& name) {
  for (int c = 0; c < CH_COUNT; ++c)
    if (name == rt_channel_name(c)) return c;
  return -1;
}

struct SeqSlot {
  std::atomic<uint64_t> seq{0};  // odd = a write is in flight
  uint64_t epoch{0};             // bumped on every committed write
  uint64_t src_epoch{0};         // state slot: cmd epoch this value was
                                 // adopted from (0 = RT-authored)
  bool enabled{true};            // vlim: false mirrors Python `None`
  double v[6]{};

  void write(const double* data, bool en, uint64_t src = 0) {
    seq.fetch_add(1, std::memory_order_acq_rel);
    std::memcpy(v, data, sizeof(v));
    enabled = en;
    src_epoch = src;
    ++epoch;
    seq.fetch_add(1, std::memory_order_release);
  }

  // Consistent snapshot; retries while a write is in flight. Returns
  // false only if the writer somehow kept the slot torn for an absurd
  // number of spins (dead writer) — callers then skip this tick.
  bool read(double* out, uint64_t* ep = nullptr, bool* en = nullptr,
            uint64_t* src = nullptr) const {
    for (uint32_t spins = 0;; ++spins) {
      const uint64_t s0 = seq.load(std::memory_order_acquire);
      if (s0 & 1) {
        if (spins > (1u << 20)) return false;
        continue;
      }
      std::memcpy(out, v, sizeof(v));
      const uint64_t e = epoch;
      const uint64_t se = src_epoch;
      const bool en_l = enabled;
      if (seq.load(std::memory_order_acquire) == s0) {
        if (ep) *ep = e;
        if (en) *en = en_l;
        if (src) *src = se;
        return true;
      }
      if (spins > (1u << 16)) std::this_thread::yield();
    }
  }
};

struct RtSharedState {
  SeqSlot cmd[CH_COUNT];
  SeqSlot state[CH_COUNT];
  uint64_t adopted[CH_COUNT]{};  // RT-side: last cmd epoch consumed

  // RT tick start. Adopt every pending cmd commit; returns a bitmask of
  // channels whose cmd epoch changed (caller applies the E6 semantics).
  // Never takes a mutex.
  uint64_t consume() {
    uint64_t changed = 0;
    double buf[6];
    for (int c = 0; c < CH_COUNT; ++c) {
      uint64_t ep, src;
      bool en;
      if (!cmd[c].read(buf, &ep, &en, &src)) continue;  // torn: next tick
      if (ep != adopted[c]) {
        state[c].write(buf, en, ep);
        adopted[c] = ep;
        changed |= (1ull << c);
      }
    }
    return changed;
  }

  // RT-side own publish (e.g. the streamed q_target every tick): writes
  // state directly, keeping the adopted src_epoch so Python readers can
  // still tell pending-cmd apart from adopted state.
  void publish(int ch, const double* data) {
    state[ch].write(data, true, adopted[ch]);
  }

  // Adopt whatever is currently committed without flagging it — the
  // install-time baseline so the first real tick does not treat the
  // seeded values as an external write.
  void sync_baseline() {
    double buf[6];
    for (int c = 0; c < CH_COUNT; ++c) {
      uint64_t ep, src;
      bool en;
      if (!cmd[c].read(buf, &ep, &en, &src)) continue;
      state[c].write(buf, en, ep);
      adopted[c] = ep;
    }
  }
};

}  // namespace rebot
