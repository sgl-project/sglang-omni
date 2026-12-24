// SPDX-License-Identifier: Apache-2.0
// Deadline-aware single-GPU priority scheduler for Apple Silicon co-residency.
// Lets a hard-real-time foreground loop (e.g. an 80 ms duplex Thinker) claim
// the GPU first while admitting background streaming slices (e.g. a co-resident
// TTS Talker) only when they fit inside the foreground slack window.
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <mutex>

namespace omni_common {

class GpuTurnGate {
public:
  class ForegroundGuard {
  public:
    explicit ForegroundGuard(
        GpuTurnGate *gate, std::chrono::steady_clock::time_point next_release =
                               std::chrono::steady_clock::time_point::min())
        : gate_(gate), next_release_(next_release) {
      if (gate_) {
        gate_->BeginForeground();
      }
    }
    ~ForegroundGuard() {
      if (gate_) {
        gate_->EndForeground(next_release_);
      }
    }
    ForegroundGuard(const ForegroundGuard &) = delete;
    ForegroundGuard &operator=(const ForegroundGuard &) = delete;

    void SetNextRelease(std::chrono::steady_clock::time_point next_release) {
      next_release_ = next_release;
    }

  private:
    GpuTurnGate *gate_;
    std::chrono::steady_clock::time_point next_release_;
  };

  void BeginForeground();
  void EndForeground(std::chrono::steady_clock::time_point next_release);
  void ClearDeadline();
  void NotifyCancel();

  // Runs `fn` inside an exclusive background GPU slice once the foreground is
  // idle and `now + estimated_ms + guard_ms < next_release` (when paced).
  // Returns false if `cancel` fires while waiting.
  bool RunBackgroundSlice(double estimated_ms, const std::atomic<bool> &cancel,
                          const std::function<void()> &fn);

private:
  std::mutex mutex_;
  std::condition_variable cv_;
  bool foreground_waiting_ = false;
  bool gpu_busy_ = false;
  bool has_deadline_ = false;
  std::chrono::steady_clock::time_point next_release_{};
  double guard_ms_ = 1.0;
};

} // namespace omni_common
