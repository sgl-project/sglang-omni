// SPDX-License-Identifier: Apache-2.0
// Shares one GPU between a loop with a deadline and background work: the
// foreground goes first, and a background slice runs only when it should end
// before the foreground is due again.
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <optional>

namespace omni_common {

class GpuTurnGate {
public:
  using TimePoint = std::chrono::steady_clock::time_point;

  // Holds the GPU for the foreground; a null gate holds nothing.
  class ForegroundGuard {
  public:
    // next_due is when the foreground will next want the GPU, if known.
    explicit ForegroundGuard(GpuTurnGate *gate,
                             std::optional<TimePoint> next_due = std::nullopt);
    ~ForegroundGuard();
    ForegroundGuard(const ForegroundGuard &) = delete;
    ForegroundGuard &operator=(const ForegroundGuard &) = delete;

  private:
    GpuTurnGate *gate_;
    std::optional<TimePoint> next_due_;
  };

  // Called by the foreground while it holds the GPU: lets one waiting
  // background slice run, whatever its length.
  void YieldForeground();
  // The foreground is not expected back, so background slices need not wait.
  void ClearDeadline();
  // Wakes the background slices to look at their cancel flags.
  void NotifyCancel();

  // Runs slice, expected to take estimated_ms, once the GPU is free for that
  // long. Returns false without running it if cancel is set first.
  bool RunBackgroundSlice(double estimated_ms, const std::atomic<bool> &cancel,
                          const std::function<void()> &slice);

private:
  void Release(std::optional<TimePoint> next_due);

  std::mutex mutex_;
  std::condition_variable changed_;
  bool is_foreground_waiting_ = false;
  bool is_busy_ = false;
  bool is_yielded_ = false;
  int waiting_slice_count_ = 0;
  std::optional<TimePoint> next_due_;
};

} // namespace omni_common
