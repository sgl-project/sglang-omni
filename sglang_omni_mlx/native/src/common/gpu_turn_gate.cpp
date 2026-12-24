// SPDX-License-Identifier: Apache-2.0
#include "common/gpu_turn_gate.h"

namespace omni_common {

void GpuTurnGate::BeginForeground() {
  std::unique_lock<std::mutex> lock(mutex_);
  foreground_waiting_ = true;
  cv_.wait(lock, [&] { return !gpu_busy_; });
  gpu_busy_ = true;
  foreground_waiting_ = false;
}

void GpuTurnGate::EndForeground(
    std::chrono::steady_clock::time_point next_release) {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    gpu_busy_ = false;
    if (next_release != std::chrono::steady_clock::time_point::min()) {
      has_deadline_ = true;
      next_release_ = next_release;
    } else {
      has_deadline_ = false;
    }
  }
  cv_.notify_all();
}

void GpuTurnGate::ClearDeadline() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    has_deadline_ = false;
  }
  cv_.notify_all();
}

void GpuTurnGate::NotifyCancel() { cv_.notify_all(); }

bool GpuTurnGate::RunBackgroundSlice(double estimated_ms,
                                     const std::atomic<bool> &cancel,
                                     const std::function<void()> &fn) {
  {
    std::unique_lock<std::mutex> lock(mutex_);
    while (true) {
      if (cancel.load()) {
        return false;
      }
      if (!gpu_busy_ && !foreground_waiting_) {
        if (!has_deadline_) {
          gpu_busy_ = true;
          break;
        }
        const auto now = std::chrono::steady_clock::now();
        const double remaining_ms =
            std::chrono::duration<double, std::milli>(next_release_ - now)
                .count();
        // Admit if the slice fits before the next foreground tick or if the
        // foreground deadline passed >15 ms ago (paused or finished).
        if (remaining_ms >= (estimated_ms + guard_ms_) ||
            remaining_ms < -15.0) {
          gpu_busy_ = true;
          break;
        }
        cv_.wait_until(lock, next_release_ + std::chrono::milliseconds(16));
        continue;
      }
      cv_.wait(lock);
    }
  }
  try {
    fn();
  } catch (...) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      gpu_busy_ = false;
    }
    cv_.notify_all();
    throw;
  }
  {
    std::lock_guard<std::mutex> lock(mutex_);
    gpu_busy_ = false;
  }
  cv_.notify_all();
  return true;
}

} // namespace omni_common
