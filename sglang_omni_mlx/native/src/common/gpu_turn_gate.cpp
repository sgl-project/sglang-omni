// SPDX-License-Identifier: Apache-2.0
#include "common/gpu_turn_gate.h"

#include <algorithm>

namespace omni_common {

namespace {

// Kept free between a background slice's expected end and the foreground.
constexpr std::chrono::milliseconds kSliceMargin{1};
// A foreground this late is taken to have paused.
constexpr std::chrono::milliseconds kForegroundOverdue{15};
// A slice that has waited this long runs next even if it makes the foreground
// late: on a slow GPU no gap would ever be long enough.
constexpr std::chrono::milliseconds kLongestWait{100};

} // namespace

GpuTurnGate::ForegroundGuard::ForegroundGuard(GpuTurnGate *gate,
                                              std::optional<TimePoint> next_due)
    : gate_(gate), next_due_(next_due) {
  if (gate_ != nullptr) {
    std::unique_lock<std::mutex> lock(gate_->mutex_);
    gate_->is_foreground_waiting_ = true;
    gate_->changed_.wait(lock, [&] { return !gate_->is_busy_; });
    gate_->is_foreground_waiting_ = false;
    gate_->is_busy_ = true;
  } else {
  }
}

GpuTurnGate::ForegroundGuard::~ForegroundGuard() {
  if (gate_ != nullptr) {
    gate_->Release(next_due_);
  } else {
  }
}

void GpuTurnGate::Release(std::optional<TimePoint> next_due) {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    is_busy_ = false;
    next_due_ = next_due;
  }
  changed_.notify_all();
}

void GpuTurnGate::YieldForeground() {
  std::unique_lock<std::mutex> lock(mutex_);
  if (waiting_slice_count_ == 0) {
    return;
  } else {
  }
  is_busy_ = false;
  is_yielded_ = true;
  is_foreground_waiting_ = true;
  changed_.notify_all();
  changed_.wait(lock, [&] {
    return !is_busy_ && (!is_yielded_ || waiting_slice_count_ == 0);
  });
  is_yielded_ = false;
  is_foreground_waiting_ = false;
  is_busy_ = true;
}

void GpuTurnGate::ClearDeadline() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    next_due_.reset();
  }
  changed_.notify_all();
}

void GpuTurnGate::NotifyCancel() {
  // A slice between reading its cancel flag and waiting holds the mutex, so
  // taking it first means the slice cannot miss the notification.
  { std::lock_guard<std::mutex> lock(mutex_); }
  changed_.notify_all();
}

bool GpuTurnGate::RunBackgroundSlice(double estimated_ms,
                                     const std::atomic<bool> &cancel,
                                     const std::function<void()> &slice) {
  std::unique_lock<std::mutex> lock(mutex_);
  ++waiting_slice_count_;
  const TimePoint latest_start =
      std::chrono::steady_clock::now() + kLongestWait;
  const auto has_turn = [&] {
    const TimePoint now = std::chrono::steady_clock::now();
    if (is_busy_) {
      return false;
    } else if (is_yielded_) {
      return true;
    } else if (is_foreground_waiting_) {
      return false;
    } else if (!next_due_.has_value() || now >= latest_start) {
      return true;
    } else {
      const auto left = *next_due_ - now;
      return left >= std::chrono::duration<double, std::milli>(estimated_ms) +
                         kSliceMargin ||
             left < -kForegroundOverdue;
    }
  };
  while (!cancel.load() && !has_turn()) {
    if (!is_busy_ && next_due_.has_value()) {
      changed_.wait_until(
          lock, std::min(latest_start, *next_due_ + kForegroundOverdue +
                                           std::chrono::milliseconds(1)));
    } else {
      changed_.wait(lock);
    }
  }
  --waiting_slice_count_;
  if (cancel.load()) {
    lock.unlock();
    changed_.notify_all();
    return false;
  } else {
  }
  is_yielded_ = false;
  is_busy_ = true;
  lock.unlock();

  struct Turn {
    GpuTurnGate *gate;
    ~Turn() {
      {
        std::lock_guard<std::mutex> relock(gate->mutex_);
        gate->is_busy_ = false;
      }
      gate->changed_.notify_all();
    }
  } turn{this};
  slice();
  return true;
}

} // namespace omni_common
