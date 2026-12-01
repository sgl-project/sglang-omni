// SPDX-License-Identifier: Apache-2.0
// Content-free decode timing records, shared by the runtime and its tests'
// checkpoint-free transcriber double so a test cannot pass on a copy that
// drifts from what the runtime emits.
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>

#include "common/transcription.h"
#include "nlohmann/json.hpp"

namespace qwen3_asr {

struct RealtimeDecodeTiming {
  uint64_t session_id = 0;
  int segment_id = 0;
  int decode_index = 0;
  std::string kind;
  int audio_sample_count = 0;
  long end_sample = 0;
  int64_t submitted_at_ms = 0;
  int64_t started_at_ms = 0;
  int64_t finished_at_ms = 0;
  bool succeeded = false;
};

inline nlohmann::ordered_json
RealtimeDecodeTimingJson(const RealtimeDecodeTiming &timing) {
  return {{"event", "qwen_realtime_timing"},
          {"session_id", timing.session_id},
          {"segment_id", timing.segment_id},
          {"decode_index", timing.decode_index},
          {"kind", timing.kind},
          {"audio_sample_count", timing.audio_sample_count},
          {"end_sample", timing.end_sample},
          {"submitted_at_ms", timing.submitted_at_ms},
          {"started_at_ms", timing.started_at_ms},
          {"finished_at_ms", timing.finished_at_ms},
          {"succeeded", timing.succeeded}};
}

inline int64_t NowRealtimeMilliseconds() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

inline uint64_t NextRealtimeProfileSessionId() {
  static std::atomic<uint64_t> next_id{0};
  return next_id.fetch_add(1, std::memory_order_relaxed) + 1;
}

inline void LogRealtimeDecodeTiming(const RealtimeDecodeTiming &timing) {
  static std::mutex log_mutex;
  const std::string line = RealtimeDecodeTimingJson(timing).dump();
  std::lock_guard<std::mutex> lock(log_mutex);
  std::cerr << line << "\n";
}

template <typename Callback>
omni_common::TranscriptionResult
RunRealtimeDecodeTiming(std::shared_ptr<RealtimeDecodeTiming> timing,
                        Callback &&callback) {
  if (timing) {
    timing->started_at_ms = NowRealtimeMilliseconds();
  } else {
  }
  try {
    omni_common::TranscriptionResult result = callback();
    if (timing) {
      timing->finished_at_ms = NowRealtimeMilliseconds();
      timing->succeeded = true;
      LogRealtimeDecodeTiming(*timing);
    } else {
    }
    return result;
  } catch (...) {
    if (timing) {
      timing->finished_at_ms = NowRealtimeMilliseconds();
      LogRealtimeDecodeTiming(*timing);
    } else {
    }
    throw;
  }
}

} // namespace qwen3_asr
