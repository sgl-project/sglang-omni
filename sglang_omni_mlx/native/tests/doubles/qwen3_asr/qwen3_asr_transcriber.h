// SPDX-License-Identifier: Apache-2.0
// Checkpoint-free Qwen3ASRTranscriber double for realtime session tests.
#pragma once

#include <atomic>
#include <exception>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/audio.h"
#include "common/generation.h"
#include "common/transcription.h"
#include "common/worker.h"
#include "qwen3_asr/timing.h"

namespace qwen3_asr {

inline constexpr size_t kMaxChunkSamples = 120 * omni_common::kSampleRate;
inline constexpr float kSilentPeak = 1e-3f;

struct TranscriptionOptions {
  std::optional<std::string> language;
  std::optional<std::string> context;
  bool stop_at_end_of_text = false;
  bool stop_on_token_loop = false;
  std::vector<int> prefix_token_ids;
  std::string prefix_text;
  std::vector<int> guessed_token_ids;
  std::optional<int> max_new_tokens;
  float repetition_penalty = 1.0f;
};

struct RefreshReuse {};

struct RetainedText {
  std::vector<int> prefix_ids;
  std::string prefix_text;
  std::vector<int> rest_ids;
};

inline std::optional<std::string>
NormalizeLanguage(const std::string &language) {
  if (language.empty()) {
    return std::nullopt;
  }
  return language;
}

struct BatchRequest {
  const std::vector<float> *samples;
  const TranscriptionOptions *options;
  const std::atomic<bool> *cancel;
};

struct BatchOutcome {
  std::optional<omni_common::TranscriptionResult> result;
  std::exception_ptr error;
};

class Qwen3ASRTranscriber {
public:
  using BatchFinished = std::function<void(size_t, BatchOutcome)>;

  mutable std::atomic<int> transcription_count{0};
  mutable std::atomic<int> reuse_count{0};
  mutable std::atomic<int> batch_calls{0};
  mutable std::atomic<int> batch_request_count{0};
  std::atomic<bool> fail_transcribe{false};
  bool length_on_prefix = false;

  RetainedText RetainedPrefix(const std::string &, int) const {
    return {{1}, "ok", {2}};
  }

  std::vector<int> AutoLanguageGuesses(const std::string &,
                                       const std::string &) const {
    return {1};
  }

  bool CanBatch(size_t sample_count,
                const TranscriptionOptions &options) const {
    return sample_count <= kMaxChunkSamples &&
           options.repetition_penalty == 1.0f;
  }

  omni_common::TranscriptionResult
  Transcribe(const std::vector<float> &, const TranscriptionOptions &options,
             const std::atomic<bool> &cancel,
             RefreshReuse *reuse = nullptr) const {
    if (cancel.load()) {
      throw omni_common::GenerationCancelled();
    } else {
    }
    if (reuse != nullptr) {
      reuse_count.fetch_add(1, std::memory_order_release);
    } else {
    }
    if (fail_transcribe.load(std::memory_order_acquire)) {
      throw std::runtime_error("transcription failed");
    } else {
    }
    omni_common::TranscriptionResult result;
    result.text = "ok";
    result.finish_reason = length_on_prefix && !options.prefix_token_ids.empty()
                               ? omni_common::FinishReason::kLength
                               : omni_common::FinishReason::kStop;
    transcription_count.fetch_add(1, std::memory_order_release);
    return result;
  }

  bool ExtendFinalPrefill(const RefreshReuse &, const std::vector<float> &,
                          long, const TranscriptionOptions &,
                          const std::atomic<bool> &, RefreshReuse &) const {
    return false;
  }

  void TranscribeBatch(const std::vector<BatchRequest> &requests,
                       const BatchFinished &on_finished) const {
    batch_calls.fetch_add(1, std::memory_order_release);
    batch_request_count.store(static_cast<int>(requests.size()),
                              std::memory_order_release);
    for (size_t i = 0; i < requests.size(); ++i) {
      on_finished(
          i, BatchOutcome{Transcribe(*requests[i].samples, *requests[i].options,
                                     *requests[i].cancel),
                          std::exception_ptr{}});
    }
  }
};

struct BatchableTranscription {
  const Qwen3ASRTranscriber *transcriber;
  std::vector<float> samples;
  TranscriptionOptions options;
  std::shared_ptr<RealtimeDecodeTiming> timing;

  omni_common::TranscriptionResult
  operator()(const std::atomic<bool> &cancel) const {
    return RunRealtimeDecodeTiming(timing, [&] {
      return transcriber->Transcribe(samples, options, cancel);
    });
  }
};

omni_server::BatchRunner BatchableTranscriptionRunner();

} // namespace qwen3_asr
