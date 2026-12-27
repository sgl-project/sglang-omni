// SPDX-License-Identifier: Apache-2.0
// Qwen3-ASR transcription on programs exported for ExecuTorch's CUDA backend.
#pragma once

#include <atomic>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "common/draft_options.h"
#include "common/transcription.h"
#include "common/worker.h"
#include "qwen3_asr/qwen3_asr_text.h"

namespace qwen3_asr {

// Nothing: the engine keeps the encoded windows and the prompts it computed
// last, and finds those that a new request has in common with them by itself.
struct RefreshReuse {};

class Qwen3ASRTranscriber {
public:
  // The programs include the draft, so draft must not name one.
  Qwen3ASRTranscriber(const std::filesystem::path &model_directory,
                      const omni_common::DraftOptions &draft);
  ~Qwen3ASRTranscriber();

  // As Qwen3ASRText's.
  RetainedText RetainedPrefix(const std::string &text,
                              int rollback_token_count) const;
  std::vector<int> AutoLanguageGuesses(const std::string &language,
                                       const std::string &text) const;
  // Audio over kMaxChunkSamples is transcribed as TranscribeInChunks says,
  // unless it has a reuse or a prefix.
  omni_common::TranscriptionResult Transcribe(
      const std::vector<float> &samples, const TranscriptionOptions &options,
      const std::atomic<bool> &cancel, RefreshReuse *reuse = nullptr) const;
  // Runs every program once, as the first run is slower.
  void WarmKernels() const;
  // Computes a Final's prompt as far as the recording's complete windows, for
  // the Final to start from. Always false: nothing is left to extend.
  bool ExtendFinalPrefill(const RefreshReuse &recording_reuse,
                          const std::vector<float> &recording_samples,
                          long recording_start_sample,
                          const TranscriptionOptions &options,
                          const std::atomic<bool> &cancel,
                          RefreshReuse &final_reuse) const;
  // Never: requests run one by one.
  bool CanBatch(size_t, const TranscriptionOptions &) const { return false; }

private:
  struct Engine;

  omni_common::TranscriptionResult
  TranscribeChunk(const std::vector<float> &samples,
                  const TranscriptionOptions &options,
                  const std::atomic<bool> &cancel) const;

  Qwen3ASRText text_;
  std::unique_ptr<Engine> engine_;
};

struct BatchableTranscription {
  const Qwen3ASRTranscriber *transcriber;
  std::vector<float> samples;
  TranscriptionOptions options;

  omni_common::TranscriptionResult
  operator()(const std::atomic<bool> &cancel) const {
    return transcriber->Transcribe(samples, options, cancel);
  }
};

inline std::optional<omni_server::BatchRunner> BatchableTranscriptionRunner() {
  return std::nullopt;
}

} // namespace qwen3_asr
