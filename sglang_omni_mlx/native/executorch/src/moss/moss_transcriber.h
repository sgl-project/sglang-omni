// SPDX-License-Identifier: Apache-2.0
// MOSS-Transcribe-Diarize transcription on programs exported for ExecuTorch's
// CUDA backend.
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
#include "moss/moss_text.h"

namespace moss {

class MossTranscriber {
public:
  // The programs include the draft, so draft must not name one.
  MossTranscriber(const std::filesystem::path &model_directory,
                  const omni_common::DraftOptions &draft);
  ~MossTranscriber();

  // Runs every program once, as the first run is slower.
  void WarmKernels() const;
  omni_common::TranscriptionResult
  Transcribe(const std::vector<float> &samples, const MossOptions &options,
             const std::atomic<bool> &cancel) const;
  // Computes the prompt through the 30 s window the samples begin with, if
  // they fill one, for the next transcription of the same recording.
  void PrefillWindow(const std::vector<float> &samples,
                     const std::optional<std::string> &prompt,
                     const std::atomic<bool> &cancel) const;
  // Never: requests run one by one.
  bool CanBatch(const std::vector<float> &, const MossOptions &) const {
    return false;
  }

private:
  struct Engine;

  omni_common::TranscriptionResult
  TranscribeChunk(const std::vector<float> &samples, const MossOptions &options,
                  int max_new_tokens, double offset_seconds,
                  const std::atomic<bool> &cancel) const;

  std::unique_ptr<Engine> engine_;
};

struct BatchableTranscription {
  const MossTranscriber *transcriber;
  std::vector<float> samples;
  MossOptions options;

  omni_common::TranscriptionResult
  operator()(const std::atomic<bool> &cancel) const {
    return transcriber->Transcribe(samples, options, cancel);
  }
};

inline std::optional<omni_server::BatchRunner> BatchableTranscriptionRunner() {
  return std::nullopt;
}

} // namespace moss
