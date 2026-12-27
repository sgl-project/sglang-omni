// SPDX-License-Identifier: Apache-2.0
// Cohere Transcribe as programs exported for ExecuTorch's CUDA backend.
#pragma once

#include <atomic>
#include <filesystem>
#include <memory>
#include <utility>
#include <vector>

#include "common/chunk_tokens.h"
#include "runtime/speech_program.h"

namespace cohere_transcribe {

class CohereModel {
public:
  explicit CohereModel(const std::filesystem::path &model_directory);

  // The tokens of each chunk, given by its first and end sample. Throws
  // std::invalid_argument for a longer one than the programs take, and
  // GenerationCancelled soon after cancel is set.
  std::vector<omni_common::ChunkTokens>
  DecodeChunks(const std::vector<float> &samples,
               const std::vector<std::pair<size_t, size_t>> &chunks,
               const omni_common::ChunkDecodeOptions &options,
               int end_of_text_id, const std::atomic<bool> &cancel) const;

private:
  std::unique_ptr<omni_executorch::SpeechProgram> program_;
};

} // namespace cohere_transcribe
