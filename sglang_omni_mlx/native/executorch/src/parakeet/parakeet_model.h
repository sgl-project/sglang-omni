// SPDX-License-Identifier: Apache-2.0
// Parakeet TDT as programs exported for ExecuTorch's CUDA backend.
#pragma once

#include <atomic>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "common/transducer.h"
#include "runtime/speech_program.h"

namespace parakeet {

class ParakeetModel {
public:
  explicit ParakeetModel(const std::filesystem::path &model_directory);

  const std::vector<std::string> &vocabulary() const { return vocabulary_; }
  // Seconds of audio in frames encoder frames.
  double FrameSeconds(int frames) const { return frames * 0.08; }
  // The tokens that greedy decoding emits on each chunk. Throws
  // std::invalid_argument for a longer one than the programs take, and
  // GenerationCancelled soon after cancel is set.
  std::vector<std::vector<omni_common::TransducerToken>>
  DecodeChunks(const std::vector<std::vector<float>> &chunks,
               const std::atomic<bool> &cancel) const;

private:
  std::unique_ptr<omni_executorch::SpeechProgram> program_;
  const std::vector<std::string> vocabulary_;
};

} // namespace parakeet
