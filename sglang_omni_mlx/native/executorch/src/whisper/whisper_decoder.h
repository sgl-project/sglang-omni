// SPDX-License-Identifier: Apache-2.0
// Whisper's windows decoded with programs exported for ExecuTorch's CUDA
// backend.
#pragma once

#include <atomic>
#include <filesystem>
#include <memory>
#include <vector>

#include "runtime/speech_program.h"
#include "whisper/window_tokens.h"

namespace whisper {

class WhisperDecoder {
public:
  // Throws std::invalid_argument for a draft, which these programs do not
  // take.
  WhisperDecoder(const std::filesystem::path &model_directory,
                 const std::filesystem::path &draft_directory, int draft_steps);

  int text_context_length() const;

  // Nothing, as the programs already leave out these tokens.
  void Suppress(const std::vector<int> &, const std::vector<int> &, int) {}

  // The tokens after the prompt of every 30 s of samples, the last window
  // padded with silence. Throws std::invalid_argument for a positive
  // temperature, and GenerationCancelled soon after cancel is set.
  std::vector<WindowTokens> Decode(const std::vector<float> &samples,
                                   const std::vector<int> &prompt_ids,
                                   int end_of_text_id, int max_new_tokens,
                                   float temperature,
                                   const std::atomic<bool> &cancel) const;

private:
  std::unique_ptr<omni_executorch::SpeechProgram> program_;
};

} // namespace whisper
