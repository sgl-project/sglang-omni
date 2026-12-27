// SPDX-License-Identifier: Apache-2.0
// Nemotron 3.5 ASR as programs exported for ExecuTorch's CUDA backend, which
// keep the state of a few streams.
#pragma once

#include <atomic>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "runtime/speech_program.h"

namespace nemotron {

class NemotronModel {
public:
  explicit NemotronModel(const std::filesystem::path &model_directory);

  const std::vector<std::string> &vocabulary() const { return vocabulary_; }
  int native_chunk_frames() const { return chunk_frames_; }
  // Seconds of audio per encoder frame.
  double frame_seconds() const { return 0.08; }
  // The number of a language, or of the default one if it is unknown or none.
  int PromptIndex(const std::optional<std::string> &language) const;

  omni_executorch::SpeechProgram &program() const { return *program_; }
  // A stream that nobody uses, until it is released; any thread may ask.
  // Throws std::runtime_error if there is none.
  int AcquireStream() const;
  void ReleaseStream(int stream) const;

private:
  std::unique_ptr<omni_executorch::SpeechProgram> program_;
  const std::vector<std::string> vocabulary_;
  const int chunk_frames_;
  mutable std::vector<std::atomic<bool>> used_streams_;
};

} // namespace nemotron
