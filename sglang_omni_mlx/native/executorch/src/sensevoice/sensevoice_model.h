// SPDX-License-Identifier: Apache-2.0
// SenseVoice Small as a program exported for ExecuTorch's CUDA backend.
#pragma once

#include <filesystem>
#include <memory>
#include <vector>

#include "runtime/speech_program.h"

namespace sensevoice {

class SenseVoiceModel {
public:
  explicit SenseVoiceModel(const std::filesystem::path &model_directory);

  // The most likely class of the language, emotion, event and text
  // normalization frames, and then of each frame of speech. Throws
  // std::invalid_argument for more audio than the program takes.
  std::vector<int> Predict(const std::vector<float> &samples, int language_id,
                           bool use_itn) const;

private:
  std::unique_ptr<omni_executorch::SpeechProgram> program_;
};

} // namespace sensevoice
