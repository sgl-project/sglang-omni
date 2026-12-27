// SPDX-License-Identifier: Apache-2.0
#include "parakeet/parakeet_model.h"

namespace parakeet {

ParakeetModel::ParakeetModel(const std::filesystem::path &model_directory)
    : program_(std::make_unique<omni_executorch::SpeechProgram>(
          model_directory, std::vector<std::string>{"encode", "round"})),
      vocabulary_(program_->settings()
                      .at("vocabulary")
                      .get<std::vector<std::string>>()) {}

std::vector<std::vector<omni_common::TransducerToken>>
ParakeetModel::DecodeChunks(const std::vector<std::vector<float>> &chunks,
                            const std::atomic<bool> &cancel) const {
  std::vector<std::vector<omni_common::TransducerToken>> tokens;
  for (const std::vector<float> &chunk : chunks) {
    omni_executorch::ThrowIfCancelled(cancel);
    const omni_executorch::NemoInput input = omni_executorch::NemoInputOf(
        chunk, program_->settings().at("max_rows"));
    program_->Run("encode", input.samples, {{input.frame_count}});
    tokens.push_back(program_->DecodeFrames(0, 0, cancel));
  }
  return tokens;
}

} // namespace parakeet
