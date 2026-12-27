// SPDX-License-Identifier: Apache-2.0
#include "nemotron/nemotron_model.h"

#include <stdexcept>

namespace nemotron {

NemotronModel::NemotronModel(const std::filesystem::path &model_directory)
    : program_(std::make_unique<omni_executorch::SpeechProgram>(
          model_directory,
          std::vector<std::string>{"encode_chunk", "encode_chunks", "round"})),
      vocabulary_(program_->settings()
                      .at("vocabulary")
                      .get<std::vector<std::string>>()),
      chunk_frames_(program_->settings().at("chunk_rows")),
      used_streams_(program_->settings().at("streams").get<size_t>()) {}

int NemotronModel::PromptIndex(
    const std::optional<std::string> &language) const {
  const nlohmann::json &settings = program_->settings();
  const nlohmann::json &prompts = settings.at("prompts");
  const std::string known =
      language.has_value() && prompts.contains(*language)
          ? *language
          : settings.at("default_language").get<std::string>();
  return prompts.at(known);
}

int NemotronModel::AcquireStream() const {
  for (size_t stream = 0; stream < used_streams_.size(); ++stream) {
    if (!used_streams_[stream].exchange(true)) {
      return static_cast<int>(stream);
    } else {
    }
  }
  throw std::runtime_error("more than " + std::to_string(used_streams_.size()) +
                           " streams at once");
}

void NemotronModel::ReleaseStream(int stream) const {
  used_streams_[stream].store(false);
}

} // namespace nemotron
