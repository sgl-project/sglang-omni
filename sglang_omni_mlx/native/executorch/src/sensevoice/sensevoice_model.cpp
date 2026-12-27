// SPDX-License-Identifier: Apache-2.0
#include "sensevoice/sensevoice_model.h"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "common/wav.h"

namespace sensevoice {

namespace {

// Windows of 25 ms every 10 ms, and a row for every 6 of them.
constexpr int kFrameSamples = omni_common::kSampleRate / 100;
constexpr int kWindowSamples = omni_common::kSampleRate / 40;
constexpr int kRowFrames = 6;
constexpr int kLeastRows = 2;
constexpr int kQueryRows = 4;
constexpr int kWithItn = 14;
constexpr int kWithoutItn = 15;

} // namespace

SenseVoiceModel::SenseVoiceModel(const std::filesystem::path &model_directory)
    : program_(std::make_unique<omni_executorch::SpeechProgram>(
          model_directory, std::vector<std::string>{"transcribe"})) {}

std::vector<int> SenseVoiceModel::Predict(const std::vector<float> &samples,
                                          int language_id, bool use_itn) const {
  const int sample_count = static_cast<int>(samples.size());
  const int frame_count =
      sample_count < kWindowSamples
          ? 0
          : 1 + (sample_count - kWindowSamples) / kFrameSamples;
  const int speech_rows =
      omni_executorch::RoundUp(frame_count, kRowFrames) / kRowFrames;
  const int rows = std::max(kLeastRows, speech_rows);
  const int most_rows = program_->settings().at("max_rows");
  if (rows > most_rows) {
    throw std::invalid_argument("the audio is longer than the " +
                                std::to_string(most_rows * kRowFrames / 100) +
                                " s that this program takes at once");
  } else {
  }
  const size_t padded_count =
      static_cast<size_t>(rows) * kRowFrames * kFrameSamples + kWindowSamples -
      kFrameSamples;
  std::vector<int> ids = program_->Run(
      "transcribe", omni_executorch::Padded(samples, 0, padded_count),
      {{std::max(1, frame_count)},
       {language_id, 1, 2, use_itn ? kWithItn : kWithoutItn}});
  ids.resize(kQueryRows + speech_rows);
  return ids;
}

} // namespace sensevoice
