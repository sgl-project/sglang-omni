// SPDX-License-Identifier: Apache-2.0
#include "whisper/whisper_decoder.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

namespace whisper {

namespace {

// Before the window its samples mirrored, and after it silence.
constexpr int kMirroredSamples = 200;
constexpr int kSamplesAfter = 40;

std::vector<float> ProgramInput(std::vector<float> window) {
  std::vector<float> input = omni_executorch::Padded(
      window, kMirroredSamples,
      kMirroredSamples + kWindowSampleCount + kSamplesAfter);
  window.resize(std::max<size_t>(window.size(), kMirroredSamples + 1), 0.0f);
  std::reverse_copy(window.begin() + 1, window.begin() + 1 + kMirroredSamples,
                    input.begin());
  return input;
}

} // namespace

WhisperDecoder::WhisperDecoder(const std::filesystem::path &model_directory,
                               const std::filesystem::path &draft_directory,
                               int) {
  if (!draft_directory.empty()) {
    throw std::invalid_argument("exported programs do not take a draft model");
  } else {
  }
  program_ = std::make_unique<omni_executorch::SpeechProgram>(
      model_directory, std::vector<std::string>{"encode", "begin", "round"});
}

int WhisperDecoder::text_context_length() const {
  return program_->settings().at("cache_length");
}

std::vector<WindowTokens>
WhisperDecoder::Decode(const std::vector<float> &samples,
                       const std::vector<int> &prompt_ids, int end_of_text_id,
                       int max_new_tokens, float temperature,
                       const std::atomic<bool> &cancel) const {
  omni_common::ChunkDecodeOptions options;
  options.prompt_ids = prompt_ids;
  options.temperature = temperature;
  std::vector<WindowTokens> results;
  size_t start = 0;
  do {
    omni_executorch::ThrowIfCancelled(cancel);
    const size_t end = std::min(
        samples.size(), start + static_cast<size_t>(kWindowSampleCount));
    const std::vector<int> rows = program_->Run(
        "encode",
        ProgramInput({samples.begin() + start, samples.begin() + end}), {});
    omni_common::ChunkTokens tokens = program_->DecodeText(
        rows.front(), options, max_new_tokens, end_of_text_id, cancel);
    WindowTokens &window = results.emplace_back();
    window.token_ids = std::move(tokens.token_ids);
    window.reached_token_limit = tokens.reached_token_limit;
    start = end;
  } while (start < samples.size());
  return results;
}

} // namespace whisper
