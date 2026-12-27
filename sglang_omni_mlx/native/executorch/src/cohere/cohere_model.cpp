// SPDX-License-Identifier: Apache-2.0
#include "cohere/cohere_model.h"

#include <algorithm>
#include <limits>
#include <string>

namespace cohere_transcribe {

CohereModel::CohereModel(const std::filesystem::path &model_directory)
    : program_(std::make_unique<omni_executorch::SpeechProgram>(
          model_directory,
          std::vector<std::string>{"encode", "begin", "round"})) {}

std::vector<omni_common::ChunkTokens>
CohereModel::DecodeChunks(const std::vector<float> &samples,
                          const std::vector<std::pair<size_t, size_t>> &chunks,
                          const omni_common::ChunkDecodeOptions &options,
                          int end_of_text_id,
                          const std::atomic<bool> &cancel) const {
  std::vector<omni_common::ChunkTokens> results;
  int tokens_left =
      options.max_new_tokens.value_or(std::numeric_limits<int>::max());
  for (const auto &[first, end] : chunks) {
    omni_executorch::ThrowIfCancelled(cancel);
    if (tokens_left <= 0) {
      break;
    } else {
    }
    std::vector<float> chunk(samples.begin() + first, samples.begin() + end);
    chunk.resize(std::max(chunk.size(), options.min_chunk_samples), 0.0f);
    const omni_executorch::NemoInput input = omni_executorch::NemoInputOf(
        chunk, program_->settings().at("max_rows"));
    const std::vector<int> rows =
        program_->Run("encode", input.samples, {{input.frame_count}});
    results.push_back(program_->DecodeText(rows.front(), options, tokens_left,
                                           end_of_text_id, cancel));
    if (options.max_new_tokens.has_value()) {
      tokens_left -= static_cast<int>(results.back().token_ids.size());
    } else {
    }
  }
  return results;
}

} // namespace cohere_transcribe
