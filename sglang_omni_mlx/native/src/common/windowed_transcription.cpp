// SPDX-License-Identifier: Apache-2.0
#include <utility>

#include "common/text.h"
#include "common/transcription.h"
#include "mlx/mlx.h"

namespace omni_common {

TranscriptionResult TranscribeEachWindow(
    const std::vector<float> &samples,
    const std::vector<std::pair<size_t, size_t>> &windows,
    const std::function<int(const std::pair<size_t, size_t> &window,
                            int generated_token_count)> &max_new_tokens,
    const std::function<TranscriptionResult(
        const std::vector<float> &window_samples, int max_new_tokens)>
        &transcribe_window) {
  TranscriptionResult combined;
  combined.finish_reason = FinishReason::kStop;
  std::vector<std::string> texts;
  for (const std::pair<size_t, size_t> &window : windows) {
    const int window_max_new_tokens =
        max_new_tokens(window, combined.generated_token_count);
    if (window_max_new_tokens < 1) {
      combined.finish_reason = FinishReason::kLength;
      break;
    } else {
    }
    const TranscriptionResult result = transcribe_window(
        {samples.begin() + window.first, samples.begin() + window.second},
        window_max_new_tokens);
    texts.push_back(result.text);
    combined.generated_token_count += result.generated_token_count;
    combined.draft_statistics += result.draft_statistics;
    if (result.finish_reason == FinishReason::kLength) {
      combined.finish_reason = FinishReason::kLength;
    } else {
    }
    mlx::core::clear_cache();
  }
  combined.text = JoinTranscriptParts(texts);
  if (windows.size() > 1) {
    combined.window_texts = std::move(texts);
  } else {
  }
  return combined;
}

} // namespace omni_common
