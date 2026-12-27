// SPDX-License-Identifier: Apache-2.0
// Whisper's windows decoded on MLX, several at once or one at a time with a
// draft.
#pragma once

#include <atomic>
#include <filesystem>
#include <optional>
#include <vector>

#include "whisper/whisper_model.h"
#include "whisper/window_tokens.h"

namespace whisper {

class WhisperDecoder {
public:
  // Reads the checkpoint. With a draft directory, greedy decoding verifies
  // draft_steps proposals of that distil decoder per round.
  WhisperDecoder(const std::filesystem::path &model_directory,
                 const std::filesystem::path &draft_directory, int draft_steps);

  int text_context_length() const {
    return model_.config().text_context_length;
  }

  // Never predict begin_ids as the first token, and step_ids and timestamps,
  // which are the ids from first_timestamp_id on, as any.
  void Suppress(const std::vector<int> &begin_ids,
                const std::vector<int> &step_ids, int first_timestamp_id);

  // The tokens after the prompt of every 30 s of samples, the last window
  // padded with silence. Zero temperature decodes greedily. Throws
  // GenerationCancelled soon after cancel is set.
  std::vector<WindowTokens> Decode(const std::vector<float> &samples,
                                   const std::vector<int> &prompt_ids,
                                   int end_of_text_id, int max_new_tokens,
                                   float temperature,
                                   const std::atomic<bool> &cancel) const;

private:
  // Logits [length, vocabulary] to the next token ids [length], from the
  // suppressed logits: sampled at a positive temperature, else the most likely.
  mlx::core::array NextToken(mlx::core::array logits, bool first_step,
                             float temperature) const;
  // Windows' encoder states [windows, 1500, width] decoded together, one step
  // for all unfinished ones at a time, or one window alone with the draft.
  std::vector<WindowTokens>
  DecodeWindows(const mlx::core::array &encoder_states,
                const std::vector<int> &prompt_ids, int end_of_text_id,
                int max_new_tokens, float temperature,
                const std::atomic<bool> &cancel) const;
  // Greedy decoding with the draft after the prompt the caches hold and the
  // first token after it: each round the target verifies the draft's
  // proposals and keeps the agreeing ones plus its own next token.
  WindowTokens DecodeWithDraft(const mlx::core::array &encoder_states,
                               const mlx::core::array &prompt,
                               const mlx::core::array &first_token,
                               std::vector<DecoderLayerCache> &caches,
                               int end_of_text_id, int max_new_tokens,
                               const std::atomic<bool> &cancel) const;

  WhisperModel model_;
  std::optional<WhisperModel> draft_;
  int draft_steps_;
  // Additive logit masks, each absent when it suppresses nothing: the first
  // step's, every step's, and the timestamps'.
  std::optional<mlx::core::array> begin_suppression_;
  std::optional<mlx::core::array> step_suppression_;
  std::optional<mlx::core::array> timestamp_suppression_;
};

} // namespace whisper
