// SPDX-License-Identifier: Apache-2.0
// The text-to-semantic model: an autoregressive decoder from phones, their
// BERT features and the reference's semantic ids to 25 semantic ids a second.
// Rows decode together, and a waiting row takes the slot of one that stops.
#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

#include "common/generation.h"
#include "common/layers.h"
#include "mlx/mlx.h"

namespace gpt_sovits {

constexpr int kSemanticQuantizedBits = 6;

struct SemanticSampling {
  int top_k = 15;
  float top_p = 1.0f;
  float temperature = 1.0f;
  float repetition_penalty = 1.35f;
};

// What a request's sentences share: the reference transcript's phones and their
// BERT features [phones, 1024], and the recording's semantic ids.
struct SemanticPrompt {
  std::vector<int> phone_ids;
  mlx::core::array bert_features;
  std::vector<int> semantic_ids;
};

// One sentence to generate; the phones and BERT features are its own.
struct SemanticRow {
  std::vector<int> phone_ids;
  mlx::core::array bert_features;
  uint64_t seed = 0;
  int max_new_tokens = 0;
};

struct SemanticOutput {
  // Without the end token; may be empty.
  std::vector<int> semantic_ids;
  omni_common::FinishReason finish_reason = omni_common::FinishReason::kStop;
};

class SemanticModel {
public:
  // Computes in dtype; is_quantized stores the layers' matrices in
  // kSemanticQuantizedBits bits rather than in dtype.
  SemanticModel(const std::filesystem::path &directory, mlx::core::Dtype dtype,
                bool is_quantized);
  ~SemanticModel();

  // Positions the prompt and a row's phones and generated ids must fit in.
  int max_positions() const;

  // Generates the rows next_row gives, at most max_batch at once, numbered in
  // the order given. next_row is called whenever another row can join and is
  // not called again once it gives none. on_finished gets a row's number and
  // output as it stops and returns whether to go on; on false Generate returns
  // at once. check runs every step and may throw to cancel. Throws
  // std::invalid_argument for a row the model cannot take, when it joins.
  void Generate(
      const SemanticPrompt &prompt,
      const std::function<std::optional<SemanticRow>()> &next_row,
      const SemanticSampling &sampling, int max_batch,
      const std::function<void()> &check,
      const std::function<bool(size_t, SemanticOutput)> &on_finished) const;

private:
  struct State;
  std::unique_ptr<State> state_;
};

} // namespace gpt_sovits
