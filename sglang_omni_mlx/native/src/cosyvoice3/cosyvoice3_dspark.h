// SPDX-License-Identifier: Apache-2.0
// DSpark speculative draft for Fun-CosyVoice3: a 3-layer Qwen3 backbone with
// a first-order VanillaMarkov head remapped onto the 6,761-token speech and
// control vocabulary, verified against CosyVoice3's exact sampling distribution
// (repetition penalty, minimum-length stop suppression, top-k, top-p and the
// 10-token repetition-aware redraw).
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <random>
#include <vector>

#include "common/dflash_draft.h"
#include "common/generation.h"
#include "common/kv_cache.h"
#include "common/layers.h"
#include "common/qwen3_decoder.h"
#include "mlx/mlx.h"

namespace cosyvoice3 {

// Unified vocabulary offset where speech token 0 starts in the published
// speculators DSpark checkpoint (speech token k -> unified id k + 151924).
inline constexpr int kUnifiedSpeechOffset = 151924;

// Target decoder contract validated when loading and running a DSpark draft.
// Defaults match Fun-CosyVoice3 0.5B; unit tests supply smaller shapes.
struct DSparkTargetSpec {
  int hidden_size = 896;
  int num_hidden_layers = 24;
  int speech_token_size = 6561;
  int total_vocab_size = 6761;
  int unified_speech_offset = kUnifiedSpeechOffset;
  int max_position_embeddings = 32768;
  size_t repetition_window = 10;
  float rms_norm_eps = 1e-6f;
  float greedy_temperature = 1e-6f;
};

struct DSparkSamplingConfig {
  float temperature = 0.7f;
  float top_p = 0.8f;
  int top_k = 20;
  float repetition_penalty = 1.21f;
  uint64_t seed = 0;
  int min_tokens = 0;
  int max_tokens = 0;
};

struct DSparkDecodeResult {
  std::vector<int> speech_tokens;
  omni_common::FinishReason finish_reason = omni_common::FinishReason::kStop;
  omni_common::DraftStatistics statistics;
};

// Exact CosyVoice3 target distribution over [0, total_vocab_size) for one
// decode row: stop suppression before min_tokens, repetition penalty on seen,
// temperature scaling, top-k/top-p nucleus filtering, and log-space recentered
// repetition-aware redraw over distinct speech ids in recent_tokens.
std::vector<double> ComputeTargetProbabilities(
    const float *raw_logits, int speech_token_size, int total_vocab_size,
    const std::vector<uint8_t> &seen, bool stop_suppressed,
    float repetition_penalty, float temperature, int top_k, float top_p,
    const std::vector<int> &recent_tokens);

// Lossless rejection sampling for one draft block against exact target
// distributions. bonus_token is -1 only when an accepted proposal was a stop
// token and generation ended early.
struct BlockVerification {
  int accepted_count = 0;
  int bonus_token = -1;
  bool stopped_on_accepted = false;
};

BlockVerification VerifyDraftBlock(
    const float *target_logits, const float *shaped_draft_logits,
    const int32_t *proposed_ids, int verify_count, int speech_token_size,
    int total_vocab_size, const std::vector<uint8_t> &seen,
    const std::vector<int> &recent_tokens, int committed_token_count,
    const DSparkSamplingConfig &sampling, float greedy_temperature,
    std::mt19937_64 &rng);

struct LoadedDSparkDraft;

class CosyVoice3DSparkDraft {
public:
  CosyVoice3DSparkDraft(const omni_common::DraftOptions &options,
                        const DSparkTargetSpec &target_spec = {});

  CosyVoice3DSparkDraft(const CosyVoice3DSparkDraft &) = delete;
  CosyVoice3DSparkDraft &operator=(const CosyVoice3DSparkDraft &) = delete;

  int stage_mask_token_id() const { return stage_mask_token_id_; }
  const mlx::core::array &unreachable_logits() const {
    return unreachable_logits_;
  }
  const omni_common::Checkpoint &checkpoint() const {
    return network_.checkpoint();
  }

  // Speculatively decodes speech tokens from prompt_embeddings using target's
  // decoder, model.norm, speech_embedding and llm_decoder. Caches are left at
  // the last committed token before stop/end when provided.
  DSparkDecodeResult
  Decode(const omni_common::Qwen3Decoder &target_decoder,
         const omni_common::Checkpoint &target_checkpoint,
         const mlx::core::array &prompt_embeddings,
         const DSparkSamplingConfig &sampling, const std::atomic<bool> &cancel,
         const std::function<void(int)> &on_token,
         std::vector<omni_common::KVCache> *out_target_caches = nullptr,
         std::vector<omni_common::KVCache> *out_draft_caches = nullptr) const;

private:
  CosyVoice3DSparkDraft(LoadedDSparkDraft draft, int quantization_bits,
                        omni_common::DraftPolicy policy,
                        const DSparkTargetSpec &target_spec);

  // Appends the first token_count positions of the target hidden states
  // entering each aux layer as context, cast to the draft's dtype.
  void AppendContext(const std::vector<mlx::core::array> &aux_hidden_states,
                     int token_count,
                     std::vector<omni_common::KVCache> &draft_caches) const;

  // Runs the draft transformer + VanillaMarkov loop for one block starting at
  // anchor_id, returning {proposed_ids [proposal_count] int32,
  // shaped_draft_logits [proposal_count, total_vocab_size] float32}.
  std::pair<mlx::core::array, mlx::core::array>
  ProposeBlock(int anchor_id, int proposal_count,
               const std::vector<uint8_t> &seen, int committed_token_count,
               const DSparkSamplingConfig &sampling,
               mlx::core::array &draft_random_key,
               std::vector<omni_common::KVCache> &draft_caches) const;

  omni_common::DraftNetwork network_;
  DSparkTargetSpec target_spec_;
  int stage_mask_token_id_ = 0;
  mlx::core::Dtype draft_dtype_ = mlx::core::bfloat16;
  mlx::core::array unreachable_logits_;
  mlx::core::array markov_w1_;
  mlx::core::array markov_w2_transposed_;
  omni_common::DraftPolicy policy_ = omni_common::DraftPolicy::kAdaptive;
  mutable double plain_seconds_per_token_ = 0.0;
};

} // namespace cosyvoice3
