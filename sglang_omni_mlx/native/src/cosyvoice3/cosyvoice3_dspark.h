// SPDX-License-Identifier: Apache-2.0
// The DSpark draft for Fun-CosyVoice3: the shared Speculators draft network
// with a first-order (vanilla) Markov head, remapped onto the 6,761 speech and
// control ids, proposing blocks the target verifies against its own sampler.
#pragma once

#include <cstdint>
#include <random>
#include <utility>
#include <vector>

#include "common/dflash_draft.h"
#include "common/kv_cache.h"
#include "common/layers.h"
#include "common/qwen3_decoder.h"
#include "cosyvoice3/cosyvoice3_model.h"
#include "mlx/mlx.h"

namespace cosyvoice3 {

// Unified id of speech token 0 in the vocabulary the published draft indexes
// (speech token k is unified id k + 151924); its mask token follows the
// speech and control ids there.
inline constexpr int kUnifiedSpeechOffset = 151924;

// The target's distribution over [0, total_vocab_size) as its sampler draws
// a token after raw_logits: stop suppression, the repetition penalty on seen,
// temperature, top-k and top-p, and the repetition-aware redraw of a speech
// token among recent_tokens.
std::vector<double> ComputeTargetProbabilities(
    const float *raw_logits, int speech_token_size, int total_vocab_size,
    const std::vector<uint8_t> &seen, bool stop_suppressed,
    float repetition_penalty, float temperature, int top_k, float top_p,
    const std::vector<int> &recent_tokens);

// Lossless rejection sampling for one draft block against exact target
// distributions. Returns {accepted_count, bonus_token} (bonus_token is -1 only
// when an accepted proposal was a stop token and generation ended early).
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
    const SamplingOptions &options, int min_tokens, std::mt19937_64 &rng);

struct LoadedDSparkDraft;

class CosyVoice3DSparkDraft {
public:
  // Loads the Speculators DSpark checkpoint in options.directory for the
  // target, whose speech token 0 is unified_speech_offset in the draft's
  // vocabulary, refusing one that does not fit.
  CosyVoice3DSparkDraft(const omni_common::DraftOptions &options,
                        const omni_common::Qwen3DecoderConfig &target,
                        int unified_speech_offset = kUnifiedSpeechOffset);
  CosyVoice3DSparkDraft(const CosyVoice3DSparkDraft &) = delete;
  CosyVoice3DSparkDraft &operator=(const CosyVoice3DSparkDraft &) = delete;

  // Proposes proposal_count tokens after anchor_id, the committed_count-th
  // committed token, and returns them, int32 [proposal_count], with the
  // logits each was drawn from, [proposal_count, 6761] float32, shaped as the
  // target's sampler shapes its own: stops suppressed before min_tokens, and
  // the repetition penalty on seen and the proposals before it. A greedy
  // request takes their argmax; the Markov head conditions each proposal on
  // the one before it.
  std::pair<mlx::core::array, mlx::core::array>
  ProposeBlock(int anchor_id, int proposal_count,
               const std::vector<uint8_t> &seen, int committed_count,
               const SamplingOptions &options, int min_tokens,
               mlx::core::array &random_key,
               std::vector<omni_common::KVCache> &draft_caches) const;
  // Appends the first token_count positions of the target hidden states
  // entering each of aux_layers(), each [1, length, hidden], as context.
  void AppendContext(const std::vector<mlx::core::array> &aux_hidden_states,
                     int token_count,
                     std::vector<omni_common::KVCache> &draft_caches) const;
  std::vector<omni_common::KVCache> NewCaches() const {
    return network_.NewCaches();
  }
  const std::vector<int> &aux_layers() const { return network_.aux_layers(); }
  int block_size() const { return network_.block_size(); }
  const omni_common::Checkpoint &checkpoint() const {
    return network_.checkpoint();
  }
  omni_common::DraftPolicy policy() const { return policy_; }
  // Note (XXXXRT666): the plain decoding speed the last probe measured, kept
  // for the next requests so that each does not pay for a probe of its own;
  // decodes run on one worker thread.
  double plain_seconds_per_token() const { return plain_seconds_per_token_; }
  void RememberPlainSpeed(double seconds_per_token) const {
    plain_seconds_per_token_ = seconds_per_token;
  }

private:
  CosyVoice3DSparkDraft(LoadedDSparkDraft draft, int quantization_bits,
                        omni_common::DraftPolicy policy);

  omni_common::DraftNetwork network_;
  mlx::core::Dtype draft_dtype_;
  // 0 for each stage id the draft predicts, else -inf.
  mlx::core::array unreachable_logits_;
  // The Markov head's embedding [6761, rank] of the token before a proposal,
  // and its projection [rank, 6761] to the proposal's logits.
  mlx::core::array markov_w1_;
  mlx::core::array markov_w2_transposed_;
  omni_common::DraftPolicy policy_;
  mutable double plain_seconds_per_token_ = 0.0;
};

} // namespace cosyvoice3
