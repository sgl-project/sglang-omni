// SPDX-License-Identifier: Apache-2.0
// The DFlash draft for a target on the Qwen3 decoder (Qwen3-ASR, MOSS-TD,
// ARK-ASR): a short Qwen3 decoder whose context is the target's hidden states,
// proposing a block of tokens per round.
#pragma once

#include <atomic>
#include <filesystem>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "common/kv_cache.h"
#include "common/layers.h"
#include "common/qwen3_decoder.h"
#include "mlx/mlx.h"

namespace omni_common {

enum class DraftPolicy { kAdaptive, kFixed };

DraftPolicy ParseDraftPolicy(const std::string &value);

// A DFlash draft as every server and CLI that takes one reads it, from
// --draft-model-path DIR and --draft-bits 4|6|8.
struct DraftOptions {
  // Empty decodes without a draft.
  std::filesystem::path directory;
  // 0 keeps the weights as stored, otherwise the linear layers are quantized
  // on load.
  int quantization_bits = 0;

  // Setters for the two flags, as ServedKind::flags takes them.
  std::map<std::string, std::function<void(const std::string &)>> Flags();
  // Throws std::invalid_argument for bits other than 4, 6 or 8, or for bits
  // without a draft.
  void Check() const;
};

struct LoadedDraft;

// One draft decode's rounds of draft blocks, and the proposals the target
// checked and accepted; the token the target adds each round is in neither.
struct DraftStatistics {
  int verify_round_count = 0;
  int proposed_token_count = 0;
  int accepted_token_count = 0;
  // The prefill span overlaps the frontend span by design: the host submits
  // the prefill while the GPU runs the encoder.
  double frontend_eval_ms = 0.0;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
};

class DFlashDraft {
public:
  // Loads the Speculators DFlash checkpoint in options.directory, trained for
  // a target of the given geometry, refusing one that does not fit it.
  DFlashDraft(const DraftOptions &options, const Qwen3DecoderConfig &target);

  // Greedy decoding with the draft: each round the target verifies the block
  // the draft proposed, cut to the tokens max_new_tokens still allows, and
  // commits the accepted tokens plus one more. Tokens go to commit until it
  // reports the output complete. A positive prefill_step_tokens bounds prompt
  // chunks, leaving the last token for the first logits; zero prefills the
  // prompt in one pass. Adaptive backoff is opt-in here so other targets retain
  // their existing fixed-draft behavior.
  DraftStatistics Decode(const Qwen3Decoder &target,
                         const mlx::core::array &embeddings, int max_new_tokens,
                         int prefill_step_tokens,
                         const std::function<bool(int)> &commit,
                         const std::atomic<bool> &cancel,
                         DraftPolicy policy = DraftPolicy::kFixed) const;
  // The same decode over caches the caller keeps: the target's keys and
  // values and the draft's context, over the same positions, which embeddings
  // and the committed tokens but the last extend. guessed_ids, tokens likely
  // to come next, are checked in the prompt's pass and kept while the target
  // agrees; after the first mismatch their continuation, realigned on the
  // committed tokens, is proposed in place of the draft's block. A backoff to
  // plain decoding empties draft_caches.
  // note (chenye): When set, reports guesses accepted in initial verification.
  // verified_guess_count, when set, reports the guesses that verification
  // checked.
  DraftStatistics Decode(const Qwen3Decoder &target,
                         const mlx::core::array &embeddings,
                         const std::vector<int> &guessed_ids,
                         int max_new_tokens, int prefill_step_tokens,
                         const std::function<bool(int)> &commit,
                         const std::atomic<bool> &cancel, DraftPolicy policy,
                         std::vector<omni_common::KVCache> &caches,
                         std::vector<omni_common::KVCache> &draft_caches,
                         int *accepted_guess_count = nullptr,
                         int *verified_guess_count = nullptr) const;
  // Extends caches the caller keeps, the target's and the draft's over the
  // same positions, by embeddings [1, length, hidden] without decoding.
  void Prefill(const Qwen3Decoder &target, const mlx::core::array &embeddings,
               std::vector<omni_common::KVCache> &caches,
               std::vector<omni_common::KVCache> &draft_caches) const;
  // Empty caches for the draft's context.
  std::vector<omni_common::KVCache> NewCaches() const {
    return decoder_.NewCaches();
  }

private:
  DFlashDraft(LoadedDraft draft, int quantization_bits);

  // Appends the first token_count positions of the target hidden states
  // entering each aux layer, each [1, length, hidden], as context.
  void AppendContext(const std::vector<mlx::core::array> &aux_hidden_states,
                     int token_count,
                     std::vector<omni_common::KVCache> &caches) const;
  // Proposes the target token ids after the anchor, [block_size - 1], from
  // the block's embeddings [1, block_size, hidden]: the anchor, then mask
  // tokens, at the positions after the context.
  mlx::core::array
  ProposeBlock(const mlx::core::array &block_embeddings,
               std::vector<omni_common::KVCache> &caches) const;

  omni_common::Checkpoint checkpoint_;
  Qwen3Decoder decoder_;
  // Target layers (0-indexed) whose entering hidden states form the context.
  std::vector<int> aux_layers_;
  // Tokens per block: the anchor and block_size - 1 proposals.
  int block_size_;
  int mask_token_id_;
  // Note (XXXXRT666): the plain decoding speed the last probe measured, kept
  // for the next requests so that each does not pay for a probe of its own
  // (5 plain tokens, about 100 ms more on an M4 Air with the 1.7B); decodes
  // run on one worker thread.
  mutable double plain_seconds_per_token_ = 0.0;
};

} // namespace omni_common
