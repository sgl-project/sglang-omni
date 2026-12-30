// SPDX-License-Identifier: Apache-2.0
// The DFlash draft for a target on the Qwen3 decoder (Qwen3-ASR, MOSS-TD,
// ARK-ASR): a short Qwen3 decoder whose context is the target's hidden states,
// proposing a block of tokens per round. Its network and checkpoint checks are
// shared with DSpark drafts.
#pragma once

#include <atomic>
#include <filesystem>
#include <functional>
#include <map>
#include <span>
#include <string>
#include <vector>

#include "common/kv_cache.h"
#include "common/layers.h"
#include "common/qwen3_decoder.h"
#include "common/transcription.h"
#include "mlx/mlx.h"

namespace omni_common {

// The group size of the draft's linear layers that --draft-bits quantizes.
inline constexpr int kDraftQuantizationGroupSize = 64;

enum class DraftPolicy { kAdaptive, kFixed };

DraftPolicy ParseDraftPolicy(const std::string &value);

// A DFlash draft as every server and CLI that takes one reads it, from
// --draft-model-path DIR, --draft-bits 4|6|8 and --draft-policy
// adaptive|fixed.
struct DraftOptions {
  // Empty decodes without a draft.
  std::filesystem::path directory;
  // 0 keeps the weights as stored, otherwise the linear layers are quantized
  // on load.
  int quantization_bits = 0;
  // Adaptive backs off to plain decoding while the draft is slower.
  DraftPolicy policy = DraftPolicy::kFixed;

  // Setters for the three flags, as ServedKind::flags takes them.
  std::map<std::string, std::function<void(const std::string &)>> Flags();
  // Throws std::invalid_argument for bits other than 4, 6 or 8, or for bits
  // without a draft.
  void Check() const;
};

// A Speculators draft checkpoint (DFlash or DSpark) as read from directory.
struct DraftCheckpoint {
  std::filesystem::path directory;
  nlohmann::json config;
  omni_common::WeightMap weights;

  // Throws std::runtime_error unless the checkpoint stores name with shape.
  void RequireShape(const std::string &name,
                    const mlx::core::Shape &shape) const;
};

// Reads the Speculators draft in directory, refusing one whose network does
// not fit the target: its hidden size, the target layers it reads (in
// order), a causal block of at least two tokens, and the fc, hidden_norm,
// norm, lm_head and d2t shapes.
DraftCheckpoint ReadDraftCheckpoint(const std::filesystem::path &directory,
                                    const Qwen3DecoderConfig &target);

// The network DFlash and DSpark drafts share: a short Qwen3 decoder whose
// context is the target's hidden states entering some of its layers, through
// fc and hidden_norm, and whose block positions after the anchor are read
// through norm and lm_head.
class DraftNetwork {
public:
  DraftNetwork(DraftCheckpoint draft, const QuantizationBits &bits_for);

  // Appends the first token_count positions of the target hidden states
  // entering each aux layer, each [1, length, hidden], as context.
  void AppendContext(const std::vector<mlx::core::array> &aux_hidden_states,
                     int token_count,
                     std::vector<omni_common::KVCache> &caches) const;
  // AppendContext for several rows: each row's context is the token_counts
  // positions from its row_starts in hidden states laid out as ForwardRows
  // lays them out.
  void AppendContext(
      const std::vector<mlx::core::array> &aux_hidden_states,
      const std::vector<int> &row_starts, const std::vector<int> &token_counts,
      const std::vector<std::vector<omni_common::KVCache> *> &row_caches) const;
  // lm_head logits [rows, block_size - 1, draft vocabulary] after each row's
  // anchor, from block_embeddings [1, rows * block_size, hidden]: each row's
  // anchor, then mask tokens, at the positions after that row's context. The
  // blocks' own keys and values leave the caches.
  mlx::core::array BlockLogits(
      const mlx::core::array &block_embeddings,
      const std::vector<std::vector<omni_common::KVCache> *> &row_caches) const;
  std::vector<omni_common::KVCache> NewCaches() const {
    return decoder_.NewCaches();
  }
  const omni_common::Checkpoint &checkpoint() const { return checkpoint_; }
  // Target layers (0-indexed) whose entering hidden states form the context.
  const std::vector<int> &aux_layers() const { return aux_layers_; }
  // Tokens per block: the anchor and block_size - 1 proposals.
  int block_size() const { return block_size_; }

private:
  omni_common::Checkpoint checkpoint_;
  Qwen3Decoder decoder_;
  std::vector<int> aux_layers_;
  int block_size_;
};

// Throws std::runtime_error unless the target's and the draft's caches both
// hold expected_offset positions: the prompt and every committed token but
// the last.
void CheckDraftAlignment(const std::vector<omni_common::KVCache> &caches,
                         const std::vector<omni_common::KVCache> &draft_caches,
                         int expected_offset);

// A sequence prefilled alone, with the draft's context over its prompt, to
// decode in a batch with others.
struct DraftSequence {
  PrefilledSequence target;
  std::vector<omni_common::KVCache> draft_caches;
  int max_new_tokens = 0;
};

enum class DraftProposalAction {
  // Run the draft network as usual.
  kDraft,
  // Verify token_ids directly without running the draft network.
  kReplace,
  // Prepend token_ids ahead of the draft network's block.
  kPrepend,
};

struct DraftProposalOverride {
  DraftProposalAction action = DraftProposalAction::kDraft;
  std::vector<int> token_ids;
};

// Optional hints for DFlash draft proposals. Hints only steer which candidate
// tokens are proposed; every candidate is still verified against the target
// model's greedy argmax.
struct DraftProposalHint {
  const mlx::core::array *draft_logit_bias = nullptr;
  // Invoked before each draft round with the current anchor token and all
  // tokens committed so far (including the anchor).
  std::function<DraftProposalOverride(int anchor_id,
                                      std::span<const int> committed_ids)>
      propose;
};

class DFlashDraft {
public:
  // Loads the Speculators DFlash checkpoint in options.directory, trained for
  // a target of the given geometry, refusing one that does not fit it.
  DFlashDraft(const DraftOptions &options, const Qwen3DecoderConfig &target);

  // Greedy decoding with the draft: each round the target verifies the block
  // the draft proposed, cut to the tokens max_new_tokens still allows, and
  // commits the accepted tokens plus one more. Tokens go to commit until it
  // reports the output complete. A positive prefill_step_tokens bounds the
  // prompt tokens of each pass; zero prefills the prompt in one.
  DraftStatistics Decode(const Qwen3Decoder &target,
                         const mlx::core::array &embeddings, int max_new_tokens,
                         int prefill_step_tokens,
                         const std::function<bool(int)> &commit,
                         const std::atomic<bool> &cancel,
                         float repetition_penalty = 1.0f) const;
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
  DraftStatistics
  Decode(const Qwen3Decoder &target, const mlx::core::array &embeddings,
         const std::vector<int> &guessed_ids, int max_new_tokens,
         int prefill_step_tokens, const std::function<bool(int)> &commit,
         const std::atomic<bool> &cancel,
         std::vector<omni_common::KVCache> &caches,
         std::vector<omni_common::KVCache> &draft_caches,
         float repetition_penalty = 1.0f, int *accepted_guess_count = nullptr,
         int *verified_guess_count = nullptr,
         const DraftProposalHint *proposal_hint = nullptr) const;
  // Decodes the sequences together, each round proposing every unfinished
  // sequence's block in one draft pass and verifying them in one target pass.
  // commit(index, token_id) takes each sequence's tokens and returns true once
  // that sequence is done, at its max_new_tokens tokens at the latest;
  // on_finished(index, statistics) follows its last round, and the
  // sequence's caches are released after it returns. Neither guesses nor the
  // adaptive backoff apply.
  void DecodeGreedyBatch(
      const Qwen3Decoder &target, std::vector<DraftSequence> &sequences,
      const std::function<bool(size_t, int)> &commit,
      const std::function<void(size_t, const DraftStatistics &)> &on_finished,
      const mlx::core::array *draft_logit_bias = nullptr) const;
  // Builds a float32 [draft_vocab] logit mask (-inf for draft tokens whose
  // target id satisfies should_mask_target_id, 0 otherwise).
  mlx::core::array BuildDraftLogitMask(
      const std::function<bool(int)> &should_mask_target_id) const;
  // Extends caches the caller keeps, the target's and the draft's over the
  // same positions, by embeddings [1, length, hidden] without decoding;
  // returns the target's last hidden states.
  mlx::core::array
  Prefill(const Qwen3Decoder &target, const mlx::core::array &embeddings,
          std::vector<omni_common::KVCache> &caches,
          std::vector<omni_common::KVCache> &draft_caches) const;
  // Empty caches for the draft's context.
  std::vector<omni_common::KVCache> NewCaches() const {
    return network_.NewCaches();
  }

private:
  DFlashDraft(DraftCheckpoint draft, int quantization_bits, DraftPolicy policy);

  // Proposes each row's target token ids after its anchor, int32 [rows,
  // block_size - 1], in one draft pass: each row's block is its anchor, then
  // mask tokens, at the positions after that row's context.
  mlx::core::array ProposeBlocks(
      const Qwen3Decoder &target, const std::vector<int> &anchor_ids,
      const std::vector<std::vector<omni_common::KVCache> *> &row_caches,
      const mlx::core::array *draft_logit_bias = nullptr) const;

  // Read from the checkpoint before network_ takes it.
  int mask_token_id_;
  DraftNetwork network_;
  DraftPolicy policy_;
  // Note (XXXXRT666): the plain decoding speed the last probe measured, kept
  // for the next requests so that each does not pay for a probe of its own
  // (5 plain tokens, about 100 ms more on an M4 Air with the 1.7B); decodes
  // run on one worker thread.
  mutable double plain_seconds_per_token_ = 0.0;
};

} // namespace omni_common
