// SPDX-License-Identifier: Apache-2.0
// The DFlash draft for a target on the Qwen3 decoder (Qwen3-ASR, MOSS-TD,
// ARK-ASR): a short Qwen3 decoder whose context is the target's hidden states,
// proposing a block of tokens per round.
#pragma once

#include <atomic>
#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "common/kv_cache.h"
#include "common/layers.h"
#include "common/qwen3_decoder.h"
#include "common/transcription.h"
#include "mlx/mlx.h"

namespace omni_common {

inline constexpr int kDraftQuantizationGroupSize = 64;
// note (ZaneZhang-67): warm one useful plain token, then time four pipelined
// steps.
inline constexpr int kDraftPlainProbeTokenCount = 5;

enum class DraftPolicy { kAdaptive, kFixed };

DraftPolicy ParseDraftPolicy(const std::string &value);

// Validated geometry shared by Speculators DFlash and DSpark checkpoints.
struct SpeculatorsDraftConfig {
  int hidden_size = 0;
  int block_size = 0;
  int draft_vocab_size = 0;
  int mask_token_id = 0;
  std::vector<int> aux_layers;
};

std::string ShapeText(const mlx::core::Shape &shape);

// Validates the common Speculators draft config fields against the target's
// hidden size and layer count.
SpeculatorsDraftConfig
ValidateSpeculatorsDraftConfig(const nlohmann::json &config,
                               const std::string &draft_label,
                               int target_hidden_size, int target_layer_count);

// Throws std::runtime_error unless weights holds name with shape expected.
void ExpectDraftWeightShape(const WeightMap &weights,
                            const std::string &draft_label,
                            const std::string &name,
                            const mlx::core::Shape &expected);

// Verifies target and draft KV caches hold the exact same expected_offset.
void CheckDraftCacheAlignment(const std::vector<KVCache> &target_caches,
                              const std::vector<KVCache> &draft_caches,
                              int expected_offset);

// Projects committed target aux hidden states through fc + hidden_norm and
// appends keys and values to each row's draft caches. Casts sliced aux states
// to input_dtype when set (for example, a float16 target feeding a bfloat16
// draft).
void AppendDraftContext(
    const Checkpoint &checkpoint, const Qwen3Decoder &decoder,
    const std::vector<mlx::core::array> &aux_hidden_states,
    const std::vector<int> &row_starts, const std::vector<int> &token_counts,
    const std::vector<std::vector<KVCache> *> &row_caches,
    std::optional<mlx::core::Dtype> input_dtype = std::nullopt);

void AppendDraftContext(
    const Checkpoint &checkpoint, const Qwen3Decoder &decoder,
    const std::vector<mlx::core::array> &aux_hidden_states, int token_count,
    std::vector<KVCache> &draft_caches,
    std::optional<mlx::core::Dtype> input_dtype = std::nullopt);

// Runs one causal draft block per row through decoder, trims each block's own
// KV entries from row_caches, and returns lm_head logits [rows, proposal_count,
// vocab] for the proposal positions after each anchor.
mlx::core::array
DraftBlockLogits(const Checkpoint &checkpoint, const Qwen3Decoder &decoder,
                 const mlx::core::array &block_embeddings, int block_size,
                 int proposal_count,
                 const std::vector<std::vector<KVCache> *> &row_caches);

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

struct LoadedDraft;

// A sequence prefilled alone, with the draft's context over its prompt, to
// decode in a batch with others.
struct DraftSequence {
  PrefilledSequence target;
  std::vector<omni_common::KVCache> draft_caches;
  int max_new_tokens = 0;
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
  // prompt in one pass.
  DraftStatistics Decode(const Qwen3Decoder &target,
                         const mlx::core::array &embeddings, int max_new_tokens,
                         int prefill_step_tokens,
                         const std::function<bool(int)> &commit,
                         const std::atomic<bool> &cancel) const;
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
                         const std::atomic<bool> &cancel,
                         std::vector<omni_common::KVCache> &caches,
                         std::vector<omni_common::KVCache> &draft_caches,
                         int *accepted_guess_count = nullptr,
                         int *verified_guess_count = nullptr) const;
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
      const std::function<void(size_t, const DraftStatistics &)> &on_finished)
      const;
  // Extends caches the caller keeps, the target's and the draft's over the
  // same positions, by embeddings [1, length, hidden] without decoding;
  // returns the target's last hidden states.
  mlx::core::array
  Prefill(const Qwen3Decoder &target, const mlx::core::array &embeddings,
          std::vector<omni_common::KVCache> &caches,
          std::vector<omni_common::KVCache> &draft_caches) const;
  // Empty caches for the draft's context.
  std::vector<omni_common::KVCache> NewCaches() const {
    return decoder_.NewCaches();
  }

private:
  DFlashDraft(LoadedDraft draft, int quantization_bits, DraftPolicy policy);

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
  // Proposes each row's target token ids after its anchor, int32 [rows,
  // block_size - 1], in one draft pass: each row's block is its anchor, then
  // mask tokens, at the positions after that row's context.
  mlx::core::array ProposeBlocks(
      const Qwen3Decoder &target, const std::vector<int> &anchor_ids,
      const std::vector<std::vector<omni_common::KVCache> *> &row_caches) const;

  omni_common::Checkpoint checkpoint_;
  Qwen3Decoder decoder_;
  // Target layers (0-indexed) whose entering hidden states form the context.
  std::vector<int> aux_layers_;
  // Tokens per block: the anchor and block_size - 1 proposals.
  int block_size_;
  int mask_token_id_;
  DraftPolicy policy_;
  // Note (XXXXRT666): the plain decoding speed the last probe measured, kept
  // for the next requests so that each does not pay for a probe of its own
  // (5 plain tokens, about 100 ms more on an M4 Air with the 1.7B); decodes
  // run on one worker thread.
  mutable double plain_seconds_per_token_ = 0.0;
};

} // namespace omni_common
