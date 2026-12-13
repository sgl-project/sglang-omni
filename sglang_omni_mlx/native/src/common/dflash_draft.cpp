// SPDX-License-Identifier: Apache-2.0
#include "common/dflash_draft.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "common/draft_backoff.h"
#include "common/generation.h"
#include "common/kv_cache.h"

namespace omni_common {

namespace mx = mlx::core;

struct LoadedDraft {
  nlohmann::json config;
  omni_common::WeightMap weights;
};

namespace {

// Note (XXXXRT666): the prompt's pass checks this many guesses and, as every
// row after a mismatch is wasted, no more than fill its last tile of
// kProductTileRows rows (MLX's matrix products take rows a tile at a time, so
// the rest of the tile costs little); later guesses are proposed this many
// at a time, which with the anchor fills the 16 rows MLX's few-row products
// take (17 rows take about 1.7x as long on an M4). They are proposed once
// the last two committed tokens occur within this many positions of where
// the guesses were expected to continue; until then the draft proposes.
constexpr int kPromptGuessTokens = 32;
constexpr int kProductTileRows = 32;
constexpr int kGuessRoundTokens = 15;
constexpr int kGuessRealignTokens = 16;

// The position in guessed_ids after the last two committed tokens, when they
// occur within kGuessRealignTokens of cursor (the nearest such place).
std::optional<int> RealignGuesses(const std::vector<int> &guessed_ids,
                                  const std::vector<int> &committed_ids,
                                  int cursor) {
  const int guessed_count = static_cast<int>(guessed_ids.size());
  const size_t n = committed_ids.size();
  if (n < 2 || guessed_count < 2) {
    return std::nullopt;
  } else {
  }
  const int last = committed_ids[n - 1];
  const int before_last = committed_ids[n - 2];
  std::optional<int> best;
  for (int end = std::max(2, cursor - kGuessRealignTokens);
       end <= std::min(guessed_count, cursor + kGuessRealignTokens); ++end) {
    if (guessed_ids[end - 2] == before_last && guessed_ids[end - 1] == last &&
        (!best.has_value() ||
         std::abs(end - cursor) < std::abs(*best - cursor))) {
      best = end;
    } else {
    }
  }
  return best;
}

// The draft's config and weights once they are known to fit the target, whose
// hidden states it reads and whose tokens it embeds and predicts.
LoadedDraft CheckedDraft(const std::filesystem::path &directory,
                         const Qwen3DecoderConfig &target) {
  const std::string draft = "the draft at " + directory.string();
  nlohmann::json config = omni_common::ReadJson(directory / "config.json");
  const SpeculatorsDraftConfig validated = ValidateSpeculatorsDraftConfig(
      config, draft, target.hidden_size, target.num_hidden_layers);
  if (validated.mask_token_id >= target.vocab_size) {
    throw std::runtime_error(draft + " masks with token " +
                             std::to_string(validated.mask_token_id) +
                             ", past the target's vocabulary of " +
                             std::to_string(target.vocab_size));
  } else {
  }
  omni_common::WeightMap weights = omni_common::LoadSafetensors(directory);
  ExpectDraftWeightShape(
      weights, draft, "fc.weight",
      {validated.hidden_size,
       static_cast<int>(validated.aux_layers.size()) * validated.hidden_size});
  ExpectDraftWeightShape(weights, draft, "lm_head.weight",
                         {validated.draft_vocab_size, validated.hidden_size});
  ExpectDraftWeightShape(weights, draft, "d2t", {validated.draft_vocab_size});
  const mx::array target_ids = mx::astype(
      mx::add(weights.at("d2t"), mx::arange(validated.draft_vocab_size)),
      mx::int32);
  mx::eval(target_ids);
  const auto [lowest, highest] =
      std::minmax_element(target_ids.data<int32_t>(),
                          target_ids.data<int32_t>() + target_ids.size());
  if (*lowest < 0 || *highest >= target.vocab_size) {
    throw std::runtime_error(draft + " maps its vocabulary to target tokens " +
                             std::to_string(*lowest) + " to " +
                             std::to_string(*highest) +
                             ", outside the target's vocabulary of " +
                             std::to_string(target.vocab_size));
  } else {
  }
  return {std::move(config), std::move(weights)};
}

struct VerifiedBlock {
  int accepted_count = 0;
  // The target's token after the last accepted proposal, the next anchor.
  int next_id = 0;
  bool finished = false;
};

// note (wilsonzheng0327): prediction i follows block token i, so proposal i
// is accepted while every earlier one was and it matches prediction i; the
// prediction after the last accepted token is committed as well.
VerifiedBlock AcceptVerified(const int32_t *proposed, const uint32_t *predicted,
                             int verify_count,
                             const std::function<bool(int)> &commit) {
  VerifiedBlock block;
  while (!block.finished && block.accepted_count < verify_count - 1 &&
         proposed[block.accepted_count] ==
             static_cast<int>(predicted[block.accepted_count])) {
    block.finished = commit(proposed[block.accepted_count]);
    ++block.accepted_count;
  }
  block.next_id = static_cast<int>(predicted[block.accepted_count]);
  if (!block.finished) {
    block.finished = commit(block.next_id);
  } else {
  }
  return block;
}

} // namespace

std::string ShapeText(const mx::Shape &shape) {
  std::string text = "[";
  for (size_t i = 0; i < shape.size(); ++i) {
    text += (i > 0 ? ", " : "") + std::to_string(shape[i]);
  }
  return text + "]";
}

SpeculatorsDraftConfig
ValidateSpeculatorsDraftConfig(const nlohmann::json &config,
                               const std::string &draft_label,
                               int target_hidden_size, int target_layer_count) {
  SpeculatorsDraftConfig validated;
  validated.hidden_size =
      config.at("transformer_layer_config").at("hidden_size").get<int>();
  validated.mask_token_id = config.at("mask_token_id").get<int>();
  validated.block_size = config.at("block_size").get<int>();
  validated.draft_vocab_size = config.at("draft_vocab_size").get<int>();
  validated.aux_layers =
      config.at("aux_hidden_state_layer_ids").get<std::vector<int>>();
  if (validated.hidden_size != target_hidden_size) {
    throw std::runtime_error(draft_label + " has hidden size " +
                             std::to_string(validated.hidden_size) +
                             ", the target's is " +
                             std::to_string(target_hidden_size));
  } else if (config.at("sample_from_anchor").get<bool>()) {
    throw std::runtime_error(draft_label + " samples from the anchor");
  } else if (config.at("sliding_window_non_causal").get<bool>()) {
    throw std::runtime_error(
        draft_label + " was trained with a bidirectional block; blocks are "
                      "decoded causally");
  } else if (validated.block_size < 2) {
    throw std::runtime_error(draft_label + " has block size " +
                             std::to_string(validated.block_size) +
                             ", the anchor needs a proposal after it");
  } else if (validated.draft_vocab_size <= 0) {
    throw std::runtime_error(draft_label + " has empty draft vocabulary");
  } else if (validated.aux_layers.empty()) {
    throw std::runtime_error(draft_label + " reads no target layer");
  } else if (std::adjacent_find(
                 validated.aux_layers.begin(), validated.aux_layers.end(),
                 std::greater_equal<int>()) != validated.aux_layers.end()) {
    // note (wilsonzheng0327): the target captures hidden states in layer
    // order, which is the order fc was trained on.
    throw std::runtime_error(draft_label +
                             " lists its target layers out of order");
  } else {
  }
  for (const int layer : validated.aux_layers) {
    if (layer < 0 || layer >= target_layer_count) {
      throw std::runtime_error(draft_label + " reads target layer " +
                               std::to_string(layer) + " of " +
                               std::to_string(target_layer_count));
    } else {
    }
  }
  return validated;
}

void ExpectDraftWeightShape(const WeightMap &weights,
                            const std::string &draft_label,
                            const std::string &name,
                            const mx::Shape &expected) {
  const auto found = weights.find(name);
  if (found == weights.end()) {
    throw std::runtime_error(draft_label + " lacks " + name);
  } else if (found->second.shape() != expected) {
    throw std::runtime_error(draft_label + " stores " + name + " as " +
                             ShapeText(found->second.shape()) +
                             ", the target needs " + ShapeText(expected));
  } else {
  }
}

// note (wilsonzheng0327): both caches hold the prompt and every committed
// token but the last; a miscounted trim need not show in the outputs.
void CheckDraftCacheAlignment(const std::vector<KVCache> &target_caches,
                              const std::vector<KVCache> &draft_caches,
                              int expected_offset) {
  if (target_caches[0].offset() != expected_offset ||
      draft_caches[0].offset() != expected_offset) {
    throw std::runtime_error("draft caches out of step: the target's at " +
                             std::to_string(target_caches[0].offset()) +
                             ", the draft's at " +
                             std::to_string(draft_caches[0].offset()) +
                             ", expected " + std::to_string(expected_offset));
  } else {
  }
}

void AppendDraftContext(const Checkpoint &checkpoint,
                        const Qwen3Decoder &decoder,
                        const std::vector<mx::array> &aux_hidden_states,
                        const std::vector<int> &row_starts,
                        const std::vector<int> &token_counts,
                        const std::vector<std::vector<KVCache> *> &row_caches,
                        std::optional<mx::Dtype> input_dtype) {
  std::vector<mx::array> committed;
  committed.reserve(aux_hidden_states.size());
  for (const mx::array &hidden_states : aux_hidden_states) {
    std::vector<mx::array> rows;
    rows.reserve(row_starts.size());
    for (size_t row = 0; row < row_starts.size(); ++row) {
      mx::array slice = mx::slice(
          hidden_states, {0, row_starts[row], 0},
          {1, row_starts[row] + token_counts[row], hidden_states.shape(2)});
      if (input_dtype.has_value()) {
        slice = mx::astype(slice, *input_dtype);
      } else {
      }
      rows.push_back(std::move(slice));
    }
    committed.push_back(mx::concatenate(rows, 1));
  }
  const mx::array context = checkpoint.RmsNorm(
      checkpoint.Linear(mx::concatenate(committed, -1), "fc"), "hidden_norm",
      decoder.config().rms_norm_eps);
  decoder.AppendKeysValuesRows(context, token_counts, row_caches);
}

void AppendDraftContext(const Checkpoint &checkpoint,
                        const Qwen3Decoder &decoder,
                        const std::vector<mx::array> &aux_hidden_states,
                        int token_count, std::vector<KVCache> &draft_caches,
                        std::optional<mx::Dtype> input_dtype) {
  AppendDraftContext(checkpoint, decoder, aux_hidden_states, {0}, {token_count},
                     {&draft_caches}, input_dtype);
}

mx::array
DraftBlockLogits(const Checkpoint &checkpoint, const Qwen3Decoder &decoder,
                 const mx::array &block_embeddings, int block_size,
                 int proposal_count,
                 const std::vector<std::vector<KVCache> *> &row_caches) {
  const int row_count = static_cast<int>(row_caches.size());
  // note (wilsonzheng0327): the block attends causally, as the pinned drafts
  // were trained (sliding_window_non_causal is false, checked at load). A
  // bidirectional block, as in the DFlash reference, lowers the acceptance on
  // the 392-clip corpus: 4.86 to 4.42 a round on the 0.6B draft and 5.50 to
  // 4.95 on the 1.7B (measured by Jiaxin Deng), with the same transcripts.
  const mx::array hidden = decoder.ForwardRows(
      block_embeddings, std::vector<int>(row_count, block_size), row_caches);
  // note (wilsonzheng0327): only context keys and values stay in the draft
  // caches; the block's own are dropped once it has been proposed.
  for (std::vector<KVCache> *caches : row_caches) {
    for (KVCache &cache : *caches) {
      cache.Trim(block_size);
    }
  }
  const mx::array blocks =
      mx::reshape(hidden, {row_count, block_size, hidden.shape(2)});
  const mx::array proposals = mx::slice(
      blocks, {0, 1, 0}, {row_count, 1 + proposal_count, blocks.shape(2)});
  return checkpoint.Linear(
      checkpoint.RmsNorm(proposals, "norm", decoder.config().rms_norm_eps),
      "lm_head");
}

std::map<std::string, std::function<void(const std::string &)>>
DraftOptions::Flags() {
  return {
      {"--draft-model-path",
       [this](const std::string &value) { directory = value; }},
      {"--draft-bits",
       [this](const std::string &value) {
         quantization_bits = std::stoi(value);
       }},
      {"--draft-policy",
       [this](const std::string &value) { policy = ParseDraftPolicy(value); }},
  };
}

void DraftOptions::Check() const {
  if (quantization_bits != 0 && quantization_bits != 4 &&
      quantization_bits != 6 && quantization_bits != 8) {
    throw std::invalid_argument("--draft-bits must be 4, 6 or 8");
  } else if (quantization_bits != 0 && directory.empty()) {
    throw std::invalid_argument("--draft-bits needs --draft-model-path");
  } else {
  }
}

DFlashDraft::DFlashDraft(const DraftOptions &options,
                         const Qwen3DecoderConfig &target)
    : DFlashDraft(CheckedDraft(options.directory, target),
                  options.quantization_bits, options.policy) {}

DFlashDraft::DFlashDraft(LoadedDraft draft, int quantization_bits,
                         DraftPolicy policy)
    : checkpoint_(omni_common::QuantizedCheckpoint(
          std::move(draft.weights), nlohmann::json::object(),
          kDraftQuantizationGroupSize,
          [quantization_bits](const std::string &) {
            return quantization_bits;
          })),
      decoder_(checkpoint_, "",
               Qwen3DecoderConfig::FromJson(
                   draft.config.at("transformer_layer_config"))),
      aux_layers_(draft.config.at("aux_hidden_state_layer_ids")
                      .get<std::vector<int>>()),
      block_size_(draft.config.at("block_size").get<int>()),
      mask_token_id_(draft.config.at("mask_token_id").get<int>()),
      policy_(policy) {}

// note (wilsonzheng0327): the draft's trained sliding window is not enforced:
// on a 194 s recording a 1.7B draft trained with a 2,048 window accepts 3.8
// tokens a round with the whole context and 3.2 with the window, and the
// transcript is the target's either way.
void DFlashDraft::AppendContext(const std::vector<mx::array> &aux_hidden_states,
                                int token_count,
                                std::vector<KVCache> &caches) const {
  AppendDraftContext(checkpoint_, decoder_, aux_hidden_states, token_count,
                     caches);
}

void DFlashDraft::AppendContext(
    const std::vector<mx::array> &aux_hidden_states,
    const std::vector<int> &row_starts, const std::vector<int> &token_counts,
    const std::vector<std::vector<KVCache> *> &row_caches) const {
  AppendDraftContext(checkpoint_, decoder_, aux_hidden_states, row_starts,
                     token_counts, row_caches);
}

mx::array DFlashDraft::ProposeBlocks(
    const Qwen3Decoder &target, const std::vector<int> &anchor_ids,
    const std::vector<std::vector<KVCache> *> &row_caches) const {
  const int row_count = static_cast<int>(anchor_ids.size());
  std::vector<int> block_ids;
  for (const int anchor_id : anchor_ids) {
    block_ids.push_back(anchor_id);
    block_ids.insert(block_ids.end(), block_size_ - 1, mask_token_id_);
  }
  const mx::array block_embeddings = target.EmbedTokens(
      mx::array(block_ids.data(), {1, row_count * block_size_}, mx::int32));
  const mx::array draft_ids =
      mx::argmax(DraftBlockLogits(checkpoint_, decoder_, block_embeddings,
                                  block_size_, block_size_ - 1, row_caches),
                 -1);
  // note (wilsonzheng0327): the draft predicts a reduced vocabulary; d2t
  // holds each draft id's offset to its target id.
  return mx::astype(
      mx::add(draft_ids, mx::take(checkpoint_.Weight("d2t"), draft_ids, 0)),
      mx::int32);
}

DraftPolicy ParseDraftPolicy(const std::string &value) {
  if (value == "adaptive") {
    return DraftPolicy::kAdaptive;
  } else if (value == "fixed") {
    return DraftPolicy::kFixed;
  } else {
    throw std::invalid_argument("--draft-policy must be adaptive or fixed");
  }
}

DraftStatistics DFlashDraft::Decode(const Qwen3Decoder &target,
                                    const mx::array &embeddings,
                                    int max_new_tokens, int prefill_step_tokens,
                                    const std::function<bool(int)> &commit,
                                    const std::atomic<bool> &cancel) const {
  std::vector<KVCache> caches = target.NewCaches();
  std::vector<KVCache> draft_caches = decoder_.NewCaches();
  return Decode(target, embeddings, {}, max_new_tokens, prefill_step_tokens,
                commit, cancel, caches, draft_caches);
}

mx::array DFlashDraft::Prefill(const Qwen3Decoder &target,
                               const mx::array &embeddings,
                               std::vector<KVCache> &caches,
                               std::vector<KVCache> &draft_caches) const {
  std::vector<mx::array> aux_hidden_states;
  const mx::array hidden =
      target.Forward(embeddings, caches, aux_layers_, &aux_hidden_states);
  AppendContext(aux_hidden_states, embeddings.shape(1), draft_caches);
  std::vector<mx::array> evaluated = {hidden};
  for (const KVCache &cache : draft_caches) {
    const auto arrays = cache.Arrays();
    evaluated.insert(evaluated.end(), arrays.begin(), arrays.end());
  }
  mx::eval(evaluated);
  return hidden;
}

void DFlashDraft::DecodeGreedyBatch(
    const Qwen3Decoder &target, std::vector<DraftSequence> &sequences,
    const std::function<bool(size_t, int)> &commit,
    const std::function<void(size_t, const DraftStatistics &)> &on_finished)
    const {
  std::vector<mx::array> first_tokens;
  for (const DraftSequence &sequence : sequences) {
    first_tokens.push_back(
        mx::astype(mx::reshape(sequence.target.first_token, {1}), mx::int32));
  }
  const mx::array first_ids = mx::concatenate(first_tokens, 0);
  mx::eval(first_ids);
  std::vector<int> anchor_ids(first_ids.data<int32_t>(),
                              first_ids.data<int32_t>() + sequences.size());
  std::vector<int> committed_token_counts(sequences.size(), 1);
  std::vector<DraftStatistics> statistics(sequences.size());
  // Each sequence's caches hold its prompt on entry.
  std::vector<int> entry_offsets;
  for (const DraftSequence &sequence : sequences) {
    entry_offsets.push_back(sequence.target.caches[0].offset());
  }
  // Nothing reads a finished sequence's caches again, so they go at once
  // rather than when the whole batch ends.
  const auto finish = [&](size_t i) {
    on_finished(i, statistics[i]);
    sequences[i].target.caches.clear();
    sequences[i].draft_caches.clear();
  };
  // The indices of the sequences still decoding.
  std::vector<size_t> active;
  for (size_t i = 0; i < sequences.size(); ++i) {
    if (commit(i, anchor_ids[i])) {
      finish(i);
    } else {
      active.push_back(i);
    }
  }
  while (!active.empty()) {
    const int row_count = static_cast<int>(active.size());
    std::vector<int> row_anchor_ids;
    std::vector<std::vector<KVCache> *> row_caches;
    std::vector<std::vector<KVCache> *> row_draft_caches;
    for (const size_t i : active) {
      row_anchor_ids.push_back(anchor_ids[i]);
      row_caches.push_back(&sequences[i].target.caches);
      row_draft_caches.push_back(&sequences[i].draft_caches);
    }
    const mx::array proposed_ids =
        ProposeBlocks(target, row_anchor_ids, row_draft_caches);
    // The draft runs while the target's verify pass is built.
    mx::async_eval(proposed_ids);
    // As in Decode, each block is cut to the tokens its budget still allows.
    std::vector<int> verify_counts;
    std::vector<mx::array> verify_ids;
    for (int row = 0; row < row_count; ++row) {
      const size_t i = active[row];
      const int verify_count = std::min(
          block_size_, sequences[i].max_new_tokens - committed_token_counts[i]);
      // commit ends a sequence at its budget, so one still decoding verifies
      // at least its anchor.
      verify_counts.push_back(verify_count);
      verify_ids.push_back(mx::array(&anchor_ids[i], {1}, mx::int32));
      if (verify_count > 1) {
        verify_ids.push_back(mx::reshape(
            mx::slice(proposed_ids, {row, 0}, {row + 1, verify_count - 1}),
            {verify_count - 1}));
      } else {
      }
    }
    const mx::array all_verify_ids = mx::concatenate(verify_ids, 0);
    std::vector<mx::array> aux_hidden_states;
    const mx::array hidden = target.ForwardRows(
        target.EmbedTokens(
            mx::reshape(all_verify_ids, {1, all_verify_ids.shape(0)})),
        verify_counts, row_caches, aux_layers_, &aux_hidden_states);
    const mx::array predictions = mx::argmax(target.Logits(hidden), -1);
    mx::eval({proposed_ids, predictions});
    std::vector<int> row_starts;
    std::vector<int> context_token_counts;
    std::vector<std::vector<KVCache> *> context_caches;
    std::vector<size_t> still_active;
    int row_start = 0;
    for (int row = 0; row < row_count; ++row) {
      const size_t i = active[row];
      const int verify_count = verify_counts[row];
      const int32_t *proposed =
          proposed_ids.data<int32_t>() + row * (block_size_ - 1);
      const uint32_t *predicted = predictions.data<uint32_t>() + row_start;
      const VerifiedBlock block =
          AcceptVerified(proposed, predicted, verify_count,
                         [&](int token_id) { return commit(i, token_id); });
      anchor_ids[i] = block.next_id;
      committed_token_counts[i] += block.accepted_count + 1;
      ++statistics[i].verify_round_count;
      statistics[i].proposed_token_count += verify_count - 1;
      statistics[i].accepted_token_count += block.accepted_count;
      for (KVCache &cache : sequences[i].target.caches) {
        cache.Trim(verify_count - 1 - block.accepted_count);
      }
      if (block.finished) {
        finish(i);
      } else {
        row_starts.push_back(row_start);
        context_token_counts.push_back(block.accepted_count + 1);
        context_caches.push_back(&sequences[i].draft_caches);
        still_active.push_back(i);
      }
      row_start += verify_count;
    }
    if (still_active.empty()) {
      break;
    } else {
    }
    AppendContext(aux_hidden_states, row_starts, context_token_counts,
                  context_caches);
    for (const size_t i : still_active) {
      CheckDraftCacheAlignment(
          sequences[i].target.caches, sequences[i].draft_caches,
          entry_offsets[i] + committed_token_counts[i] - 1);
    }
    active = std::move(still_active);
  }
}

DraftStatistics DFlashDraft::Decode(
    const Qwen3Decoder &target, const mx::array &embeddings,
    const std::vector<int> &guessed_ids, int max_new_tokens,
    int prefill_step_tokens, const std::function<bool(int)> &commit,
    const std::atomic<bool> &cancel, std::vector<KVCache> &caches,
    std::vector<KVCache> &draft_caches, int *accepted_guess_count,
    int *verified_guess_count) const {
  if (accepted_guess_count != nullptr) {
    *accepted_guess_count = 0;
  }
  const int entry_offset = caches[0].offset();
  std::vector<mx::array> aux_hidden_states;
  int processed = 0;
  while (prefill_step_tokens > 0 && embeddings.shape(1) - processed > 1) {
    if (cancel.load()) {
      throw GenerationCancelled();
    } else {
    }
    const int token_count =
        std::min(prefill_step_tokens, embeddings.shape(1) - processed - 1);
    const mx::array hidden = target.Forward(
        mx::slice(embeddings, {0, processed, 0},
                  {1, processed + token_count, embeddings.shape(2)}),
        caches, aux_layers_, &aux_hidden_states, &cancel);
    AppendContext(aux_hidden_states, token_count, draft_caches);
    std::vector<mx::array> evaluated = {hidden};
    for (const KVCache &cache : draft_caches) {
      const auto arrays = cache.Arrays();
      evaluated.insert(evaluated.end(), arrays.begin(), arrays.end());
    }
    mx::async_eval(evaluated);
    aux_hidden_states.clear();
    processed += token_count;
  }
  if (cancel.load()) {
    throw GenerationCancelled();
  } else {
  }
  const int guessed_count = static_cast<int>(guessed_ids.size());
  const int prompt_count = embeddings.shape(1) - processed;
  const int prompt_guess_count =
      std::min(guessed_count,
               (prompt_count + kPromptGuessTokens + kProductTileRows - 1) /
                       kProductTileRows * kProductTileRows -
                   prompt_count);
  if (verified_guess_count != nullptr) {
    *verified_guess_count = prompt_guess_count;
  } else {
  }
  bool finished = false;
  int committed_token_count = 0;
  int anchor_id;
  // The tokens committed so far, to realign the guesses on.
  std::vector<int> committed_ids;
  const auto check_alignment = [&]() {
    CheckDraftCacheAlignment(caches, draft_caches,
                             entry_offset + embeddings.shape(1) +
                                 committed_token_count - 1);
  };
  {
    mx::array prompt =
        mx::slice(embeddings, {0, processed, 0}, embeddings.shape());
    if (prompt_guess_count > 0) {
      prompt = mx::concatenate(
          {prompt,
           target.EmbedTokens(mx::array(guessed_ids.data(),
                                        {1, prompt_guess_count}, mx::int32))},
          1);
    } else {
    }
    const mx::array prompt_hidden = target.Forward(prompt, caches, aux_layers_,
                                                   &aux_hidden_states, &cancel);
    // The prediction after the prompt, then after each guess.
    const mx::array predicted = mx::argmax(
        target.Logits(mx::slice(
            prompt_hidden, {0, prompt_count - 1, 0},
            {1, prompt_count + prompt_guess_count, prompt_hidden.shape(2)})),
        -1);
    mx::eval(predicted);
    const uint32_t *predicted_ids = predicted.data<uint32_t>();
    int accepted_count = 0;
    while (!finished && accepted_count < prompt_guess_count &&
           static_cast<int>(predicted_ids[accepted_count]) ==
               guessed_ids[accepted_count]) {
      finished = commit(guessed_ids[accepted_count]);
      ++accepted_count;
    }
    if (accepted_guess_count != nullptr) {
      *accepted_guess_count = accepted_count;
    }
    for (KVCache &cache : caches) {
      cache.Trim(prompt_guess_count - accepted_count);
    }
    AppendContext(aux_hidden_states, prompt_count + accepted_count,
                  draft_caches);
    committed_token_count = accepted_count;
    anchor_id = static_cast<int>(predicted_ids[accepted_count]);
    committed_ids.assign(guessed_ids.begin(),
                         guessed_ids.begin() + accepted_count);
  }
  if (cancel.load()) {
    throw GenerationCancelled();
  } else {
  }
  // The anchor took the place of the guess at committed_token_count, so the
  // guesses would go on after it.
  int guess_cursor = committed_token_count + 1;
  if (!finished) {
    finished = commit(anchor_id);
    ++committed_token_count;
    committed_ids.push_back(anchor_id);
    check_alignment();
  } else {
  }
  DraftBackoff backoff(plain_seconds_per_token_);
  DraftStatistics statistics;
  while (!finished) {
    if (cancel.load()) {
      throw GenerationCancelled();
    } else {
    }
    const auto round_started = std::chrono::steady_clock::now();
    // Note (XXXXRT666): after a mismatch the guesses usually go on matching a
    // few tokens later (a punctuation mark differs, then the same words), so
    // once realigned their continuation is proposed instead of the draft's.
    const std::optional<int> realigned =
        RealignGuesses(guessed_ids, committed_ids, guess_cursor);
    if (realigned.has_value()) {
      guess_cursor = *realigned;
    } else {
    }
    const int guess_room = guessed_count - guess_cursor;
    const bool from_guesses = realigned.has_value() && guess_room > 0;
    mx::array proposed_ids = mx::array(0, mx::int32);
    int proposal_count;
    if (from_guesses) {
      proposal_count = std::min(kGuessRoundTokens, guess_room);
      proposed_ids = mx::array(guessed_ids.data() + guess_cursor,
                               {proposal_count}, mx::int32);
    } else {
      proposed_ids =
          mx::reshape(ProposeBlocks(target, {anchor_id}, {&draft_caches}),
                      {block_size_ - 1});
      // The draft runs while the target's verify pass is built.
      mx::async_eval(proposed_ids);
      proposal_count = block_size_ - 1;
    }
    // note (wilsonzheng0327): the block is cut to the tokens the budget still
    // allows, so the caches never hold a position plain decoding would not
    // have reached.
    const int verify_count =
        std::min(proposal_count + 1, max_new_tokens - committed_token_count);
    const mx::array verify_ids =
        mx::slice(mx::concatenate(
                      {mx::array(&anchor_id, {1}, mx::int32), proposed_ids}, 0),
                  {0}, {verify_count});
    aux_hidden_states.clear();
    const mx::array hidden = target.Forward(
        target.EmbedTokens(mx::reshape(verify_ids, {1, verify_count})), caches,
        aux_layers_, &aux_hidden_states);
    const mx::array predictions = mx::argmax(target.Logits(hidden), -1);
    mx::eval({proposed_ids, predictions});
    const VerifiedBlock block = AcceptVerified(
        proposed_ids.data<int32_t>(), predictions.data<uint32_t>(),
        verify_count, [&](int token_id) {
          committed_ids.push_back(token_id);
          return commit(token_id);
        });
    const int accepted_count = block.accepted_count;
    anchor_id = block.next_id;
    finished = block.finished;
    committed_token_count += accepted_count + 1;
    guess_cursor += accepted_count + 1;
    if (!from_guesses) {
      ++statistics.verify_round_count;
      statistics.proposed_token_count += verify_count - 1;
      statistics.accepted_token_count += accepted_count;
    } else {
    }
    // note (wilsonzheng0327): the caches keep the anchor and the accepted
    // proposals; the committed positions' hidden states become the draft's
    // context.
    for (KVCache &cache : caches) {
      cache.Trim(verify_count - 1 - accepted_count);
    }
    AppendContext(aux_hidden_states, accepted_count + 1, draft_caches);
    check_alignment();
    // The backoff weighs the draft's rounds against plain decoding; a round
    // of guesses says nothing about the draft.
    if (policy_ == DraftPolicy::kFixed || finished || from_guesses) {
      continue;
    } else {
    }
    backoff.RecordRound(accepted_count + 1,
                        std::chrono::duration<double>(
                            std::chrono::steady_clock::now() - round_started)
                            .count());
    if (!backoff.ShouldMeasurePlain() ||
        max_new_tokens - committed_token_count <= kDraftPlainProbeTokenCount) {
      continue;
    } else {
    }

    if (cancel.load()) {
      throw GenerationCancelled();
    } else {
    }
    std::vector<std::vector<mx::array>> probe_hidden_states;
    const uint32_t warm_anchor_id = static_cast<uint32_t>(anchor_id);
    const mx::array warm_hidden = target.Forward(
        target.EmbedTokens(mx::array(&warm_anchor_id, {1, 1}, mx::uint32)),
        caches, aux_layers_, &probe_hidden_states.emplace_back());
    anchor_id = static_cast<int>(
        mx::argmax(target.LastLogits(warm_hidden)).item<uint32_t>());
    finished = commit(anchor_id);
    ++committed_token_count;
    committed_ids.push_back(anchor_id);
    ++guess_cursor;
    if (finished) {
      break;
    } else if (cancel.load()) {
      throw GenerationCancelled();
    } else {
    }
    const uint32_t probe_anchor_id = static_cast<uint32_t>(anchor_id);
    const mx::array probe_hidden = target.Forward(
        target.EmbedTokens(mx::array(&probe_anchor_id, {1, 1}, mx::uint32)),
        caches, aux_layers_, &probe_hidden_states.emplace_back());
    mx::array next_token = mx::argmax(target.LastLogits(probe_hidden));
    mx::eval({next_token});
    int measured_token_count = 0;
    const auto probe_commit = [&](int token_id) {
      anchor_id = token_id;
      finished = commit(token_id);
      committed_ids.push_back(token_id);
      ++guess_cursor;
      ++measured_token_count;
      ++committed_token_count;
      return finished || measured_token_count == kDraftPlainProbeTokenCount - 1;
    };
    const auto probe_started = std::chrono::steady_clock::now();
    target.DecodePlain(next_token, caches, 1.0f, probe_commit, cancel,
                       aux_layers_, &probe_hidden_states);
    // note (ZaneZhang-67): measure completed work with the same queued
    // lookahead as ordinary decoding, not the host's lazy graph construction.
    mx::eval({next_token});
    const double plain_seconds_per_token =
        std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                      probe_started)
            .count() /
        measured_token_count;
    if (finished) {
      break;
    } else {
    }
    plain_seconds_per_token_ = plain_seconds_per_token;
    if (backoff.ObservePlain(plain_seconds_per_token)) {
      std::cerr << "DFlash backoff after " << statistics.verify_round_count
                << " rounds: plain " << plain_seconds_per_token * 1000.0
                << " ms/token; continuing with target KV cache\n";
      probe_hidden_states.clear();
      aux_hidden_states.clear();
      draft_caches.clear();
      target.DecodePlain(next_token, caches, 1.0f, commit, cancel);
      break;
    } else {
      // note (ZaneZhang-67): plain queued the committed anchor's successor;
      // speculation needs that anchor uncached, and must not append its aux.
      for (KVCache &cache : caches) {
        cache.Trim(1);
      }
      probe_hidden_states.pop_back();
      for (const auto &captured : probe_hidden_states) {
        AppendContext(captured, 1, draft_caches);
      }
      check_alignment();
    }
  }
  return statistics;
}

} // namespace omni_common
