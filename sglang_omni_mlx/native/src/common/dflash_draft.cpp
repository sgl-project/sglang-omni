// SPDX-License-Identifier: Apache-2.0
#include "common/dflash_draft.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <limits>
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

namespace {

// note (ZaneZhang-67): warm one useful plain token, then time four pipelined
// steps.
constexpr int kPlainProbeTokenCount = 5;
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

std::string ShapeText(const mx::Shape &shape) {
  std::string text = "[";
  for (size_t i = 0; i < shape.size(); ++i) {
    text += (i > 0 ? ", " : "") + std::to_string(shape[i]);
  }
  return text + "]";
}

// The draft, once its mask and vocabulary are known to be the target's: it
// embeds its blocks with the target's embeddings and predicts target tokens.
DraftCheckpoint CheckedDraft(const std::filesystem::path &directory,
                             const Qwen3DecoderConfig &target) {
  DraftCheckpoint checkpoint = ReadDraftCheckpoint(directory, target);
  const std::string draft = "the draft at " + directory.string();
  const int mask_token_id = checkpoint.config.at("mask_token_id").get<int>();
  if (mask_token_id >= target.vocab_size) {
    throw std::runtime_error(draft + " masks with token " +
                             std::to_string(mask_token_id) +
                             ", past the target's vocabulary of " +
                             std::to_string(target.vocab_size));
  } else {
  }
  const int draft_vocab_size =
      checkpoint.config.at("draft_vocab_size").get<int>();
  const mx::array target_ids = mx::astype(
      mx::add(checkpoint.weights.at("d2t"), mx::arange(draft_vocab_size)),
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
  return checkpoint;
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

void DraftCheckpoint::RequireShape(const std::string &name,
                                   const mx::Shape &shape) const {
  const std::string draft = "the draft at " + directory.string();
  const auto found = weights.find(name);
  if (found == weights.end()) {
    throw std::runtime_error(draft + " lacks " + name);
  } else if (found->second.shape() != shape) {
    throw std::runtime_error(draft + " stores " + name + " as " +
                             ShapeText(found->second.shape()) +
                             ", the target needs " + ShapeText(shape));
  } else {
  }
}

DraftCheckpoint ReadDraftCheckpoint(const std::filesystem::path &directory,
                                    const Qwen3DecoderConfig &target) {
  const std::string draft = "the draft at " + directory.string();
  nlohmann::json config = omni_common::ReadJson(directory / "config.json");
  const int hidden_size =
      config.at("transformer_layer_config").at("hidden_size").get<int>();
  const int block_size = config.at("block_size").get<int>();
  const int draft_vocab_size = config.at("draft_vocab_size").get<int>();
  const std::vector<int> aux_layers =
      config.at("aux_hidden_state_layer_ids").get<std::vector<int>>();
  if (hidden_size != target.hidden_size) {
    throw std::runtime_error(
        draft + " has hidden size " + std::to_string(hidden_size) +
        ", the target's is " + std::to_string(target.hidden_size));
  } else if (config.at("sample_from_anchor").get<bool>()) {
    throw std::runtime_error(draft + " samples from the anchor");
  } else if (config.at("sliding_window_non_causal").get<bool>()) {
    throw std::runtime_error(
        draft + " was trained with a bidirectional block; blocks are decoded "
                "causally");
  } else if (block_size < 2) {
    throw std::runtime_error(draft + " has block size " +
                             std::to_string(block_size) +
                             ", the anchor needs a proposal after it");
  } else if (draft_vocab_size <= 0) {
    throw std::runtime_error(draft + " has an empty draft vocabulary");
  } else if (aux_layers.empty()) {
    throw std::runtime_error(draft + " reads no target layer");
  } else if (std::adjacent_find(aux_layers.begin(), aux_layers.end(),
                                std::greater_equal<int>()) !=
             aux_layers.end()) {
    // note (wilsonzheng0327): the target captures hidden states in layer
    // order, which is the order fc was trained on.
    throw std::runtime_error(draft + " lists its target layers out of order");
  } else {
  }
  for (const int layer : aux_layers) {
    if (layer < 0 || layer >= target.num_hidden_layers) {
      throw std::runtime_error(draft + " reads target layer " +
                               std::to_string(layer) + " of " +
                               std::to_string(target.num_hidden_layers));
    } else {
    }
  }
  DraftCheckpoint checkpoint{directory, std::move(config),
                             omni_common::LoadSafetensors(directory)};
  checkpoint.RequireShape(
      "fc.weight",
      {hidden_size, static_cast<int>(aux_layers.size()) * hidden_size});
  checkpoint.RequireShape("hidden_norm.weight", {hidden_size});
  checkpoint.RequireShape("norm.weight", {hidden_size});
  checkpoint.RequireShape("lm_head.weight", {draft_vocab_size, hidden_size});
  checkpoint.RequireShape("d2t", {draft_vocab_size});
  return checkpoint;
}

DraftNetwork::DraftNetwork(DraftCheckpoint draft,
                           const QuantizationBits &bits_for)
    : checkpoint_(omni_common::QuantizedCheckpoint(
          std::move(draft.weights), nlohmann::json::object(),
          kDraftQuantizationGroupSize, bits_for)),
      decoder_(checkpoint_, "",
               Qwen3DecoderConfig::FromJson(
                   draft.config.at("transformer_layer_config"))),
      aux_layers_(draft.config.at("aux_hidden_state_layer_ids")
                      .get<std::vector<int>>()),
      block_size_(draft.config.at("block_size").get<int>()) {}

// note (wilsonzheng0327): the draft's trained sliding window is not enforced:
// on a 194 s recording a 1.7B draft trained with a 2,048 window accepts 3.8
// tokens a round with the whole context and 3.2 with the window, and the
// transcript is the target's either way.
void DraftNetwork::AppendContext(
    const std::vector<mx::array> &aux_hidden_states, int token_count,
    std::vector<KVCache> &caches) const {
  AppendContext(aux_hidden_states, {0}, {token_count}, {&caches});
}

void DraftNetwork::AppendContext(
    const std::vector<mx::array> &aux_hidden_states,
    const std::vector<int> &row_starts, const std::vector<int> &token_counts,
    const std::vector<std::vector<KVCache> *> &row_caches) const {
  std::vector<mx::array> committed;
  for (const mx::array &hidden_states : aux_hidden_states) {
    std::vector<mx::array> rows;
    for (size_t row = 0; row < row_starts.size(); ++row) {
      rows.push_back(mx::slice(
          hidden_states, {0, row_starts[row], 0},
          {1, row_starts[row] + token_counts[row], hidden_states.shape(2)}));
    }
    committed.push_back(mx::concatenate(rows, 1));
  }
  const mx::array context = checkpoint_.RmsNorm(
      checkpoint_.Linear(mx::concatenate(committed, -1), "fc"), "hidden_norm",
      decoder_.config().rms_norm_eps);
  decoder_.AppendKeysValuesRows(context, token_counts, row_caches);
}

mx::array DraftNetwork::BlockLogits(
    const mx::array &block_embeddings,
    const std::vector<std::vector<KVCache> *> &row_caches) const {
  const int row_count = static_cast<int>(row_caches.size());
  // note (wilsonzheng0327): the block attends causally, as the pinned drafts
  // were trained (sliding_window_non_causal is false, checked at load). A
  // bidirectional block, as in the DFlash reference, lowers the acceptance on
  // the 392-clip corpus: 4.86 to 4.42 a round on the 0.6B draft and 5.50 to
  // 4.95 on the 1.7B (measured by Jiaxin Deng), with the same transcripts.
  const mx::array hidden = decoder_.ForwardRows(
      block_embeddings, std::vector<int>(row_count, block_size_), row_caches);
  // note (wilsonzheng0327): only context keys and values stay in the draft
  // caches; the block's own are dropped once it has been proposed.
  for (std::vector<KVCache> *caches : row_caches) {
    for (KVCache &cache : *caches) {
      cache.Trim(block_size_);
    }
  }
  const mx::array blocks =
      mx::reshape(hidden, {row_count, block_size_, hidden.shape(2)});
  return checkpoint_.Linear(
      checkpoint_.RmsNorm(mx::slice(blocks, {0, 1, 0}, blocks.shape()), "norm",
                          decoder_.config().rms_norm_eps),
      "lm_head");
}

// note (wilsonzheng0327): both caches hold the prompt and every committed
// token but the last; a miscounted trim need not show in the outputs.
void CheckDraftAlignment(const std::vector<KVCache> &caches,
                         const std::vector<KVCache> &draft_caches,
                         int expected_offset) {
  if (caches[0].offset() != expected_offset ||
      draft_caches[0].offset() != expected_offset) {
    throw std::runtime_error("draft caches out of step: the target's at " +
                             std::to_string(caches[0].offset()) +
                             ", the draft's at " +
                             std::to_string(draft_caches[0].offset()) +
                             ", expected " + std::to_string(expected_offset));
  } else {
  }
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

DFlashDraft::DFlashDraft(DraftCheckpoint draft, int quantization_bits,
                         DraftPolicy policy)
    : mask_token_id_(draft.config.at("mask_token_id").get<int>()),
      network_(std::move(draft),
               [quantization_bits](const std::string &) {
                 return quantization_bits;
               }),
      policy_(policy) {}

mx::array DFlashDraft::BuildDraftLogitMask(
    const std::function<bool(int)> &should_mask_target_id) const {
  const mx::array &d2t = network_.checkpoint().Weight("d2t");
  const int draft_vocab_size = d2t.shape(0);
  const mx::array target_ids =
      mx::astype(mx::add(d2t, mx::arange(draft_vocab_size)), mx::int32);
  mx::eval(target_ids);
  const int32_t *target_id_data = target_ids.data<int32_t>();
  std::vector<float> mask(static_cast<size_t>(draft_vocab_size), 0.0f);
  for (int draft_id = 0; draft_id < draft_vocab_size; ++draft_id) {
    if (should_mask_target_id(static_cast<int>(target_id_data[draft_id]))) {
      mask[static_cast<size_t>(draft_id)] =
          -std::numeric_limits<float>::infinity();
    } else {
    }
  }
  const mx::array array(mask.data(), {draft_vocab_size}, mx::float32);
  mx::eval(array);
  return array;
}

mx::array DFlashDraft::ProposeBlocks(
    const Qwen3Decoder &target, const std::vector<int> &anchor_ids,
    const std::vector<std::vector<KVCache> *> &row_caches,
    const mx::array *draft_logit_bias) const {
  const int row_count = static_cast<int>(anchor_ids.size());
  std::vector<int> block_ids;
  for (const int anchor_id : anchor_ids) {
    block_ids.push_back(anchor_id);
    block_ids.insert(block_ids.end(), network_.block_size() - 1,
                     mask_token_id_);
  }
  mx::array logits = network_.BlockLogits(
      target.EmbedTokens(mx::array(
          block_ids.data(), {1, row_count * network_.block_size()}, mx::int32)),
      row_caches);
  if (draft_logit_bias != nullptr) {
    logits = mx::add(logits, mx::astype(*draft_logit_bias, logits.dtype()));
  } else {
  }
  const mx::array draft_ids = mx::argmax(logits, -1);
  // note (wilsonzheng0327): the draft predicts a reduced vocabulary; d2t
  // holds each draft id's offset to its target id.
  return mx::astype(
      mx::add(draft_ids,
              mx::take(network_.checkpoint().Weight("d2t"), draft_ids, 0)),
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
                                    const std::atomic<bool> &cancel,
                                    float repetition_penalty) const {
  std::vector<KVCache> caches = target.NewCaches();
  std::vector<KVCache> draft_caches = network_.NewCaches();
  return Decode(target, embeddings, {}, max_new_tokens, prefill_step_tokens,
                commit, cancel, caches, draft_caches, repetition_penalty);
}

mx::array DFlashDraft::Prefill(const Qwen3Decoder &target,
                               const mx::array &embeddings,
                               std::vector<KVCache> &caches,
                               std::vector<KVCache> &draft_caches) const {
  std::vector<mx::array> aux_hidden_states;
  const mx::array hidden = target.Forward(
      embeddings, caches, network_.aux_layers(), &aux_hidden_states);
  network_.AppendContext(aux_hidden_states, embeddings.shape(1), draft_caches);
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
    const std::function<void(size_t, const DraftStatistics &)> &on_finished,
    const mx::array *draft_logit_bias) const {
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
    const mx::array proposed_ids = ProposeBlocks(
        target, row_anchor_ids, row_draft_caches, draft_logit_bias);
    // The draft runs while the target's verify pass is built.
    mx::async_eval(proposed_ids);
    // As in Decode, each block is cut to the tokens its budget still allows.
    std::vector<int> verify_counts;
    std::vector<mx::array> verify_ids;
    for (int row = 0; row < row_count; ++row) {
      const size_t i = active[row];
      const int verify_count =
          std::min(network_.block_size(),
                   sequences[i].max_new_tokens - committed_token_counts[i]);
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
        verify_counts, row_caches, network_.aux_layers(), &aux_hidden_states);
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
          proposed_ids.data<int32_t>() + row * (network_.block_size() - 1);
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
    network_.AppendContext(aux_hidden_states, row_starts, context_token_counts,
                           context_caches);
    for (const size_t i : still_active) {
      CheckDraftAlignment(sequences[i].target.caches, sequences[i].draft_caches,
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
    std::vector<KVCache> &draft_caches, float repetition_penalty,
    int *accepted_guess_count, int *verified_guess_count,
    const DraftProposalHint *proposal_hint) const {
  if (accepted_guess_count != nullptr) {
    *accepted_guess_count = 0;
  } else {
  }
  const int entry_offset = caches[0].offset();
  std::vector<mx::array> aux_hidden_states;
  int processed = 0;
  while (prefill_step_tokens > 0 &&
         embeddings.shape(1) - processed > prefill_step_tokens) {
    if (cancel.load()) {
      throw GenerationCancelled();
    } else {
    }
    const mx::array hidden = target.Forward(
        mx::slice(embeddings, {0, processed, 0},
                  {1, processed + prefill_step_tokens, embeddings.shape(2)}),
        caches, network_.aux_layers(), &aux_hidden_states, &cancel);
    network_.AppendContext(aux_hidden_states, prefill_step_tokens,
                           draft_caches);
    std::vector<mx::array> evaluated = {hidden};
    for (const KVCache &cache : draft_caches) {
      const auto arrays = cache.Arrays();
      evaluated.insert(evaluated.end(), arrays.begin(), arrays.end());
    }
    mx::async_eval(evaluated);
    aux_hidden_states.clear();
    processed += prefill_step_tokens;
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
  RepetitionPenalty penalty(repetition_penalty, target.config().vocab_size);
  const auto check_alignment = [&]() {
    CheckDraftAlignment(caches, draft_caches,
                        entry_offset + embeddings.shape(1) +
                            committed_token_count - 1);
  };
  {
    GuessedPrefill prefill = target.PrefillWithGuesses(
        mx::slice(embeddings, {0, processed, 0}, embeddings.shape()),
        {guessed_ids.begin(), guessed_ids.begin() + prompt_guess_count}, caches,
        penalty, commit, network_.aux_layers(), &aux_hidden_states, &cancel);
    finished = prefill.finished;
    committed_token_count = prefill.accepted_guess_count;
    if (accepted_guess_count != nullptr) {
      *accepted_guess_count = committed_token_count;
    } else {
    }
    anchor_id = static_cast<int>(prefill.next_token.item<uint32_t>());
    network_.AppendContext(aux_hidden_states,
                           prompt_count + committed_token_count, draft_caches);
    committed_ids.assign(guessed_ids.begin(),
                         guessed_ids.begin() + committed_token_count);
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
    penalty.Record(mx::array({anchor_id}));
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
    DraftProposalOverride proposal_override;
    if (!from_guesses && proposal_hint != nullptr && proposal_hint->propose) {
      proposal_override = proposal_hint->propose(anchor_id, committed_ids);
    } else {
    }
    const int remaining_tokens = max_new_tokens - committed_token_count;
    const bool prepend_fills_budget =
        proposal_override.action == DraftProposalAction::kPrepend &&
        remaining_tokens <=
            1 + static_cast<int>(proposal_override.token_ids.size());
    mx::array proposed_ids = mx::array(0, mx::int32);
    int proposal_count = 0;
    if (from_guesses) {
      proposal_count = std::min(kGuessRoundTokens, guess_room);
      proposed_ids = mx::array(guessed_ids.data() + guess_cursor,
                               {proposal_count}, mx::int32);
    } else if ((proposal_override.action == DraftProposalAction::kReplace ||
                prepend_fills_budget) &&
               !proposal_override.token_ids.empty()) {
      proposal_count = static_cast<int>(proposal_override.token_ids.size());
      proposed_ids = mx::array(proposal_override.token_ids.data(),
                               {proposal_count}, mx::int32);
    } else {
      const mx::array *draft_bias =
          proposal_hint != nullptr ? proposal_hint->draft_logit_bias : nullptr;
      proposed_ids = mx::reshape(
          ProposeBlocks(target, {anchor_id}, {&draft_caches}, draft_bias),
          {network_.block_size() - 1});
      proposal_count = network_.block_size() - 1;
      if (proposal_override.action == DraftProposalAction::kPrepend &&
          !proposal_override.token_ids.empty()) {
        const int prefix_count =
            static_cast<int>(proposal_override.token_ids.size());
        proposed_ids =
            mx::concatenate({mx::array(proposal_override.token_ids.data(),
                                       {prefix_count}, mx::int32),
                             proposed_ids},
                            0);
        proposal_count += prefix_count;
      } else {
      }
      // The draft runs while the target's verify pass is built.
      mx::async_eval(proposed_ids);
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
        network_.aux_layers(), &aux_hidden_states);
    const mx::array predictions = mx::argmax(
        penalty.Apply(target.Logits(hidden),
                      mx::slice(proposed_ids, {0}, {verify_count - 1})),
        -1);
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
    penalty.Record(mx::slice(verify_ids, {1}, {accepted_count + 1}));
    penalty.Record(mx::array({anchor_id}));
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
    network_.AppendContext(aux_hidden_states, accepted_count + 1, draft_caches);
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
        max_new_tokens - committed_token_count <= kPlainProbeTokenCount) {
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
        caches, network_.aux_layers(), &probe_hidden_states.emplace_back());
    anchor_id = static_cast<int>(
        mx::argmax(penalty.Apply(target.LastLogits(warm_hidden)))
            .item<uint32_t>());
    finished = commit(anchor_id);
    ++committed_token_count;
    committed_ids.push_back(anchor_id);
    penalty.Record(mx::array({anchor_id}));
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
        caches, network_.aux_layers(), &probe_hidden_states.emplace_back());
    mx::array next_token =
        mx::argmax(penalty.Apply(target.LastLogits(probe_hidden)));
    mx::eval({next_token});
    int measured_token_count = 0;
    const auto probe_commit = [&](int token_id) {
      anchor_id = token_id;
      finished = commit(token_id);
      committed_ids.push_back(token_id);
      ++guess_cursor;
      ++measured_token_count;
      ++committed_token_count;
      return finished || measured_token_count == kPlainProbeTokenCount - 1;
    };
    const auto probe_started = std::chrono::steady_clock::now();
    target.DecodePlain(next_token, caches, penalty, probe_commit, cancel,
                       network_.aux_layers(), &probe_hidden_states);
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
      target.DecodePlain(next_token, caches, penalty, commit, cancel);
      break;
    } else {
      // note (ZaneZhang-67): plain queued the committed anchor's successor;
      // speculation needs that anchor uncached, and must not append its aux.
      for (KVCache &cache : caches) {
        cache.Trim(1);
      }
      probe_hidden_states.pop_back();
      for (const auto &captured : probe_hidden_states) {
        network_.AppendContext(captured, 1, draft_caches);
      }
      check_alignment();
    }
  }
  return statistics;
}

} // namespace omni_common
