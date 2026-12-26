// SPDX-License-Identifier: Apache-2.0
#include "cosyvoice3/cosyvoice3_dspark.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "common/generation.h"
#include "common/kv_cache.h"

namespace cosyvoice3 {

namespace mx = mlx::core;

struct LoadedDSparkDraft {
  // Its embedding and lm_head remapped onto the stage vocabulary.
  omni_common::DraftCheckpoint checkpoint;
  mx::Dtype draft_dtype = mx::bfloat16;
  mx::array unreachable_logits;
  mx::array markov_w1;
  mx::array markov_w2_transposed;
};

namespace {

// Remaps rows of src [draft_vocab_size, cols] into [total_vocab_size, cols]
// using gather_indices (0 -> zero row, k > 0 -> src row k - 1).
mx::array RemapRows(const mx::array &src, const mx::array &gather_indices) {
  const int cols = src.shape(1);
  const mx::array padded =
      mx::concatenate({mx::zeros({1, cols}, src.dtype()), src}, 0);
  return mx::take(padded, gather_indices, 0);
}

LoadedDSparkDraft CheckedDraft(const std::filesystem::path &directory,
                               const omni_common::Qwen3DecoderConfig &target,
                               int unified_speech_offset) {
  omni_common::DraftCheckpoint checkpoint =
      omni_common::ReadDraftCheckpoint(directory, target);
  const nlohmann::json &config = checkpoint.config;
  const std::string draft = "the draft at " + directory.string();
  const int hidden_size = target.hidden_size;
  const int mask_token_id = config.at("mask_token_id").get<int>();
  const int draft_vocab_size = config.at("draft_vocab_size").get<int>();
  const int markov_rank = config.at("markov_rank").get<int>();
  const int unified_vocab_size =
      config.at("transformer_layer_config").at("vocab_size").get<int>();
  const int total_vocab_size = kTotalSpeechVocabularySize;
  const int offset = unified_speech_offset;
  if (config.value("speculators_model_type", std::string()) != "dspark") {
    throw std::runtime_error(draft + " is not a speculators dspark checkpoint");
  } else if (config.value("markov_head_type", std::string()) != "vanilla") {
    throw std::runtime_error(
        draft + " must use the vanilla Markov head for Fun-CosyVoice3");
  } else if (mask_token_id != offset + total_vocab_size) {
    throw std::runtime_error(draft + " masks with token " +
                             std::to_string(mask_token_id) + ", expected " +
                             std::to_string(offset + total_vocab_size));
  } else if (unified_vocab_size <= mask_token_id) {
    throw std::runtime_error(draft + " has a vocabulary of " +
                             std::to_string(unified_vocab_size) +
                             ", without its mask token");
  } else if (markov_rank <= 0) {
    throw std::runtime_error(draft + " has non-positive markov_rank");
  } else {
  }
  checkpoint.RequireShape("embed_tokens.weight",
                          {unified_vocab_size, hidden_size});
  checkpoint.RequireShape("markov_head.markov_w1.weight",
                          {unified_vocab_size, markov_rank});
  checkpoint.RequireShape("markov_head.markov_w2.weight",
                          {draft_vocab_size, markov_rank});

  omni_common::WeightMap &weights = checkpoint.weights;
  // The confidence head and the target-to-draft map are unused.
  for (auto it = weights.begin(); it != weights.end();) {
    if (it->first == "t2d" || it->first.starts_with("confidence_head.")) {
      it = weights.erase(it);
    } else {
      ++it;
    }
  }
  const mx::array raw_embed = weights.at("embed_tokens.weight");
  const mx::array raw_markov_w1 = weights.at("markov_head.markov_w1.weight");
  const mx::Dtype draft_dtype = weights.at("fc.weight").dtype();
  const int stage_mask_id = total_vocab_size - 1;

  const mx::array d2t = mx::astype(weights.at("d2t"), mx::int64);
  mx::eval(d2t);
  const int64_t *d2t_values = d2t.data<int64_t>();
  std::vector<int32_t> gather_indices(static_cast<size_t>(total_vocab_size), 0);
  std::vector<float> unreachable_values(
      static_cast<size_t>(total_vocab_size),
      -std::numeric_limits<float>::infinity());
  int reachable_count = 0;
  for (int i = 0; i < draft_vocab_size; ++i) {
    const int64_t unified_id = d2t_values[i] + static_cast<int64_t>(i);
    const int64_t stage_id = unified_id - static_cast<int64_t>(offset);
    // note (wilsonzheng0327): stage_mask_id is reserved for the draft mask
    // token and never proposed.
    if (stage_id >= 0 && stage_id < stage_mask_id) {
      gather_indices[static_cast<size_t>(stage_id)] =
          static_cast<int32_t>(i + 1);
      unreachable_values[static_cast<size_t>(stage_id)] = 0.0f;
      ++reachable_count;
    } else {
    }
  }
  if (reachable_count == 0) {
    throw std::runtime_error(draft +
                             " maps no token into the speech vocabulary");
  } else {
  }

  const mx::array gather_array(gather_indices.data(), {total_vocab_size},
                               mx::int32);
  const mx::array stage_embed_base = mx::slice(
      raw_embed, {offset, 0}, {offset + total_vocab_size, hidden_size});
  const mx::array mask_embed_row = mx::slice(raw_embed, {mask_token_id, 0},
                                             {mask_token_id + 1, hidden_size});
  const mx::array remapped_embed =
      mx::slice_update(stage_embed_base, mask_embed_row, {stage_mask_id, 0},
                       {stage_mask_id + 1, hidden_size});
  const mx::array remapped_lm_head =
      RemapRows(weights.at("lm_head.weight"), gather_array);
  // Note (XXXXRT666): a slice shares its source's buffer, and astype to the
  // stored dtype keeps the slice, so the whole 158,720-row table (77.5 MiB)
  // would stay loaded; gathering the rows copies them.
  const mx::array remapped_markov_w1 = mx::astype(
      mx::take(raw_markov_w1,
               mx::arange(offset, offset + total_vocab_size, mx::int32), 0),
      draft_dtype);
  const mx::array remapped_markov_w2_t = mx::transpose(mx::astype(
      RemapRows(weights.at("markov_head.markov_w2.weight"), gather_array),
      draft_dtype));
  const mx::array unreachable_logits(unreachable_values.data(),
                                     {total_vocab_size}, mx::float32);
  mx::eval({remapped_embed, remapped_lm_head, remapped_markov_w1,
            remapped_markov_w2_t, unreachable_logits});

  weights.insert_or_assign("embed_tokens.weight", remapped_embed);
  weights.insert_or_assign("lm_head.weight", remapped_lm_head);
  weights.erase("d2t");
  weights.erase("markov_head.markov_w1.weight");
  weights.erase("markov_head.markov_w2.weight");

  return {std::move(checkpoint), draft_dtype, unreachable_logits,
          remapped_markov_w1, remapped_markov_w2_t};
}

} // namespace

CosyVoice3DSparkDraft::CosyVoice3DSparkDraft(
    const omni_common::DraftOptions &options,
    const omni_common::Qwen3DecoderConfig &target, int unified_speech_offset)
    : CosyVoice3DSparkDraft(
          CheckedDraft(options.directory, target, unified_speech_offset),
          options.quantization_bits, options.policy) {}

CosyVoice3DSparkDraft::CosyVoice3DSparkDraft(LoadedDSparkDraft draft,
                                             int quantization_bits,
                                             omni_common::DraftPolicy policy)
    : network_(std::move(draft.checkpoint),
               [quantization_bits](const std::string &name) {
                 return name == "embed_tokens.weight" ? 0 : quantization_bits;
               }),
      draft_dtype_(draft.draft_dtype),
      unreachable_logits_(std::move(draft.unreachable_logits)),
      markov_w1_(std::move(draft.markov_w1)),
      markov_w2_transposed_(std::move(draft.markov_w2_transposed)),
      policy_(policy) {}

// The target's hidden states are cast to the draft's dtype, as it was
// trained on them.
void CosyVoice3DSparkDraft::AppendContext(
    const std::vector<mx::array> &aux_hidden_states, int token_count,
    std::vector<omni_common::KVCache> &draft_caches) const {
  std::vector<mx::array> cast_hidden_states;
  for (const mx::array &hidden_states : aux_hidden_states) {
    cast_hidden_states.push_back(mx::astype(hidden_states, draft_dtype_));
  }
  network_.AppendContext(cast_hidden_states, token_count, draft_caches);
}

std::pair<mx::array, mx::array> CosyVoice3DSparkDraft::ProposeBlock(
    int anchor_id, int proposal_count, const mx::array &seen,
    int committed_count, const SamplingOptions &options, int min_tokens,
    mx::array &random_key,
    std::vector<omni_common::KVCache> &draft_caches) const {
  const int total_vocab_size = kTotalSpeechVocabularySize;
  const int block_size = network_.block_size();
  // note (wilsonzheng0327): the mask row needs an id inside the stage
  // vocabulary; the last control id stops a request, so it is never an anchor
  // or a proposal.
  std::vector<int> block_ids(static_cast<size_t>(block_size),
                             total_vocab_size - 1);
  block_ids[0] = anchor_id;
  const mx::array block_logits = network_.BlockLogits(
      network_.checkpoint().Embed(
          mx::array(block_ids.data(), {1, block_size}, mx::int32),
          "embed_tokens"),
      {&draft_caches});
  const mx::array base_logits = mx::add(
      mx::astype(mx::reshape(mx::slice(block_logits, {0, 0, 0},
                                       {1, proposal_count, total_vocab_size}),
                             {proposal_count, total_vocab_size}),
                 mx::float32),
      unreachable_logits_);

  const bool greedy =
      options.temperature < kGreedyTemperature || options.top_k == 1;
  const mx::array vocabulary = mx::arange(total_vocab_size, mx::int32);
  const mx::array is_control =
      mx::greater_equal(vocabulary, mx::array(kSpeechTokenSize));
  const mx::array negative_infinity =
      mx::array(-std::numeric_limits<float>::infinity());
  const mx::array zero = mx::array(0.0f);
  const mx::array penalty = mx::array(options.repetition_penalty);
  const mx::array temperature(options.temperature);

  mx::array seen_mask = seen;

  mx::array previous = mx::array(anchor_id, mx::int32);
  std::vector<mx::array> proposed_steps;
  std::vector<mx::array> shaped_steps;
  proposed_steps.reserve(static_cast<size_t>(proposal_count));
  shaped_steps.reserve(static_cast<size_t>(proposal_count));

  for (int step = 0; step < proposal_count; ++step) {
    const mx::array markov_bias = mx::astype(
        mx::matmul(mx::take(markov_w1_, previous, 0), markov_w2_transposed_),
        mx::float32);
    mx::array row = mx::add(mx::reshape(mx::slice(base_logits, {step, 0},
                                                  {step + 1, total_vocab_size}),
                                        {total_vocab_size}),
                            markov_bias);
    if (committed_count + step < min_tokens) {
      row = mx::where(is_control, negative_infinity, row);
    } else {
    }
    if (options.repetition_penalty != 1.0f) {
      row =
          mx::where(seen_mask,
                    mx::where(mx::greater(row, zero), mx::divide(row, penalty),
                              mx::multiply(row, penalty)),
                    row);
    } else {
    }
    shaped_steps.push_back(row);
    if (greedy) {
      previous = mx::astype(mx::argmax(row, -1), mx::int32);
    } else {
      const auto [carried, drawn] = mx::random::split(random_key);
      random_key = carried;
      // Centered as in the plain sampler; the verifier divides the same way.
      const mx::array scores = mx::divide(row, temperature);
      previous =
          mx::astype(mx::random::categorical(
                         mx::subtract(scores, mx::max(scores)), -1, drawn),
                     mx::int32);
    }
    proposed_steps.push_back(mx::reshape(previous, {1}));
    if (step + 1 < proposal_count && options.repetition_penalty != 1.0f) {
      seen_mask = mx::logical_or(seen_mask, mx::equal(vocabulary, previous));
    } else {
    }
  }
  return {mx::concatenate(proposed_steps, 0), mx::stack(shaped_steps, 0)};
}

} // namespace cosyvoice3
