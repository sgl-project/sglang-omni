// SPDX-License-Identifier: Apache-2.0
#include "cosyvoice3/cosyvoice3_dspark.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "common/draft_backoff.h"
#include "common/generation.h"
#include "common/kv_cache.h"

namespace cosyvoice3 {

namespace mx = mlx::core;

struct LoadedDSparkDraft {
  nlohmann::json config;
  omni_common::WeightMap weights;
  mx::Dtype draft_dtype = mx::bfloat16;
  mx::array unreachable_logits;
  mx::array markov_w1;
  mx::array markov_w2_transposed;
};

namespace {

void CheckContextLimit(const std::vector<omni_common::KVCache> &caches,
                       int token_count, int max_position_embeddings) {
  const int offset = caches.empty() ? 0 : caches.front().offset();
  if (token_count <= 0 || token_count > max_position_embeddings - offset) {
    throw std::invalid_argument("CosyVoice3 input exceeds the " +
                                std::to_string(max_position_embeddings) +
                                "-token context");
  } else {
  }
}

void PushRecentToken(std::vector<int> &recent_tokens, int token_id) {
  if (recent_tokens.empty()) {
    return;
  } else {
  }
  std::rotate(recent_tokens.begin(), recent_tokens.begin() + 1,
              recent_tokens.end());
  recent_tokens.back() = token_id;
}

int ArgmaxShapedLogits(const float *raw_logits, int speech_token_size,
                       int total_vocab_size, const std::vector<uint8_t> &seen,
                       bool stop_suppressed, float repetition_penalty) {
  int best_id = 0;
  float best_value = -std::numeric_limits<float>::infinity();
  for (int token = 0; token < total_vocab_size; ++token) {
    float value = raw_logits[token];
    if (stop_suppressed && token >= speech_token_size) {
      value = -std::numeric_limits<float>::infinity();
    } else {
    }
    if (repetition_penalty != 1.0f && seen[static_cast<size_t>(token)]) {
      value = value > 0.0f ? (value / repetition_penalty)
                           : (value * repetition_penalty);
    } else {
    }
    if (value > best_value) {
      best_value = value;
      best_id = token;
    } else {
    }
  }
  return best_id;
}

std::vector<double> SoftmaxScaled(const float *logits, int total_vocab_size,
                                  float temperature) {
  std::vector<double> probs(static_cast<size_t>(total_vocab_size), 0.0);
  double max_scaled = -std::numeric_limits<double>::infinity();
  const double inv_temp = 1.0 / static_cast<double>(temperature);
  for (int v = 0; v < total_vocab_size; ++v) {
    const double scaled = static_cast<double>(logits[v]) * inv_temp;
    probs[static_cast<size_t>(v)] = scaled;
    if (scaled > max_scaled) {
      max_scaled = scaled;
    } else {
    }
  }
  if (!std::isfinite(max_scaled)) {
    std::fill(probs.begin(), probs.end(),
              1.0 / static_cast<double>(total_vocab_size));
    return probs;
  } else {
  }
  double sum = 0.0;
  for (int v = 0; v < total_vocab_size; ++v) {
    const double val = probs[static_cast<size_t>(v)];
    const double exp_val =
        std::isfinite(val) ? std::exp(val - max_scaled) : 0.0;
    probs[static_cast<size_t>(v)] = exp_val;
    sum += exp_val;
  }
  if (sum > 0.0) {
    const double inv_sum = 1.0 / sum;
    for (double &p : probs) {
      p *= inv_sum;
    }
  } else {
    std::fill(probs.begin(), probs.end(),
              1.0 / static_cast<double>(total_vocab_size));
  }
  return probs;
}

int SampleDiscrete(const std::vector<double> &weights, std::mt19937_64 &rng) {
  double total = 0.0;
  for (double w : weights) {
    if (w > 0.0) {
      total += w;
    } else {
    }
  }
  if (!(total > 0.0)) {
    return 0;
  } else {
  }
  std::uniform_real_distribution<double> uniform(0.0, total);
  const double target = uniform(rng);
  double running = 0.0;
  int last_positive = 0;
  for (int v = 0; v < static_cast<int>(weights.size()); ++v) {
    const double w = weights[static_cast<size_t>(v)];
    if (w > 0.0) {
      last_positive = v;
      running += w;
      if (running >= target) {
        return v;
      } else {
      }
    } else {
    }
  }
  return last_positive;
}

// Remaps rows of src [draft_vocab_size, cols] into [total_vocab_size, cols]
// using gather_indices (0 -> zero row, k > 0 -> src row k - 1).
mx::array RemapRows(const mx::array &src, const mx::array &gather_indices) {
  const int cols = src.shape(1);
  const mx::array padded =
      mx::concatenate({mx::zeros({1, cols}, src.dtype()), src}, 0);
  return mx::take(padded, gather_indices, 0);
}

LoadedDSparkDraft CheckedDraft(const std::filesystem::path &directory,
                               const DSparkTargetSpec &target_spec) {
  const std::string draft = "the draft at " + directory.string();
  nlohmann::json config = omni_common::ReadJson(directory / "config.json");
  if (config.value("speculators_model_type", std::string()) != "dspark") {
    throw std::runtime_error(draft + " is not a speculators dspark checkpoint");
  } else if (config.value("markov_head_type", std::string()) != "vanilla") {
    throw std::runtime_error(
        draft + " must use the vanilla Markov head for Fun-CosyVoice3");
  } else {
  }

  const omni_common::SpeculatorsDraftConfig validated =
      omni_common::ValidateSpeculatorsDraftConfig(
          config, draft, target_spec.hidden_size,
          target_spec.num_hidden_layers);
  const int markov_rank = config.at("markov_rank").get<int>();
  const int expected_unified_mask_id =
      target_spec.unified_speech_offset + target_spec.total_vocab_size;
  if (validated.mask_token_id != expected_unified_mask_id) {
    throw std::runtime_error(
        draft + " masks with token " + std::to_string(validated.mask_token_id) +
        ", expected " + std::to_string(expected_unified_mask_id));
  } else if (markov_rank <= 0) {
    throw std::runtime_error(draft + " has non-positive markov_rank");
  } else {
  }

  omni_common::WeightMap raw_weights = omni_common::LoadSafetensors(directory);
  omni_common::WeightMap weights;
  for (auto &[raw_name, tensor] : raw_weights) {
    std::string name = raw_name;
    if (name.starts_with("model.")) {
      name.erase(0, 6);
    } else {
    }
    if (name == "t2d" || name.starts_with("confidence_head.")) {
      continue;
    } else {
    }
    weights.insert_or_assign(std::move(name), std::move(tensor));
  }

  omni_common::ExpectDraftWeightShape(
      weights, draft, "fc.weight",
      {validated.hidden_size,
       static_cast<int>(validated.aux_layers.size()) * validated.hidden_size});
  omni_common::ExpectDraftWeightShape(weights, draft, "hidden_norm.weight",
                                      {validated.hidden_size});
  omni_common::ExpectDraftWeightShape(weights, draft, "norm.weight",
                                      {validated.hidden_size});
  omni_common::ExpectDraftWeightShape(
      weights, draft, "lm_head.weight",
      {validated.draft_vocab_size, validated.hidden_size});
  omni_common::ExpectDraftWeightShape(weights, draft, "d2t",
                                      {validated.draft_vocab_size});
  omni_common::ExpectDraftWeightShape(
      weights, draft, "markov_head.markov_w2.weight",
      {validated.draft_vocab_size, markov_rank});

  const auto require_weight =
      [&](const std::string &name) -> const mx::array & {
    const auto found = weights.find(name);
    if (found == weights.end()) {
      throw std::runtime_error(draft + " lacks " + name);
    } else {
      return found->second;
    }
  };
  const mx::array &raw_embed = require_weight("embed_tokens.weight");
  const mx::array &raw_markov_w1 =
      require_weight("markov_head.markov_w1.weight");
  if (raw_embed.ndim() != 2 || raw_embed.shape(1) != validated.hidden_size ||
      raw_embed.shape(0) <= validated.mask_token_id) {
    throw std::runtime_error(draft + " has incompatible embed_tokens.weight " +
                             omni_common::ShapeText(raw_embed.shape()));
  } else if (raw_markov_w1.ndim() != 2 ||
             raw_markov_w1.shape(1) != markov_rank ||
             raw_markov_w1.shape(0) < expected_unified_mask_id) {
    throw std::runtime_error(draft +
                             " has incompatible markov_head.markov_w1.weight " +
                             omni_common::ShapeText(raw_markov_w1.shape()));
  } else {
  }

  const mx::Dtype draft_dtype = weights.at("fc.weight").dtype();
  const int total_vocab_size = target_spec.total_vocab_size;
  const int stage_mask_id = total_vocab_size - 1;
  const int offset = target_spec.unified_speech_offset;

  const mx::array d2t = mx::astype(weights.at("d2t"), mx::int64);
  mx::eval(d2t);
  const int64_t *d2t_values = d2t.data<int64_t>();
  std::vector<int32_t> gather_indices(static_cast<size_t>(total_vocab_size), 0);
  std::vector<float> unreachable_values(
      static_cast<size_t>(total_vocab_size),
      -std::numeric_limits<float>::infinity());
  int reachable_count = 0;
  for (int i = 0; i < validated.draft_vocab_size; ++i) {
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
  const mx::array stage_embed_base =
      mx::slice(raw_embed, {offset, 0},
                {offset + total_vocab_size, validated.hidden_size});
  const mx::array mask_embed_row =
      mx::slice(raw_embed, {validated.mask_token_id, 0},
                {validated.mask_token_id + 1, validated.hidden_size});
  const mx::array remapped_embed =
      mx::slice_update(stage_embed_base, mask_embed_row, {stage_mask_id, 0},
                       {stage_mask_id + 1, validated.hidden_size});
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

  return {std::move(config),  std::move(weights), draft_dtype,
          unreachable_logits, remapped_markov_w1, remapped_markov_w2_t};
}

} // namespace

std::vector<double> ComputeTargetProbabilities(
    const float *raw_logits, int speech_token_size, int total_vocab_size,
    const std::vector<uint8_t> &seen, bool stop_suppressed,
    float repetition_penalty, float temperature, int top_k, float top_p,
    const std::vector<int> &recent_tokens) {
  std::vector<double> scaled(static_cast<size_t>(total_vocab_size));
  double max_scaled = -std::numeric_limits<double>::infinity();
  const double inv_temp = 1.0 / static_cast<double>(temperature);
  for (int v = 0; v < total_vocab_size; ++v) {
    float val = raw_logits[v];
    if (stop_suppressed && v >= speech_token_size) {
      val = -std::numeric_limits<float>::infinity();
    } else {
    }
    if (repetition_penalty != 1.0f && seen[static_cast<size_t>(v)]) {
      val =
          val > 0.0f ? (val / repetition_penalty) : (val * repetition_penalty);
    } else {
    }
    const double s = static_cast<double>(val) * inv_temp;
    scaled[static_cast<size_t>(v)] = s;
    if (s > max_scaled) {
      max_scaled = s;
    } else {
    }
  }

  std::vector<double> tempered(static_cast<size_t>(total_vocab_size), 0.0);
  double sum_exp = 0.0;
  for (int v = 0; v < total_vocab_size; ++v) {
    const double s = scaled[static_cast<size_t>(v)];
    const double e = std::isfinite(s) ? std::exp(s - max_scaled) : 0.0;
    tempered[static_cast<size_t>(v)] = e;
    sum_exp += e;
  }
  const double inv_sum_exp = sum_exp > 0.0 ? (1.0 / sum_exp) : 0.0;
  for (double &p : tempered) {
    p *= inv_sum_exp;
  }

  std::vector<int> order(static_cast<size_t>(total_vocab_size));
  std::iota(order.begin(), order.end(), 0);
  const int sort_limit =
      (top_k > 0 && top_k < total_vocab_size) ? top_k : total_vocab_size;
  const auto compare_desc = [&](int a, int b) {
    const double sa = scaled[static_cast<size_t>(a)];
    const double sb = scaled[static_cast<size_t>(b)];
    if (sa != sb) {
      return sa > sb;
    } else {
      return a < b;
    }
  };
  if (sort_limit < total_vocab_size) {
    std::partial_sort(order.begin(), order.begin() + sort_limit, order.end(),
                      compare_desc);
  } else {
    std::sort(order.begin(), order.end(), compare_desc);
  }

  std::vector<double> nucleus(static_cast<size_t>(total_vocab_size), 0.0);
  double cumulative = 0.0;
  double kept_sum = 0.0;
  for (int rank = 0; rank < sort_limit; ++rank) {
    const int id = order[static_cast<size_t>(rank)];
    const double p = tempered[static_cast<size_t>(id)];
    if (cumulative <= static_cast<double>(top_p)) {
      nucleus[static_cast<size_t>(id)] = p;
      kept_sum += p;
    } else {
      break;
    }
    cumulative += p;
  }
  if (kept_sum > 0.0) {
    const double inv_kept = 1.0 / kept_sum;
    for (int rank = 0; rank < sort_limit; ++rank) {
      const int id = order[static_cast<size_t>(rank)];
      nucleus[static_cast<size_t>(id)] *= inv_kept;
    }
  } else {
    nucleus[static_cast<size_t>(order[0])] = 1.0;
  }

  // Distinct speech ids inside the repetition-aware redraw window.
  std::vector<int> window_ids;
  window_ids.reserve(recent_tokens.size());
  for (const int id : recent_tokens) {
    if (id >= 0 && id < speech_token_size &&
        std::find(window_ids.begin(), window_ids.end(), id) ==
            window_ids.end()) {
      window_ids.push_back(id);
    } else {
    }
  }
  if (window_ids.empty()) {
    return nucleus;
  } else {
  }

  // Clear direct nucleus mass on every window token before accumulating
  // per-candidate redraws so one candidate's redraw onto another window token
  // is preserved.
  std::vector<double> redrawn = nucleus;
  for (const int id : window_ids) {
    redrawn[static_cast<size_t>(id)] = 0.0;
  }
  // Recenter each excluded-token redraw independently in log space so low
  // positive temperatures neither underflow alternative logits before
  // exclusion nor overflow division by a tiny remaining probability mass.
  for (const int excluded_id : window_ids) {
    const double candidate_mass = nucleus[static_cast<size_t>(excluded_id)];
    if (!(candidate_mass > 0.0)) {
      continue;
    } else {
    }
    double max_other = -std::numeric_limits<double>::infinity();
    for (int v = 0; v < total_vocab_size; ++v) {
      if (v != excluded_id && scaled[static_cast<size_t>(v)] > max_other) {
        max_other = scaled[static_cast<size_t>(v)];
      } else {
      }
    }
    if (!std::isfinite(max_other)) {
      redrawn[static_cast<size_t>(excluded_id)] += candidate_mass;
      continue;
    } else {
    }
    double sum_other = 0.0;
    for (int v = 0; v < total_vocab_size; ++v) {
      if (v != excluded_id && std::isfinite(scaled[static_cast<size_t>(v)])) {
        sum_other += std::exp(scaled[static_cast<size_t>(v)] - max_other);
      } else {
      }
    }
    const double weight = candidate_mass / sum_other;
    for (int v = 0; v < total_vocab_size; ++v) {
      if (v != excluded_id && std::isfinite(scaled[static_cast<size_t>(v)])) {
        redrawn[static_cast<size_t>(v)] +=
            weight * std::exp(scaled[static_cast<size_t>(v)] - max_other);
      } else {
      }
    }
  }
  return redrawn;
}

BlockVerification VerifyDraftBlock(
    const float *target_logits, const float *shaped_draft_logits,
    const int32_t *proposed_ids, int verify_count, int speech_token_size,
    int total_vocab_size, const std::vector<uint8_t> &seen,
    const std::vector<int> &recent_tokens, int committed_token_count,
    const DSparkSamplingConfig &sampling, float greedy_temperature,
    std::mt19937_64 &rng) {
  std::vector<uint8_t> local_seen = seen;
  std::vector<int> local_recent = recent_tokens;
  const bool greedy =
      sampling.temperature < greedy_temperature || sampling.top_k == 1;
  BlockVerification result;

  if (greedy) {
    for (int j = 0; j < verify_count - 1; ++j) {
      const bool stop_suppressed =
          (committed_token_count + j) < sampling.min_tokens;
      const int target_token = ArgmaxShapedLogits(
          target_logits + static_cast<size_t>(j) * total_vocab_size,
          speech_token_size, total_vocab_size, local_seen, stop_suppressed,
          sampling.repetition_penalty);
      if (proposed_ids[j] == target_token) {
        ++result.accepted_count;
        local_seen[static_cast<size_t>(target_token)] = 1;
        PushRecentToken(local_recent, target_token);
        if (target_token >= speech_token_size) {
          result.stopped_on_accepted = true;
          return result;
        } else {
        }
      } else {
        result.bonus_token = target_token;
        return result;
      }
    }
    const bool bonus_suppressed =
        (committed_token_count + verify_count - 1) < sampling.min_tokens;
    result.bonus_token = ArgmaxShapedLogits(
        target_logits +
            static_cast<size_t>(verify_count - 1) * total_vocab_size,
        speech_token_size, total_vocab_size, local_seen, bonus_suppressed,
        sampling.repetition_penalty);
    return result;
  } else {
  }

  std::uniform_real_distribution<double> uniform(0.0, 1.0);
  for (int j = 0; j < verify_count - 1; ++j) {
    const bool stop_suppressed =
        (committed_token_count + j) < sampling.min_tokens;
    const std::vector<double> target_probs = ComputeTargetProbabilities(
        target_logits + static_cast<size_t>(j) * total_vocab_size,
        speech_token_size, total_vocab_size, local_seen, stop_suppressed,
        sampling.repetition_penalty, sampling.temperature, sampling.top_k,
        sampling.top_p, local_recent);
    const std::vector<double> draft_probs = SoftmaxScaled(
        shaped_draft_logits + static_cast<size_t>(j) * total_vocab_size,
        total_vocab_size, sampling.temperature);
    const int proposed = proposed_ids[j];
    const double u = uniform(rng);
    const bool accepted = proposed >= 0 && proposed < total_vocab_size &&
                          u * draft_probs[static_cast<size_t>(proposed)] <
                              target_probs[static_cast<size_t>(proposed)];
    if (accepted) {
      ++result.accepted_count;
      local_seen[static_cast<size_t>(proposed)] = 1;
      PushRecentToken(local_recent, proposed);
      if (proposed >= speech_token_size) {
        result.stopped_on_accepted = true;
        return result;
      } else {
      }
    } else {
      std::vector<double> residual(static_cast<size_t>(total_vocab_size), 0.0);
      double residual_sum = 0.0;
      for (int v = 0; v < total_vocab_size; ++v) {
        const double diff = target_probs[static_cast<size_t>(v)] -
                            draft_probs[static_cast<size_t>(v)];
        if (diff > 0.0) {
          residual[static_cast<size_t>(v)] = diff;
          residual_sum += diff;
        } else {
        }
      }
      result.bonus_token =
          SampleDiscrete(residual_sum > 0.0 ? residual : target_probs, rng);
      return result;
    }
  }
  const bool bonus_suppressed =
      (committed_token_count + verify_count - 1) < sampling.min_tokens;
  const std::vector<double> bonus_probs = ComputeTargetProbabilities(
      target_logits + static_cast<size_t>(verify_count - 1) * total_vocab_size,
      speech_token_size, total_vocab_size, local_seen, bonus_suppressed,
      sampling.repetition_penalty, sampling.temperature, sampling.top_k,
      sampling.top_p, local_recent);
  result.bonus_token = SampleDiscrete(bonus_probs, rng);
  return result;
}

CosyVoice3DSparkDraft::CosyVoice3DSparkDraft(
    const omni_common::DraftOptions &options,
    const DSparkTargetSpec &target_spec)
    : CosyVoice3DSparkDraft(CheckedDraft(options.directory, target_spec),
                            options.quantization_bits, options.policy,
                            target_spec) {}

CosyVoice3DSparkDraft::CosyVoice3DSparkDraft(
    LoadedDSparkDraft draft, int quantization_bits,
    omni_common::DraftPolicy policy, const DSparkTargetSpec &target_spec)
    : checkpoint_(omni_common::QuantizedCheckpoint(
          std::move(draft.weights), nlohmann::json::object(),
          omni_common::kDraftQuantizationGroupSize,
          [quantization_bits](const std::string &name) {
            return name == "embed_tokens.weight" ? 0 : quantization_bits;
          })),
      decoder_(checkpoint_, "",
               omni_common::Qwen3DecoderConfig::FromJson(
                   draft.config.at("transformer_layer_config"))),
      target_spec_(target_spec),
      aux_layers_(draft.config.at("aux_hidden_state_layer_ids")
                      .get<std::vector<int>>()),
      block_size_(draft.config.at("block_size").get<int>()),
      stage_mask_token_id_(target_spec.total_vocab_size - 1),
      draft_dtype_(draft.draft_dtype),
      unreachable_logits_(std::move(draft.unreachable_logits)),
      markov_w1_(std::move(draft.markov_w1)),
      markov_w2_transposed_(std::move(draft.markov_w2_transposed)),
      policy_(policy) {}

std::pair<mx::array, mx::array> CosyVoice3DSparkDraft::ProposeBlock(
    int anchor_id, int proposal_count, const std::vector<uint8_t> &seen,
    int committed_token_count, const DSparkSamplingConfig &sampling,
    mx::array &draft_random_key,
    std::vector<omni_common::KVCache> &draft_caches) const {
  const int total_vocab_size = target_spec_.total_vocab_size;
  std::vector<int> block_ids(static_cast<size_t>(block_size_),
                             stage_mask_token_id_);
  block_ids[0] = anchor_id;
  const mx::array block_embeddings = checkpoint_.Embed(
      mx::array(block_ids.data(), {1, block_size_}, mx::int32), "embed_tokens");
  const mx::array block_logits = omni_common::DraftBlockLogits(
      checkpoint_, decoder_, block_embeddings, block_size_, proposal_count,
      {&draft_caches});
  const mx::array base_logits =
      mx::add(mx::reshape(mx::astype(block_logits, mx::float32),
                          {proposal_count, total_vocab_size}),
              unreachable_logits_);

  const bool greedy = sampling.temperature < target_spec_.greedy_temperature ||
                      sampling.top_k == 1;
  const mx::array vocabulary = mx::arange(total_vocab_size, mx::int32);
  const mx::array is_control =
      mx::greater_equal(vocabulary, mx::array(target_spec_.speech_token_size));
  const mx::array negative_infinity =
      mx::array(-std::numeric_limits<float>::infinity());
  const mx::array zero = mx::array(0.0f);
  const mx::array penalty = mx::array(sampling.repetition_penalty);
  const mx::array inv_temperature =
      mx::array(greedy ? 1.0f : (1.0f / sampling.temperature));

  mx::array seen_mask = mx::astype(
      mx::array(seen.data(), {total_vocab_size}, mx::uint8), mx::bool_);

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
    if (committed_token_count + step < sampling.min_tokens) {
      row = mx::where(is_control, negative_infinity, row);
    } else {
    }
    if (sampling.repetition_penalty != 1.0f) {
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
      const auto [carried, drawn] = mx::random::split(draft_random_key);
      draft_random_key = carried;
      previous = mx::astype(mx::random::categorical(
                                mx::multiply(row, inv_temperature), -1, drawn),
                            mx::int32);
    }
    proposed_steps.push_back(mx::reshape(previous, {1}));
    if (step + 1 < proposal_count && sampling.repetition_penalty != 1.0f) {
      seen_mask = mx::logical_or(seen_mask, mx::equal(vocabulary, previous));
    } else {
    }
  }
  return {mx::concatenate(proposed_steps, 0), mx::stack(shaped_steps, 0)};
}

DSparkDecodeResult CosyVoice3DSparkDraft::Decode(
    const omni_common::Qwen3Decoder &target_decoder,
    const omni_common::Checkpoint &target_checkpoint,
    const mx::array &prompt_embeddings, const DSparkSamplingConfig &sampling,
    const std::atomic<bool> &cancel, const std::function<void(int)> &on_token,
    std::vector<omni_common::KVCache> *out_target_caches,
    std::vector<omni_common::KVCache> *out_draft_caches) const {
  if (cancel.load()) {
    throw omni_common::GenerationCancelled();
  } else {
  }
  const int total_vocab_size = target_spec_.total_vocab_size;
  const int speech_token_size = target_spec_.speech_token_size;
  const int max_position_embeddings = target_spec_.max_position_embeddings;
  const bool greedy = sampling.temperature < target_spec_.greedy_temperature ||
                      sampling.top_k == 1;

  DSparkDecodeResult result;
  result.finish_reason = omni_common::FinishReason::kLength;
  if (sampling.max_tokens <= 0) {
    return result;
  } else {
  }

  std::vector<omni_common::KVCache> caches = target_decoder.NewCaches();
  std::vector<omni_common::KVCache> draft_caches = decoder_.NewCaches();
  const int prompt_length = prompt_embeddings.shape(1);
  CheckContextLimit(caches, prompt_length, max_position_embeddings);

  std::vector<uint8_t> seen(static_cast<size_t>(total_vocab_size), 0);
  std::vector<int> recent(target_spec_.repetition_window, -1);
  // Separate RNG streams for draft proposal (MLX) and target verification
  // (host).
  mx::array draft_random_key =
      mx::random::key(sampling.seed ^ 0x9e3779b97f4a7c15ULL);
  std::mt19937_64 verify_rng(sampling.seed);

  const auto target_logits_of = [&](const mx::array &hidden_states) {
    const mx::array normed = target_checkpoint.RmsNorm(
        hidden_states, "model.norm", target_spec_.rms_norm_eps);
    const mx::array logits = target_checkpoint.Linear(normed, "llm_decoder");
    return mx::reshape(mx::astype(logits, mx::float32),
                       {hidden_states.shape(1), total_vocab_size});
  };

  const auto sample_single_row = [&](const float *row_logits,
                                     int generated_count) {
    const bool stop_suppressed = generated_count < sampling.min_tokens;
    if (greedy) {
      return ArgmaxShapedLogits(row_logits, speech_token_size, total_vocab_size,
                                seen, stop_suppressed,
                                sampling.repetition_penalty);
    } else {
      const std::vector<double> probs = ComputeTargetProbabilities(
          row_logits, speech_token_size, total_vocab_size, seen,
          stop_suppressed, sampling.repetition_penalty, sampling.temperature,
          sampling.top_k, sampling.top_p, recent);
      return SampleDiscrete(probs, verify_rng);
    }
  };

  // Prefill prompt and capture aux hidden states for the draft context.
  std::vector<mx::array> aux_hidden_states;
  const mx::array prompt_hidden = target_decoder.Forward(
      prompt_embeddings, caches, aux_layers_, &aux_hidden_states, &cancel);
  omni_common::AppendDraftContext(checkpoint_, decoder_, aux_hidden_states,
                                  prompt_length, draft_caches, draft_dtype_);
  const mx::array first_logits =
      target_logits_of(mx::slice(prompt_hidden, {0, prompt_length - 1, 0},
                                 {1, prompt_length, prompt_hidden.shape(2)}));
  std::vector<mx::array> prefill_eval = {first_logits};
  for (const omni_common::KVCache &cache : draft_caches) {
    const auto arrays = cache.Arrays();
    prefill_eval.insert(prefill_eval.end(), arrays.begin(), arrays.end());
  }
  mx::eval(prefill_eval);

  int anchor_id = sample_single_row(first_logits.data<float>(), 0);
  int committed_token_count = 0;
  bool finished = false;
  const auto commit_token = [&](int token_id) {
    ++committed_token_count;
    seen[static_cast<size_t>(token_id)] = 1;
    PushRecentToken(recent, token_id);
    if (token_id >= speech_token_size) {
      result.finish_reason = omni_common::FinishReason::kStop;
      finished = true;
    } else {
      result.speech_tokens.push_back(token_id);
      on_token(token_id);
      if (committed_token_count >= sampling.max_tokens) {
        finished = true;
      } else {
      }
    }
  };

  commit_token(anchor_id);
  if (!finished) {
    omni_common::CheckDraftCacheAlignment(
        caches, draft_caches, prompt_length + committed_token_count - 1);
  } else {
  }

  omni_common::DraftBackoff backoff(plain_seconds_per_token_);
  while (!finished) {
    if (cancel.load()) {
      throw omni_common::GenerationCancelled();
    } else {
    }
    const auto round_started = std::chrono::steady_clock::now();
    // Enforce the same context limit as plain decoding: fail once the cache is
    // full, and clamp speculative lookahead so a proposal never trips the limit
    // before a committed token would.
    CheckContextLimit(caches, 1, max_position_embeddings);
    const int context_room = max_position_embeddings - caches.front().offset();
    const int remaining_budget = sampling.max_tokens - committed_token_count;
    const int verify_count =
        std::min({block_size_, remaining_budget, context_room});
    const int proposal_count = verify_count - 1;

    mx::array verify_ids = mx::array(&anchor_id, {1}, mx::int32);
    std::optional<mx::array> proposed_ids;
    std::optional<mx::array> shaped_draft_logits;
    if (proposal_count > 0) {
      auto [ids, logits] =
          ProposeBlock(anchor_id, proposal_count, seen, committed_token_count,
                       sampling, draft_random_key, draft_caches);
      proposed_ids = std::move(ids);
      shaped_draft_logits = std::move(logits);
      mx::async_eval({*proposed_ids, *shaped_draft_logits});
      verify_ids = mx::concatenate({verify_ids, *proposed_ids}, 0);
    } else {
    }

    aux_hidden_states.clear();
    const mx::array verify_hidden = target_decoder.Forward(
        target_checkpoint.Embed(mx::reshape(verify_ids, {1, verify_count}),
                                "speech_embedding"),
        caches, aux_layers_, &aux_hidden_states, &cancel);
    const mx::array target_logits = target_logits_of(verify_hidden);
    if (proposal_count > 0) {
      mx::eval({*proposed_ids, *shaped_draft_logits, target_logits});
    } else {
      mx::eval(target_logits);
    }

    const int32_t *proposed_data =
        proposal_count > 0 ? proposed_ids->data<int32_t>() : nullptr;
    const float *draft_logits_data =
        proposal_count > 0 ? shaped_draft_logits->data<float>() : nullptr;
    const BlockVerification verified =
        VerifyDraftBlock(target_logits.data<float>(), draft_logits_data,
                         proposed_data, verify_count, speech_token_size,
                         total_vocab_size, seen, recent, committed_token_count,
                         sampling, target_spec_.greedy_temperature, verify_rng);

    for (int i = 0; i < verified.accepted_count; ++i) {
      commit_token(proposed_data[i]);
    }
    if (!finished && !verified.stopped_on_accepted) {
      anchor_id = verified.bonus_token;
      commit_token(anchor_id);
    } else {
    }

    if (proposal_count > 0) {
      ++result.statistics.verify_round_count;
      result.statistics.proposed_token_count += proposal_count;
      result.statistics.accepted_token_count += verified.accepted_count;
    } else {
    }

    const int trim_count = verify_count - 1 - verified.accepted_count;
    if (trim_count > 0) {
      for (omni_common::KVCache &cache : caches) {
        cache.Trim(trim_count);
      }
    } else {
    }
    omni_common::AppendDraftContext(checkpoint_, decoder_, aux_hidden_states,
                                    verified.accepted_count + 1, draft_caches,
                                    draft_dtype_);
    if (!finished) {
      omni_common::CheckDraftCacheAlignment(
          caches, draft_caches, prompt_length + committed_token_count - 1);
    } else {
    }

    if (policy_ == omni_common::DraftPolicy::kFixed || finished ||
        proposal_count == 0) {
      continue;
    } else {
    }
    backoff.RecordRound(verified.accepted_count + 1,
                        std::chrono::duration<double>(
                            std::chrono::steady_clock::now() - round_started)
                            .count());
    if (!backoff.ShouldMeasurePlain() ||
        sampling.max_tokens - committed_token_count <=
            omni_common::kDraftPlainProbeTokenCount ||
        max_position_embeddings - caches.front().offset() <=
            omni_common::kDraftPlainProbeTokenCount) {
      continue;
    } else {
    }

    // Measure plain target speed while capturing aux states so we can resume
    // speculation cleanly if the draft is still faster.
    std::vector<std::vector<mx::array>> probe_hidden_states;
    const auto probe_step = [&](int token_id) {
      CheckContextLimit(caches, 1, max_position_embeddings);
      std::vector<mx::array> captured;
      const mx::array h = target_decoder.Forward(
          target_checkpoint.Embed(mx::array(&token_id, {1, 1}, mx::int32),
                                  "speech_embedding"),
          caches, aux_layers_, &captured, &cancel);
      const mx::array logits = target_logits_of(h);
      mx::eval(logits);
      probe_hidden_states.push_back(std::move(captured));
      return sample_single_row(logits.data<float>(), committed_token_count);
    };

    // Warm one token, then time kDraftPlainProbeTokenCount - 1 tokens.
    anchor_id = probe_step(anchor_id);
    commit_token(anchor_id);
    if (finished) {
      break;
    } else {
    }
    const auto probe_started = std::chrono::steady_clock::now();
    int measured_count = 0;
    while (!finished &&
           measured_count < omni_common::kDraftPlainProbeTokenCount - 1) {
      if (cancel.load()) {
        throw omni_common::GenerationCancelled();
      } else {
      }
      anchor_id = probe_step(anchor_id);
      commit_token(anchor_id);
      ++measured_count;
    }
    if (finished) {
      break;
    } else {
    }
    const double plain_seconds_per_token =
        std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                      probe_started)
            .count() /
        measured_count;
    plain_seconds_per_token_ = plain_seconds_per_token;
    if (backoff.ObservePlain(plain_seconds_per_token)) {
      std::cerr << "CosyVoice3 DSpark backoff after "
                << result.statistics.verify_round_count << " rounds: plain "
                << plain_seconds_per_token * 1000.0
                << " ms/token; continuing with target KV cache\n";
      probe_hidden_states.clear();
      draft_caches.clear();
      while (!finished) {
        if (cancel.load()) {
          throw omni_common::GenerationCancelled();
        } else {
        }
        CheckContextLimit(caches, 1, max_position_embeddings);
        const mx::array h = target_decoder.Forward(
            target_checkpoint.Embed(mx::array(&anchor_id, {1, 1}, mx::int32),
                                    "speech_embedding"),
            caches, {}, nullptr, &cancel);
        const mx::array logits = target_logits_of(h);
        mx::eval(logits);
        anchor_id =
            sample_single_row(logits.data<float>(), committed_token_count);
        commit_token(anchor_id);
      }
      break;
    } else {
      for (const auto &captured : probe_hidden_states) {
        omni_common::AppendDraftContext(checkpoint_, decoder_, captured, 1,
                                        draft_caches, draft_dtype_);
      }
      omni_common::CheckDraftCacheAlignment(
          caches, draft_caches, prompt_length + committed_token_count - 1);
    }
  }

  if (out_target_caches != nullptr) {
    *out_target_caches = std::move(caches);
  } else {
  }
  if (out_draft_caches != nullptr) {
    *out_draft_caches = std::move(draft_caches);
  } else {
  }
  return result;
}

} // namespace cosyvoice3
