// SPDX-License-Identifier: Apache-2.0
#include "common/dflash_draft.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "common/kv_cache.h"
#include "common/layers.h"
#include "common/qwen3_decoder.h"
#include "draft_test_utils.h"
#include "mlx/mlx.h"
#include "nlohmann/json.hpp"

namespace {

namespace mx = mlx::core;
using omni_test::FormatTokens;
using omni_test::NormWeights;
using omni_test::RandomMatrix;
using omni_test::Require;
using omni_test::RequireClose;
using omni_test::RequireTokensEqual;

constexpr int kTargetLayers = 2;
constexpr int kDraftLayers = 1;
constexpr int kHeads = 2;
constexpr int kKvHeads = 2;
constexpr int kHeadDim = 8;
constexpr int kHiddenSize = kHeads * kHeadDim;
constexpr int kIntermediateSize = 32;
constexpr int kVocabSize = 32;
constexpr int kBlockSize = 4;
constexpr int kMaskTokenId = 0;
constexpr float kRmsNormEps = 1e-6f;
constexpr float kRopeTheta = 10000.0f;
constexpr float kMinLogitGap = 0.02f;

void AddQwen3Layers(omni_common::WeightMap &weights, std::mt19937 &rng,
                    int num_layers, float weight_scale) {
  omni_test::AddQwen3Layers(weights, rng, "",
                            {num_layers, kHiddenSize, kIntermediateSize, kHeads,
                             kKvHeads, kHeadDim, true},
                            weight_scale);
}

omni_common::Qwen3DecoderConfig MakeDecoderConfig(int num_layers) {
  omni_common::Qwen3DecoderConfig config;
  config.num_hidden_layers = num_layers;
  config.num_attention_heads = kHeads;
  config.num_key_value_heads = kKvHeads;
  config.head_dim = kHeadDim;
  config.rms_norm_eps = kRmsNormEps;
  config.rope_theta = kRopeTheta;
  config.has_query_key_norm = true;
  config.traditional_rope = false;
  config.hidden_size = kHiddenSize;
  config.vocab_size = kVocabSize;
  return config;
}

omni_common::Checkpoint MakeRandomTargetCheckpoint(uint32_t seed) {
  std::mt19937 rng(seed);
  omni_common::WeightMap weights;
  weights.emplace("embed_tokens.weight",
                  RandomMatrix(rng, {kVocabSize, kHiddenSize}, 0.6f));
  weights.emplace("norm.weight", NormWeights(rng, kHiddenSize));
  AddQwen3Layers(weights, rng, kTargetLayers, 0.35f);
  weights.emplace("output_projection.weight",
                  RandomMatrix(rng, {kVocabSize, kHiddenSize}, 0.6f));
  return omni_common::Checkpoint(std::move(weights), nlohmann::json::object());
}

omni_common::Checkpoint MakeRepeatingTargetCheckpoint(uint32_t seed,
                                                      int repeat_token) {
  constexpr int kDominantChannel = 0;
  constexpr float kDominantEmbedding = 2.5f;
  constexpr float kDominantProjection = 8.0f;
  constexpr int kRunnerUpCount = 16;
  constexpr float kProjectionStep = 0.2f;

  std::mt19937 rng(seed);
  omni_common::WeightMap weights;
  weights.emplace("norm.weight", NormWeights(rng, kHiddenSize));
  AddQwen3Layers(weights, rng, kTargetLayers, 0.35f);

  std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
  std::vector<float> embed_vals(static_cast<size_t>(kVocabSize * kHiddenSize));
  for (int t = 0; t < kVocabSize; ++t) {
    for (int d = 0; d < kHiddenSize; ++d) {
      embed_vals[static_cast<size_t>(t * kHiddenSize + d)] =
          (d == kDominantChannel) ? kDominantEmbedding : dist(rng);
    }
  }
  weights.emplace(
      "embed_tokens.weight",
      mx::array(embed_vals.data(), {kVocabSize, kHiddenSize}, mx::float32));

  std::vector<float> proj_vals(static_cast<size_t>(kVocabSize * kHiddenSize),
                               0.0f);
  for (int rank = 0; rank <= kRunnerUpCount; ++rank) {
    const int token_id = (repeat_token + rank) % kVocabSize;
    proj_vals[token_id * kHiddenSize + kDominantChannel] =
        kDominantProjection - rank * kProjectionStep;
  }
  weights.emplace(
      "output_projection.weight",
      mx::array(proj_vals.data(), {kVocabSize, kHiddenSize}, mx::float32));
  return omni_common::Checkpoint(std::move(weights), nlohmann::json::object());
}

struct TargetModel {
  explicit TargetModel(uint32_t seed)
      : checkpoint(MakeRandomTargetCheckpoint(seed)),
        decoder(checkpoint, "", MakeDecoderConfig(kTargetLayers)) {}

  TargetModel(uint32_t seed, int repeat_token)
      : checkpoint(MakeRepeatingTargetCheckpoint(seed, repeat_token)),
        decoder(checkpoint, "", MakeDecoderConfig(kTargetLayers)) {}

  TargetModel(const TargetModel &) = delete;
  TargetModel &operator=(const TargetModel &) = delete;

  omni_common::Checkpoint checkpoint;
  omni_common::Qwen3Decoder decoder;
};

omni_common::DFlashDraft MakeConstantDraft(
    const omni_common::Qwen3Decoder &target, int proposed_token_id,
    int block_size, uint32_t seed,
    omni_common::DraftPolicy policy = omni_common::DraftPolicy::kFixed) {
  omni_test::TempDir dir("sglang_omni_dflash_test", "draft");
  const nlohmann::json config = {
      {"block_size", block_size},
      {"mask_token_id", kMaskTokenId},
      {"draft_vocab_size", 1},
      {"aux_hidden_state_layer_ids", {0, 1}},
      {"sample_from_anchor", false},
      {"sliding_window_non_causal", false},
      {"transformer_layer_config",
       {
           {"num_hidden_layers", kDraftLayers},
           {"num_attention_heads", kHeads},
           {"num_key_value_heads", kKvHeads},
           {"head_dim", kHeadDim},
           {"hidden_size", kHiddenSize},
           {"vocab_size", kVocabSize},
           {"rms_norm_eps", kRmsNormEps},
           {"rope_theta", kRopeTheta},
       }},
  };
  {
    std::ofstream out(dir.path() / "config.json");
    out << config.dump(2);
  }

  std::mt19937 rng(seed);
  std::unordered_map<std::string, mx::array> weights;
  weights.emplace("fc.weight",
                  RandomMatrix(rng, {kHiddenSize, 2 * kHiddenSize}, 0.3f));
  weights.emplace("hidden_norm.weight", NormWeights(rng, kHiddenSize));
  weights.emplace("norm.weight", NormWeights(rng, kHiddenSize));
  weights.emplace("lm_head.weight", RandomMatrix(rng, {1, kHiddenSize}, 0.4f));
  const int32_t d2t_value = static_cast<int32_t>(proposed_token_id);
  weights.emplace("d2t", mx::array(&d2t_value, {1}, mx::int32));
  AddQwen3Layers(weights, rng, kDraftLayers, 0.3f);

  mx::save_safetensors((dir.path() / "model.safetensors").string(), weights);

  omni_common::DraftOptions options;
  options.directory = dir.path();
  options.policy = policy;
  return omni_common::DFlashDraft(options, target.config());
}

mx::array PromptEmbeddings(const omni_common::Qwen3Decoder &target,
                           const std::vector<int> &prompt_ids) {
  const mx::array ids(prompt_ids.data(),
                      {1, static_cast<int>(prompt_ids.size())}, mx::int32);
  mx::array embeddings = target.EmbedTokens(ids);
  mx::eval(embeddings);
  return embeddings;
}

float ReferenceLogit(float logit, int token_id,
                     const std::unordered_set<int> &generated_ids,
                     float repetition_penalty) {
  if (!generated_ids.contains(token_id)) {
    return logit;
  } else {
    return logit < 0 ? logit * repetition_penalty : logit / repetition_penalty;
  }
}

void TestVerifyRepetitionPenalty() {
  std::vector<int> speculative_ids = {2, 1, 2, 3};
  for (int i = 4; i < 128; ++i) {
    speculative_ids.push_back(i % kVocabSize);
  }
  for (float penalty : {1.0f, 1.5f, 0.5f}) {
    omni_common::RepetitionPenalty repetition_penalty(penalty, kVocabSize);
    repetition_penalty.Record(mx::array({1, 4, 1}));
    for (int count : {0, 4, 128}) {
      const mx::Shape shape = {count + 1, kVocabSize};
      std::vector<float> logits;
      std::vector<float> expected;
      std::unordered_set<int> generated_ids = {1, 4};
      for (int row = 0; row <= count; ++row) {
        if (row > 0) {
          generated_ids.insert(speculative_ids[row - 1]);
        } else {
        }
        for (int token_id = 0; token_id < kVocabSize; ++token_id) {
          const float score = (row + token_id) % 7 - 3;
          logits.push_back(score);
          expected.push_back(
              ReferenceLogit(score, token_id, generated_ids, penalty));
        }
      }
      const mx::array actual = repetition_penalty.Apply(
          mx::astype(mx::array(logits.data(), shape, mx::float32), mx::float16),
          mx::array(speculative_ids.data(), {count}, mx::int32));
      Require(actual.dtype() == (penalty == 1.0f ? mx::float16 : mx::float32),
              "verification must promote logits only for active penalties");
      RequireClose(
          actual, mx::array(expected.data(), shape, mx::float32), 1e-6f,
          "verification vs sequential penalties, count=" +
              std::to_string(count) + " penalty=" + std::to_string(penalty));
    }
  }
}

int GreedyTokenWithMargin(const mx::array &logits, int step,
                          std::string_view label,
                          const std::unordered_set<int> &generated_ids,
                          float repetition_penalty) {
  mx::eval(logits);
  const float *data = logits.data<float>();
  float top1 = -INFINITY;
  float top2 = -INFINITY;
  int token_id = -1;
  for (int i = 0; i < logits.shape(0); ++i) {
    const float v =
        ReferenceLogit(data[i], i, generated_ids, repetition_penalty);
    if (v > top1) {
      token_id = i;
      top2 = top1;
      top1 = v;
    } else if (v > top2) {
      top2 = v;
    } else {
    }
  }
  const float gap = top1 - top2;
  if (!(gap >= kMinLogitGap)) {
    throw std::runtime_error(
        std::string(label) + ": fixture near-tie at plain step " +
        std::to_string(step) + " (top-1/top-2 logit gap " +
        std::to_string(gap) + " < " + std::to_string(kMinLogitGap) + ")");
  } else {
    return token_id;
  }
}

std::vector<int> RunPlainDecode(const omni_common::Qwen3Decoder &target,
                                const mx::array &embeddings, int max_new_tokens,
                                std::string_view label,
                                float repetition_penalty = 1.0f) {
  std::vector<omni_common::KVCache> margin_caches = target.NewCaches();
  mx::array step_hidden = target.Forward(embeddings, margin_caches);
  std::vector<int> margin_tokens;
  std::unordered_set<int> generated_ids;
  margin_tokens.reserve(static_cast<size_t>(max_new_tokens));
  for (int step = 0; step < max_new_tokens; ++step) {
    const mx::array logits = target.LastLogits(step_hidden);
    const int token_id = GreedyTokenWithMargin(
        logits, step, label, generated_ids, repetition_penalty);
    generated_ids.insert(token_id);
    margin_tokens.push_back(token_id);
    if (step + 1 < max_new_tokens) {
      const mx::array tok(&token_id, {1, 1}, mx::int32);
      step_hidden = target.Forward(target.EmbedTokens(tok), margin_caches);
    } else {
    }
  }

  std::vector<omni_common::KVCache> caches = target.NewCaches();
  const mx::array hidden = target.Forward(embeddings, caches);
  mx::array next_token = mx::argmax(target.LastLogits(hidden));
  std::vector<int> tokens;
  const std::atomic<bool> cancel{false};
  omni_common::RepetitionPenalty penalty(repetition_penalty,
                                         target.config().vocab_size);
  target.DecodePlain(
      next_token, caches, penalty,
      [&](int token_id) {
        tokens.push_back(token_id);
        return static_cast<int>(tokens.size()) >= max_new_tokens;
      },
      cancel);
  RequireTokensEqual(tokens, margin_tokens,
                     std::string(label) + " DecodePlain parity");
  return tokens;
}

void VerifyCaches(const omni_common::Qwen3Decoder &target,
                  const omni_common::DFlashDraft &draft,
                  const mx::array &full_prompt_embeddings,
                  const std::vector<int> &committed_tokens,
                  const std::vector<omni_common::KVCache> &target_caches,
                  const std::vector<omni_common::KVCache> &draft_caches,
                  int expected_offset, std::string_view label) {
  const int prompt_len = full_prompt_embeddings.shape(1);
  Require(static_cast<int>(target_caches.size()) == kTargetLayers,
          std::string(label) + ": unexpected target cache count");
  Require(static_cast<int>(draft_caches.size()) == kDraftLayers,
          std::string(label) + ": unexpected draft cache count");
  for (int layer = 0; layer < kTargetLayers; ++layer) {
    if (target_caches[layer].offset() != expected_offset) {
      throw std::runtime_error(
          std::string(label) + ": target cache layer " + std::to_string(layer) +
          " offset " + std::to_string(target_caches[layer].offset()) +
          " != expected " + std::to_string(expected_offset));
    } else {
    }
  }
  for (int layer = 0; layer < kDraftLayers; ++layer) {
    if (draft_caches[layer].offset() != expected_offset) {
      throw std::runtime_error(
          std::string(label) + ": draft cache layer " + std::to_string(layer) +
          " offset " + std::to_string(draft_caches[layer].offset()) +
          " != expected " + std::to_string(expected_offset));
    } else {
    }
  }
  const int cached_generated = expected_offset - prompt_len;
  Require(cached_generated >= 0 &&
              cached_generated <= static_cast<int>(committed_tokens.size()),
          std::string(label) + ": invalid cached_generated count");
  mx::array reference_embeddings = full_prompt_embeddings;
  if (cached_generated > 0) {
    const mx::array cached_ids(committed_tokens.data(), {1, cached_generated},
                               mx::int32);
    reference_embeddings = mx::concatenate(
        {full_prompt_embeddings, target.EmbedTokens(cached_ids)}, 1);
  } else {
  }
  auto expected_target_caches = target.NewCaches();
  auto expected_draft_caches = draft.NewCaches();
  draft.Prefill(target, reference_embeddings, expected_target_caches,
                expected_draft_caches);
  for (int layer = 0; layer < kTargetLayers; ++layer) {
    const auto [actual_k, actual_v] = target_caches[layer].Filled();
    const auto [expected_k, expected_v] =
        expected_target_caches[layer].Filled();
    RequireClose(actual_k, expected_k, 1e-4f,
                 std::string(label) + " target layer " + std::to_string(layer) +
                     " keys");
    RequireClose(actual_v, expected_v, 1e-4f,
                 std::string(label) + " target layer " + std::to_string(layer) +
                     " values");
  }
  for (int layer = 0; layer < kDraftLayers; ++layer) {
    const auto [actual_k, actual_v] = draft_caches[layer].Filled();
    const auto [expected_k, expected_v] = expected_draft_caches[layer].Filled();
    RequireClose(actual_k, expected_k, 1e-4f,
                 std::string(label) + " draft layer " + std::to_string(layer) +
                     " keys");
    RequireClose(actual_v, expected_v, 1e-4f,
                 std::string(label) + " draft layer " + std::to_string(layer) +
                     " values");
  }
}

int PickAbsentToken(const std::vector<int> &tokens) {
  for (int id = 1; id < kVocabSize; ++id) {
    bool found = false;
    for (int t : tokens) {
      if (t == id) {
        found = true;
        break;
      } else {
      }
    }
    if (!found) {
      return id;
    } else {
    }
  }
  throw std::runtime_error("no absent token id found");
}

std::vector<int> TestRejectedRounds(float repetition_penalty) {
  const TargetModel model(106);
  const std::vector<int> prompt_ids = {1, 4, 9, 12, 7};
  const mx::array embeddings = PromptEmbeddings(model.decoder, prompt_ids);
  constexpr int kMaxNewTokens = 11;

  const std::vector<int> plain =
      RunPlainDecode(model.decoder, embeddings, kMaxNewTokens,
                     "rejected rounds", repetition_penalty);
  const int never_id = PickAbsentToken(plain);
  const omni_common::DFlashDraft draft =
      MakeConstantDraft(model.decoder, never_id, kBlockSize, 201);

  std::vector<int> committed;
  auto caches = model.decoder.NewCaches();
  auto draft_caches = draft.NewCaches();
  const std::atomic<bool> cancel{false};
  const omni_common::DraftStatistics stats = draft.Decode(
      model.decoder, embeddings, {}, kMaxNewTokens, 0,
      [&](int token_id) {
        committed.push_back(token_id);
        return static_cast<int>(committed.size()) >= kMaxNewTokens;
      },
      cancel, caches, draft_caches, repetition_penalty);

  RequireTokensEqual(committed, plain, "rejected rounds");
  Require(stats.accepted_token_count == 0,
          "rejected rounds must accept 0 proposals");
  Require(stats.verify_round_count == kMaxNewTokens - 1,
          "rejected rounds must run one verify round per post-anchor token");
  // note (BenYao21): 7 rounds propose 3, then budget-clamped rounds 2, 1, 0.
  Require(stats.proposed_token_count == 24,
          "rejected rounds proposed_token_count must reflect budget clamping");
  VerifyCaches(model.decoder, draft, embeddings, committed, caches,
               draft_caches,
               static_cast<int>(prompt_ids.size()) + kMaxNewTokens - 1,
               "rejected rounds");

  std::vector<int> internal_committed;
  const omni_common::DraftStatistics internal_stats = draft.Decode(
      model.decoder, embeddings, kMaxNewTokens, 0,
      [&](int token_id) {
        internal_committed.push_back(token_id);
        return static_cast<int>(internal_committed.size()) >= kMaxNewTokens;
      },
      cancel, repetition_penalty);
  RequireTokensEqual(internal_committed, plain,
                     "rejected rounds (internal caches)");
  Require(internal_stats.verify_round_count == stats.verify_round_count &&
              internal_stats.proposed_token_count ==
                  stats.proposed_token_count &&
              internal_stats.accepted_token_count == stats.accepted_token_count,
          "both Decode overloads must report the same statistics");
  return plain;
}

void TestAcceptedRounds() {
  constexpr int kRepeatToken = 5;
  const TargetModel model(102, kRepeatToken);
  const std::vector<int> prompt_ids = {2, 6, 11, 15, 3};
  const mx::array embeddings = PromptEmbeddings(model.decoder, prompt_ids);
  constexpr int kMaxNewTokens = 11;

  const std::vector<int> plain = RunPlainDecode(
      model.decoder, embeddings, kMaxNewTokens, "accepted rounds");
  for (int token_id : plain) {
    Require(token_id == kRepeatToken,
            "repeating target must greedily emit kRepeatToken");
  }

  const omni_common::DFlashDraft draft =
      MakeConstantDraft(model.decoder, kRepeatToken, kBlockSize, 202);
  std::vector<int> committed;
  auto caches = model.decoder.NewCaches();
  auto draft_caches = draft.NewCaches();
  const std::atomic<bool> cancel{false};
  const omni_common::DraftStatistics stats = draft.Decode(
      model.decoder, embeddings, {}, kMaxNewTokens, 0,
      [&](int token_id) {
        committed.push_back(token_id);
        return static_cast<int>(committed.size()) >= kMaxNewTokens;
      },
      cancel, caches, draft_caches);

  RequireTokensEqual(committed, plain, "accepted rounds");
  // note (BenYao21): rounds commit 4, 4, then a budget-clamped 2 (1 + 1).
  Require(stats.verify_round_count == 3,
          "accepted rounds must finish in 3 verify rounds");
  Require(stats.proposed_token_count == 7,
          "accepted rounds must propose 3 + 3 + 1 = 7 tokens");
  Require(stats.accepted_token_count == 7,
          "accepted rounds must accept every proposed token");
  VerifyCaches(model.decoder, draft, embeddings, committed, caches,
               draft_caches,
               static_cast<int>(prompt_ids.size()) + kMaxNewTokens - 1,
               "accepted rounds");
}

void TestChunkedPrefill() {
  const TargetModel model(103);
  const std::vector<int> prompt_ids = {3, 8, 14, 2, 19, 5, 11};
  const mx::array embeddings = PromptEmbeddings(model.decoder, prompt_ids);
  constexpr int kMaxNewTokens = 10;

  const std::vector<int> plain = RunPlainDecode(
      model.decoder, embeddings, kMaxNewTokens, "chunked prefill");
  Require(plain[1] != plain[2],
          "chunked-prefill fixture needs plain[1] != plain[2]");
  const omni_common::DFlashDraft draft =
      MakeConstantDraft(model.decoder, plain[1], kBlockSize, 204);

  omni_common::DraftStatistics baseline_stats;
  bool has_baseline = false;
  for (int step : {0, 1, 2, 3, 6}) {
    std::vector<int> committed;
    auto caches = model.decoder.NewCaches();
    auto draft_caches = draft.NewCaches();
    const std::atomic<bool> cancel{false};
    const omni_common::DraftStatistics stats = draft.Decode(
        model.decoder, embeddings, {}, kMaxNewTokens, step,
        [&](int token_id) {
          committed.push_back(token_id);
          return static_cast<int>(committed.size()) >= kMaxNewTokens;
        },
        cancel, caches, draft_caches);

    const std::string label = "chunked prefill step=" + std::to_string(step);
    RequireTokensEqual(committed, plain, label);
    if (!has_baseline) {
      Require(stats.accepted_token_count >= 1 &&
                  stats.accepted_token_count < stats.proposed_token_count,
              "mixed rounds must have both accepted and rejected proposals");
      Require(stats.verify_round_count >= 2,
              "mixed rounds must span multiple verify rounds");
      baseline_stats = stats;
      has_baseline = true;
    } else {
      Require(stats.verify_round_count == baseline_stats.verify_round_count &&
                  stats.proposed_token_count ==
                      baseline_stats.proposed_token_count &&
                  stats.accepted_token_count ==
                      baseline_stats.accepted_token_count,
              label + ": stats diverged from unchunked prefill");
    }
    VerifyCaches(
        model.decoder, draft, embeddings, committed, caches, draft_caches,
        static_cast<int>(prompt_ids.size()) + kMaxNewTokens - 1, label);
  }
}

void TestStopTokens() {
  const TargetModel model(101);
  const std::vector<int> prompt_ids = {1, 4, 9, 12, 7};
  const mx::array embeddings = PromptEmbeddings(model.decoder, prompt_ids);
  const int prompt_len = static_cast<int>(prompt_ids.size());
  const std::vector<int> plain =
      RunPlainDecode(model.decoder, embeddings, 8, "stop tokens");
  Require(plain[1] != plain[2],
          "stop-token fixture needs plain[1] != plain[2]");
  const omni_common::DFlashDraft draft =
      MakeConstantDraft(model.decoder, plain[1], kBlockSize, 205);
  const std::atomic<bool> cancel{false};

  {
    std::vector<int> committed;
    auto caches = model.decoder.NewCaches();
    auto draft_caches = draft.NewCaches();
    const auto stats = draft.Decode(
        model.decoder, embeddings, {}, 16, 0,
        [&](int token_id) {
          committed.push_back(token_id);
          return true;
        },
        cancel, caches, draft_caches);
    RequireTokensEqual(committed, {plain[0]}, "stop on prompt anchor");
    Require(stats.verify_round_count == 0,
            "stop on prompt anchor must not run a verify round");
    VerifyCaches(model.decoder, draft, embeddings, committed, caches,
                 draft_caches, prompt_len, "stop on prompt anchor");
  }

  {
    std::vector<int> committed;
    auto caches = model.decoder.NewCaches();
    auto draft_caches = draft.NewCaches();
    const auto stats = draft.Decode(
        model.decoder, embeddings, {}, 16, 0,
        [&](int token_id) {
          committed.push_back(token_id);
          return committed.size() == 2;
        },
        cancel, caches, draft_caches);
    RequireTokensEqual(committed, {plain[0], plain[1]},
                       "stop mid-block on accepted proposal");
    Require(stats.verify_round_count == 1 && stats.accepted_token_count == 1,
            "stop mid-block must accept 1 proposal in 1 round");
    VerifyCaches(model.decoder, draft, embeddings, committed, caches,
                 draft_caches, prompt_len + 2,
                 "stop mid-block on accepted proposal");
  }

  {
    std::vector<int> committed;
    auto caches = model.decoder.NewCaches();
    auto draft_caches = draft.NewCaches();
    const auto stats = draft.Decode(
        model.decoder, embeddings, {}, 16, 0,
        [&](int token_id) {
          committed.push_back(token_id);
          return committed.size() == 3;
        },
        cancel, caches, draft_caches);
    RequireTokensEqual(committed, {plain[0], plain[1], plain[2]},
                       "stop on bonus token");
    Require(stats.verify_round_count == 1 && stats.accepted_token_count == 1,
            "stop on bonus token must finish in 1 mixed round");
    VerifyCaches(model.decoder, draft, embeddings, committed, caches,
                 draft_caches, prompt_len + 2, "stop on bonus token");
  }

  {
    constexpr int kRepeatToken = 5;
    const TargetModel repeat_model(102, kRepeatToken);
    const mx::array repeat_emb =
        PromptEmbeddings(repeat_model.decoder, prompt_ids);
    const omni_common::DFlashDraft repeat_draft =
        MakeConstantDraft(repeat_model.decoder, kRepeatToken, kBlockSize, 206);
    std::vector<int> committed;
    auto caches = repeat_model.decoder.NewCaches();
    auto draft_caches = repeat_draft.NewCaches();
    const auto stats = repeat_draft.Decode(
        repeat_model.decoder, repeat_emb, {}, 16, 0,
        [&](int token_id) {
          committed.push_back(token_id);
          return committed.size() == 3;
        },
        cancel, caches, draft_caches);
    RequireTokensEqual(committed, {kRepeatToken, kRepeatToken, kRepeatToken},
                       "stop mid-block all-accepted");
    Require(stats.verify_round_count == 1 && stats.accepted_token_count == 2,
            "stop mid-block all-accepted must accept 2 proposals");
    VerifyCaches(repeat_model.decoder, repeat_draft, repeat_emb, committed,
                 caches, draft_caches, prompt_len + 3,
                 "stop mid-block all-accepted");
  }
}

void TestPrefillAndPromptGuesses() {
  const TargetModel model(104);
  const std::vector<int> prompt_ids = {4, 7, 1, 13, 9, 2, 16};
  const mx::array full_embeddings = PromptEmbeddings(model.decoder, prompt_ids);
  const mx::array prefix_embeddings =
      mx::slice(full_embeddings, {0, 0, 0}, {1, 3, kHiddenSize});
  const mx::array suffix_embeddings =
      mx::slice(full_embeddings, {0, 3, 0}, {1, 7, kHiddenSize});
  constexpr int kMaxNewTokens = 10;

  const std::vector<int> plain = RunPlainDecode(
      model.decoder, full_embeddings, kMaxNewTokens, "prefill and guesses");
  const int wrong_id = PickAbsentToken(plain);
  const omni_common::DFlashDraft draft =
      MakeConstantDraft(model.decoder, wrong_id, kBlockSize, 207);
  const std::atomic<bool> cancel{false};

  {
    auto caches = model.decoder.NewCaches();
    auto draft_caches = draft.NewCaches();
    draft.Prefill(model.decoder, prefix_embeddings, caches, draft_caches);
    Require(caches[0].offset() == 3 && draft_caches[0].offset() == 3,
            "Prefill must advance target and draft caches equally");

    const std::vector<int> guesses = {wrong_id, wrong_id, wrong_id};
    int accepted_guesses = -1;
    int verified_guesses = -1;
    std::vector<int> committed;
    draft.Decode(
        model.decoder, suffix_embeddings, guesses, kMaxNewTokens, 0,
        [&](int token_id) {
          committed.push_back(token_id);
          return static_cast<int>(committed.size()) >= kMaxNewTokens;
        },
        cancel, caches, draft_caches, 1.0f, &accepted_guesses,
        &verified_guesses);
    Require(accepted_guesses == 0 && verified_guesses == 3,
            "all-rejected prompt guesses must report 0 accepted of 3 verified");
    RequireTokensEqual(committed, plain, "prefill + all-rejected guesses");
    VerifyCaches(model.decoder, draft, full_embeddings, committed, caches,
                 draft_caches,
                 static_cast<int>(prompt_ids.size()) + kMaxNewTokens - 1,
                 "prefill + all-rejected guesses");
  }

  {
    auto caches = model.decoder.NewCaches();
    auto draft_caches = draft.NewCaches();
    draft.Prefill(model.decoder, prefix_embeddings, caches, draft_caches);

    std::vector<int> guesses = {plain[0], plain[1], wrong_id, plain[3],
                                plain[4], plain[5], plain[6], plain[7]};
    int accepted_guesses = -1;
    int verified_guesses = -1;
    std::vector<int> committed;
    const auto stats = draft.Decode(
        model.decoder, suffix_embeddings, guesses, kMaxNewTokens, 0,
        [&](int token_id) {
          committed.push_back(token_id);
          return static_cast<int>(committed.size()) >= kMaxNewTokens;
        },
        cancel, caches, draft_caches, 1.0f, &accepted_guesses,
        &verified_guesses);
    Require(accepted_guesses == 2 &&
                verified_guesses == static_cast<int>(guesses.size()),
            "partially-accepted prompt guesses must report 2 accepted");
    Require(stats.verify_round_count < kMaxNewTokens - 3,
            "realigned guesses must reduce draft verify rounds");
    RequireTokensEqual(committed, plain,
                       "prefill + partially-accepted guesses");
    VerifyCaches(model.decoder, draft, full_embeddings, committed, caches,
                 draft_caches,
                 static_cast<int>(prompt_ids.size()) + kMaxNewTokens - 1,
                 "prefill + partially-accepted guesses");
  }

  {
    auto caches = model.decoder.NewCaches();
    auto draft_caches = draft.NewCaches();
    const std::vector<int> guesses = {plain[0], plain[1], plain[2], plain[3]};
    int accepted_guesses = -1;
    int verified_guesses = -1;
    std::vector<int> committed;
    const auto stats = draft.Decode(
        model.decoder, full_embeddings, guesses, kMaxNewTokens, 0,
        [&](int token_id) {
          committed.push_back(token_id);
          return committed.size() == 2;
        },
        cancel, caches, draft_caches, 1.0f, &accepted_guesses,
        &verified_guesses);
    Require(accepted_guesses == 2 && verified_guesses == 4,
            "stop-on-guess must report 2 accepted of 4 verified");
    Require(stats.verify_round_count == 0,
            "stop-on-guess must not enter verify rounds");
    RequireTokensEqual(committed, {plain[0], plain[1]}, "stop on prompt guess");
    VerifyCaches(model.decoder, draft, full_embeddings, committed, caches,
                 draft_caches, static_cast<int>(prompt_ids.size()) + 2,
                 "stop on prompt guess");
  }

  {
    auto caches = model.decoder.NewCaches();
    auto draft_caches = draft.NewCaches();
    const std::vector<int> guesses = {plain[0], plain[1], plain[2]};
    int accepted_guesses = -1;
    int verified_guesses = -1;
    std::vector<int> committed;
    const auto stats = draft.Decode(
        model.decoder, full_embeddings, guesses, kMaxNewTokens, 0,
        [&](int token_id) {
          committed.push_back(token_id);
          return static_cast<int>(committed.size()) >= kMaxNewTokens;
        },
        cancel, caches, draft_caches, 1.0f, &accepted_guesses,
        &verified_guesses);
    Require(accepted_guesses == 3 && verified_guesses == 3,
            "all-accepted prompt guesses must report 3 accepted of 3 verified");
    Require(stats.verify_round_count > 0,
            "all-accepted prompt guesses must continue into draft rounds");
    RequireTokensEqual(committed, plain, "all-accepted prompt guesses");
    VerifyCaches(model.decoder, draft, full_embeddings, committed, caches,
                 draft_caches,
                 static_cast<int>(prompt_ids.size()) + kMaxNewTokens - 1,
                 "all-accepted prompt guesses");
  }
}

void TestPenalizedGuesses() {
  constexpr int kRepeatToken = 5;
  constexpr float kPenalty = 2.0f;
  constexpr int kBudget = 20;
  const TargetModel model(102, kRepeatToken);
  const mx::array embeddings = PromptEmbeddings(model.decoder, {5, 6, 7});
  const auto plain = RunPlainDecode(model.decoder, embeddings, kBudget,
                                    "penalized guesses", kPenalty);
  const auto unpenalized =
      RunPlainDecode(model.decoder, embeddings, kBudget, "unpenalized guesses");
  Require(plain != unpenalized && plain.front() == kRepeatToken &&
              plain.back() == kRepeatToken,
          "penalties must change the loop without counting prompt tokens");
  const auto draft =
      MakeConstantDraft(model.decoder, kRepeatToken, kBlockSize, 210);
  const std::atomic<bool> cancel{false};
  const auto check = [&](const std::vector<int> &guesses, int budget,
                         int expected_accepted, const std::string &label) {
    auto caches = model.decoder.NewCaches();
    auto draft_caches = draft.NewCaches();
    std::vector<int> committed;
    int accepted = -1;
    int verified = -1;
    const auto stats = draft.Decode(
        model.decoder, embeddings, guesses, budget, 0,
        [&](int token_id) {
          committed.push_back(token_id);
          return static_cast<int>(committed.size()) == budget;
        },
        cancel, caches, draft_caches, kPenalty, &accepted, &verified);
    Require(accepted == expected_accepted &&
                verified == static_cast<int>(guesses.size()),
            label + ": wrong prompt guess counts");
    RequireTokensEqual(committed,
                       std::vector<int>(plain.begin(), plain.begin() + budget),
                       label);
    VerifyCaches(
        model.decoder, draft, embeddings, committed, caches, draft_caches,
        embeddings.shape(1) + budget - (accepted == budget ? 0 : 1), label);
    return stats;
  };
  Require(check({}, 1, 0, "penalized anchor").verify_round_count == 0,
          "a one-token budget must stop at the anchor");
  const auto single_row = check({}, 2, 0, "penalized single-row verify");
  Require(single_row.verify_round_count == 1 &&
              single_row.proposed_token_count == 0 &&
              single_row.accepted_token_count == 0,
          "a two-token budget must verify the anchor alone");
  const auto drafted = check({}, kBudget, 0, "penalized draft");
  Require(drafted.verify_round_count > 0 && drafted.proposed_token_count > 0 &&
              drafted.accepted_token_count > 0,
          "the penalized draft must propose and accept repeated tokens");
  Require(
      check(plain, kBudget, kBudget, "complete guesses").verify_round_count ==
          0,
      "matching guesses must finish in the prompt pass");
  auto guesses = plain;
  guesses[2] = plain[5];
  const auto realigned =
      check(guesses, kBudget, 2, "rejected then realigned guesses");
  Require(
      realigned.verify_round_count == 2,
      "two draft rounds must realign guesses before the rejected token wins");
}

void TestPlainGuessHandoff() {
  constexpr float kPenalty = 2.0f;
  constexpr int kBudget = 6;
  const TargetModel model(102, 5);
  const mx::array prompt = PromptEmbeddings(model.decoder, {5, 6, 7});
  const auto plain =
      RunPlainDecode(model.decoder, prompt, kBudget, "guess handoff", kPenalty);
  for (int accepted_count : {0, 2, 3}) {
    std::vector<int> guesses(plain.begin(), plain.begin() + accepted_count);
    if (accepted_count == 2) {
      guesses.push_back(PickAbsentToken(plain));
    } else {
    }
    const std::string label = "plain continuation after " +
                              std::to_string(accepted_count) +
                              " accepted guesses";
    auto caches = model.decoder.NewCaches();
    omni_common::RepetitionPenalty penalty(kPenalty, kVocabSize);
    std::vector<int> committed;
    const auto commit = [&](int token_id) {
      committed.push_back(token_id);
      return committed.size() == kBudget - 1;
    };
    auto prefill = model.decoder.PrefillWithGuesses(prompt, guesses, caches,
                                                    penalty, commit);
    Require(prefill.accepted_guess_count == accepted_count && !prefill.finished,
            label + ": wrong accepted guess count");
    Require(caches[0].offset() == prompt.shape(1) + accepted_count,
            label + ": the caches must end after the accepted guesses");
    const std::atomic<bool> cancel{false};
    model.decoder.DecodePlain(prefill.next_token, caches, penalty, commit,
                              cancel);
    committed.push_back(static_cast<int>(prefill.next_token.item<uint32_t>()));
    RequireTokensEqual(committed, plain, label);
  }
}

void TestAdaptiveProbe(const TargetModel &model, float repetition_penalty,
                       bool resume) {
  const std::vector<int> prompt_ids = {1, 4, 9, 12, 7};
  const mx::array embeddings = PromptEmbeddings(model.decoder, prompt_ids);
  constexpr int kMaxNewTokens = 20;
  constexpr int kPlainProbeTokenCount = 5;
  constexpr int kRejectedRoundsBeforeProbe = 9;
  constexpr size_t kTokensBeforeProbe = 1 + kRejectedRoundsBeforeProbe;

  const std::vector<int> plain =
      RunPlainDecode(model.decoder, embeddings, kMaxNewTokens, "adaptive probe",
                     repetition_penalty);
  const omni_common::DFlashDraft draft =
      MakeConstantDraft(model.decoder, PickAbsentToken(plain), kBlockSize, 208,
                        omni_common::DraftPolicy::kAdaptive);
  std::vector<int> committed;
  auto caches = model.decoder.NewCaches();
  auto draft_caches = draft.NewCaches();
  const std::atomic<bool> cancel{false};
  const omni_common::DraftStatistics stats = draft.Decode(
      model.decoder, embeddings, {}, kMaxNewTokens, 0,
      [&](int token_id) {
        committed.push_back(token_id);
        const size_t count = committed.size();
        const bool in_probe =
            count > kTokensBeforeProbe &&
            count <= kTokensBeforeProbe + kPlainProbeTokenCount;
        if (resume ? in_probe : count <= kTokensBeforeProbe) {
          std::this_thread::sleep_for(std::chrono::milliseconds(50));
        } else {
        }
        return static_cast<int>(committed.size()) >= kMaxNewTokens;
      },
      cancel, caches, draft_caches, repetition_penalty);

  RequireTokensEqual(committed, plain, "adaptive probe");
  if (resume) {
    Require(stats.verify_round_count ==
                kMaxNewTokens - 1 - kPlainProbeTokenCount,
            "the draft must resume after the probe, one round per token");
    VerifyCaches(model.decoder, draft, embeddings, committed, caches,
                 draft_caches,
                 static_cast<int>(prompt_ids.size()) + kMaxNewTokens - 1,
                 "adaptive probe");
  } else {
    Require(stats.verify_round_count == kRejectedRoundsBeforeProbe &&
                draft_caches.empty(),
            "a slow draft must release its caches and stop verifying");
    Require(caches[0].offset() == embeddings.shape(1) + kMaxNewTokens,
            "plain fallback must cache every committed token");
  }
}

// One sequence of a batched decode: its prompt, its token budget, and the
// committed token count its commit stops at.
struct BatchRowCase {
  std::vector<int> prompt_ids;
  int max_new_tokens;
  int stop_token_count;
};

// Requires every layer of actual to hold the first positions of expected's, all
// of them when is_whole.
void RequireCachePrefix(const std::vector<omni_common::KVCache> &actual,
                        const std::vector<omni_common::KVCache> &expected,
                        bool is_whole, const std::string &label) {
  Require(actual.size() == expected.size(), label + ": cache count differs");
  for (size_t layer = 0; layer < actual.size(); ++layer) {
    const std::string layer_label = label + " layer " + std::to_string(layer);
    const int length = actual[layer].offset();
    Require(is_whole ? length == expected[layer].offset()
                     : length <= expected[layer].offset(),
            layer_label + ": holds " + std::to_string(length) + " of " +
                std::to_string(expected[layer].offset()) + " positions");
    const auto first = [&](const mx::array &heads) {
      return mx::slice(
          heads, {0, 0, 0, 0},
          {heads.shape(0), heads.shape(1), length, heads.shape(3)});
    };
    const auto [actual_keys, actual_values] = actual[layer].Filled();
    const auto [expected_keys, expected_values] = expected[layer].Filled();
    RequireClose(actual_keys, first(expected_keys), 1e-4f,
                 layer_label + " keys");
    RequireClose(actual_values, first(expected_values), 1e-4f,
                 layer_label + " values");
  }
}

// Each row of DecodeGreedyBatch commits the tokens, reports the statistics and
// finishes with the target caches Decode leaves for the same sequence, and the
// first positions of its draft caches, which then go.
void RequireBatchMatchesSerial(const TargetModel &model,
                               const omni_common::DFlashDraft &draft,
                               const std::vector<BatchRowCase> &cases,
                               std::string_view label) {
  const std::atomic<bool> cancel{false};
  std::vector<mx::array> embeddings;
  std::vector<std::vector<int>> serial_tokens(cases.size());
  std::vector<omni_common::DraftStatistics> serial_statistics;
  std::vector<std::vector<omni_common::KVCache>> serial_caches;
  std::vector<std::vector<omni_common::KVCache>> serial_draft_caches;
  std::vector<omni_common::DraftSequence> sequences;
  for (size_t i = 0; i < cases.size(); ++i) {
    embeddings.push_back(PromptEmbeddings(model.decoder, cases[i].prompt_ids));
    auto caches = model.decoder.NewCaches();
    auto draft_caches = draft.NewCaches();
    serial_statistics.push_back(draft.Decode(
        model.decoder, embeddings[i], {}, cases[i].max_new_tokens, 0,
        [&](int token_id) {
          serial_tokens[i].push_back(token_id);
          return static_cast<int>(serial_tokens[i].size()) >=
                 cases[i].stop_token_count;
        },
        cancel, caches, draft_caches));
    VerifyCaches(model.decoder, draft, embeddings[i], serial_tokens[i], caches,
                 draft_caches, caches[0].offset(),
                 std::string(label) + " serial row " + std::to_string(i));
    serial_caches.push_back(std::move(caches));
    serial_draft_caches.push_back(std::move(draft_caches));

    auto batch_caches = model.decoder.NewCaches();
    auto batch_draft_caches = draft.NewCaches();
    const mx::array first_token =
        mx::argmax(model.decoder.LastLogits(draft.Prefill(
            model.decoder, embeddings[i], batch_caches, batch_draft_caches)));
    sequences.push_back(
        {{std::move(batch_caches), embeddings[i].shape(1), first_token},
         std::move(batch_draft_caches),
         cases[i].max_new_tokens});
  }

  std::vector<std::vector<int>> batch_tokens(cases.size());
  std::vector<std::optional<omni_common::DraftStatistics>> batch_statistics(
      cases.size());
  draft.DecodeGreedyBatch(
      model.decoder, sequences,
      [&](size_t i, int token_id) {
        Require(!batch_statistics[i].has_value(),
                std::string(label) + ": a finished row took another token");
        batch_tokens[i].push_back(token_id);
        return static_cast<int>(batch_tokens[i].size()) >=
               cases[i].stop_token_count;
      },
      [&](size_t i, const omni_common::DraftStatistics &statistics) {
        const std::string row_label =
            std::string(label) + " row " + std::to_string(i);
        Require(!batch_statistics[i].has_value(),
                row_label + ": finished twice");
        batch_statistics[i] = statistics;
        RequireCachePrefix(sequences[i].target.caches, serial_caches[i], true,
                           row_label + " target");
        RequireCachePrefix(sequences[i].draft_caches, serial_draft_caches[i],
                           false, row_label + " draft");
      });

  for (size_t i = 0; i < cases.size(); ++i) {
    const std::string row_label =
        std::string(label) + " row " + std::to_string(i);
    Require(batch_statistics[i].has_value(), row_label + ": never finished");
    RequireTokensEqual(batch_tokens[i], serial_tokens[i], row_label);
    Require(batch_statistics[i]->verify_round_count ==
                    serial_statistics[i].verify_round_count &&
                batch_statistics[i]->proposed_token_count ==
                    serial_statistics[i].proposed_token_count &&
                batch_statistics[i]->accepted_token_count ==
                    serial_statistics[i].accepted_token_count,
            row_label + ": statistics differ from Decode's");
    Require(sequences[i].target.caches.empty() &&
                sequences[i].draft_caches.empty(),
            row_label + ": caches kept after the row finished");
  }
}

void TestBatchedRows() {
  {
    const TargetModel model(106);
    const std::vector<BatchRowCase> cases = {
        {{1, 4, 9, 12, 7}, 11, 11},
        {{3, 8, 14, 2, 19, 5, 11}, 6, 6},
        {{2, 6}, 9, 4},
    };
    std::vector<int> plain_tokens;
    for (const BatchRowCase &row_case : cases) {
      const std::vector<int> plain = RunPlainDecode(
          model.decoder, PromptEmbeddings(model.decoder, row_case.prompt_ids),
          row_case.max_new_tokens, "batched rejected rounds");
      plain_tokens.insert(plain_tokens.end(), plain.begin(), plain.end());
    }
    const omni_common::DFlashDraft draft = MakeConstantDraft(
        model.decoder, PickAbsentToken(plain_tokens), kBlockSize, 208);
    RequireBatchMatchesSerial(model, draft, cases, "batched rejected rounds");
  }
  {
    constexpr int kRepeatToken = 5;
    const TargetModel model(102, kRepeatToken);
    const omni_common::DFlashDraft draft =
        MakeConstantDraft(model.decoder, kRepeatToken, kBlockSize, 209);
    // The last row's budget leaves its one round the anchor alone.
    RequireBatchMatchesSerial(model, draft,
                              {
                                  {{2, 6, 11, 15, 3}, 11, 11},
                                  {{4, 7, 1}, 16, 3},
                                  {{9, 1, 13, 5, 2, 8}, 2, 2},
                              },
                              "batched accepted rounds");
  }
}

// A 2-token draft whose zero lm_head ties both logits at 0.0 so argmax picks
// draft index 0 (first_token_id) unless draft_logit_bias masks it, in which
// case argmax switches deterministically to draft index 1 (second_token_id).
omni_common::DFlashDraft
MakeTwoTokenTieDraft(const omni_common::Qwen3Decoder &target,
                     int first_token_id, int second_token_id, int block_size,
                     uint32_t seed) {
  omni_test::TempDir dir("sglang_omni_dflash_test", "two_token_draft");
  const nlohmann::json config = {
      {"block_size", block_size},
      {"mask_token_id", kMaskTokenId},
      {"draft_vocab_size", 2},
      {"aux_hidden_state_layer_ids", {0, 1}},
      {"sample_from_anchor", false},
      {"sliding_window_non_causal", false},
      {"transformer_layer_config",
       {
           {"num_hidden_layers", kDraftLayers},
           {"num_attention_heads", kHeads},
           {"num_key_value_heads", kKvHeads},
           {"head_dim", kHeadDim},
           {"hidden_size", kHiddenSize},
           {"vocab_size", kVocabSize},
           {"rms_norm_eps", kRmsNormEps},
           {"rope_theta", kRopeTheta},
       }},
  };
  {
    std::ofstream out(dir.path() / "config.json");
    out << config.dump(2);
  }

  std::mt19937 rng(seed);
  std::unordered_map<std::string, mx::array> weights;
  weights.emplace("fc.weight",
                  RandomMatrix(rng, {kHiddenSize, 2 * kHiddenSize}, 0.3f));
  weights.emplace("hidden_norm.weight", NormWeights(rng, kHiddenSize));
  weights.emplace("norm.weight", NormWeights(rng, kHiddenSize));
  weights.emplace("lm_head.weight", mx::zeros({2, kHiddenSize}, mx::float32));
  const int32_t d2t_values[2] = {static_cast<int32_t>(first_token_id),
                                 static_cast<int32_t>(second_token_id - 1)};
  weights.emplace("d2t", mx::array(d2t_values, {2}, mx::int32));
  AddQwen3Layers(weights, rng, kDraftLayers, 0.3f);

  mx::save_safetensors((dir.path() / "model.safetensors").string(), weights);

  omni_common::DraftOptions options;
  options.directory = dir.path();
  return omni_common::DFlashDraft(options, target.config());
}

void TestDraftProposalHint() {
  const std::atomic<bool> cancel{false};

  // 1. draft_logit_bias steers both Decode and multi-row DecodeGreedyBatch from
  // a rejected token (0 accepted) to the target's repeating token.
  {
    constexpr int kRepeatToken = 5;
    constexpr int kWrongToken = 12;
    const TargetModel model(102, kRepeatToken);
    const auto &target = model.decoder;
    const omni_common::DFlashDraft draft = MakeTwoTokenTieDraft(
        target, kWrongToken, kRepeatToken, kBlockSize, 210);
    const mx::array draft_mask = draft.BuildDraftLogitMask(
        [](int target_id) { return target_id == kWrongToken; });

    const std::vector<int> prompt_ids = {2, 6, 11, 15, 3};
    const mx::array embeddings = PromptEmbeddings(target, prompt_ids);
    constexpr int kBudget = 11;
    const std::vector<int> plain =
        RunPlainDecode(target, embeddings, kBudget, "mask plain");

    auto run_decode = [&](const omni_common::DraftProposalHint *hint) {
      auto caches = target.NewCaches();
      auto draft_caches = draft.NewCaches();
      std::vector<int> committed;
      const omni_common::DraftStatistics stats = draft.Decode(
          target, embeddings, {}, kBudget, 0,
          [&](int token_id) {
            committed.push_back(token_id);
            return static_cast<int>(committed.size()) >= kBudget;
          },
          cancel, caches, draft_caches, 1.0f, nullptr, nullptr, hint);
      RequireTokensEqual(committed, plain, "draft_logit_bias decode");
      VerifyCaches(target, draft, embeddings, committed, caches, draft_caches,
                   static_cast<int>(prompt_ids.size()) + kBudget - 1,
                   "draft_logit_bias decode");
      return stats;
    };

    const omni_common::DraftStatistics unmasked = run_decode(nullptr);
    omni_common::DraftProposalHint mask_hint;
    mask_hint.draft_logit_bias = &draft_mask;
    const omni_common::DraftStatistics masked = run_decode(&mask_hint);
    Require(unmasked.accepted_token_count == 0,
            "unmasked tie draft must propose the wrong token");
    Require(masked.accepted_token_count == 7 &&
                masked.verify_round_count == 3 &&
                masked.verify_round_count < unmasked.verify_round_count,
            "draft_logit_bias must switch proposals to the accepted token");

    // Multi-row batch with varying lengths and budgets.
    struct BatchCase {
      std::vector<int> prompt;
      int budget;
    };
    const std::vector<BatchCase> cases = {
        {{2, 6, 11, 15, 3}, 11},
        {{4, 7, 1}, 7},
        {{9, 1, 13, 5, 2, 8}, 2},
    };
    auto run_batch = [&](const mx::array *bias) {
      std::vector<omni_common::DraftSequence> sequences;
      std::vector<std::vector<int>> expected(cases.size());
      for (size_t i = 0; i < cases.size(); ++i) {
        const mx::array row_embeddings =
            PromptEmbeddings(target, cases[i].prompt);
        expected[i] = RunPlainDecode(target, row_embeddings, cases[i].budget,
                                     "batch mask plain");
        auto caches = target.NewCaches();
        auto draft_caches = draft.NewCaches();
        const mx::array hidden =
            draft.Prefill(target, row_embeddings, caches, draft_caches);
        sequences.push_back(
            {{std::move(caches), static_cast<int>(cases[i].prompt.size()),
              mx::argmax(target.LastLogits(hidden))},
             std::move(draft_caches),
             cases[i].budget});
      }
      std::vector<std::vector<int>> outputs(cases.size());
      std::vector<omni_common::DraftStatistics> stats(cases.size());
      draft.DecodeGreedyBatch(
          target, sequences,
          [&](size_t i, int token_id) {
            outputs[i].push_back(token_id);
            return static_cast<int>(outputs[i].size()) >= cases[i].budget;
          },
          [&](size_t i, const omni_common::DraftStatistics &row_stats) {
            stats[i] = row_stats;
          },
          bias);
      for (size_t i = 0; i < cases.size(); ++i) {
        RequireTokensEqual(outputs[i], expected[i], "batch draft_logit_bias");
      }
      return stats;
    };

    const auto batch_unmasked = run_batch(nullptr);
    const auto batch_masked = run_batch(&draft_mask);
    Require(batch_unmasked[0].accepted_token_count == 0 &&
                batch_unmasked[1].accepted_token_count == 0,
            "unmasked batch must reject every draft proposal");
    Require(batch_masked[0].accepted_token_count == 7 &&
                batch_masked[0].verify_round_count == 3 &&
                batch_masked[1].accepted_token_count == 4 &&
                batch_masked[1].verify_round_count == 2 &&
                batch_masked[2].verify_round_count == 1,
            "masked batch must accept masked-in proposals across all rows");
  }

  // 2. kReplace and kPrepend proposal overrides against a constant-wrong draft
  // must both preserve exact outputs/caches and measurably change statistics.
  {
    const TargetModel model(104);
    const auto &target = model.decoder;
    const std::vector<int> prompt_ids = {4, 7, 1, 13, 9, 2, 16};
    const mx::array embeddings = PromptEmbeddings(target, prompt_ids);
    constexpr int kMaxNewTokens = 12;

    const std::vector<int> plain =
        RunPlainDecode(target, embeddings, kMaxNewTokens, "override plain");
    const int wrong_id = PickAbsentToken(plain);
    const omni_common::DFlashDraft draft =
        MakeConstantDraft(target, wrong_id, kBlockSize, 207);

    // kReplace: replaces the draft round after plain[0] with plain[1..4].
    omni_common::DraftProposalHint replace_hint;
    replace_hint.propose = [&](int anchor_id,
                               std::span<const int> committed_ids)
        -> omni_common::DraftProposalOverride {
      if (anchor_id == plain[0] && committed_ids.size() == 1) {
        return {omni_common::DraftProposalAction::kReplace,
                {plain[1], plain[2], plain[3], plain[4]}};
      } else {
        return {};
      }
    };
    for (const int budget : {1, 4, kMaxNewTokens}) {
      auto caches = target.NewCaches();
      auto draft_caches = draft.NewCaches();
      std::vector<int> committed;
      const omni_common::DraftStatistics stats = draft.Decode(
          target, embeddings, {}, budget, 0,
          [&](int token_id) {
            committed.push_back(token_id);
            return static_cast<int>(committed.size()) >= budget;
          },
          cancel, caches, draft_caches, 1.0f, nullptr, nullptr, &replace_hint);
      const std::vector<int> expected(plain.begin(), plain.begin() + budget);
      RequireTokensEqual(committed, expected, "kReplace decode");
      VerifyCaches(target, draft, embeddings, committed, caches, draft_caches,
                   static_cast<int>(prompt_ids.size()) + budget - 1,
                   "kReplace decode");
      if (budget == kMaxNewTokens) {
        Require(stats.accepted_token_count == 4 &&
                    stats.verify_round_count == 7,
                "kReplace must accept all 4 replacement tokens and skip 4 "
                "rounds");
      } else if (budget == 4) {
        Require(stats.accepted_token_count == 2 &&
                    stats.verify_round_count == 1,
                "kReplace must clamp proposals to the remaining token budget");
      } else {
      }
    }

    // kPrepend: prepends plain[3..4] ahead of the draft block after plain[2].
    omni_common::DraftProposalHint prepend_hint;
    prepend_hint.propose = [&](int anchor_id,
                               std::span<const int> committed_ids)
        -> omni_common::DraftProposalOverride {
      if (anchor_id == plain[2] && committed_ids.size() == 3) {
        return {omni_common::DraftProposalAction::kPrepend,
                {plain[3], plain[4]}};
      } else {
        return {};
      }
    };
    auto caches = target.NewCaches();
    auto draft_caches = draft.NewCaches();
    std::vector<int> committed;
    const omni_common::DraftStatistics prepend_stats = draft.Decode(
        target, embeddings, {}, kMaxNewTokens, 0,
        [&](int token_id) {
          committed.push_back(token_id);
          return static_cast<int>(committed.size()) >= kMaxNewTokens;
        },
        cancel, caches, draft_caches, 1.0f, nullptr, nullptr, &prepend_hint);
    RequireTokensEqual(committed, plain, "kPrepend decode");
    VerifyCaches(target, draft, embeddings, committed, caches, draft_caches,
                 static_cast<int>(prompt_ids.size()) + kMaxNewTokens - 1,
                 "kPrepend decode");
    // Round 0 (3), Round 1 (3), Round 2 prepend+draft (2+3=5, accepts 2 ->
    // commits 3), Rounds 3..8 (3, 3, 3, 2, 1, 0) => total proposed = 23.
    Require(prepend_stats.accepted_token_count == 2 &&
                prepend_stats.verify_round_count == 9 &&
                prepend_stats.proposed_token_count == 23,
            "kPrepend must prepend tokens ahead of the draft block");

    // When remaining budget leaves no room past the prepended prefix
    // (remaining_tokens <= 1 + prefix.size()), kPrepend must skip ProposeBlocks
    // completely; one token more must invoke ProposeBlocks. A shape-mismatched
    // draft_logit_bias fails inside ProposeBlocks, proving whether it ran.
    {
      const mx::array bad_bias = mx::zeros({kBlockSize, 2}, mx::float32);
      omni_common::DraftProposalHint round0_prepend_hint;
      round0_prepend_hint.draft_logit_bias = &bad_bias;
      round0_prepend_hint.propose = [&](int anchor_id,
                                        std::span<const int> committed_ids)
          -> omni_common::DraftProposalOverride {
        if (anchor_id == plain[0] && committed_ids.size() == 1) {
          return {omni_common::DraftProposalAction::kPrepend,
                  {plain[1], plain[2]}};
        } else {
          return {};
        }
      };

      for (const int budget : {3, 4}) {
        auto tight_caches = target.NewCaches();
        auto tight_draft_caches = draft.NewCaches();
        std::vector<int> tight_committed;
        const omni_common::DraftStatistics tight_stats = draft.Decode(
            target, embeddings, {}, budget, 0,
            [&](int token_id) {
              tight_committed.push_back(token_id);
              return static_cast<int>(tight_committed.size()) >= budget;
            },
            cancel, tight_caches, tight_draft_caches, 1.0f, nullptr, nullptr,
            &round0_prepend_hint);
        const std::vector<int> tight_expected(plain.begin(),
                                              plain.begin() + budget);
        RequireTokensEqual(tight_committed, tight_expected,
                           "kPrepend tight budget decode");
        VerifyCaches(target, draft, embeddings, tight_committed, tight_caches,
                     tight_draft_caches,
                     static_cast<int>(prompt_ids.size()) + budget - 1,
                     "kPrepend tight budget decode");
        Require(tight_stats.accepted_token_count == budget - 2 &&
                    tight_stats.verify_round_count == 1,
                "kPrepend tight budget must finish in one round without draft");
      }

      {
        constexpr int kBoundaryPlusOne = 5;
        bool draft_called = false;
        try {
          auto probe_caches = target.NewCaches();
          auto probe_draft_caches = draft.NewCaches();
          draft.Decode(
              target, embeddings, {}, kBoundaryPlusOne, 0,
              [&](int) { return false; }, cancel, probe_caches,
              probe_draft_caches, 1.0f, nullptr, nullptr, &round0_prepend_hint);
        } catch (const std::invalid_argument &) {
          draft_called = true;
        }
        Require(draft_called, "kPrepend past tight budget boundary must invoke "
                              "ProposeBlocks");

        round0_prepend_hint.draft_logit_bias = nullptr;
        auto boundary_caches = target.NewCaches();
        auto boundary_draft_caches = draft.NewCaches();
        std::vector<int> boundary_committed;
        const omni_common::DraftStatistics boundary_stats = draft.Decode(
            target, embeddings, {}, kBoundaryPlusOne, 0,
            [&](int token_id) {
              boundary_committed.push_back(token_id);
              return static_cast<int>(boundary_committed.size()) >=
                     kBoundaryPlusOne;
            },
            cancel, boundary_caches, boundary_draft_caches, 1.0f, nullptr,
            nullptr, &round0_prepend_hint);
        const std::vector<int> boundary_expected(
            plain.begin(), plain.begin() + kBoundaryPlusOne);
        RequireTokensEqual(boundary_committed, boundary_expected,
                           "kPrepend boundary+1 decode");
        VerifyCaches(target, draft, embeddings, boundary_committed,
                     boundary_caches, boundary_draft_caches,
                     static_cast<int>(prompt_ids.size()) + kBoundaryPlusOne - 1,
                     "kPrepend boundary+1 decode");
        Require(boundary_stats.accepted_token_count == 2 &&
                    boundary_stats.verify_round_count == 2,
                "kPrepend boundary+1 must verify draft token after prefix");
      }
    }
  }
}

} // namespace

int main() {
  try {
    TestVerifyRepetitionPenalty();
    const std::vector<int> baseline_rejected = TestRejectedRounds(1.0f);
    for (float penalty : {1.1f, 0.5f}) {
      Require(TestRejectedRounds(penalty) != baseline_rejected,
              "rejected-round penalty fixture must alter greedy tokens");
    }
    TestAcceptedRounds();
    TestChunkedPrefill();
    TestStopTokens();
    TestPrefillAndPromptGuesses();
    TestPenalizedGuesses();
    TestPlainGuessHandoff();
    for (bool resume : {true, false}) {
      TestAdaptiveProbe(TargetModel(108), 1.0f, resume);
      TestAdaptiveProbe(TargetModel(102, 5), 2.0f, resume);
    }
    TestBatchedRows();
    TestDraftProposalHint();
  } catch (const std::exception &error) {
    std::cerr << "dflash_draft_test failed: " << error.what() << "\n";
    return 1;
  }
  std::cout << "dflash draft tests passed\n";
  return 0;
}
