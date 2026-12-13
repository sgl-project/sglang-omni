// SPDX-License-Identifier: Apache-2.0
#include "cosyvoice3/cosyvoice3_dspark.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "common/kv_cache.h"
#include "common/layers.h"
#include "common/qwen3_decoder.h"
#include "draft_test_utils.h"
#include "mlx/mlx.h"
#include "nlohmann/json.hpp"

namespace {

namespace mx = mlx::core;
using omni_test::NormWeights;
using omni_test::RandomMatrix;
using omni_test::Require;
using omni_test::RequireTokensEqual;

constexpr int kTargetLayers = 2;
constexpr int kDraftLayers = 1;
constexpr int kHeads = 2;
constexpr int kKvHeads = 2;
constexpr int kHeadDim = 32;
constexpr int kHiddenSize =
    kHeads * kHeadDim; // 64 (multiple of quant group 64)
constexpr int kIntermediateSize = 128;
constexpr int kSpeechTokenSize = 24;
constexpr int kTotalVocabSize = 32; // 24 speech + 8 control, stage_mask = 31
constexpr int kUnifiedOffset = 16;
constexpr int kUnifiedVocabSize = kUnifiedOffset + kTotalVocabSize + 4;
constexpr int kUnifiedMaskId = kUnifiedOffset + kTotalVocabSize;
constexpr int kMarkovRank = 8;
constexpr int kBlockSize = 4;
constexpr int kMaxPositionEmbeddings = 256;
constexpr size_t kRepetitionWindow = 10;
constexpr float kRmsNormEps = 1e-6f;
constexpr float kGreedyTemperature = 1e-6f;
constexpr float kRopeTheta = 10000.0f;

cosyvoice3::DSparkTargetSpec
SyntheticTargetSpec(int max_position_embeddings = kMaxPositionEmbeddings) {
  cosyvoice3::DSparkTargetSpec spec;
  spec.hidden_size = kHiddenSize;
  spec.num_hidden_layers = kTargetLayers;
  spec.speech_token_size = kSpeechTokenSize;
  spec.total_vocab_size = kTotalVocabSize;
  spec.unified_speech_offset = kUnifiedOffset;
  spec.max_position_embeddings = max_position_embeddings;
  spec.repetition_window = kRepetitionWindow;
  spec.rms_norm_eps = kRmsNormEps;
  spec.greedy_temperature = kGreedyTemperature;
  return spec;
}

omni_common::Qwen3DecoderConfig MakeTargetDecoderConfig() {
  omni_common::Qwen3DecoderConfig config;
  config.num_hidden_layers = kTargetLayers;
  config.num_attention_heads = kHeads;
  config.num_key_value_heads = kKvHeads;
  config.head_dim = kHeadDim;
  config.rms_norm_eps = kRmsNormEps;
  config.rope_theta = kRopeTheta;
  config.has_query_key_norm = false;
  config.traditional_rope = false;
  config.hidden_size = kHiddenSize;
  config.vocab_size = kTotalVocabSize;
  return config;
}

struct SyntheticTarget {
  explicit SyntheticTarget(uint32_t seed, int forced_token = -1)
      : checkpoint(MakeCheckpoint(seed, forced_token)),
        decoder(checkpoint, "model", MakeTargetDecoderConfig()) {}

  static omni_common::Checkpoint MakeCheckpoint(uint32_t seed,
                                                int forced_token) {
    std::mt19937 rng(seed);
    omni_common::WeightMap weights;
    weights.emplace("model.norm.weight", NormWeights(rng, kHiddenSize));
    omni_test::AddQwen3Layers(weights, rng, "model",
                              {kTargetLayers, kHiddenSize, kIntermediateSize,
                               kHeads, kKvHeads, kHeadDim, false},
                              0.2f);
    if (forced_token >= 0) {
      std::vector<float> embed_vals(
          static_cast<size_t>(kTotalVocabSize * kHiddenSize), 0.0f);
      std::uniform_real_distribution<float> dist(-0.1f, 0.1f);
      for (int t = 0; t < kTotalVocabSize; ++t) {
        for (int d = 0; d < kHiddenSize; ++d) {
          embed_vals[static_cast<size_t>(t * kHiddenSize + d)] =
              (d == 0) ? 3.0f : dist(rng);
        }
      }
      weights.emplace("speech_embedding.weight",
                      mx::array(embed_vals.data(),
                                {kTotalVocabSize, kHiddenSize}, mx::float32));
      std::vector<float> head_vals(
          static_cast<size_t>(kTotalVocabSize * kHiddenSize), 0.0f);
      for (int t = 0; t < kTotalVocabSize; ++t) {
        for (int d = 0; d < kHiddenSize; ++d) {
          head_vals[static_cast<size_t>(t * kHiddenSize + d)] =
              dist(rng) * 0.05f;
        }
      }
      head_vals[static_cast<size_t>(forced_token * kHiddenSize + 0)] = 10.0f;
      weights.emplace("llm_decoder.weight",
                      mx::array(head_vals.data(),
                                {kTotalVocabSize, kHiddenSize}, mx::float32));
    } else {
      weights.emplace("speech_embedding.weight",
                      RandomMatrix(rng, {kTotalVocabSize, kHiddenSize}, 0.5f));
      weights.emplace("llm_decoder.weight",
                      RandomMatrix(rng, {kTotalVocabSize, kHiddenSize}, 0.6f));
    }
    return omni_common::Checkpoint(std::move(weights),
                                   nlohmann::json::object());
  }

  omni_common::Checkpoint checkpoint;
  omni_common::Qwen3Decoder decoder;
};

// Plain greedy reference matching CosyVoice3Model::Generate for greedy mode.
std::pair<std::vector<int>, omni_common::FinishReason>
RunPlainGreedy(const SyntheticTarget &target, const mx::array &prompt_embed,
               const cosyvoice3::DSparkSamplingConfig &sampling) {
  std::vector<omni_common::KVCache> caches = target.decoder.NewCaches();
  const auto forward_last_logits = [&](const mx::array &emb) {
    const mx::array h = target.decoder.Forward(emb, caches);
    const int len = h.shape(1);
    const mx::array last = target.checkpoint.RmsNorm(
        mx::slice(h, {0, len - 1, 0}, {1, len, kHiddenSize}), "model.norm",
        kRmsNormEps);
    const mx::array logits = mx::reshape(
        mx::astype(target.checkpoint.Linear(last, "llm_decoder"), mx::float32),
        {kTotalVocabSize});
    mx::eval(logits);
    return std::vector<float>(logits.data<float>(),
                              logits.data<float>() + kTotalVocabSize);
  };

  std::vector<uint8_t> seen(kTotalVocabSize, 0);
  std::vector<int> tokens;
  auto finish = omni_common::FinishReason::kLength;
  std::vector<float> logits = forward_last_logits(prompt_embed);
  for (int step = 0; step < sampling.max_tokens; ++step) {
    const bool suppress_stop = step < sampling.min_tokens;
    int best_id = 0;
    float best_val = -std::numeric_limits<float>::infinity();
    for (int v = 0; v < kTotalVocabSize; ++v) {
      float val = logits[v];
      if (suppress_stop && v >= kSpeechTokenSize) {
        val = -std::numeric_limits<float>::infinity();
      } else {
      }
      if (sampling.repetition_penalty != 1.0f && seen[v]) {
        val = val > 0.0f ? (val / sampling.repetition_penalty)
                         : (val * sampling.repetition_penalty);
      } else {
      }
      if (val > best_val) {
        best_val = val;
        best_id = v;
      } else {
      }
    }
    if (best_id >= kSpeechTokenSize) {
      finish = omni_common::FinishReason::kStop;
      break;
    } else {
    }
    tokens.push_back(best_id);
    seen[best_id] = 1;
    if (step + 1 < sampling.max_tokens) {
      const mx::array id(&best_id, {1, 1}, mx::int32);
      logits =
          forward_last_logits(target.checkpoint.Embed(id, "speech_embedding"));
    } else {
    }
  }
  return {tokens, finish};
}

void WriteSyntheticDraftDir(const std::filesystem::path &dir,
                            const std::vector<int> &target_stage_ids,
                            uint32_t seed, int block_size = kBlockSize,
                            nlohmann::json config_overrides = {}) {
  const int draft_vocab_size = static_cast<int>(target_stage_ids.size());
  nlohmann::json config = {
      {"speculators_model_type", "dspark"},
      {"markov_head_type", "vanilla"},
      {"markov_rank", kMarkovRank},
      {"aux_hidden_state_layer_ids", {0, 1}},
      {"block_size", block_size},
      {"draft_vocab_size", draft_vocab_size},
      {"mask_token_id", kUnifiedMaskId},
      {"sample_from_anchor", false},
      {"sliding_window_non_causal", false},
      {"transformer_layer_config",
       {
           {"num_hidden_layers", kDraftLayers},
           {"num_attention_heads", kHeads},
           {"num_key_value_heads", kKvHeads},
           {"head_dim", kHeadDim},
           {"hidden_size", kHiddenSize},
           {"vocab_size", kUnifiedVocabSize},
           {"rms_norm_eps", kRmsNormEps},
           {"rope_parameters", {{"rope_theta", kRopeTheta}}},
       }},
  };
  for (const auto &[k, v] : config_overrides.items()) {
    config[k] = v;
  }
  {
    std::ofstream out(dir / "config.json");
    out << config.dump(2);
  }

  std::mt19937 rng(seed);
  std::unordered_map<std::string, mx::array> weights;
  weights.emplace("fc.weight",
                  RandomMatrix(rng, {kHiddenSize, 2 * kHiddenSize}, 0.25f));
  weights.emplace("hidden_norm.weight", NormWeights(rng, kHiddenSize));
  weights.emplace("norm.weight", NormWeights(rng, kHiddenSize));
  // Distinctive row at kUnifiedMaskId so remapping tests can verify it landed
  // in stage_mask_token_id = kTotalVocabSize - 1.
  mx::array embed = RandomMatrix(rng, {kUnifiedVocabSize, kHiddenSize}, 0.4f);
  {
    mx::eval(embed);
    std::vector<float> buf(embed.data<float>(),
                           embed.data<float>() + embed.size());
    for (int d = 0; d < kHiddenSize; ++d) {
      buf[static_cast<size_t>(kUnifiedMaskId * kHiddenSize + d)] = 7.25f;
    }
    embed =
        mx::array(buf.data(), {kUnifiedVocabSize, kHiddenSize}, mx::float32);
  }
  weights.emplace("embed_tokens.weight", embed);
  weights.emplace("lm_head.weight",
                  RandomMatrix(rng, {draft_vocab_size, kHiddenSize}, 0.4f));
  weights.emplace("markov_head.markov_w1.weight",
                  RandomMatrix(rng, {kUnifiedVocabSize, kMarkovRank}, 0.3f));
  weights.emplace("markov_head.markov_w2.weight",
                  RandomMatrix(rng, {draft_vocab_size, kMarkovRank}, 0.3f));
  // Include unused confidence_head and t2d tensors as in the real checkpoint to
  // verify they are ignored cleanly at load time.
  weights.emplace("confidence_head.proj.weight",
                  RandomMatrix(rng, {1, kHiddenSize + kMarkovRank}, 0.1f));
  weights.emplace("confidence_head.proj.bias", mx::zeros({1}, mx::float32));
  weights.emplace("t2d", mx::zeros({kUnifiedVocabSize}, mx::bool_));

  std::vector<int64_t> d2t(static_cast<size_t>(draft_vocab_size));
  for (int i = 0; i < draft_vocab_size; ++i) {
    const int64_t unified_id =
        static_cast<int64_t>(kUnifiedOffset + target_stage_ids[i]);
    d2t[static_cast<size_t>(i)] = unified_id - static_cast<int64_t>(i);
  }
  weights.emplace("d2t", mx::array(d2t.data(), {draft_vocab_size}, mx::int64));
  omni_test::AddQwen3Layers(weights, rng, "",
                            {kDraftLayers, kHiddenSize, kIntermediateSize,
                             kHeads, kKvHeads, kHeadDim, true},
                            0.25f);
  mx::save_safetensors((dir / "model.safetensors").string(), weights);
}

void TestValidationRejectsInvalidCheckpoints() {
  const auto spec = SyntheticTargetSpec();
  const auto expect_throw = [&](const std::string &tag,
                                const nlohmann::json &overrides,
                                const std::string &substr) {
    omni_test::TempDir dir("sglang_omni_cosyvoice3_dspark_test", tag);
    WriteSyntheticDraftDir(dir.path(), {0, 1, 2}, 11, kBlockSize, overrides);
    omni_common::DraftOptions opts;
    opts.directory = dir.path();
    bool threw = false;
    try {
      cosyvoice3::CosyVoice3DSparkDraft draft(opts, spec);
    } catch (const std::exception &err) {
      threw = true;
      Require(std::string(err.what()).find(substr) != std::string::npos,
              tag + ": unexpected error: " + err.what());
    }
    Require(threw, tag + ": expected exception");
  };

  expect_throw("bad_type", {{"speculators_model_type", "dflash"}}, "dspark");
  expect_throw("bad_markov", {{"markov_head_type", "gated"}}, "vanilla");
  expect_throw("bad_mask", {{"mask_token_id", kUnifiedMaskId + 1}}, "mask");
  expect_throw("bad_anchor", {{"sample_from_anchor", true}}, "anchor");
  expect_throw("bad_non_causal", {{"sliding_window_non_causal", true}},
               "bidirectional");
  expect_throw("bad_block", {{"block_size", 1}}, "block size");
  expect_throw("bad_aux_order", {{"aux_hidden_state_layer_ids", {1, 0}}},
               "order");
  expect_throw("bad_aux_range", {{"aux_hidden_state_layer_ids", {0, 2}}},
               "target layer");
}

void TestVocabRemappingAndMaskIsolation() {
  omni_test::TempDir dir("sglang_omni_cosyvoice3_dspark_test", "remap");
  // Include stage_mask_token_id (31) and an out-of-range id (-2) in d2t to
  // verify both are filtered out as unreachable, while {2, 5, 25} survive.
  WriteSyntheticDraftDir(dir.path(), {-2, 2, 5, 25, kTotalVocabSize - 1}, 17);
  omni_common::DraftOptions opts;
  opts.directory = dir.path();
  const cosyvoice3::CosyVoice3DSparkDraft draft(opts, SyntheticTargetSpec());

  Require(draft.stage_mask_token_id() == kTotalVocabSize - 1,
          "unexpected stage_mask_token_id");
  const mx::array &unreach = draft.unreachable_logits();
  mx::eval(unreach);
  const float *u = unreach.data<float>();
  for (int v = 0; v < kTotalVocabSize; ++v) {
    const bool expect_reachable = (v == 2 || v == 5 || v == 25);
    if (expect_reachable) {
      Require(u[v] == 0.0f, "expected reachable stage id " + std::to_string(v));
    } else {
      Require(std::isinf(u[v]) && u[v] < 0.0f,
              "expected unreachable stage id " + std::to_string(v));
    }
  }
  // Verify stage_mask_token_id row in remapped embed_tokens holds 7.25f.
  const int mask_id = draft.stage_mask_token_id();
  const mx::array mask_row =
      mx::astype(draft.checkpoint().Embed(mx::array(&mask_id, {1}, mx::int32),
                                          "embed_tokens"),
                 mx::float32);
  mx::eval(mask_row);
  const float *vals = mask_row.data<float>();
  for (int d = 0; d < kHiddenSize; ++d) {
    Require(std::fabs(vals[d] - 7.25f) < 1e-3f,
            "mask embedding row was not remapped from unified mask id");
  }
}

void TestTargetProbabilitiesExactRasAndStability() {
  // Case 1: stop_suppressed masks control token 3; recent = {0} triggers exact
  // analytical RAS redraw with dominant token 0.
  {
    const std::vector<float> logits = {14.0f, 1.0f, 0.0f, 5.0f};
    const std::vector<uint8_t> seen = {0, 0, 0, 0};
    const std::vector<int> recent = {0, 0, -1}; // duplicate 0 + padding -1
    const auto probs = cosyvoice3::ComputeTargetProbabilities(
        logits.data(), /*speech_token_size=*/3, /*total_vocab_size=*/4, seen,
        /*stop_suppressed=*/true, /*repetition_penalty=*/1.0f,
        /*temperature=*/1.0f, /*top_k=*/2, /*top_p=*/0.99f, recent);

    Require(probs.size() == 4, "probs size");
    const double sum = std::accumulate(probs.begin(), probs.end(), 0.0);
    Require(std::fabs(sum - 1.0) < 1e-9,
            "probabilities must sum to 1, got " + std::to_string(sum));
    Require(probs[3] == 0.0, "stop token must be masked when stop_suppressed");
    const double expected_p1 = std::exp(1.0) / (std::exp(1.0) + 1.0);
    const double expected_p2 = 1.0 / (std::exp(1.0) + 1.0);
    Require(probs[0] < 1e-5, "repeated dominant token 0 should redraw away");
    Require(std::fabs(probs[1] - expected_p1) < 1e-4,
            "RAS redraw p1 mismatch: " + std::to_string(probs[1]));
    Require(std::fabs(probs[2] - expected_p2) < 1e-4,
            "RAS redraw p2 mismatch: " + std::to_string(probs[2]));
  }

  // Case 2: Low positive temperatures where exp(scaled - max) underflows for
  // alternatives before excluding the repeated candidate. Log-space recentering
  // must still redraw onto token 1 with unit probability and stay finite.
  for (const float low_temp : {0.001f, 0.002f, 0.005f}) {
    const std::vector<float> logits = {2.0f, 1.0f, 0.0f, -10.0f};
    const std::vector<uint8_t> seen = {0, 0, 0, 0};
    const std::vector<int> recent = {0};
    const auto probs = cosyvoice3::ComputeTargetProbabilities(
        logits.data(), /*speech_token_size=*/3, /*total_vocab_size=*/4, seen,
        /*stop_suppressed=*/false, /*repetition_penalty=*/1.0f, low_temp,
        /*top_k=*/4, /*top_p=*/1.0f, recent);
    double sum = 0.0;
    for (double p : probs) {
      Require(std::isfinite(p) && p >= 0.0,
              "non-finite or negative RAS probability at temp=" +
                  std::to_string(low_temp));
      sum += p;
    }
    Require(std::fabs(sum - 1.0) < 1e-9,
            "low-temp RAS sum != 1 at temp=" + std::to_string(low_temp));
    Require(probs[0] < 1e-12, "low-temp RAS must not retain repeated token 0");
    Require(std::fabs(probs[1] - 1.0) < 1e-9,
            "low-temp RAS must select token 1");
  }

  // Case 3: Two distinct repeated tokens in recent both carry nucleus mass;
  // each redraw excludes only itself and preserves mass redrawn onto the other.
  {
    const std::vector<float> logits = {1.0f, 1.0f, 0.0f, -1e9f};
    const std::vector<uint8_t> seen = {0, 0, 0, 0};
    const std::vector<int> recent = {0, 1};
    const auto probs = cosyvoice3::ComputeTargetProbabilities(
        logits.data(), /*speech_token_size=*/3, /*total_vocab_size=*/4, seen,
        /*stop_suppressed=*/true, /*repetition_penalty=*/1.0f,
        /*temperature=*/1.0f, /*top_k=*/3, /*top_p=*/1.0f, recent);
    const double e1 = std::exp(1.0);
    const double z_full = 2.0 * e1 + 1.0;
    const double n0 = e1 / z_full;
    const double n1 = e1 / z_full;
    const double n2 = 1.0 / z_full;
    const double z_other = e1 + 1.0;
    const double expected_0 = n1 * (e1 / z_other);
    const double expected_1 = n0 * (e1 / z_other);
    const double expected_2 = n2 + (n0 + n1) * (1.0 / z_other);
    Require(std::fabs(probs[0] - expected_0) < 1e-9, "multi-window p0");
    Require(std::fabs(probs[1] - expected_1) < 1e-9, "multi-window p1");
    Require(std::fabs(probs[2] - expected_2) < 1e-9, "multi-window p2");
  }
}

void TestStochasticRejectionSamplingLossless() {
  // Verify VerifyDraftBlock recovers exact TargetProbabilities (including RAS
  // redraw and repetition penalty) even with a heavily mismatched draft.
  constexpr int kSpeech = 5;
  constexpr int kVocab = 6;
  const std::vector<float> target_row = {2.0f, 1.4f, 0.8f, 0.2f, -0.5f, 1.0f};
  std::vector<float> target_logits;
  target_logits.insert(target_logits.end(), target_row.begin(),
                       target_row.end());
  target_logits.insert(target_logits.end(), target_row.begin(),
                       target_row.end());
  // Skewed draft logits that strongly prefer token 3 instead of token 0.
  const std::vector<float> draft_logits = {0.1f, 0.2f,  0.3f,
                                           2.5f, -0.2f, -1e9f};
  const std::vector<uint8_t> seen = {0, 1, 0, 0, 0, 0};
  const std::vector<int> recent = {0, -1, -1};
  cosyvoice3::DSparkSamplingConfig cfg;
  cfg.temperature = 0.8f;
  cfg.top_p = 0.9f;
  cfg.top_k = 4;
  cfg.repetition_penalty = 1.21f;
  cfg.min_tokens = 5;
  cfg.max_tokens = 20;

  const auto exact = cosyvoice3::ComputeTargetProbabilities(
      target_row.data(), kSpeech, kVocab, seen, /*stop_suppressed=*/true,
      cfg.repetition_penalty, cfg.temperature, cfg.top_k, cfg.top_p, recent);

  std::vector<double> q(kVocab);
  double max_q = -1e30;
  for (int v = 0; v < kVocab; ++v) {
    max_q =
        std::max(max_q, static_cast<double>(draft_logits[v]) / cfg.temperature);
  }
  double sum_q = 0.0;
  for (int v = 0; v < kVocab; ++v) {
    q[v] = std::exp(static_cast<double>(draft_logits[v]) / cfg.temperature -
                    max_q);
    sum_q += q[v];
  }
  for (double &p : q) {
    p /= sum_q;
  }

  std::mt19937_64 draft_rng(123);
  std::mt19937_64 verify_rng(456);
  std::discrete_distribution<int> draft_dist(q.begin(), q.end());
  constexpr int kTrials = 30000;
  std::vector<int> counts(kVocab, 0);
  for (int t = 0; t < kTrials; ++t) {
    const int32_t proposed = static_cast<int32_t>(draft_dist(draft_rng));
    const auto res = cosyvoice3::VerifyDraftBlock(
        target_logits.data(), draft_logits.data(), &proposed,
        /*verify_count=*/2, kSpeech, kVocab, seen, recent,
        /*committed_token_count=*/1, cfg, kGreedyTemperature, verify_rng);
    const int emitted = (res.accepted_count >= 1) ? proposed : res.bonus_token;
    Require(emitted >= 0 && emitted < kVocab, "invalid emitted token");
    ++counts[static_cast<size_t>(emitted)];
  }
  for (int v = 0; v < kVocab; ++v) {
    const double empirical = static_cast<double>(counts[v]) / kTrials;
    Require(std::fabs(empirical - exact[v]) < 0.015,
            "rejection sampling distribution mismatch at token " +
                std::to_string(v) + ": got " + std::to_string(empirical) +
                ", expected " + std::to_string(exact[v]));
  }
}

void TestGreedyExactParityAndCacheAlignment() {
  const auto spec = SyntheticTargetSpec();
  // Test both a repeating target (100% draft acceptance when draft only
  // proposes token 5) and a general random target (partial/zero acceptance)
  // with repetition_penalty + min_tokens + both unquantized and 8-bit draft.
  for (const int forced_token : {5, -1}) {
    const SyntheticTarget target(forced_token >= 0 ? 101 : 202, forced_token);
    std::vector<int> draft_vocab;
    if (forced_token >= 0) {
      draft_vocab = {forced_token};
    } else {
      for (int v = 0; v < kTotalVocabSize - 1; ++v) {
        draft_vocab.push_back(v);
      }
    }
    omni_test::TempDir dir("sglang_omni_cosyvoice3_dspark_test",
                           forced_token >= 0 ? "greedy_match"
                                             : "greedy_random");
    WriteSyntheticDraftDir(dir.path(), draft_vocab, 303);

    const std::vector<int> prompt_ids = {1, 3, 7, 2};
    const mx::array prompt_embed = target.checkpoint.Embed(
        mx::array(prompt_ids.data(), {1, static_cast<int>(prompt_ids.size())},
                  mx::int32),
        "speech_embedding");
    mx::eval(prompt_embed);

    cosyvoice3::DSparkSamplingConfig sampling;
    sampling.temperature = 0.0f;
    sampling.top_k = 1;
    sampling.repetition_penalty = (forced_token >= 0) ? 1.0f : 1.21f;
    sampling.min_tokens = 4;
    sampling.max_tokens = 14;

    const auto [plain_tokens, plain_finish] =
        RunPlainGreedy(target, prompt_embed, sampling);

    for (const int draft_bits : {0, 8}) {
      omni_common::DraftOptions opts;
      opts.directory = dir.path();
      opts.quantization_bits = draft_bits;
      opts.policy = omni_common::DraftPolicy::kFixed;
      const cosyvoice3::CosyVoice3DSparkDraft draft(opts, spec);

      std::vector<omni_common::KVCache> target_caches;
      std::vector<omni_common::KVCache> draft_caches;
      std::vector<int> streamed;
      const std::atomic<bool> cancel(false);
      const auto result = draft.Decode(
          target.decoder, target.checkpoint, prompt_embed, sampling, cancel,
          [&](int tok) { streamed.push_back(tok); }, &target_caches,
          &draft_caches);

      const std::string label = "forced=" + std::to_string(forced_token) +
                                " bits=" + std::to_string(draft_bits);
      RequireTokensEqual(result.speech_tokens, plain_tokens, label);
      RequireTokensEqual(streamed, plain_tokens, label + " callback");
      Require(result.finish_reason == plain_finish, label + " finish_reason");
      Require(result.statistics.verify_round_count > 0, label + " rounds");
      Require(result.statistics.proposed_token_count > 0, label + " proposed");
      if (forced_token >= 0) {
        Require(result.statistics.accepted_token_count ==
                    result.statistics.proposed_token_count,
                label + " expected 100% acceptance on repeating target");
      } else {
      }
      if (result.finish_reason == omni_common::FinishReason::kLength) {
        const int expected_offset = static_cast<int>(prompt_ids.size()) +
                                    static_cast<int>(plain_tokens.size()) - 1;
        Require(target_caches[0].offset() == expected_offset,
                label + " target cache offset mismatch");
        Require(draft_caches[0].offset() == expected_offset,
                label + " draft cache offset mismatch");
      } else {
      }
    }
  }
}

void TestStochasticDecodeDeterminismAndCancellation() {
  const auto spec = SyntheticTargetSpec();
  const SyntheticTarget target(404);
  std::vector<int> draft_vocab;
  for (int v = 0; v < kTotalVocabSize - 1; ++v) {
    draft_vocab.push_back(v);
  }
  omni_test::TempDir dir("sglang_omni_cosyvoice3_dspark_test", "stochastic");
  WriteSyntheticDraftDir(dir.path(), draft_vocab, 505);
  omni_common::DraftOptions opts;
  opts.directory = dir.path();
  opts.policy = omni_common::DraftPolicy::kFixed;
  const cosyvoice3::CosyVoice3DSparkDraft draft(opts, spec);

  const std::vector<int> prompt_ids = {2, 4, 6};
  const mx::array prompt_embed = target.checkpoint.Embed(
      mx::array(prompt_ids.data(), {1, static_cast<int>(prompt_ids.size())},
                mx::int32),
      "speech_embedding");
  mx::eval(prompt_embed);

  cosyvoice3::DSparkSamplingConfig sampling;
  sampling.temperature = 0.7f;
  sampling.top_p = 0.8f;
  sampling.top_k = 8;
  sampling.repetition_penalty = 1.21f;
  sampling.seed = 999;
  sampling.min_tokens = 6;
  sampling.max_tokens = 12;

  const std::atomic<bool> cancel(false);
  const auto run1 = draft.Decode(target.decoder, target.checkpoint,
                                 prompt_embed, sampling, cancel, [](int) {});
  const auto run2 = draft.Decode(target.decoder, target.checkpoint,
                                 prompt_embed, sampling, cancel, [](int) {});
  RequireTokensEqual(run1.speech_tokens, run2.speech_tokens,
                     "seeded stochastic determinism");
  Require(static_cast<int>(run1.speech_tokens.size()) >= sampling.min_tokens,
          "stopped before min_tokens");

  std::atomic<bool> cancel_mid(false);
  bool cancelled = false;
  try {
    draft.Decode(target.decoder, target.checkpoint, prompt_embed, sampling,
                 cancel_mid, [&](int) { cancel_mid.store(true); });
  } catch (const omni_common::GenerationCancelled &) {
    cancelled = true;
  }
  Require(cancelled, "expected GenerationCancelled");
}

void TestAdaptivePolicyAndStopOnAcceptedProposal() {
  const auto spec = SyntheticTargetSpec();
  // Adaptive policy over a 40-token decode exercises the plain speed probe and
  // either resumes with aligned caches or backs off to plain decoding; either
  // way greedy tokens must equal plain decoding exactly.
  {
    const SyntheticTarget target(606);
    std::vector<int> draft_vocab;
    for (int v = 0; v < kTotalVocabSize - 1; ++v) {
      draft_vocab.push_back(v);
    }
    omni_test::TempDir dir("sglang_omni_cosyvoice3_dspark_test", "adaptive");
    WriteSyntheticDraftDir(dir.path(), draft_vocab, 707);
    const std::vector<int> prompt_ids = {1, 2, 3};
    const mx::array prompt_embed = target.checkpoint.Embed(
        mx::array(prompt_ids.data(), {1, static_cast<int>(prompt_ids.size())},
                  mx::int32),
        "speech_embedding");
    mx::eval(prompt_embed);

    cosyvoice3::DSparkSamplingConfig sampling;
    sampling.temperature = 0.0f;
    sampling.top_k = 1;
    sampling.repetition_penalty = 1.21f;
    sampling.min_tokens = 40;
    sampling.max_tokens = 40;

    const auto [plain_tokens, plain_finish] =
        RunPlainGreedy(target, prompt_embed, sampling);

    omni_common::DraftOptions opts;
    opts.directory = dir.path();
    opts.policy = omni_common::DraftPolicy::kAdaptive;
    const cosyvoice3::CosyVoice3DSparkDraft draft(opts, spec);
    const std::atomic<bool> cancel(false);
    const auto result =
        draft.Decode(target.decoder, target.checkpoint, prompt_embed, sampling,
                     cancel, [](int) {});
    RequireTokensEqual(result.speech_tokens, plain_tokens, "adaptive greedy");
    Require(result.finish_reason == plain_finish, "adaptive finish_reason");
  }

  // Stop token accepted mid-block: target forces control token kSpeechTokenSize
  // once min_tokens (2) is reached, and draft proposes kSpeechTokenSize.
  {
    const int stop_token = kSpeechTokenSize;
    const SyntheticTarget target(808, stop_token);
    omni_test::TempDir dir("sglang_omni_cosyvoice3_dspark_test",
                           "stop_mid_block");
    WriteSyntheticDraftDir(dir.path(), {0, stop_token}, 909);
    const std::vector<int> prompt_ids = {0, 1};
    const mx::array prompt_embed = target.checkpoint.Embed(
        mx::array(prompt_ids.data(), {1, static_cast<int>(prompt_ids.size())},
                  mx::int32),
        "speech_embedding");
    mx::eval(prompt_embed);

    cosyvoice3::DSparkSamplingConfig sampling;
    sampling.temperature = 0.0f;
    sampling.top_k = 1;
    sampling.repetition_penalty = 1.0f;
    sampling.min_tokens = 2;
    sampling.max_tokens = 12;

    const auto [plain_tokens, plain_finish] =
        RunPlainGreedy(target, prompt_embed, sampling);
    Require(plain_finish == omni_common::FinishReason::kStop,
            "expected plain stop");
    Require(static_cast<int>(plain_tokens.size()) == 2,
            "expected plain stop right at min_tokens");

    omni_common::DraftOptions opts;
    opts.directory = dir.path();
    opts.policy = omni_common::DraftPolicy::kFixed;
    const cosyvoice3::CosyVoice3DSparkDraft draft(opts, spec);
    const std::atomic<bool> cancel(false);
    const auto result =
        draft.Decode(target.decoder, target.checkpoint, prompt_embed, sampling,
                     cancel, [](int) {});
    RequireTokensEqual(result.speech_tokens, plain_tokens, "stop mid-block");
    Require(result.finish_reason == omni_common::FinishReason::kStop,
            "stop mid-block finish_reason");
  }
}

void TestContextLimitEnforced() {
  constexpr int kSmallContext = 8;
  const SyntheticTarget target(1001, /*forced_token=*/5);
  omni_test::TempDir dir("sglang_omni_cosyvoice3_dspark_test", "context_limit");
  WriteSyntheticDraftDir(dir.path(), {5}, 1002);
  omni_common::DraftOptions opts;
  opts.directory = dir.path();
  opts.policy = omni_common::DraftPolicy::kFixed;
  const cosyvoice3::CosyVoice3DSparkDraft draft(
      opts, SyntheticTargetSpec(kSmallContext));
  const std::atomic<bool> cancel(false);

  // 1. Prompt longer than max_position_embeddings fails before prefill.
  {
    const std::vector<int> oversized_prompt(kSmallContext + 1, 1);
    const mx::array prompt_embed = target.checkpoint.Embed(
        mx::array(oversized_prompt.data(), {1, kSmallContext + 1}, mx::int32),
        "speech_embedding");
    mx::eval(prompt_embed);
    cosyvoice3::DSparkSamplingConfig sampling;
    sampling.temperature = 0.0f;
    sampling.top_k = 1;
    sampling.max_tokens = 2;
    bool threw = false;
    try {
      draft.Decode(target.decoder, target.checkpoint, prompt_embed, sampling,
                   cancel, [](int) {});
    } catch (const std::invalid_argument &err) {
      threw = std::string(err.what()).find("exceeds") != std::string::npos;
    }
    Require(threw, "oversized prompt must throw invalid_argument");
  }

  // 2. Decode fitting exactly within kSmallContext (prompt=4 + 5 generated =>
  // final cache offset 8) succeeds even though block_size=4 would look ahead.
  {
    const std::vector<int> prompt_ids = {1, 2, 3, 4};
    const mx::array prompt_embed = target.checkpoint.Embed(
        mx::array(prompt_ids.data(), {1, 4}, mx::int32), "speech_embedding");
    mx::eval(prompt_embed);
    cosyvoice3::DSparkSamplingConfig sampling;
    sampling.temperature = 0.0f;
    sampling.top_k = 1;
    sampling.repetition_penalty = 1.0f;
    sampling.min_tokens = 5;
    sampling.max_tokens = 5;
    const auto res = draft.Decode(target.decoder, target.checkpoint,
                                  prompt_embed, sampling, cancel, [](int) {});
    Require(static_cast<int>(res.speech_tokens.size()) == 5,
            "exact-fit context decode should succeed");
  }

  // 3. Decode growing past kSmallContext (prompt=4, max_tokens=6 needs a
  // forward at cache offset 8) throws invalid_argument just like plain decode.
  {
    const std::vector<int> prompt_ids = {1, 2, 3, 4};
    const mx::array prompt_embed = target.checkpoint.Embed(
        mx::array(prompt_ids.data(), {1, 4}, mx::int32), "speech_embedding");
    mx::eval(prompt_embed);
    cosyvoice3::DSparkSamplingConfig sampling;
    sampling.temperature = 0.0f;
    sampling.top_k = 1;
    sampling.repetition_penalty = 1.0f;
    sampling.min_tokens = 6;
    sampling.max_tokens = 6;
    bool threw = false;
    try {
      draft.Decode(target.decoder, target.checkpoint, prompt_embed, sampling,
                   cancel, [](int) {});
    } catch (const std::invalid_argument &err) {
      threw = std::string(err.what()).find("exceeds") != std::string::npos;
    }
    Require(threw, "decode exceeding context must throw invalid_argument");
  }
}

} // namespace

int main() {
  TestValidationRejectsInvalidCheckpoints();
  TestVocabRemappingAndMaskIsolation();
  TestTargetProbabilitiesExactRasAndStability();
  TestStochasticRejectionSamplingLossless();
  TestGreedyExactParityAndCacheAlignment();
  TestStochasticDecodeDeterminismAndCancellation();
  TestAdaptivePolicyAndStopOnAcceptedProposal();
  TestContextLimitEnforced();
  std::cout << "cosyvoice3 dspark tests passed\n";
  return 0;
}
