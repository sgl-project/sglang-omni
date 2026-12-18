// SPDX-License-Identifier: Apache-2.0
#include "cosyvoice3/cosyvoice3_dspark.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "common/generation.h"
#include "common/kv_cache.h"
#include "common/layers.h"
#include "common/qwen3_decoder.h"
#include "cosyvoice3/cosyvoice3_model.h"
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
constexpr int kSpeechTokenSize = cosyvoice3::kSpeechTokenSize;
constexpr int kTotalVocabSize = cosyvoice3::kTotalSpeechVocabularySize;
// The draft's unified vocabulary: a few ids before the speech ids, which the
// draft's mask token follows.
constexpr int kUnifiedOffset = 16;
constexpr int kUnifiedVocabSize = kUnifiedOffset + kTotalVocabSize + 4;
constexpr int kUnifiedMaskId = kUnifiedOffset + kTotalVocabSize;
constexpr int kMarkovRank = 8;
constexpr int kBlockSize = 4;
constexpr float kRmsNormEps = 1e-6f;
constexpr float kRopeTheta = 10000.0f;

omni_test::Qwen3LayerShape LayerShape(int num_layers, bool has_qk_norm) {
  return {num_layers, kHiddenSize, kIntermediateSize, kHeads,
          kKvHeads,   kHeadDim,    has_qk_norm};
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
                              LayerShape(kTargetLayers, false), 0.2f);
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

cosyvoice3::GeneratedSpeech Decode(
    const SyntheticTarget &target, const mx::array &prompt_embeddings,
    const cosyvoice3::SamplingOptions &options, int min_tokens, int max_tokens,
    const cosyvoice3::CosyVoice3DSparkDraft *draft,
    const std::atomic<bool> &cancel,
    const std::function<void(int)> &on_token = [](int) {}) {
  return cosyvoice3::DecodeSpeechTokens(target.decoder, target.checkpoint,
                                        prompt_embeddings, options, min_tokens,
                                        max_tokens, draft, cancel, on_token);
}

cosyvoice3::CosyVoice3DSparkDraft
LoadDraft(const std::filesystem::path &directory, int quantization_bits = 0,
          omni_common::DraftPolicy policy = omni_common::DraftPolicy::kFixed) {
  omni_common::DraftOptions options;
  options.directory = directory;
  options.quantization_bits = quantization_bits;
  options.policy = policy;
  return cosyvoice3::CosyVoice3DSparkDraft(options, MakeTargetDecoderConfig(),
                                           kUnifiedOffset);
}

mx::array PromptEmbeddings(const SyntheticTarget &target,
                           const std::vector<int> &prompt_ids) {
  const mx::array embeddings = target.checkpoint.Embed(
      mx::array(prompt_ids.data(), {1, static_cast<int>(prompt_ids.size())},
                mx::int32),
      "speech_embedding");
  mx::eval(embeddings);
  return embeddings;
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
  omni_test::AddQwen3Layers(weights, rng, "", LayerShape(kDraftLayers, true),
                            0.25f);
  mx::save_safetensors((dir / "model.safetensors").string(), weights);
}

void TestValidationRejectsInvalidCheckpoints() {
  const auto expect_throw = [&](const std::string &tag,
                                const nlohmann::json &overrides,
                                const std::string &substr) {
    omni_test::TempDir dir("sglang_omni_cosyvoice3_dspark_test", tag);
    WriteSyntheticDraftDir(dir.path(), {0, 1, 2}, 11, kBlockSize, overrides);
    bool threw = false;
    try {
      LoadDraft(dir.path());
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
  // The draft maps an id before the speech ids, the stop the mask row takes
  // and one past the stage vocabulary; only 2, 5 and 25 can be proposed.
  WriteSyntheticDraftDir(dir.path(), {-2, 2, 5, 25, kTotalVocabSize - 1}, 17);
  const cosyvoice3::CosyVoice3DSparkDraft draft = LoadDraft(dir.path());
  const int mask_id = kTotalVocabSize - 1;
  const mx::array mask_row =
      mx::astype(draft.checkpoint().Embed(mx::array(&mask_id, {1}, mx::int32),
                                          "embed_tokens"),
                 mx::float32);
  mx::eval(mask_row);
  for (int d = 0; d < kHiddenSize; ++d) {
    Require(std::fabs(mask_row.data<float>()[d] - 7.25f) < 1e-3f,
            "mask embedding row was not remapped from unified mask id");
  }
  cosyvoice3::SamplingOptions options;
  options.temperature = 1.0f;
  options.top_k = 0;
  options.repetition_penalty = 1.0f;
  std::vector<uint8_t> seen(kTotalVocabSize, 0);
  mx::array random_key = mx::random::key(5);
  for (int trial = 0; trial < 32; ++trial) {
    std::vector<omni_common::KVCache> draft_caches = draft.NewCaches();
    const auto [proposed_ids, draft_logits] = draft.ProposeBlock(
        3, kBlockSize - 1, seen, 10, options, 0, random_key, draft_caches);
    mx::eval({proposed_ids, draft_logits});
    for (int i = 0; i < kBlockSize - 1; ++i) {
      const int token_id = proposed_ids.data<int32_t>()[i];
      Require(token_id == 2 || token_id == 5 || token_id == 25,
              "proposed unreachable id " + std::to_string(token_id));
    }
  }
}

void TestTargetProbabilitiesExactRasAndStability() {
  // 4-token toy vocab: speech tokens 0, 1, 2; control token 3.
  // Case 1: stop_suppressed masks control token 3; recent = {0} triggers exact
  // analytical RAS redraw with dominant token 0 (testing float64 stability).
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
  // Token 0 has ~1.0 nucleus mass and is in recent window -> almost all mass
  // redraws onto tokens 1 and 2 in ratio exp(1) : exp(0)!
  const double expected_p1 = std::exp(1.0) / (std::exp(1.0) + 1.0);
  const double expected_p2 = 1.0 / (std::exp(1.0) + 1.0);
  Require(probs[0] < 1e-5, "repeated dominant token 0 should redraw away");
  Require(std::fabs(probs[1] - expected_p1) < 1e-4,
          "RAS redraw p1 mismatch: " + std::to_string(probs[1]));
  Require(std::fabs(probs[2] - expected_p2) < 1e-4,
          "RAS redraw p2 mismatch: " + std::to_string(probs[2]));
}

void TestStochasticRejectionSamplingLossless() {
  // Verify VerifyDraftBlock recovers exact TargetProbabilities (including RAS
  // redraw and repetition penalty) even with a heavily mismatched draft!
  constexpr int kSpeech = 5;
  constexpr int kVocab = 6;
  const std::vector<float> target_row = {2.0f, 1.4f, 0.8f, 0.2f, -0.5f, 1.0f};
  // Verify 1 proposal -> 2 rows of target_logits.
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
  cosyvoice3::SamplingOptions cfg;
  cfg.temperature = 0.8f;
  cfg.top_p = 0.9f;
  cfg.top_k = 4;
  cfg.repetition_penalty = 1.21f;
  const int min_tokens = 5;

  const auto exact = cosyvoice3::ComputeTargetProbabilities(
      target_row.data(), kSpeech, kVocab, seen, /*stop_suppressed=*/true,
      cfg.repetition_penalty, cfg.temperature, cfg.top_k, cfg.top_p, recent);

  // Build draft distribution q = softmax(draft_logits / temperature).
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
        /*committed_token_count=*/1, cfg, min_tokens, verify_rng);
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

void TestGreedyExactParity() {
  // A target that always predicts token 5 with a draft that only proposes it
  // accepts every proposal; a random target and draft accept few. Both with
  // the repetition penalty, a minimum length and an 8-bit draft.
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
    const mx::array prompt_embed = PromptEmbeddings(target, {1, 3, 7, 2});
    cosyvoice3::SamplingOptions options;
    options.temperature = 0.0f;
    options.top_k = 1;
    options.repetition_penalty = (forced_token >= 0) ? 1.0f : 1.21f;
    const std::atomic<bool> cancel(false);
    const cosyvoice3::GeneratedSpeech plain =
        Decode(target, prompt_embed, options, 4, 14, nullptr, cancel);

    for (const int draft_bits : {0, 8}) {
      const cosyvoice3::CosyVoice3DSparkDraft draft =
          LoadDraft(dir.path(), draft_bits);
      std::vector<int> streamed;
      const cosyvoice3::GeneratedSpeech drafted =
          Decode(target, prompt_embed, options, 4, 14, &draft, cancel,
                 [&](int token_id) { streamed.push_back(token_id); });
      const std::string label = "forced=" + std::to_string(forced_token) +
                                " bits=" + std::to_string(draft_bits);
      RequireTokensEqual(drafted.speech_tokens, plain.speech_tokens, label);
      RequireTokensEqual(streamed, plain.speech_tokens, label + " callback");
      Require(drafted.finish_reason == plain.finish_reason,
              label + " finish_reason");
      const omni_common::DraftStatistics &statistics = drafted.draft_statistics;
      Require(statistics.verify_round_count > 0, label + " rounds");
      Require(statistics.proposed_token_count > 0, label + " proposed");
      if (forced_token >= 0) {
        Require(statistics.accepted_token_count ==
                    statistics.proposed_token_count,
                label + " expected 100% acceptance on repeating target");
      } else {
      }
    }
  }
}

void TestStochasticDecodeDeterminismAndCancellation() {
  const SyntheticTarget target(404);
  std::vector<int> draft_vocab;
  for (int v = 0; v < kTotalVocabSize - 1; ++v) {
    draft_vocab.push_back(v);
  }
  omni_test::TempDir dir("sglang_omni_cosyvoice3_dspark_test", "stochastic");
  WriteSyntheticDraftDir(dir.path(), draft_vocab, 505);
  const cosyvoice3::CosyVoice3DSparkDraft draft = LoadDraft(dir.path());
  const mx::array prompt_embed = PromptEmbeddings(target, {2, 4, 6});
  cosyvoice3::SamplingOptions options;
  options.temperature = 0.7f;
  options.top_p = 0.8f;
  options.top_k = 8;
  options.repetition_penalty = 1.21f;
  options.seed = 999;
  const std::atomic<bool> cancel(false);
  const auto run1 =
      Decode(target, prompt_embed, options, 6, 12, &draft, cancel);
  const auto run2 =
      Decode(target, prompt_embed, options, 6, 12, &draft, cancel);
  RequireTokensEqual(run1.speech_tokens, run2.speech_tokens,
                     "seeded stochastic determinism");
  Require(static_cast<int>(run1.speech_tokens.size()) >= 6,
          "stopped before min_tokens");

  std::atomic<bool> cancel_mid(false);
  bool cancelled = false;
  try {
    Decode(target, prompt_embed, options, 6, 12, &draft, cancel_mid,
           [&](int) { cancel_mid.store(true); });
  } catch (const omni_common::GenerationCancelled &) {
    cancelled = true;
  }
  Require(cancelled, "expected GenerationCancelled");
}

void TestAdaptivePolicyAndStopOnAcceptedProposal() {
  // Adaptive drafting over an 80-token decode probes plain decoding and either
  // resumes the draft or finishes plainly; either way greedy tokens equal
  // plain decoding's. A draft that always agrees resumes, one that never does
  // backs off.
  for (const bool agreeing : {true, false}) {
    const SyntheticTarget target(606, agreeing ? 9 : -1);
    std::vector<int> draft_vocab;
    if (agreeing) {
      draft_vocab = {9};
    } else {
      for (int v = 0; v < kTotalVocabSize - 1; ++v) {
        draft_vocab.push_back(v);
      }
    }
    omni_test::TempDir dir("sglang_omni_cosyvoice3_dspark_test",
                           agreeing ? "adaptive_agreeing" : "adaptive");
    WriteSyntheticDraftDir(dir.path(), draft_vocab, 707);
    const mx::array prompt_embed = PromptEmbeddings(target, {1, 2, 3});
    cosyvoice3::SamplingOptions options;
    options.temperature = 0.0f;
    options.top_k = 1;
    options.repetition_penalty = agreeing ? 1.0f : 1.21f;
    const std::atomic<bool> cancel(false);
    const auto plain =
        Decode(target, prompt_embed, options, 80, 80, nullptr, cancel);
    const cosyvoice3::CosyVoice3DSparkDraft draft =
        LoadDraft(dir.path(), 0, omni_common::DraftPolicy::kAdaptive);
    const auto drafted =
        Decode(target, prompt_embed, options, 80, 80, &draft, cancel);
    RequireTokensEqual(drafted.speech_tokens, plain.speech_tokens,
                       "adaptive greedy");
    Require(drafted.finish_reason == plain.finish_reason,
            "adaptive finish_reason");
    Require(draft.plain_seconds_per_token() > 0.0,
            "adaptive drafting never probed plain decoding");
  }

  // Stop token accepted mid-block: target forces control token kSpeechTokenSize
  // once min_tokens (2) is reached, and draft proposes kSpeechTokenSize.
  {
    const int stop_token = kSpeechTokenSize;
    const SyntheticTarget target(808, stop_token);
    omni_test::TempDir dir("sglang_omni_cosyvoice3_dspark_test",
                           "stop_mid_block");
    WriteSyntheticDraftDir(dir.path(), {0, stop_token}, 909);
    const mx::array prompt_embed = PromptEmbeddings(target, {0, 1});
    cosyvoice3::SamplingOptions options;
    options.temperature = 0.0f;
    options.top_k = 1;
    options.repetition_penalty = 1.0f;
    const std::atomic<bool> cancel(false);
    const auto plain =
        Decode(target, prompt_embed, options, 2, 12, nullptr, cancel);
    Require(plain.finish_reason == omni_common::FinishReason::kStop,
            "expected plain stop");
    Require(static_cast<int>(plain.speech_tokens.size()) == 2,
            "expected plain stop right at min_tokens");
    const cosyvoice3::CosyVoice3DSparkDraft draft = LoadDraft(dir.path());
    const auto drafted =
        Decode(target, prompt_embed, options, 2, 12, &draft, cancel);
    RequireTokensEqual(drafted.speech_tokens, plain.speech_tokens,
                       "stop mid-block");
    Require(drafted.finish_reason == omni_common::FinishReason::kStop,
            "stop mid-block finish_reason");
  }
}

} // namespace

int main() {
  TestValidationRejectsInvalidCheckpoints();
  TestVocabRemappingAndMaskIsolation();
  TestTargetProbabilitiesExactRasAndStability();
  TestStochasticRejectionSamplingLossless();
  TestGreedyExactParity();
  TestStochasticDecodeDeterminismAndCancellation();
  TestAdaptivePolicyAndStopOnAcceptedProposal();
  std::cout << "cosyvoice3 dspark tests passed\n";
  return 0;
}
