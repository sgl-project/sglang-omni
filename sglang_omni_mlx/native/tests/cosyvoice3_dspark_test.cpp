// SPDX-License-Identifier: Apache-2.0
#include "cosyvoice3/cosyvoice3_dspark.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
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
  explicit SyntheticTarget(uint32_t seed, int forced_token = -1,
                           int tied_count = 1)
      : checkpoint(MakeCheckpoint(seed, forced_token, tied_count)),
        decoder(checkpoint, "model", MakeTargetDecoderConfig()) {}

  static omni_common::Checkpoint MakeCheckpoint(uint32_t seed, int forced_token,
                                                int tied_count) {
    std::mt19937 rng(seed);
    omni_common::WeightMap weights;
    weights.emplace("model.norm.weight", NormWeights(rng, kHiddenSize));
    omni_test::AddQwen3Layers(weights, rng, "model",
                              LayerShape(kTargetLayers, false), 0.2f);
    if (forced_token >= 0) {
      Require(tied_count > 0 && forced_token <= kTotalVocabSize - tied_count,
              "forced token range must fit the speech vocabulary");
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
      const auto first = head_vals.begin() + forced_token * kHiddenSize;
      for (int i = 1; i < tied_count; ++i) {
        std::copy_n(first, kHiddenSize, first + i * kHiddenSize);
      }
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
                            nlohmann::json config_overrides = {},
                            const std::vector<float> &fixed_logits = {}) {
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
  if (!fixed_logits.empty()) {
    Require(fixed_logits.size() == target_stage_ids.size(),
            "expected one fixed logit per reachable token");
    weights.at("lm_head.weight") = mx::zeros({draft_vocab_size, kHiddenSize});
    weights.at("markov_head.markov_w1.weight") =
        mx::ones({kUnifiedVocabSize, kMarkovRank});
    weights.at("markov_head.markov_w2.weight") = mx::pad(
        mx::array(fixed_logits.data(), {draft_vocab_size, 1}, mx::float32),
        {{0, 0}, {0, kMarkovRank - 1}});
  } else {
  }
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
  const mx::array seen = mx::zeros({kTotalVocabSize}, mx::bool_);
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

// The sampler's distribution after one row of logits, in float64 from its
// definition: stops suppressed, the repetition penalty on seen, temperature,
// top-k and top-p, then each distinct speech token of recent drawn again from
// the tempered distribution without it.
std::vector<double>
ReferenceProbabilities(const float *logits, const std::vector<uint8_t> &seen,
                       const std::vector<int> &recent, bool stop_suppressed,
                       const cosyvoice3::SamplingOptions &options) {
  const double negative_infinity = -std::numeric_limits<double>::infinity();
  std::vector<double> scaled(kTotalVocabSize);
  for (int v = 0; v < kTotalVocabSize; ++v) {
    double value = logits[v];
    if (stop_suppressed && v >= kSpeechTokenSize) {
      value = negative_infinity;
    } else if (options.repetition_penalty != 1.0f && seen[v] != 0) {
      value = value > 0.0 ? value / options.repetition_penalty
                          : value * options.repetition_penalty;
    } else {
    }
    scaled[v] = value / options.temperature;
  }
  const auto softmax_without = [&](int excluded) {
    double maximum = negative_infinity;
    for (int v = 0; v < kTotalVocabSize; ++v) {
      if (v != excluded) {
        maximum = std::max(maximum, scaled[v]);
      } else {
      }
    }
    std::vector<double> probabilities(kTotalVocabSize, 0.0);
    double total = 0.0;
    for (int v = 0; v < kTotalVocabSize; ++v) {
      if (v != excluded) {
        probabilities[v] = std::exp(scaled[v] - maximum);
        total += probabilities[v];
      } else {
      }
    }
    for (double &probability : probabilities) {
      probability /= total;
    }
    return probabilities;
  };
  const std::vector<double> tempered = softmax_without(-1);
  std::vector<int> order(kTotalVocabSize);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(),
                   [&](int a, int b) { return scaled[a] > scaled[b]; });
  std::vector<double> nucleus(kTotalVocabSize, 0.0);
  double cumulative = 0.0;
  for (int rank = 0; rank < kTotalVocabSize; ++rank) {
    if ((options.top_k > 0 && rank >= options.top_k) ||
        cumulative > options.top_p) {
      break;
    } else {
    }
    nucleus[order[rank]] = tempered[order[rank]];
    cumulative += tempered[order[rank]];
  }
  for (double &probability : nucleus) {
    probability /= cumulative;
  }
  std::vector<int> repeated;
  for (const int token_id : recent) {
    if (token_id >= 0 && token_id < kSpeechTokenSize &&
        std::find(repeated.begin(), repeated.end(), token_id) ==
            repeated.end()) {
      repeated.push_back(token_id);
    } else {
    }
  }
  std::vector<double> probabilities = nucleus;
  for (const int token_id : repeated) {
    probabilities[token_id] = 0.0;
  }
  for (const int token_id : repeated) {
    const std::vector<double> redraw = softmax_without(token_id);
    for (int v = 0; v < kTotalVocabSize; ++v) {
      probabilities[v] += nucleus[token_id] * redraw[v];
    }
  }
  return probabilities;
}

mx::array SeenMask(const std::vector<uint8_t> &seen) {
  return mx::astype(mx::array(seen.data(), {kTotalVocabSize}, mx::uint8),
                    mx::bool_);
}

// Temperature cannot change the probabilities of equal logits. With the
// same keys, a large common score used to round away the sampling noise.
void TestLowTemperatureTies() {
  omni_test::TempDir dir("sglang_omni_cosyvoice3_dspark_test", "tied");
  WriteSyntheticDraftDir(dir.path(), {2, 5}, 97, kBlockSize, {},
                         {32.0f, 32.0f});
  const auto draft = LoadDraft(dir.path());
  const mx::array seen = mx::zeros({kTotalVocabSize}, mx::bool_);
  const SyntheticTarget target(88, 0, 3);
  const auto prompt = PromptEmbeddings(target, {1, 2});
  const std::atomic<bool> cancel(false);

  const auto draw = [&](float temperature) {
    cosyvoice3::SamplingOptions options;
    options.temperature = temperature;
    options.repetition_penalty = 1.0f;
    options.top_k = 3;
    options.top_p = 1.0f;
    mx::array random_key = mx::random::key(13);
    std::vector<int> proposals;
    for (int trial = 0; trial < 16; ++trial) {
      auto caches = draft.NewCaches();
      const auto block = draft.ProposeBlock(2, kBlockSize - 1, seen, 1, options,
                                            0, random_key, caches);
      mx::eval(block.first);
      const int32_t *tokens = block.first.data<int32_t>();
      proposals.insert(proposals.end(), tokens, tokens + kBlockSize - 1);
    }
    const auto plain = Decode(target, prompt, options, 16, 16, nullptr, cancel);
    return std::pair{proposals, plain.speech_tokens};
  };
  const auto warm = draw(1e-3f);
  const auto cold = draw(cosyvoice3::kGreedyTemperature);
  Require(std::find(warm.first.begin(), warm.first.end(), 2) !=
                  warm.first.end() &&
              std::find(warm.first.begin(), warm.first.end(), 5) !=
                  warm.first.end(),
          "expected both reachable draft tokens");
  Require(warm.second.size() == 16 &&
              std::adjacent_find(warm.second.begin(), warm.second.end(),
                                 std::not_equal_to<>()) != warm.second.end(),
          "expected sampled speech tokens");
  RequireTokensEqual(cold.first, warm.first, "tied draft logits");
  RequireTokensEqual(cold.second, warm.second, "tied plain logits and redraws");
}

void TestDraftTemperatureMatchesVerifier() {
  // Division and multiplication by the FP32 reciprocal can disagree on
  // whether these adjacent logits tie. The verifier uses division.
  omni_test::TempDir dir("sglang_omni_cosyvoice3_dspark_test", "temperature");
  constexpr float lower = 18.46875f;
  WriteSyntheticDraftDir(dir.path(), {2, 5}, 97, kBlockSize, {},
                         {lower, std::nextafter(lower, 19.0f)});
  const auto draft = LoadDraft(dir.path());
  cosyvoice3::SamplingOptions options;
  options.temperature = 1.1e-6f;
  options.repetition_penalty = 1.0f;
  const mx::array seen = mx::zeros({kTotalVocabSize}, mx::bool_);
  mx::array random_key = mx::random::key(13);
  for (int trial = 0; trial < 16; ++trial) {
    auto caches = draft.NewCaches();
    const auto draw_key = mx::random::split(random_key).second;
    const auto [ids, logits] =
        draft.ProposeBlock(2, 1, seen, 1, options, 0, random_key, caches);
    const auto probabilities = mx::softmax(
        mx::divide(mx::reshape(logits, {-1}), mx::array(options.temperature)),
        -1, true);
    const auto expected =
        mx::random::categorical(mx::log(probabilities), -1, draw_key);
    mx::eval({ids, expected});
    Require(ids.item<int32_t>() == static_cast<int>(expected.item<uint32_t>()),
            "the proposal must use the verifier's temperature scaling");
  }
}

void TestBlockTargetProbabilities() {
  // A block of three proposals, one a stop, after an anchor: each row's
  // distribution on the GPU against the float64 reference with that row's
  // seen tokens, window and stop suppression. The last case puts nearly all
  // of a repeated token's mass on it, where 1 - T(x) would cancel.
  std::mt19937 rng(17);
  std::normal_distribution<float> normal(0.0f, 2.0f);
  const std::vector<int> proposals = {11, 42, kSpeechTokenSize};
  const int row_count = static_cast<int>(proposals.size()) + 1;
  std::vector<float> logits(static_cast<size_t>(row_count) * kTotalVocabSize);
  for (float &logit : logits) {
    logit = normal(rng);
  }
  for (int row = 0; row < row_count; ++row) {
    float *row_logits = logits.data() + row * kTotalVocabSize;
    row_logits[7] = 9.0f;
    row_logits[11] = 8.5f;
    row_logits[42] = 8.0f - row;
    row_logits[5] = 7.5f;
    row_logits[kSpeechTokenSize] = 8.8f;
  }
  std::vector<uint8_t> seen(kTotalVocabSize, 0);
  seen[5] = 1;
  seen[7] = 1;
  const std::vector<int> recent = {-1, -1, -1, -1, -1, 7, 11, 7, 3, 9};

  struct Case {
    std::string label;
    float temperature;
    int top_k;
    float top_p;
    float repetition_penalty;
    int committed_count;
    int min_tokens;
    float dominant_logit;
  };
  const std::vector<Case> cases = {
      {"default", 0.7f, 20, 0.8f, 1.21f, 1, 3, 0.0f},
      {"no cut", 1.0f, 0, 1.0f, 1.0f, 4, 3, 0.0f},
      {"top_k 4", 0.8f, 4, 0.9f, 1.21f, 0, 2, 0.0f},
      {"dominant repeat", 0.7f, 20, 0.8f, 1.0f, 5, 3, 60.0f},
  };
  for (const Case &test_case : cases) {
    std::vector<float> case_logits = logits;
    if (test_case.dominant_logit != 0.0f) {
      for (int row = 0; row < row_count; ++row) {
        case_logits[row * kTotalVocabSize + 7] = test_case.dominant_logit;
      }
    } else {
    }
    cosyvoice3::SamplingOptions options;
    options.temperature = test_case.temperature;
    options.top_k = test_case.top_k;
    options.top_p = test_case.top_p;
    options.repetition_penalty = test_case.repetition_penalty;
    const mx::array probabilities = cosyvoice3::BlockTargetProbabilities(
        mx::array(case_logits.data(), {row_count, kTotalVocabSize}),
        mx::array(proposals.data(), {row_count - 1}, mx::int32), SeenMask(seen),
        mx::array(recent.data(), {10}, mx::int32), test_case.committed_count,
        test_case.min_tokens, options);
    mx::eval(probabilities);
    std::vector<uint8_t> row_seen = seen;
    std::vector<int> row_recent = recent;
    for (int row = 0; row < row_count; ++row) {
      const std::vector<double> expected = ReferenceProbabilities(
          case_logits.data() + row * kTotalVocabSize, row_seen, row_recent,
          test_case.committed_count + row < test_case.min_tokens, options);
      const float *actual = probabilities.data<float>() + row * kTotalVocabSize;
      double total = 0.0;
      for (int v = 0; v < kTotalVocabSize; ++v) {
        total += actual[v];
        Require(std::fabs(actual[v] - expected[v]) < 2e-5,
                test_case.label + " row " + std::to_string(row) + " token " +
                    std::to_string(v) + ": got " + std::to_string(actual[v]) +
                    ", expected " + std::to_string(expected[v]));
      }
      Require(std::fabs(total - 1.0) < 1e-4,
              test_case.label + " row " + std::to_string(row) + " sums to " +
                  std::to_string(total));
      if (row + 1 < row_count) {
        row_seen[proposals[row]] = 1;
        row_recent.erase(row_recent.begin());
        row_recent.push_back(proposals[row]);
      } else {
      }
    }
  }
}

void TestRejectionSamplingLossless() {
  // Independent trials stacked as rows: each proposal drawn from a draft that
  // prefers token 3, then accepted or replaced. The committed tokens must be
  // distributed as the target's, with its repetition-aware redraw.
  std::vector<float> target_logits(kTotalVocabSize, -12.0f);
  const std::vector<float> leading = {2.0f, 1.4f, 0.8f, 0.2f, -0.5f};
  std::copy(leading.begin(), leading.end(), target_logits.begin());
  target_logits[kSpeechTokenSize] = 1.0f;
  std::vector<uint8_t> seen(kTotalVocabSize, 0);
  seen[1] = 1;
  cosyvoice3::SamplingOptions options;
  options.temperature = 0.8f;
  options.top_p = 0.9f;
  options.top_k = 4;
  options.repetition_penalty = 1.21f;
  const std::vector<double> target = ReferenceProbabilities(
      target_logits.data(), seen, {0}, /*stop_suppressed=*/true, options);

  std::vector<double> draft(kTotalVocabSize);
  const std::vector<double> draft_leading = {0.1, 0.2, 0.3, 2.5, -0.2};
  double draft_total = 0.0;
  for (int v = 0; v < kTotalVocabSize; ++v) {
    const double logit =
        v < 5 ? draft_leading[v] : (v >= kSpeechTokenSize ? -1e9 : -12.0);
    draft[v] = std::exp(logit / options.temperature);
    draft_total += draft[v];
  }
  for (double &probability : draft) {
    probability /= draft_total;
  }
  const std::vector<float> target_row(target.begin(), target.end());
  const std::vector<float> draft_row(draft.begin(), draft.end());

  constexpr int kTrialsPerCall = 2048;
  constexpr int kCalls = 12;
  std::mt19937_64 draft_rng(123);
  std::discrete_distribution<int> draw_draft(draft.begin(), draft.end());
  // Tokens 0..4, then every other token together.
  std::vector<int> counts(6, 0);
  for (int call = 0; call < kCalls; ++call) {
    std::vector<int32_t> proposed(kTrialsPerCall);
    for (int32_t &token_id : proposed) {
      token_id = draw_draft(draft_rng);
    }
    const cosyvoice3::BlockVerification verified = cosyvoice3::RejectionSample(
        mx::broadcast_to(mx::array(target_row.data(), {1, kTotalVocabSize}),
                         {kTrialsPerCall + 1, kTotalVocabSize}),
        mx::broadcast_to(mx::array(draft_row.data(), {1, kTotalVocabSize}),
                         {kTrialsPerCall, kTotalVocabSize}),
        mx::array(proposed.data(), {kTrialsPerCall}, mx::int32),
        mx::random::key(call));
    mx::eval({verified.accepted, verified.tokens});
    for (int t = 0; t < kTrialsPerCall; ++t) {
      const int emitted = verified.accepted.data<bool>()[t]
                              ? proposed[t]
                              : verified.tokens.data<int32_t>()[t];
      Require(emitted >= 0 && emitted < kTotalVocabSize,
              "invalid emitted token");
      ++counts[std::min(emitted, 5)];
    }
  }
  constexpr double kTrials = static_cast<double>(kTrialsPerCall) * kCalls;
  for (int bucket = 0; bucket < 6; ++bucket) {
    double expected = 0.0;
    if (bucket < 5) {
      expected = target[bucket];
    } else {
      for (int v = 5; v < kTotalVocabSize; ++v) {
        expected += target[v];
      }
    }
    const double empirical = counts[bucket] / kTrials;
    Require(std::fabs(empirical - expected) < 0.012,
            "rejection sampling distribution mismatch at bucket " +
                std::to_string(bucket) + ": got " + std::to_string(empirical) +
                ", expected " + std::to_string(expected));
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
    // Round one rejects token 0. Round two accepts the stop, then ends.
    const auto &statistics = drafted.draft_statistics;
    Require(statistics.verify_round_count == 2 &&
                statistics.proposed_token_count == 2 * (kBlockSize - 1),
            "stop mid-block must count both full blocks of proposals");
    Require(statistics.accepted_token_count == 1,
            "expected only the stop to be accepted, got " +
                std::to_string(statistics.accepted_token_count));
  }
}

// The tokens streamed before decoding fails for want of context.
std::vector<int>
StreamedBeforeContextError(const SyntheticTarget &target,
                           const mx::array &prompt_embeddings, int max_tokens,
                           const cosyvoice3::CosyVoice3DSparkDraft *draft,
                           const std::string &label) {
  cosyvoice3::SamplingOptions options;
  options.temperature = 0.0f;
  options.top_k = 1;
  options.repetition_penalty = 1.0f;
  const std::atomic<bool> cancel(false);
  std::vector<int> streamed;
  try {
    Decode(target, prompt_embeddings, options, 0, max_tokens, draft, cancel,
           [&](int token_id) { streamed.push_back(token_id); });
  } catch (const std::invalid_argument &error) {
    Require(std::string(error.what()).find("32768-token context") !=
                std::string::npos,
            label + ": unexpected error " + error.what());
    return streamed;
  }
  throw std::runtime_error(label + ": decoded past the context");
}

void TestContextLimit() {
  // Every proposal is accepted, so without the cut the second 4-token block
  // would not fit the 2 positions left. With it, the drafted run fills the
  // context as plain decoding does; it has also committed the anchor whose
  // own step overflows, one token more than plain.
  const SyntheticTarget target(1001, /*forced_token=*/5);
  omni_test::TempDir dir("sglang_omni_cosyvoice3_dspark_test", "context");
  WriteSyntheticDraftDir(dir.path(), {5}, 1002);
  const cosyvoice3::CosyVoice3DSparkDraft draft = LoadDraft(dir.path());

  const mx::array oversized = PromptEmbeddings(
      target, std::vector<int>(cosyvoice3::kMaxContextTokens + 1, 1));
  Require(StreamedBeforeContextError(target, oversized, 4, &draft, "oversized")
              .empty(),
          "an oversized prompt streamed tokens");

  constexpr int kRoom = 6;
  const mx::array prompt = PromptEmbeddings(
      target, std::vector<int>(cosyvoice3::kMaxContextTokens - kRoom, 1));
  const std::vector<int> plain =
      StreamedBeforeContextError(target, prompt, 20, nullptr, "plain");
  Require(static_cast<int>(plain.size()) == kRoom,
          "plain decoding streamed " + std::to_string(plain.size()) +
              " tokens in a room of " + std::to_string(kRoom));
  const std::vector<int> drafted =
      StreamedBeforeContextError(target, prompt, 20, &draft, "drafted");
  Require(drafted.size() == plain.size() + 1,
          "drafted decoding streamed " + std::to_string(drafted.size()) +
              " tokens, plain " + std::to_string(plain.size()));
  RequireTokensEqual(std::vector<int>(drafted.begin(), drafted.end() - 1),
                     plain, "context limit");
}

} // namespace

int main() {
  TestValidationRejectsInvalidCheckpoints();
  TestVocabRemappingAndMaskIsolation();
  TestLowTemperatureTies();
  TestDraftTemperatureMatchesVerifier();
  TestBlockTargetProbabilities();
  TestRejectionSamplingLossless();
  TestGreedyExactParity();
  TestStochasticDecodeDeterminismAndCancellation();
  TestAdaptivePolicyAndStopOnAcceptedProposal();
  TestContextLimit();
  std::cout << "cosyvoice3 dspark tests passed\n";
  return 0;
}
