// SPDX-License-Identifier: Apache-2.0
#include "common/dflash_draft.h"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "common/kv_cache.h"
#include "common/layers.h"
#include "common/qwen3_decoder.h"
#include "mlx/mlx.h"
#include "nlohmann/json.hpp"

namespace {

namespace mx = mlx::core;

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

void Require(bool condition, std::string_view message) {
  if (!condition) {
    throw std::runtime_error(std::string(message));
  } else {
  }
}

std::string FormatTokens(const std::vector<int> &tokens) {
  std::ostringstream out;
  out << "[";
  for (size_t i = 0; i < tokens.size(); ++i) {
    if (i > 0) {
      out << ", ";
    } else {
    }
    out << tokens[i];
  }
  out << "]";
  return out.str();
}

void RequireTokensEqual(const std::vector<int> &actual,
                        const std::vector<int> &expected,
                        std::string_view label) {
  if (actual != expected) {
    throw std::runtime_error(std::string(label) + ": got tokens " +
                             FormatTokens(actual) + ", expected " +
                             FormatTokens(expected));
  } else {
  }
}

void RequireClose(const mx::array &actual, const mx::array &expected,
                  float atol, std::string_view label) {
  if (actual.shape() != expected.shape()) {
    throw std::runtime_error(std::string(label) + ": shape mismatch");
  } else {
  }
  const mx::array diff = mx::max(mx::abs(mx::subtract(actual, expected)));
  mx::eval(diff);
  const float max_diff = diff.item<float>();
  if (!(max_diff <= atol)) {
    throw std::runtime_error(std::string(label) + ": max abs diff " +
                             std::to_string(max_diff) + " exceeds " +
                             std::to_string(atol));
  } else {
  }
}

mx::array RandomMatrix(std::mt19937 &rng, const mx::Shape &shape, float scale) {
  std::uniform_real_distribution<float> dist(-scale, scale);
  size_t count = 1;
  for (int dim : shape) {
    count *= static_cast<size_t>(dim);
  }
  std::vector<float> values(count);
  for (float &v : values) {
    v = dist(rng);
  }
  return mx::array(values.data(), shape, mx::float32);
}

mx::array NormWeights(std::mt19937 &rng, int size) {
  std::uniform_real_distribution<float> dist(0.8f, 1.2f);
  std::vector<float> values(static_cast<size_t>(size));
  for (float &v : values) {
    v = dist(rng);
  }
  return mx::array(values.data(), {size}, mx::float32);
}

void AddQwen3Layers(omni_common::WeightMap &weights, std::mt19937 &rng,
                    int num_layers, float weight_scale) {
  for (int layer = 0; layer < num_layers; ++layer) {
    const std::string prefix = "layers." + std::to_string(layer);
    weights.emplace(prefix + ".input_layernorm.weight",
                    NormWeights(rng, kHiddenSize));
    weights.emplace(prefix + ".post_attention_layernorm.weight",
                    NormWeights(rng, kHiddenSize));
    weights.emplace(
        prefix + ".self_attn.q_proj.weight",
        RandomMatrix(rng, {kHeads * kHeadDim, kHiddenSize}, weight_scale));
    weights.emplace(
        prefix + ".self_attn.k_proj.weight",
        RandomMatrix(rng, {kKvHeads * kHeadDim, kHiddenSize}, weight_scale));
    weights.emplace(
        prefix + ".self_attn.v_proj.weight",
        RandomMatrix(rng, {kKvHeads * kHeadDim, kHiddenSize}, weight_scale));
    weights.emplace(
        prefix + ".self_attn.o_proj.weight",
        RandomMatrix(rng, {kHiddenSize, kHeads * kHeadDim}, weight_scale));
    weights.emplace(prefix + ".self_attn.q_norm.weight",
                    NormWeights(rng, kHeadDim));
    weights.emplace(prefix + ".self_attn.k_norm.weight",
                    NormWeights(rng, kHeadDim));
    weights.emplace(
        prefix + ".mlp.gate_proj.weight",
        RandomMatrix(rng, {kIntermediateSize, kHiddenSize}, weight_scale));
    weights.emplace(
        prefix + ".mlp.up_proj.weight",
        RandomMatrix(rng, {kIntermediateSize, kHiddenSize}, weight_scale));
    weights.emplace(
        prefix + ".mlp.down_proj.weight",
        RandomMatrix(rng, {kHiddenSize, kIntermediateSize}, weight_scale));
  }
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

omni_common::Checkpoint MakeTargetCheckpoint(uint32_t seed,
                                             int forced_repeat_token) {
  std::mt19937 rng(seed);
  omni_common::WeightMap weights;
  weights.emplace("embed_tokens.weight",
                  RandomMatrix(rng, {kVocabSize, kHiddenSize}, 0.6f));
  weights.emplace("norm.weight", NormWeights(rng, kHiddenSize));
  AddQwen3Layers(weights, rng, kTargetLayers, 0.35f);
  if (forced_repeat_token >= 0) {
    // Keep all attention and MLP layers non-zero while steering every step's
    // greedy argmax to forced_repeat_token via a dominant output row.
    std::vector<float> embed_vals(
        static_cast<size_t>(kVocabSize * kHiddenSize));
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    for (int t = 0; t < kVocabSize; ++t) {
      for (int d = 0; d < kHiddenSize; ++d) {
        embed_vals[static_cast<size_t>(t * kHiddenSize + d)] =
            (d == 0) ? 2.5f : dist(rng);
      }
    }
    weights.insert_or_assign(
        "embed_tokens.weight",
        mx::array(embed_vals.data(), {kVocabSize, kHiddenSize}, mx::float32));

    std::vector<float> proj_vals(static_cast<size_t>(kVocabSize * kHiddenSize),
                                 0.0f);
    for (int t = 0; t < kVocabSize; ++t) {
      for (int d = 0; d < kHiddenSize; ++d) {
        proj_vals[static_cast<size_t>(t * kHiddenSize + d)] = dist(rng) * 0.1f;
      }
    }
    proj_vals[static_cast<size_t>(forced_repeat_token * kHiddenSize + 0)] =
        8.0f;
    weights.emplace(
        "output_projection.weight",
        mx::array(proj_vals.data(), {kVocabSize, kHiddenSize}, mx::float32));
  } else {
    // Untied output projection keeps greedy decoding from collapsing onto a
    // single self-repeating token.
    weights.emplace("output_projection.weight",
                    RandomMatrix(rng, {kVocabSize, kHiddenSize}, 0.6f));
  }
  return omni_common::Checkpoint(std::move(weights), nlohmann::json::object());
}

struct TargetModel {
  explicit TargetModel(uint32_t seed, int forced_repeat_token = -1)
      : checkpoint(MakeTargetCheckpoint(seed, forced_repeat_token)),
        decoder(checkpoint, "", MakeDecoderConfig(kTargetLayers)) {}

  TargetModel(const TargetModel &) = delete;
  TargetModel &operator=(const TargetModel &) = delete;

  omni_common::Checkpoint checkpoint;
  omni_common::Qwen3Decoder decoder;
};

class TempDir {
public:
  explicit TempDir(std::string_view tag) {
    static std::atomic<int> counter{0};
    path_ = std::filesystem::temp_directory_path() /
            ("sglang_omni_dflash_test_" + std::string(tag) + "_" +
             std::to_string(counter.fetch_add(1)));
    std::filesystem::remove_all(path_);
    std::filesystem::create_directories(path_);
  }

  ~TempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
  }

  TempDir(const TempDir &) = delete;
  TempDir &operator=(const TempDir &) = delete;

  const std::filesystem::path &path() const { return path_; }

private:
  std::filesystem::path path_;
};

// Writes a minimal constant DFlash checkpoint (draft_vocab_size = 1,
// d2t = [proposed_token_id]) with non-zero draft weights into a temp dir.
omni_common::DFlashDraft
MakeConstantDraft(const omni_common::Qwen3Decoder &target,
                  int proposed_token_id, int block_size, uint32_t seed) {
  TempDir dir("draft");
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

std::vector<int> RunPlainDecode(const omni_common::Qwen3Decoder &target,
                                const mx::array &embeddings,
                                int max_new_tokens) {
  std::vector<omni_common::KVCache> caches = target.NewCaches();
  const mx::array hidden = target.Forward(embeddings, caches);
  mx::array next_token = mx::argmax(target.LastLogits(hidden));
  std::vector<int> tokens;
  const std::atomic<bool> cancel{false};
  target.DecodePlain(
      next_token, caches, 1.0f,
      [&](int token_id) {
        tokens.push_back(token_id);
        return static_cast<int>(tokens.size()) >= max_new_tokens;
      },
      cancel);
  return tokens;
}

// Replays prompt_embeddings and cached_generated_tokens one token at a time
// through target.Forward so we can compare exact KV cache contents.
std::vector<omni_common::KVCache>
BuildPlainCaches(const omni_common::Qwen3Decoder &target,
                 const mx::array &prompt_embeddings,
                 const std::vector<int> &cached_generated_tokens) {
  std::vector<omni_common::KVCache> caches = target.NewCaches();
  mx::array hidden = target.Forward(prompt_embeddings, caches);
  mx::eval(hidden);
  for (int token_id : cached_generated_tokens) {
    const mx::array tok(&token_id, {1, 1}, mx::int32);
    hidden = target.Forward(target.EmbedTokens(tok), caches);
    mx::eval(hidden);
  }
  return caches;
}

void VerifyCaches(const omni_common::Qwen3Decoder &target,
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
  const std::vector<int> cached_tokens(
      committed_tokens.begin(), committed_tokens.begin() + cached_generated);
  const auto plain_caches =
      BuildPlainCaches(target, full_prompt_embeddings, cached_tokens);
  for (int layer = 0; layer < kTargetLayers; ++layer) {
    const auto [actual_k, actual_v] = target_caches[layer].Filled();
    const auto [plain_k, plain_v] = plain_caches[layer].Filled();
    RequireClose(actual_k, plain_k, 1e-4f,
                 std::string(label) + " layer " + std::to_string(layer) +
                     " keys");
    RequireClose(actual_v, plain_v, 1e-4f,
                 std::string(label) + " layer " + std::to_string(layer) +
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

void TestRejectedRounds() {
  const TargetModel model(101);
  const std::vector<int> prompt_ids = {1, 4, 9, 12, 7};
  const mx::array embeddings = PromptEmbeddings(model.decoder, prompt_ids);
  constexpr int kMaxNewTokens = 11;

  const std::vector<int> plain =
      RunPlainDecode(model.decoder, embeddings, kMaxNewTokens);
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
      cancel, omni_common::DraftPolicy::kFixed, caches, draft_caches);

  RequireTokensEqual(committed, plain, "rejected rounds");
  Require(stats.accepted_token_count == 0,
          "rejected rounds must accept 0 proposals");
  Require(stats.verify_round_count == kMaxNewTokens - 1,
          "rejected rounds must run one verify round per post-anchor token");
  // Rounds 1..7 propose 3 tokens each (21); rounds 8, 9, 10 have remaining
  // budgets 3, 2, 1 so they propose 2, 1, 0 tokens respectively -> total 24.
  Require(stats.proposed_token_count == 24,
          "rejected rounds proposed_token_count must reflect budget clamping");
  VerifyCaches(model.decoder, embeddings, committed, caches, draft_caches,
               static_cast<int>(prompt_ids.size()) + kMaxNewTokens - 1,
               "rejected rounds");

  // Also exercise the 7-argument Decode overload with internal caches.
  std::vector<int> internal_committed;
  const omni_common::DraftStatistics internal_stats = draft.Decode(
      model.decoder, embeddings, kMaxNewTokens, 0,
      [&](int token_id) {
        internal_committed.push_back(token_id);
        return static_cast<int>(internal_committed.size()) >= kMaxNewTokens;
      },
      cancel, omni_common::DraftPolicy::kFixed);
  RequireTokensEqual(internal_committed, plain,
                     "rejected rounds (internal caches)");
  Require(internal_stats.verify_round_count == stats.verify_round_count &&
              internal_stats.proposed_token_count ==
                  stats.proposed_token_count &&
              internal_stats.accepted_token_count == stats.accepted_token_count,
          "7-arg Decode must match 10-arg Decode statistics");
}

void TestAcceptedRounds() {
  constexpr int kRepeatToken = 5;
  const TargetModel model(102, kRepeatToken);
  const std::vector<int> prompt_ids = {2, 6, 11, 15, 3};
  const mx::array embeddings = PromptEmbeddings(model.decoder, prompt_ids);
  constexpr int kMaxNewTokens = 11;

  const std::vector<int> plain =
      RunPlainDecode(model.decoder, embeddings, kMaxNewTokens);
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
      cancel, omni_common::DraftPolicy::kFixed, caches, draft_caches);

  RequireTokensEqual(committed, plain, "accepted rounds");
  // Anchor (1) + round 1 (3+1=4 -> 5) + round 2 (3+1=4 -> 9) + clamped round 3
  // (verify_count=2: 1+1=2 -> 11).
  Require(stats.verify_round_count == 3,
          "accepted rounds must finish in 3 verify rounds");
  Require(stats.proposed_token_count == 7,
          "accepted rounds must propose 3 + 3 + 1 = 7 tokens");
  Require(stats.accepted_token_count == 7,
          "accepted rounds must accept every proposed token");
  VerifyCaches(model.decoder, embeddings, committed, caches, draft_caches,
               static_cast<int>(prompt_ids.size()) + kMaxNewTokens - 1,
               "accepted rounds");
}

void TestMixedRounds() {
  const TargetModel model(101);
  const std::vector<int> prompt_ids = {1, 4, 9, 12, 7};
  const mx::array embeddings = PromptEmbeddings(model.decoder, prompt_ids);
  constexpr int kMaxNewTokens = 11;

  const std::vector<int> plain =
      RunPlainDecode(model.decoder, embeddings, kMaxNewTokens);
  Require(plain.size() == kMaxNewTokens && plain[1] != plain[2],
          "mixed-round fixture needs plain[1] != plain[2]");

  // Constant draft proposing plain[1]: in round 1, proposal 0 matches plain[1]
  // (accepted) and proposal 1 mismatches plain[2] (rejected), exercising a
  // partial trim in a single round with non-zero attention.
  const omni_common::DFlashDraft draft =
      MakeConstantDraft(model.decoder, plain[1], kBlockSize, 203);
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
      cancel, omni_common::DraftPolicy::kFixed, caches, draft_caches);

  RequireTokensEqual(committed, plain, "mixed rounds");
  Require(stats.accepted_token_count >= 1 &&
              stats.accepted_token_count < stats.proposed_token_count,
          "mixed rounds must have both accepted and rejected proposals");
  Require(stats.verify_round_count >= 2,
          "mixed rounds must span multiple verify rounds");
  VerifyCaches(model.decoder, embeddings, committed, caches, draft_caches,
               static_cast<int>(prompt_ids.size()) + kMaxNewTokens - 1,
               "mixed rounds");
}

void TestChunkedPrefill() {
  const TargetModel model(103);
  const std::vector<int> prompt_ids = {3, 8, 14, 2, 19, 5, 11};
  const mx::array embeddings = PromptEmbeddings(model.decoder, prompt_ids);
  constexpr int kMaxNewTokens = 10;

  const std::vector<int> plain =
      RunPlainDecode(model.decoder, embeddings, kMaxNewTokens);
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
        cancel, omni_common::DraftPolicy::kFixed, caches, draft_caches);

    const std::string label = "chunked prefill step=" + std::to_string(step);
    RequireTokensEqual(committed, plain, label);
    if (!has_baseline) {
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
    VerifyCaches(model.decoder, embeddings, committed, caches, draft_caches,
                 static_cast<int>(prompt_ids.size()) + kMaxNewTokens - 1,
                 label);
  }
}

void TestStopTokens() {
  const TargetModel model(101);
  const std::vector<int> prompt_ids = {1, 4, 9, 12, 7};
  const mx::array embeddings = PromptEmbeddings(model.decoder, prompt_ids);
  const int prompt_len = static_cast<int>(prompt_ids.size());
  const std::vector<int> plain = RunPlainDecode(model.decoder, embeddings, 8);
  Require(plain[1] != plain[2],
          "stop-token fixture needs plain[1] != plain[2]");
  const omni_common::DFlashDraft draft =
      MakeConstantDraft(model.decoder, plain[1], kBlockSize, 205);
  const std::atomic<bool> cancel{false};

  // 1. Stop immediately on the prompt anchor (plain[0]).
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
        cancel, omni_common::DraftPolicy::kFixed, caches, draft_caches);
    RequireTokensEqual(committed, {plain[0]}, "stop on prompt anchor");
    Require(stats.verify_round_count == 0,
            "stop on prompt anchor must not run a verify round");
    VerifyCaches(model.decoder, embeddings, committed, caches, draft_caches,
                 prompt_len, "stop on prompt anchor");
  }

  // 2. Stop mid-block on an accepted proposal (plain[1], proposal 0 of round 1)
  // before the bonus token is committed.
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
        cancel, omni_common::DraftPolicy::kFixed, caches, draft_caches);
    RequireTokensEqual(committed, {plain[0], plain[1]},
                       "stop mid-block on accepted proposal");
    Require(stats.verify_round_count == 1 && stats.accepted_token_count == 1,
            "stop mid-block must accept 1 proposal in 1 round");
    // Both anchor (plain[0]) and accepted proposal (plain[1]) were verified and
    // kept in cache; the remaining rejected proposals were trimmed.
    VerifyCaches(model.decoder, embeddings, committed, caches, draft_caches,
                 prompt_len + 2, "stop mid-block on accepted proposal");
  }

  // 3. Stop on the bonus token (plain[2]) after a mixed round.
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
        cancel, omni_common::DraftPolicy::kFixed, caches, draft_caches);
    RequireTokensEqual(committed, {plain[0], plain[1], plain[2]},
                       "stop on bonus token");
    Require(stats.verify_round_count == 1 && stats.accepted_token_count == 1,
            "stop on bonus token must finish in 1 mixed round");
    // Bonus token plain[2] is committed but not yet in cache.
    VerifyCaches(model.decoder, embeddings, committed, caches, draft_caches,
                 prompt_len + 2, "stop on bonus token");
  }

  // 4. Stop mid-block inside an all-accepted block (repeating target, stop on
  // the 2nd proposal = 3rd committed token).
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
        cancel, omni_common::DraftPolicy::kFixed, caches, draft_caches);
    RequireTokensEqual(committed, {kRepeatToken, kRepeatToken, kRepeatToken},
                       "stop mid-block all-accepted");
    Require(stats.verify_round_count == 1 && stats.accepted_token_count == 2,
            "stop mid-block all-accepted must accept 2 proposals");
    VerifyCaches(repeat_model.decoder, repeat_emb, committed, caches,
                 draft_caches, prompt_len + 3, "stop mid-block all-accepted");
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

  const std::vector<int> plain =
      RunPlainDecode(model.decoder, full_embeddings, kMaxNewTokens);
  const int wrong_id = PickAbsentToken(plain);
  const omni_common::DFlashDraft draft =
      MakeConstantDraft(model.decoder, wrong_id, kBlockSize, 207);
  const std::atomic<bool> cancel{false};

  // 1. Prefill + all-rejected prompt guesses: exercises
  // Trim(prompt_guess_count).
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
        cancel, omni_common::DraftPolicy::kFixed, caches, draft_caches,
        &accepted_guesses, &verified_guesses);
    Require(accepted_guesses == 0 && verified_guesses == 3,
            "all-rejected prompt guesses must report 0 accepted of 3 verified");
    RequireTokensEqual(committed, plain, "prefill + all-rejected guesses");
    VerifyCaches(model.decoder, full_embeddings, committed, caches,
                 draft_caches,
                 static_cast<int>(prompt_ids.size()) + kMaxNewTokens - 1,
                 "prefill + all-rejected guesses");
  }

  // 2. Partially-accepted prompt guesses (2 accepted, 1 mismatch, plus a
  // realignable continuation after the mismatch).
  {
    auto caches = model.decoder.NewCaches();
    auto draft_caches = draft.NewCaches();
    draft.Prefill(model.decoder, prefix_embeddings, caches, draft_caches);

    std::vector<int> guesses = {plain[0], plain[1], wrong_id, plain[3],
                                plain[4], plain[5], plain[6], plain[7]};
    int accepted_guesses = -1;
    int verified_guesses = -1;
    std::vector<int> committed;
    draft.Decode(
        model.decoder, suffix_embeddings, guesses, kMaxNewTokens, 0,
        [&](int token_id) {
          committed.push_back(token_id);
          return static_cast<int>(committed.size()) >= kMaxNewTokens;
        },
        cancel, omni_common::DraftPolicy::kFixed, caches, draft_caches,
        &accepted_guesses, &verified_guesses);
    Require(accepted_guesses == 2 &&
                verified_guesses == static_cast<int>(guesses.size()),
            "partially-accepted prompt guesses must report 2 accepted");
    RequireTokensEqual(committed, plain,
                       "prefill + partially-accepted guesses");
    VerifyCaches(model.decoder, full_embeddings, committed, caches,
                 draft_caches,
                 static_cast<int>(prompt_ids.size()) + kMaxNewTokens - 1,
                 "prefill + partially-accepted guesses");
  }

  // 3. Stop during prompt-guess acceptance (2 accepted guesses, stop on 2nd).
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
        cancel, omni_common::DraftPolicy::kFixed, caches, draft_caches,
        &accepted_guesses, &verified_guesses);
    Require(accepted_guesses == 2 && verified_guesses == 4,
            "stop-on-guess must report 2 accepted of 4 verified");
    Require(stats.verify_round_count == 0,
            "stop-on-guess must not enter verify rounds");
    RequireTokensEqual(committed, {plain[0], plain[1]}, "stop on prompt guess");
    VerifyCaches(model.decoder, full_embeddings, committed, caches,
                 draft_caches, static_cast<int>(prompt_ids.size()) + 2,
                 "stop on prompt guess");
  }

  // 4. All-accepted prompt guesses (Trim(0)) followed by draft verify rounds.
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
        cancel, omni_common::DraftPolicy::kFixed, caches, draft_caches,
        &accepted_guesses, &verified_guesses);
    Require(accepted_guesses == 3 && verified_guesses == 3,
            "all-accepted prompt guesses must report 3 accepted of 3 verified");
    Require(stats.verify_round_count > 0,
            "all-accepted prompt guesses must continue into draft rounds");
    RequireTokensEqual(committed, plain, "all-accepted prompt guesses");
    VerifyCaches(model.decoder, full_embeddings, committed, caches,
                 draft_caches,
                 static_cast<int>(prompt_ids.size()) + kMaxNewTokens - 1,
                 "all-accepted prompt guesses");
  }
}

} // namespace

int main() {
  try {
    TestRejectedRounds();
    TestAcceptedRounds();
    TestMixedRounds();
    TestChunkedPrefill();
    TestStopTokens();
    TestPrefillAndPromptGuesses();
  } catch (const std::exception &error) {
    std::cerr << "dflash_draft_test failed: " << error.what() << "\n";
    return 1;
  }
  std::cout << "dflash draft tests passed\n";
  return 0;
}
