// SPDX-License-Identifier: Apache-2.0
#include "common/qwen3_decoder.h"

#include <algorithm>
#include <atomic>
#include <iostream>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "draft_test_utils.h"
#include "mlx/mlx.h"

namespace {

namespace mx = mlx::core;
using omni_common::BatchedKVCache;
using omni_common::kKvCacheStepTokens;
using omni_test::Require;

constexpr int kPromptLengths[] = {5, 5, 3, 1};

mx::array CacheKeys(int row, int start_token, int token_count) {
  const int first = (row + 1) * 10000 + 4 * start_token;
  return mx::transpose(
      mx::reshape(mx::arange(first, first + 4 * token_count, mx::float32),
                  {1, token_count, 2, 2}),
      {0, 2, 1, 3});
}

BatchedKVCache MakeCache() {
  std::vector<std::pair<mx::array, mx::array>> rows;
  for (int length : kPromptLengths) {
    const auto keys = CacheKeys(static_cast<int>(rows.size()), 0, length);
    rows.emplace_back(keys, mx::negative(keys));
  }
  return BatchedKVCache(rows);
}

void AppendAndCheck(BatchedKVCache &cache,
                    const std::vector<int> &original_rows,
                    int generated_tokens) {
  int longest = 0;
  for (int row : original_rows) {
    longest = std::max(longest, kPromptLengths[row] + generated_tokens);
  }
  std::vector<mx::array> new_keys;
  std::vector<mx::array> expected_rows;
  for (int row : original_rows) {
    const int length = kPromptLengths[row] + generated_tokens;
    new_keys.push_back(CacheKeys(row, length - 1, 1));
    expected_rows.push_back(
        mx::pad(CacheKeys(row, 0, length),
                {{0, 0}, {0, 0}, {longest - length, 0}, {0, 0}}));
  }
  const auto keys = mx::concatenate(new_keys, 0);
  const auto [filled_keys, filled_values] =
      cache.Append(keys, mx::negative(keys));
  const auto expected = mx::concatenate(expected_rows, 0);
  Require(cache.length() == longest, "incorrect filled cache length");
  Require(mx::array_equal(filled_keys, expected).item<bool>(),
          "incorrect keys");
  Require(mx::array_equal(filled_values, mx::negative(expected)).item<bool>(),
          "incorrect values");
}

void CheckKeepRows(BatchedKVCache &cache, const mx::array &rows,
                   int trim_left_tokens) {
  const int length = cache.length();
  const int capacity = cache.capacity();
  cache.KeepRows(rows, trim_left_tokens);
  Require(cache.length() == length - trim_left_tokens, "incorrect left trim");
  Require(cache.capacity() == capacity - trim_left_tokens,
          "right slack changed");
}

void TestConsecutiveShrinks() {
  auto cache = MakeCache();
  CheckKeepRows(cache, mx::array({0, 2, 3}), 0);
  AppendAndCheck(cache, {0, 2, 3}, 1);
  CheckKeepRows(cache, mx::array({1, 2}), 2);
  AppendAndCheck(cache, {2, 3}, 2);
  CheckKeepRows(cache, mx::array({1}), 2);
  AppendAndCheck(cache, {3}, 3);
}

void TestGrowthBoundaries() {
  for (int slack : {0, 1, kKvCacheStepTokens - 1}) {
    for (bool trim : {false, true}) {
      auto cache = MakeCache();
      int generated_tokens = 0;
      const int initial_appends = slack == 0 ? 0 : kKvCacheStepTokens - slack;
      while (generated_tokens < initial_appends) {
        AppendAndCheck(cache, {0, 1, 2, 3}, ++generated_tokens);
      }
      Require(cache.capacity() - cache.length() == slack,
              "wrong initial slack");
      const std::vector<int> rows = {trim ? 2 : 1, 3};
      CheckKeepRows(cache, mx::array(rows.data(), {2}), trim ? 2 : 0);
      const int capacity = cache.capacity();
      for (int step = 0; step < slack; ++step) {
        AppendAndCheck(cache, rows, ++generated_tokens);
      }
      Require(cache.capacity() == capacity, "grew before exhausting slack");
      AppendAndCheck(cache, rows, ++generated_tokens);
      Require(cache.capacity() == capacity + kKvCacheStepTokens,
              "did not grow by one cache step");
    }
  }
}

struct BatchRow {
  std::vector<int> prompt_ids;
  size_t stop_after_tokens;
};

void RequireBatchMatchesSerial(const omni_common::Qwen3Decoder &decoder,
                               const std::vector<BatchRow> &rows,
                               const std::string &label) {
  const std::atomic<bool> cancel{false};
  std::vector<omni_common::PrefilledSequence> sequences;
  std::vector<std::vector<int>> serial_tokens(rows.size());
  for (size_t i = 0; i < rows.size(); ++i) {
    const int length = static_cast<int>(rows[i].prompt_ids.size());
    const mx::array ids(rows[i].prompt_ids.data(), {1, length}, mx::int32);
    auto caches = decoder.NewCaches();
    const auto hidden = decoder.Forward(decoder.EmbedTokens(ids), caches);
    auto first_token = mx::argmax(decoder.LastLogits(hidden));
    sequences.push_back({caches, length, first_token});
    omni_common::RepetitionPenalty repetition_penalty(
        1.0f, decoder.config().vocab_size);
    decoder.DecodePlain(
        first_token, caches, repetition_penalty,
        [&](int token_id) {
          serial_tokens[i].push_back(token_id);
          return serial_tokens[i].size() == rows[i].stop_after_tokens;
        },
        cancel);
  }

  std::vector<std::vector<int>> batch_tokens(rows.size());
  decoder.DecodeGreedyBatch(sequences, [&](size_t i, int token_id) {
    Require(i < rows.size(), label + " invalid sequence index");
    Require(batch_tokens[i].size() < rows[i].stop_after_tokens,
            label + " callback after completion");
    batch_tokens[i].push_back(token_id);
    return batch_tokens[i].size() == rows[i].stop_after_tokens;
  });
  for (size_t i = 0; i < rows.size(); ++i) {
    omni_test::RequireTokensEqual(batch_tokens[i], serial_tokens[i],
                                  label + " row " + std::to_string(i));
  }
}

void TestBatchedDecode(const omni_test::Qwen3LayerShape &shape,
                       float weight_scale) {
  constexpr int vocab_size = 32;
  std::mt19937 random(106);
  omni_common::WeightMap weights;
  weights.emplace(
      "embed_tokens.weight",
      omni_test::RandomMatrix(random, {vocab_size, shape.hidden_size}, 0.6f));
  weights.emplace("norm.weight",
                  omni_test::NormWeights(random, shape.hidden_size));
  omni_test::AddQwen3Layers(weights, random, "", shape, weight_scale);
  weights.emplace(
      "output_projection.weight",
      omni_test::RandomMatrix(random, {vocab_size, shape.hidden_size}, 0.6f));
  const omni_common::Checkpoint checkpoint(std::move(weights),
                                           nlohmann::json::object());
  const omni_common::Qwen3Decoder decoder(
      checkpoint, "",
      {shape.num_layers, shape.attention_heads, shape.kv_heads, shape.head_dim,
       1e-6f, 10000.0f, true, false, shape.hidden_size, vocab_size});

  RequireBatchMatchesSerial(decoder, {}, "empty batch");
  RequireBatchMatchesSerial(decoder, {{{2, 6}, 6}}, "single row");
  RequireBatchMatchesSerial(decoder, {{{1, 4, 9}, 1}, {{3}, 1}},
                            "all stop immediately");
  RequireBatchMatchesSerial(
      decoder, {{{2, 6}, 2}, {{1, 4, 9, 12, 7}, 11}, {{3, 8, 14}, 5}},
      "shortest prompt first");
  RequireBatchMatchesSerial(decoder,
                            {{{1, 4, 9, 12, 7}, 2},
                             {{3, 8, 14, 2, 19, 5, 11}, 1},
                             {{2, 6}, 11},
                             {{3, 8, 14}, 3}},
                            "consecutive longest prompts first");
  RequireBatchMatchesSerial(
      decoder,
      {{{1, 4, 9}, 1}, {{3, 8, 14}, 6}, {{2, 6, 7}, 1}, {{6, 9, 2}, 6}},
      "equal prompt lengths with simultaneous stops");
  RequireBatchMatchesSerial(decoder,
                            {{{1, 4, 9, 12, 7}, kKvCacheStepTokens + 1},
                             {{2, 6}, 2 * kKvCacheStepTokens + 2}},
                            "cache growth before and after trimming");
}

} // namespace

int main() {
  try {
    TestConsecutiveShrinks();
    TestGrowthBoundaries();
    TestBatchedDecode({2, 16, 32, 2, 2, 8}, 0.35f);
    TestBatchedDecode({2, 128, 256, 2, 1, 128}, 0.1f);
  } catch (const std::exception &error) {
    std::cerr << "qwen3_decoder_test failed: " << error.what() << "\n";
    return 1;
  }
  std::cout << "qwen3 decoder tests passed\n";
  return 0;
}
