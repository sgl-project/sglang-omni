// SPDX-License-Identifier: Apache-2.0
#include "common/qwen3_decoder.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <numeric>

#include "common/generation.h"
#include "common/kv_cache.h"

namespace omni_common {

namespace mx = mlx::core;

namespace {

// The longest input, such as a draft's verify block, that runs as one graph.
constexpr int kSingleGraphTokens = 32;

#ifdef __APPLE__
// KeepRows runs in the next step's graph and retires when the following step
// awaits it.
constexpr int kShrinkCacheClearDelaySteps = 2;
#endif

} // namespace

Qwen3DecoderConfig
Qwen3DecoderConfig::FromJson(const nlohmann::json &text_config) {
  // note (wilsonzheng0327): newer configs keep rope_theta under
  // rope_parameters.
  const nlohmann::json &rope = text_config.contains("rope_parameters")
                                   ? text_config.at("rope_parameters")
                                   : text_config;
  Qwen3DecoderConfig config{text_config.at("num_hidden_layers").get<int>(),
                            text_config.at("num_attention_heads").get<int>(),
                            text_config.at("num_key_value_heads").get<int>(),
                            text_config.at("head_dim").get<int>(),
                            text_config.at("rms_norm_eps").get<float>(),
                            rope.at("rope_theta").get<float>()};
  config.hidden_size = text_config.at("hidden_size").get<int>();
  config.vocab_size = text_config.at("vocab_size").get<int>();
  return config;
}

namespace {

// Left-pads each row to the longest and stacks the rows.
mx::array StackRows(const std::vector<mx::array> &rows) {
  int longest = 0;
  for (const mx::array &row : rows) {
    longest = std::max(longest, row.shape(2));
  }
  std::vector<mx::array> padded;
  for (const mx::array &row : rows) {
    const int pad = longest - row.shape(2);
    if (pad > 0) {
      padded.push_back(mx::concatenate(
          {mx::zeros({1, row.shape(1), pad, row.shape(3)}, row.dtype()), row},
          2));
    } else {
      padded.push_back(row);
    }
  }
  return mx::concatenate(padded, 0);
}

// Causal attention of queries [batch, heads, length, head_dim] over keys and
// values [batch, kv_heads, key_count, head_dim], over the newest window_size
// positions when it is positive. mask is this row's in every layer without a
// window, made by the first.
mx::array CausalAttention(const mx::array &queries, const mx::array &keys,
                          const mx::array &values, float scale, int window_size,
                          [[maybe_unused]] std::optional<mx::array> &mask) {
  const int length = queries.shape(2);
#ifdef __APPLE__
  return mx::fast::scaled_dot_product_attention(
      queries, keys, values, scale, window_size,
      length > 1 || window_size > 0 ? "causal" : "");
#else
  if (window_size > 0) {
    return mx::fast::scaled_dot_product_attention(queries, keys, values, scale,
                                                  window_size, "causal");
  } else {
  }
  // Note (XXXXRT666): without cuDNN, MLX on CUDA runs attention as separate
  // operations: it makes the causal mask again in each layer and multiplies
  // grouped queries through lists of pointers. Here the queries that share a
  // key head form one matrix, and the first product also scales and masks, so
  // a decode round of MOSS launches 814 kernels instead of 1039. Launching them
  // is most of its time, which fell from 7.6 to 6.8 ms on an H200.
  const int batch = queries.shape(0);
  const int kv_head_count = keys.shape(1);
  const int key_count = keys.shape(2);
  const int group_size = queries.shape(1) / kv_head_count;
  const int query_count = group_size * length;
  if (!mask.has_value()) {
    const mx::array query_positions = mx::add(
        mx::remainder(mx::arange(query_count, mx::int32), mx::array(length)),
        mx::array(key_count - length));
    mask = mx::where(
        mx::greater_equal(mx::expand_dims(query_positions, 1),
                          mx::expand_dims(mx::arange(key_count, mx::int32), 0)),
        mx::array(0.0f, queries.dtype()),
        mx::array(mx::finfo(queries.dtype()).min, queries.dtype()));
  } else {
  }
  const mx::array scores = mx::addmm(
      mx::broadcast_to(*mask, {batch, kv_head_count, query_count, key_count}),
      mx::reshape(queries,
                  {batch, kv_head_count, query_count, queries.shape(3)}),
      mx::swapaxes(keys, -1, -2), scale);
  return mx::reshape(
      mx::matmul(mx::softmax(scores, -1, /*precise=*/true), values),
      queries.shape());
#endif
}

} // namespace

BatchedKVCache::BatchedKVCache(
    const std::vector<std::pair<mx::array, mx::array>> &rows)
    : keys_(StackRows([&] {
        std::vector<mx::array> keys;
        for (const auto &row : rows) {
          keys.push_back(row.first);
        }
        return keys;
      }())),
      values_(StackRows([&] {
        std::vector<mx::array> values;
        for (const auto &row : rows) {
          values.push_back(row.second);
        }
        return values;
      }())) {
  int longest = 0;
  for (const auto &row : rows) {
    longest = std::max(longest, row.first.shape(2));
  }
  end_ = longest;
}

std::pair<mx::array, mx::array>
BatchedKVCache::Append(const mx::array &keys, const mx::array &values) {
  // Grown a step at a time, like KVCache, so the reservation follows the
  // tokens decoded rather than the largest budget in the batch.
  if (end_ + 1 > capacity()) {
    const auto grown = [](const mx::array &heads) {
      return mx::concatenate(
          {heads, mx::zeros({heads.shape(0), heads.shape(1),
                             omni_common::kKvCacheStepTokens, heads.shape(3)},
                            heads.dtype())},
          2);
    };
    keys_ = grown(keys_);
    values_ = grown(values_);
  } else {
  }
  const mx::Shape start = {0, 0, end_, 0};
  const mx::Shape stop = {keys.shape(0), keys.shape(1), end_ + 1,
                          keys.shape(3)};
  keys_ = mx::slice_update(keys_, keys, start, stop);
  values_ = mx::slice_update(values_, values, start, stop);
  end_ += 1;
  const mx::Shape fetched = {keys_.shape(0), keys_.shape(1), end_,
                             keys_.shape(3)};
  return {mx::slice(keys_, {0, 0, 0, 0}, fetched),
          mx::slice(values_, {0, 0, 0, 0}, fetched)};
}

void BatchedKVCache::KeepRows(const mx::array &rows, int trim_left_tokens) {
  assert(rows.ndim() == 1 && rows.dtype() == mx::int32 && rows.size() > 0);
  assert(0 <= trim_left_tokens && trim_left_tokens <= end_);
#ifndef NDEBUG
  mx::eval(rows);
  const int32_t *indices = rows.data<int32_t>();
  int previous = -1;
  for (size_t i = 0; i < rows.size(); ++i) {
    const int row = indices[i * rows.strides(0)];
    assert(previous < row && row < keys_.shape(0));
    previous = row;
  }
#endif
  if (trim_left_tokens > 0) {
    const mx::Shape start = {0, 0, trim_left_tokens, 0};
    keys_ = mx::slice(keys_, start, keys_.shape());
    values_ = mx::slice(values_, start, values_.shape());
  } else {
  }
  keys_ = mx::take(keys_, rows, 0);
  values_ = mx::take(values_, rows, 0);
  end_ -= trim_left_tokens;
}

Qwen3Decoder::Qwen3Decoder(const omni_common::Checkpoint &checkpoint,
                           std::string prefix, Qwen3DecoderConfig config)
    : checkpoint_(checkpoint), prefix_(std::move(prefix)), config_(config) {}

std::string Qwen3Decoder::Name(const std::string &suffix) const {
  return prefix_.empty() ? suffix : prefix_ + "." + suffix;
}

mx::array Qwen3Decoder::ProjectionInput(const mx::array &x,
                                        const std::string &norm_prefix) const {
  const mx::array normed =
      checkpoint_.RmsNorm(x, norm_prefix, config_.rms_norm_eps);
  return config_.projection_dtype
             ? mx::astype(normed, *config_.projection_dtype)
             : normed;
}

mx::array Qwen3Decoder::Project(const mx::array &x,
                                const std::string &prefix) const {
  return checkpoint_.Linear(x, prefix);
}

mx::array Qwen3Decoder::OutputProjection(const mx::array &x) const {
  const std::string projection = Name("output_projection");
  return checkpoint_.Has(projection + ".weight")
             ? checkpoint_.Linear(x, projection)
             : checkpoint_.TiedProjection(x, Name("embed_tokens"));
}

mx::array Qwen3Decoder::EmbedTokens(const mx::array &ids) const {
  return checkpoint_.Embed(ids, Name("embed_tokens"));
}

mx::array Qwen3Decoder::Queries(const mx::array &normed,
                                const std::string &prefix) const {
  mx::array queries =
      mx::reshape(Project(normed, prefix + ".self_attn.q_proj"),
                  {normed.shape(0), normed.shape(1),
                   config_.num_attention_heads, config_.head_dim});
  if (config_.has_query_key_norm) {
    queries = checkpoint_.RmsNorm(queries, prefix + ".self_attn.q_norm",
                                  config_.rms_norm_eps);
  } else {
  }
  return mx::transpose(queries, {0, 2, 1, 3});
}

float Qwen3Decoder::AttentionScale() const {
  return static_cast<float>(
      std::pow(static_cast<double>(config_.head_dim), -0.5));
}

mx::array Qwen3Decoder::AttentionOutputAndMlp(const mx::array &x,
                                              const mx::array &attended,
                                              const std::string &prefix) const {
  const mx::array hidden =
      mx::add(x, Project(mx::reshape(mx::transpose(attended, {0, 2, 1, 3}),
                                     {x.shape(0), x.shape(1), -1}),
                         prefix + ".self_attn.o_proj"));
  const mx::array mlp_input =
      ProjectionInput(hidden, prefix + ".post_attention_layernorm");
  return mx::add(
      hidden,
      Project(omni_common::Swiglu(Project(mlp_input, prefix + ".mlp.gate_proj"),
                                  Project(mlp_input, prefix + ".mlp.up_proj")),
              prefix + ".mlp.down_proj"));
}

mx::array
Qwen3Decoder::Layer(const mx::array &x, int layer,
                    const std::vector<int> &row_lengths,
                    const std::vector<std::vector<KVCache> *> &row_caches,
                    std::vector<std::optional<mx::array>> &row_masks) const {
  const std::string prefix = Name("layers." + std::to_string(layer));
  const mx::array normed = ProjectionInput(x, prefix + ".input_layernorm");
  const mx::array queries = Queries(normed, prefix);
  // Each row's queries rotate at its cache's positions before the row's keys
  // extend it. A slice over a whole axis is the array itself, so one row
  // builds no extra operations.
  std::vector<mx::array> row_queries;
  int start = 0;
  for (size_t row = 0; row < row_lengths.size(); ++row) {
    row_queries.push_back(
        Rotated(mx::slice(queries, {0, 0, start, 0},
                          {queries.shape(0), queries.shape(1),
                           start + row_lengths[row], queries.shape(3)}),
                (*row_caches[row])[layer]));
    start += row_lengths[row];
  }
  const auto [keys, values] = UnrotatedKeysValues(normed, prefix);
  const auto filled = AppendRows(keys, values, layer, row_lengths, row_caches);
  std::vector<mx::array> attended;
  for (size_t row = 0; row < row_lengths.size(); ++row) {
    attended.push_back(CausalAttention(row_queries[row], filled[row].first,
                                       filled[row].second, AttentionScale(),
                                       config_.sliding_window, row_masks[row]));
  }
  return AttentionOutputAndMlp(x, mx::concatenate(attended, 2), prefix);
}

mx::array Qwen3Decoder::Forward(const mx::array &embeddings,
                                std::vector<KVCache> &caches,
                                const std::vector<int> &capture_layers,
                                std::vector<mx::array> *captured,
                                const std::atomic<bool> *cancel) const {
  mx::array hidden = embeddings;
  // Note (Yucheng Hu): MLX frees temporaries per buffer, so eval per layer.
  // Note (XXXXRT666): only past kSingleGraphTokens, so a short input such as a
  // draft block or a code predictor's first step builds without waiting.
  const bool is_prefill = embeddings.shape(1) > kSingleGraphTokens;
  const std::vector<int> row_lengths = {embeddings.shape(1)};
  const std::vector<std::vector<KVCache> *> row_caches = {&caches};
  std::vector<std::optional<mx::array>> row_masks(1);
  for (int layer = 0; layer < config_.num_hidden_layers; ++layer) {
    if (std::count(capture_layers.begin(), capture_layers.end(), layer) > 0) {
      captured->push_back(hidden);
    } else {
    }
    const mx::array layer_input = hidden;
    hidden = Layer(hidden, layer, row_lengths, row_caches, row_masks);
    if (is_prefill) {
      mx::async_eval(hidden);
      mx::eval(layer_input);
      // Note (XXXXRT666): a background decode stops within a layer when a
      // request needs the GPU (a session's shadow Final).
      if (cancel != nullptr && cancel->load()) {
        throw GenerationCancelled();
      } else {
      }
    } else {
    }
  }
  return hidden;
}

mx::array
Qwen3Decoder::ForwardRows(const mx::array &embeddings,
                          const std::vector<int> &row_lengths,
                          const std::vector<std::vector<KVCache> *> &row_caches,
                          const std::vector<int> &capture_layers,
                          std::vector<mx::array> *captured) const {
  mx::array hidden = embeddings;
  std::vector<std::optional<mx::array>> row_masks(row_lengths.size());
  for (int layer = 0; layer < config_.num_hidden_layers; ++layer) {
    if (std::count(capture_layers.begin(), capture_layers.end(), layer) > 0) {
      captured->push_back(hidden);
    } else {
    }
    hidden = Layer(hidden, layer, row_lengths, row_caches, row_masks);
  }
  return hidden;
}

std::pair<mx::array, mx::array>
Qwen3Decoder::UnrotatedKeysValues(const mx::array &x,
                                  const std::string &prefix) const {
  const int batch = x.shape(0);
  const int length = x.shape(1);
  const int kv_head_count = config_.num_key_value_heads;
  const int head_dim = config_.head_dim;
  mx::array keys = mx::reshape(Project(x, prefix + ".self_attn.k_proj"),
                               {batch, length, kv_head_count, head_dim});
  if (config_.has_query_key_norm) {
    keys = checkpoint_.RmsNorm(keys, prefix + ".self_attn.k_norm",
                               config_.rms_norm_eps);
  } else {
  }
  const mx::array values =
      mx::reshape(Project(x, prefix + ".self_attn.v_proj"),
                  {batch, length, kv_head_count, head_dim});
  return {mx::transpose(keys, {0, 2, 1, 3}),
          mx::transpose(values, {0, 2, 1, 3})};
}

std::vector<std::pair<mx::array, mx::array>> Qwen3Decoder::AppendRows(
    const mx::array &keys, const mx::array &values, int layer,
    const std::vector<int> &row_lengths,
    const std::vector<std::vector<KVCache> *> &row_caches) const {
  std::vector<std::pair<mx::array, mx::array>> filled;
  int start = 0;
  for (size_t row = 0; row < row_lengths.size(); ++row) {
    const int stop = start + row_lengths[row];
    const auto positions = [&](const mx::array &heads) {
      return mx::slice(heads, {0, 0, start, 0},
                       {heads.shape(0), heads.shape(1), stop, heads.shape(3)});
    };
    KVCache &cache = (*row_caches[row])[layer];
    filled.push_back(cache.UpdateAndFetch(Rotated(positions(keys), cache),
                                          positions(values)));
    start = stop;
  }
  return filled;
}

void Qwen3Decoder::AppendKeysValuesRows(
    const mx::array &hidden_states, const std::vector<int> &row_lengths,
    const std::vector<std::vector<KVCache> *> &row_caches) const {
  for (int layer = 0; layer < config_.num_hidden_layers; ++layer) {
    const auto [keys, values] = UnrotatedKeysValues(
        hidden_states, Name("layers." + std::to_string(layer)));
    AppendRows(keys, values, layer, row_lengths, row_caches);
  }
}

mx::array Qwen3Decoder::Normalize(const mx::array &hidden_states) const {
  return checkpoint_.RmsNorm(hidden_states, Name("norm"), config_.rms_norm_eps);
}

mx::array Qwen3Decoder::LastLogits(const mx::array &hidden_states) const {
  const int length = hidden_states.shape(1);
  const mx::array last = Normalize(
      mx::slice(hidden_states, {0, length - 1, 0},
                {hidden_states.shape(0), length, hidden_states.shape(2)}));
  const mx::array logits = OutputProjection(last);
  return mx::reshape(logits, {logits.shape(-1)});
}

mx::array Qwen3Decoder::Rotated(const mx::array &heads,
                                const KVCache &cache) const {
  return mx::fast::rope(heads, config_.head_dim, config_.traditional_rope,
                        config_.rope_theta, 1.0f, cache.offset());
}

mx::array Qwen3Decoder::Logits(const mx::array &hidden_states) const {
  const mx::array logits = OutputProjection(Normalize(hidden_states));
  return mx::reshape(logits, {hidden_states.shape(1), logits.shape(-1)});
}

mx::array Qwen3Decoder::BatchLayer(const mx::array &x, int layer,
                                   BatchedKVCache &cache,
                                   const mx::array &offsets,
                                   const std::optional<mx::array> &mask) const {
  const std::string prefix = Name("layers." + std::to_string(layer));
  const mx::array normed = ProjectionInput(x, prefix + ".input_layernorm");
  // Each row rotates at its own position.
  const auto rotated = [&](const mx::array &heads) {
    return mx::fast::rope(heads, config_.head_dim, config_.traditional_rope,
                          config_.rope_theta, 1.0f, offsets);
  };
  const auto [keys, values] = UnrotatedKeysValues(normed, prefix);
  auto [cached_keys, cached_values] = cache.Append(rotated(keys), values);
  const mx::array attended = mx::fast::scaled_dot_product_attention(
      rotated(Queries(normed, prefix)), cached_keys, cached_values,
      AttentionScale(), /*window_size=*/-1, mask ? "array" : "", mask);
  return AttentionOutputAndMlp(x, attended, prefix);
}

void Qwen3Decoder::DecodeGreedyBatch(
    std::vector<PrefilledSequence> &sequences,
    const std::function<bool(size_t, int)> &accept) const {
  if (sequences.empty()) {
    return;
  } else {
  }
  int longest_prompt = 0;
  std::vector<mx::array> first_tokens;
  // Each row's true position, which differs from the shared cache index.
  std::vector<int32_t> positions;
  for (const PrefilledSequence &sequence : sequences) {
    longest_prompt = std::max(longest_prompt, sequence.prompt_length);
    first_tokens.push_back(mx::reshape(sequence.first_token, {1}));
    positions.push_back(sequence.prompt_length);
  }
  // Rows are left-padded to the longest prompt; the pad slots are masked out.
  std::vector<int32_t> pads;
  for (const PrefilledSequence &sequence : sequences) {
    pads.push_back(longest_prompt - sequence.prompt_length);
  }
  std::vector<BatchedKVCache> caches;
  caches.reserve(config_.num_hidden_layers);
  for (int layer = 0; layer < config_.num_hidden_layers; ++layer) {
    std::vector<std::pair<mx::array, mx::array>> filled;
    for (const PrefilledSequence &sequence : sequences) {
      filled.push_back(sequence.caches[layer].Filled());
    }
    caches.emplace_back(filled);
  }
  // The stacked caches hold the prefill keys and values; drop the
  // per-sequence copies so the decode does not keep both alive.
  for (PrefilledSequence &sequence : sequences) {
    sequence.caches.clear();
  }
  const auto make_pad_counts = [&pads]() -> std::optional<mx::array> {
    if (*std::max_element(pads.begin(), pads.end()) == 0) {
      return std::nullopt;
    } else {
      return mx::array(pads.data(), {static_cast<int>(pads.size()), 1},
                       mx::int32);
    }
  };
  auto pad_counts = make_pad_counts();
  mx::array next_tokens = mx::concatenate(first_tokens, 0);
  mx::async_eval({next_tokens});
  std::vector<size_t> active_sequence_indices(sequences.size());
  std::iota(active_sequence_indices.begin(), active_sequence_indices.end(),
            size_t{0});
  std::vector<int32_t> kept_rows;
  kept_rows.reserve(sequences.size());
#ifdef __APPLE__
  int steps_until_cache_clear = 0;
#endif
  while (true) {
    const int batch = static_cast<int>(active_sequence_indices.size());
    const mx::array tokens = next_tokens;
    // Queue the next step for the whole batch before reading this one, as the
    // single-sequence loop does.
    next_tokens = mx::argmax(
        DecodeBatch(EmbedTokens(mx::reshape(tokens, {batch, 1})), caches,
                    mx::array(positions.data(), {batch}, mx::int32),
                    pad_counts),
        -1);
    mx::async_eval({next_tokens});
    mx::eval(tokens);
    const uint32_t *token_ids = tokens.data<uint32_t>();
    kept_rows.clear();
    for (int row = 0; row < batch; ++row) {
      ++positions[row];
      if (!accept(active_sequence_indices[row],
                  static_cast<int>(token_ids[row]))) {
        kept_rows.push_back(row);
      } else {
      }
    }
    if (kept_rows.empty()) {
      break;
    } else if (kept_rows.size() < active_sequence_indices.size()) {
      const int kept_count = static_cast<int>(kept_rows.size());
      const mx::array keep(kept_rows.data(), {kept_count}, mx::int32);
      next_tokens = mx::take(next_tokens, keep, 0);
      // Reading the gathered tokens must not wait for the next decode.
      mx::async_eval({next_tokens});

      for (int row = 0; row < kept_count; ++row) {
        const int source = kept_rows[row];
        active_sequence_indices[row] = active_sequence_indices[source];
        positions[row] = positions[source];
        pads[row] = pads[source];
      }
      active_sequence_indices.resize(kept_count);
      positions.resize(kept_count);
      pads.resize(kept_count);
      const int minimum_pad_tokens =
          *std::min_element(pads.begin(), pads.end());
      if (minimum_pad_tokens > 0) {
        for (int32_t &pad : pads) {
          pad -= minimum_pad_tokens;
        }
      } else {
      }
      for (auto &cache : caches) {
        cache.KeepRows(keep, minimum_pad_tokens);
      }
      pad_counts = make_pad_counts();
#ifdef __APPLE__
      // Note (YJmodZ): smaller-batch buffers cannot reuse larger-batch Metal
      // cache entries; clear now and again once the lazy KeepRows graph
      // retires, keeping CUDA free of stream syncs.
      mx::clear_cache();
      steps_until_cache_clear = kShrinkCacheClearDelaySteps;
#endif
    } else {
#ifdef __APPLE__
      if (steps_until_cache_clear > 0 && --steps_until_cache_clear == 0) {
        mx::clear_cache();
      } else {
      }
#endif
    }
  }
}

mx::array Qwen3Decoder::DecodeBatch(
    const mx::array &embeddings, std::vector<BatchedKVCache> &caches,
    const mx::array &offsets, const std::optional<mx::array> &pads) const {
  std::optional<mx::array> mask;
  if (pads) {
    const int attended = caches[0].length() + 1;
    mask =
        mx::reshape(mx::greater_equal(mx::arange(attended, mx::int32), *pads),
                    {pads->shape(0), 1, 1, attended});
  } else {
  }
  mx::array hidden = embeddings;
  for (int layer = 0; layer < config_.num_hidden_layers; ++layer) {
    hidden = BatchLayer(hidden, layer, caches[layer], offsets, mask);
  }
  const mx::array normed = Normalize(hidden);
  const mx::array logits = OutputProjection(normed);
  return mx::reshape(logits, {logits.shape(0), logits.shape(-1)});
}

GuessedPrefill Qwen3Decoder::PrefillWithGuesses(
    const mx::array &embeddings, const std::vector<int> &guessed_ids,
    std::vector<KVCache> &caches, RepetitionPenalty &repetition_penalty,
    const std::function<bool(int)> &commit,
    const std::vector<int> &capture_layers, std::vector<mx::array> *captured,
    const std::atomic<bool> *cancel) const {
  const int prompt_count = embeddings.shape(1);
  const int guessed_count = static_cast<int>(guessed_ids.size());
  if (guessed_count == 0) {
    return {0, false,
            mx::argmax(LastLogits(Forward(embeddings, caches, capture_layers,
                                          captured, cancel)))};
  } else {
  }
  // Note (XXXXRT666): the guesses ride in the prompt's pass; the logits of the
  // prompt's last position and of each guess check them.
  const mx::array guesses(guessed_ids.data(), {guessed_count}, mx::int32);
  const mx::array hidden = Forward(
      mx::concatenate(
          {embeddings, EmbedTokens(mx::reshape(guesses, {1, guessed_count}))},
          1),
      caches, capture_layers, captured, cancel);
  const mx::array predicted = mx::argmax(
      repetition_penalty.Apply(
          Logits(mx::slice(hidden, {0, prompt_count - 1, 0},
                           {1, prompt_count + guessed_count, hidden.shape(2)})),
          guesses),
      -1);
  mx::eval(predicted);
  const uint32_t *predicted_ids = predicted.data<uint32_t>();
  int accepted_count = 0;
  bool finished = false;
  while (!finished && accepted_count < guessed_count &&
         static_cast<int>(predicted_ids[accepted_count]) ==
             guessed_ids[accepted_count]) {
    finished = commit(guessed_ids[accepted_count]);
    ++accepted_count;
  }
  repetition_penalty.Record(mx::slice(guesses, {0}, {accepted_count}));
  for (KVCache &cache : caches) {
    cache.Trim(guessed_count - accepted_count);
  }
  return {accepted_count, finished, mx::take(predicted, accepted_count, 0)};
}

void Qwen3Decoder::DecodePlain(
    mx::array &next_token, std::vector<KVCache> &caches,
    RepetitionPenalty &repetition_penalty,
    const std::function<bool(int)> &commit, const std::atomic<bool> &cancel,
    const std::vector<int> &capture_layers,
    std::vector<std::vector<mx::array>> *captured) const {
  bool finished = false;
  while (!finished) {
    if (cancel.load()) {
      throw omni_common::GenerationCancelled();
    } else {
    }
    const mx::array token = next_token;
    // Note (Jiaxin Deng): queue the next step before reading this token, so
    // the GPU decodes while the stop rules are checked.
    const mx::array embeddings = EmbedTokens(mx::reshape(token, {1, 1}));
    const mx::array logits = LastLogits(
        Forward(embeddings, caches, capture_layers,
                captured == nullptr ? nullptr : &captured->emplace_back()));
    // Note (Minyi Tang): only generated tokens are penalized, as on CUDA; the
    // penalty stays lazy so it adds no host sync to the queued step.
    repetition_penalty.Record(mx::reshape(token, {1}));
    next_token = mx::argmax(repetition_penalty.Apply(logits));
    mx::async_eval({next_token});
    finished = commit(static_cast<int>(token.item<uint32_t>()));
  }
}

std::vector<KVCache> Qwen3Decoder::NewCaches() const {
  return std::vector<KVCache>(config_.num_hidden_layers,
                              KVCache(config_.sliding_window));
}

} // namespace omni_common
