// SPDX-License-Identifier: Apache-2.0
// The Qwen3 text decoder Qwen3-ASR and MOSS-Transcribe-Diarize share; only the
// weight-name prefix differs. Voxtral TTS's Mistral decoder is the same
// without the query/key norms and with traditional rotary embeddings.
#pragma once

#include <atomic>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "common/kv_cache.h"
#include "common/layers.h"
#include "mlx/mlx.h"
#include "nlohmann/json.hpp"

namespace omni_common {

struct Qwen3DecoderConfig {
  int num_hidden_layers = 0;
  int num_attention_heads = 0;
  int num_key_value_heads = 0;
  int head_dim = 0;
  float rms_norm_eps = 0.0f;
  float rope_theta = 0.0f;
  bool has_query_key_norm = true;
  // Rotates adjacent rather than half-split pairs of each head.
  bool traditional_rope = false;
  int hidden_size = 0;
  int vocab_size = 0;
  // When set, each layer's norms output this dtype for the projections, so a
  // float32 residual stream still multiplies in the weights' dtype (AuK's
  // conditioner).
  std::optional<mlx::core::Dtype> projection_dtype = std::nullopt;

  static Qwen3DecoderConfig FromJson(const nlohmann::json &text_config);
};

// Key/value cache for sequences decoded in lockstep. Rows are left-padded to
// the longest, so every row appends at the same index; the pad slots are
// masked out of attention.
class BatchedKVCache {
public:
  // Each row is one sequence's filled [1, kv_heads, length, head_dim].
  explicit BatchedKVCache(
      const std::vector<std::pair<mlx::core::array, mlx::core::array>> &rows);
  // Appends [batch, kv_heads, 1, head_dim] and returns everything filled.
  std::pair<mlx::core::array, mlx::core::array>
  Append(const mlx::core::array &keys, const mlx::core::array &values);
  int length() const { return end_; }
  int capacity() const { return keys_.shape(2); }

private:
  mlx::core::array keys_;
  mlx::core::array values_;
  int end_ = 0;
};

// A sequence prefilled alone, to decode in a batch with others.
struct PrefilledSequence {
  std::vector<omni_common::KVCache> caches;
  int prompt_length = 0;
  // The greedy token after the prompt, a single id of any shape.
  mlx::core::array first_token;
};

mlx::core::array
RecordPenalizedTokens(const mlx::core::array &penalty_by_token_id,
                      const mlx::core::array &token_ids,
                      float repetition_penalty);
mlx::core::array
ApplyRepetitionPenalty(const mlx::core::array &logits,
                       const mlx::core::array &penalty_by_token_id);
// Row i predicts after the committed output and the first i speculative ids.
mlx::core::array ApplyVerifyRepetitionPenalty(
    const mlx::core::array &logits, const mlx::core::array &speculative_ids,
    const mlx::core::array &penalty_by_token_id, float repetition_penalty);

class Qwen3Decoder {
public:
  // Weights under prefix (layers, norm, embed_tokens), or at the top level
  // when the prefix is empty; the output projection is output_projection
  // when the checkpoint has one (the tied table quantized apart from the
  // embedding), else the tied embedding table.
  Qwen3Decoder(const omni_common::Checkpoint &checkpoint, std::string prefix,
               Qwen3DecoderConfig config);

  // Token ids [1, length] to embeddings [1, length, hidden].
  mlx::core::array EmbedTokens(const mlx::core::array &ids) const;
  // Runs every layer over the embeddings, appending to the caches; returns
  // the last layer's hidden states. The hidden states entering each layer in
  // capture_layers are appended to captured, in that order. A long input
  // stops with GenerationCancelled between layers once cancel is set.
  mlx::core::array Forward(const mlx::core::array &embeddings,
                           std::vector<omni_common::KVCache> &caches,
                           const std::vector<int> &capture_layers = {},
                           std::vector<mlx::core::array> *captured = nullptr,
                           const std::atomic<bool> *cancel = nullptr) const;
  // Forward for several sequences at once: embeddings [1, total, hidden] hold
  // each row's row_lengths tokens in turn, and each row attends over its own
  // caches at its own positions. The projections take every row's tokens in
  // one product, so each pass reads the weights once for all the rows. The
  // result and the captured hidden states are laid out as the embeddings.
  mlx::core::array ForwardRows(
      const mlx::core::array &embeddings, const std::vector<int> &row_lengths,
      const std::vector<std::vector<omni_common::KVCache> *> &row_caches,
      const std::vector<int> &capture_layers = {},
      std::vector<mlx::core::array> *captured = nullptr) const;
  // Appends every layer's keys and values of hidden_states [1, total,
  // hidden], laid out as ForwardRows takes them, to each row's caches, for
  // later queries to attend to. The hidden states are projected as given,
  // without the layers' input norms.
  void AppendKeysValuesRows(
      const mlx::core::array &hidden_states,
      const std::vector<int> &row_lengths,
      const std::vector<std::vector<omni_common::KVCache> *> &row_caches) const;
  // Logits of the last position of the hidden states, [vocab].
  mlx::core::array LastLogits(const mlx::core::array &hidden_states) const;
  // Logits of every position of the hidden states, [length, vocab].
  mlx::core::array Logits(const mlx::core::array &hidden_states) const;
  // Continues the queued next token; leaves its successor queued when commit
  // stops. Probes capture hidden states to resume the draft without prefill.
  // A supplied penalty vector includes all committed output on entry and
  // return, excluding the queued token. A penalty of 1 leaves it untouched.
  void
  DecodePlain(mlx::core::array &next_token,
              std::vector<omni_common::KVCache> &caches,
              float repetition_penalty, const std::function<bool(int)> &commit,
              const std::atomic<bool> &cancel,
              const std::vector<int> &capture_layers = {},
              std::vector<std::vector<mlx::core::array>> *captured = nullptr,
              mlx::core::array *penalty_by_token_id = nullptr) const;
  std::vector<omni_common::KVCache> NewCaches() const;
  const Qwen3DecoderConfig &config() const { return config_; }
  // Greedy decoding of sequences together, left-padded to the longest prompt:
  // accept(index, token_id) takes each unfinished sequence's next token and
  // returns true once that sequence is done; returns when every one is. The
  // sequences' caches are moved into the batch's.
  void DecodeGreedyBatch(std::vector<PrefilledSequence> &sequences,
                         const std::function<bool(size_t, int)> &accept) const;
  // One decode step for a batch, embeddings [batch, 1, hidden]. offsets is
  // each row's true position, int32 [batch]; pads is each row's count of
  // left-padding cache slots, int32 [batch, 1]. Returns logits [batch, vocab].
  mlx::core::array DecodeBatch(const mlx::core::array &embeddings,
                               std::vector<BatchedKVCache> &caches,
                               const mlx::core::array &offsets,
                               const mlx::core::array &pads) const;

private:
  std::string Name(const std::string &suffix) const;
  // x through the RMS norm at norm_prefix, as the projections take it.
  mlx::core::array ProjectionInput(const mlx::core::array &x,
                                   const std::string &norm_prefix) const;
  mlx::core::array Project(const mlx::core::array &x,
                           const std::string &prefix) const;
  // Logits of normalized hidden states x.
  mlx::core::array OutputProjection(const mlx::core::array &x) const;
  // One layer over x laid out as ForwardRows takes its embeddings; a single
  // row is a plain sequence of any batch.
  mlx::core::array Layer(
      const mlx::core::array &x, int layer, const std::vector<int> &row_lengths,
      const std::vector<std::vector<omni_common::KVCache> *> &row_caches) const;
  // Queries of the normed input, [batch, heads, length, head_dim], before
  // rotation.
  mlx::core::array Queries(const mlx::core::array &normed,
                           const std::string &prefix) const;
  // The softmax scale of every layer's attention, 1 / sqrt(head_dim).
  float AttentionScale() const;
  // x plus the output projection of attended [batch, heads, length,
  // head_dim], then plus the MLP of that.
  mlx::core::array AttentionOutputAndMlp(const mlx::core::array &x,
                                         const mlx::core::array &attended,
                                         const std::string &prefix) const;
  mlx::core::array BatchLayer(const mlx::core::array &x, int layer,
                              BatchedKVCache &cache,
                              const mlx::core::array &offsets,
                              const mlx::core::array &mask) const;
  // Rotates heads [batch, heads, length, head_dim] at the cache's next
  // positions.
  mlx::core::array Rotated(const mlx::core::array &heads,
                           const omni_common::KVCache &cache) const;
  // One layer's keys, before rotation, and values of x, each [batch,
  // kv_heads, length, head_dim].
  std::pair<mlx::core::array, mlx::core::array>
  UnrotatedKeysValues(const mlx::core::array &x,
                      const std::string &prefix) const;
  // Appends each row's slice of unrotated keys and values, [batch, kv_heads,
  // total, head_dim], to that row's cache at layer, the keys rotated at the
  // row's positions; returns each row's filled keys and values.
  std::vector<std::pair<mlx::core::array, mlx::core::array>> AppendRows(
      const mlx::core::array &keys, const mlx::core::array &values, int layer,
      const std::vector<int> &row_lengths,
      const std::vector<std::vector<omni_common::KVCache> *> &row_caches) const;

  const omni_common::Checkpoint &checkpoint_;
  std::string prefix_;
  Qwen3DecoderConfig config_;
};

} // namespace omni_common
