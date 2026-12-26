// SPDX-License-Identifier: Apache-2.0
#include "gpt_sovits/gpt_sovits_semantic.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

#include "common/kv_cache.h"

namespace gpt_sovits {

namespace mx = mlx::core;

namespace {

constexpr double kSinusoidBase = 10000.0;
// A zero temperature still divides.
constexpr float kMinTemperature = 1e-5f;
// Draws whose noise is generated at once.
constexpr int kNoiseSteps = 32;
// Once no row waits, the cache is packed when at least one slot in this many
// is empty: the copy costs about as much as a few steps over the empty slots.
constexpr int kPackingRatio = 5;
// Note (XXXXRT666): MLX may back an array with a buffer one 16 KB page larger
// than it needs, and updates the array in place only if at most 16 KB of the
// buffer is spare. A cache that does not fill whole pages could therefore be
// copied on every step; 64 positions of any layer's do fill them.
constexpr int kCapacityMultiple = 64;
// Reading the layers' weights is most of a one-row step, so they are quantized
// by default: the distribution of the next id stays within 0.0005 nats of
// float32's.
constexpr int kWeightGroupSize = 64;

struct DecoderConfig {
  int layer_count = 0;
  int head_count = 0;
  int head_width = 0;
  int hidden_size = 0;
  int vocabulary_size = 0;
  int phone_vocabulary_size = 0;
  int bert_feature_size = 0;
  int end_id = 0;
  int max_positions = 0;
  float norm_epsilon = 0.0f;
};

DecoderConfig ReadConfig(const std::filesystem::path &directory) {
  const nlohmann::json json = omni_common::ReadJson(directory / "config.json");
  DecoderConfig config;
  config.layer_count = json.at("num_hidden_layers").get<int>();
  config.head_count = json.at("num_attention_heads").get<int>();
  config.head_width = json.at("head_dim").get<int>();
  config.hidden_size = json.at("hidden_size").get<int>();
  config.vocabulary_size = json.at("vocab_size").get<int>();
  config.phone_vocabulary_size = json.at("phone_vocab_size").get<int>();
  config.bert_feature_size = json.at("bert_feature_size").get<int>();
  config.end_id = json.at("eos_token_id").get<int>();
  config.max_positions = json.at("max_position_embeddings").get<int>();
  config.norm_epsilon = json.at("layer_norm_eps").get<float>();
  if (config.head_count * config.head_width != config.hidden_size) {
    throw std::runtime_error(
        "the text-to-semantic model's heads do not fill its hidden size");
  } else {
  }
  return config;
}

// Sines in the even channels and cosines in the odd, [positions, width].
mx::array SinusoidTable(int positions, int width) {
  const mx::array frequencies = mx::exp(mx::multiply(
      mx::arange(0, width, 2, mx::float32),
      mx::array(static_cast<float>(-std::log(kSinusoidBase) / width))));
  const mx::array angles = mx::multiply(
      mx::expand_dims(mx::arange(0, positions, mx::float32), 1), frequencies);
  return mx::reshape(mx::stack({mx::sin(angles), mx::cos(angles)}, -1),
                     {positions, width});
}

// A matrix [in, out]. Unquantized, weight is a transposed view of the stored
// [out, in], the layout MLX multiplies a few rows by fastest; otherwise it is
// the quantized [out, in], with its groups' scales and offsets.
struct LayerMatrix {
  mx::array weight;
  std::optional<mx::array> scales;
  std::optional<mx::array> offsets;
};

LayerMatrix StoreMatrix(const mx::array &matrix, mx::Dtype dtype,
                        bool is_quantized) {
  const mx::array converted = mx::astype(matrix, dtype);
  if (is_quantized) {
    const std::vector<mx::array> parts =
        mx::quantize(converted, kWeightGroupSize, kSemanticQuantizedBits);
    return {parts[0], parts[1], parts[2]};
  } else {
    return {mx::transpose(mx::contiguous(converted)), std::nullopt,
            std::nullopt};
  }
}

// x * matrix.
mx::array Product(const mx::array &x, const LayerMatrix &matrix) {
  if (matrix.scales.has_value()) {
    return mx::quantized_matmul(x, matrix.weight, matrix.scales.value(),
                                matrix.offsets, /*transpose=*/true,
                                kWeightGroupSize, kSemanticQuantizedBits);
  } else {
    return mx::matmul(x, matrix.weight);
  }
}

// sum + x * matrix.
mx::array AddProduct(const mx::array &sum, const mx::array &x,
                     const LayerMatrix &matrix) {
  if (matrix.scales.has_value()) {
    return mx::add(sum, Product(x, matrix));
  } else {
    return mx::addmm(sum, x, matrix.weight);
  }
}

// Queries [rows, heads, length, 1, head_width] with their bias added, padded
// to the width of a key and value by the factors [2, 1].
std::vector<mx::array> PadQueriesGraph(const std::vector<mx::array> &inputs) {
  return {mx::multiply(mx::add(inputs[0], inputs[1]), inputs[2])};
}

// max(x + bias, 0).
std::vector<mx::array> BiasedReluGraph(const std::vector<mx::array> &inputs) {
  return {mx::maximum(mx::add(inputs[0], inputs[1]),
                      mx::array(0.0f, inputs[0].dtype()))};
}

// A post-norm layer. Only the queries and the up projection add a bias. Those
// of the output and down projections are folded into the residual before each,
// by the norm that produces that residual and the projection that also reads
// it. A bias on the values adds a constant to what a query gathers, so it is
// folded along with the output projection's. One on the keys adds the same to
// all of a query's scores, which the softmax ignores.
struct DecoderLayer {
  // To every head's query, key and value in turn.
  LayerMatrix projection;
  // [heads, 1, 1, head_width].
  mx::array query_bias;
  LayerMatrix output;
  mx::array attention_norm_weight;
  mx::array attention_norm_bias;
  LayerMatrix up;
  mx::array up_bias;
  LayerMatrix down;
  mx::array feed_forward_norm_weight;
  mx::array feed_forward_norm_bias;
};

// A prompt's logits [1, vocabulary] after its last position, and every layer's
// keys and values [1, heads, length, 2 * head_width].
struct PrefilledRow {
  mx::array logits;
  std::vector<mx::array> keys_values;
  int length = 0;
};

// Returns the keys and values a query attends to, given the new ones.
using KeyValueStore = std::function<mx::array(const mx::array &keys_values)>;

class SemanticDecoder {
public:
  SemanticDecoder(const std::filesystem::path &directory, mx::Dtype dtype,
                  bool is_quantized);

  const DecoderConfig &config() const { return config_; }
  mx::Dtype dtype() const { return dtype_; }

  PrefilledRow Prefill(const SemanticPrompt &prompt,
                       const SemanticRow &row) const;

  // Logits [slots, vocabulary] after semantic ids [slots], each at its own
  // position among its row's semantic ids. Writes the new keys and values at
  // end in every layer's cache [slots, heads, capacity, 2 * head_width] and
  // attends from first to end, where mask, [slots, heads, 1, end + 1 - first],
  // allows.
  mx::array Decode(const mx::array &ids, const std::vector<int> &positions,
                   std::vector<mx::array> &caches, int first, int end,
                   const std::optional<mx::array> &mask) const;

private:
  // The last query_count of one row's positions, or every row's one position,
  // after a layer; hidden is [rows * length, hidden_size].
  mx::array RunLayer(const DecoderLayer &layer, const mx::array &hidden,
                     int rows, int query_count, const KeyValueStore &store,
                     const std::optional<mx::array> &mask) const;
  mx::array Logits(const mx::array &hidden) const;

  DecoderConfig config_;
  mx::Dtype dtype_;
  std::vector<DecoderLayer> layers_;
  mx::array text_embedding_;
  mx::array bert_weight_;
  mx::array audio_embedding_;
  // Position tables with the constant terms of the embeddings added.
  mx::array text_positions_;
  mx::array audio_positions_;
  // Never quantized: its error goes straight into the logits.
  mx::array head_weight_;
  // Pads a query to the width of a key and value.
  mx::array query_padding_;
};

SemanticDecoder::SemanticDecoder(const std::filesystem::path &directory,
                                 mx::Dtype dtype, bool is_quantized)
    : config_(ReadConfig(directory)), dtype_(dtype),
      text_embedding_(mx::array(0.0f)), bert_weight_(mx::array(0.0f)),
      audio_embedding_(mx::array(0.0f)), text_positions_(mx::array(0.0f)),
      audio_positions_(mx::array(0.0f)), head_weight_(mx::array(0.0f)),
      query_padding_(mx::astype(mx::array({1.0f, 0.0f}, {2, 1}), dtype)) {
  const omni_common::WeightMap weights =
      omni_common::LoadSafetensors(directory);
  const auto weight = [&](const std::string &name, const mx::Shape &shape) {
    const auto found = weights.find(name);
    if (found == weights.end()) {
      throw std::runtime_error("the text-to-semantic model is missing " + name);
    } else if (found->second.shape() != shape) {
      throw std::runtime_error(
          "the text-to-semantic model has an unexpected shape for " + name);
    } else {
      return mx::astype(found->second, mx::float32);
    }
  };
  const int width = config_.hidden_size;
  const int head_count = config_.head_count;
  const int head_width = config_.head_width;
  const int vocabulary_size = config_.vocabulary_size;
  const int feed_forward_size =
      weights.contains("layers.0.up_projection.bias")
          ? weights.at("layers.0.up_projection.bias").shape(0)
          : 0;
  const auto stored = [&](const mx::array &array) {
    return mx::contiguous(mx::astype(array, dtype));
  };
  const auto name = [](int layer, const std::string &suffix) {
    return "layers." + std::to_string(layer) + "." + suffix;
  };
  // Rows of [query, key, value] x heads x head_width, reordered to heads first.
  const auto by_head = [&](const mx::array &projection) {
    return mx::flatten(
        mx::swapaxes(mx::unflatten(projection, 0, {3, head_count, head_width}),
                     0, 1),
        0, 2);
  };
  // Note (XXXXRT666): with the value and output projections V x + v and
  // O y + o, a layer's attention adds O (V x + v) + o to its residual x. One
  // without the biases adds O V (x + s) to x + s. The sums are the same when
  // s + O V s = O v + o, so the residual that enters the layer carries s.
  std::vector<mx::array> folded_biases;
  for (int layer = 0; layer < config_.layer_count; ++layer) {
    const mx::array output =
        weight(name(layer, "output_projection.weight"), {width, width});
    const auto values = [&](const std::string &suffix, const mx::Shape &shape) {
      return mx::split(weight(name(layer, "qkv_projection." + suffix), shape),
                       3, 0)[2];
    };
    folded_biases.push_back(mx::linalg::solve(
        mx::add(mx::eye(width),
                mx::matmul(output, values("weight", {3 * width, width}))),
        mx::add(mx::matmul(output, values("bias", {3 * width})),
                weight(name(layer, "output_projection.bias"), {width})),
        mx::Device::cpu));
  }

  std::vector<mx::array> arrays = {query_padding_};
  for (int layer = 0; layer < config_.layer_count; ++layer) {
    const mx::array down_bias =
        weight(name(layer, "down_projection.bias"), {width});
    const mx::array projection =
        weight(name(layer, "qkv_projection.weight"), {3 * width, width});
    const mx::array projection_bias =
        weight(name(layer, "qkv_projection.bias"), {3 * width});
    const mx::array up =
        weight(name(layer, "up_projection.weight"), {feed_forward_size, width});
    mx::array feed_forward_norm_bias =
        weight(name(layer, "feed_forward_norm.bias"), {width});
    if (layer + 1 < config_.layer_count) {
      feed_forward_norm_bias =
          mx::add(feed_forward_norm_bias, folded_biases[layer + 1]);
    } else {
    }
    layers_.push_back(
        {StoreMatrix(by_head(projection), dtype, is_quantized),
         stored(
             mx::reshape(mx::subtract(mx::split(projection_bias, 3)[0],
                                      mx::matmul(mx::split(projection, 3, 0)[0],
                                                 folded_biases[layer])),
                         {head_count, 1, 1, head_width})),
         StoreMatrix(
             weight(name(layer, "output_projection.weight"), {width, width}),
             dtype, is_quantized),
         stored(weight(name(layer, "attention_norm.weight"), {width})),
         stored(mx::add(weight(name(layer, "attention_norm.bias"), {width}),
                        down_bias)),
         StoreMatrix(up, dtype, is_quantized),
         stored(mx::subtract(
             weight(name(layer, "up_projection.bias"), {feed_forward_size}),
             mx::matmul(up, down_bias))),
         StoreMatrix(weight(name(layer, "down_projection.weight"),
                            {width, feed_forward_size}),
                     dtype, is_quantized),
         stored(weight(name(layer, "feed_forward_norm.weight"), {width})),
         stored(feed_forward_norm_bias)});
    const DecoderLayer &added = layers_.back();
    arrays.insert(arrays.end(), {added.query_bias, added.attention_norm_weight,
                                 added.attention_norm_bias, added.up_bias,
                                 added.feed_forward_norm_weight,
                                 added.feed_forward_norm_bias});
    for (const LayerMatrix &matrix :
         {added.projection, added.output, added.up, added.down}) {
      arrays.push_back(matrix.weight);
      if (matrix.scales.has_value()) {
        arrays.push_back(matrix.scales.value());
        arrays.push_back(matrix.offsets.value());
      } else {
      }
    }
  }

  const mx::array sinusoids = SinusoidTable(config_.max_positions, width);
  const mx::array &first_bias = folded_biases.front();
  text_embedding_ = stored(
      weight("text_embedding.weight", {config_.phone_vocabulary_size, width}));
  bert_weight_ = mx::transpose(stored(
      weight("bert_projection.weight", {width, config_.bert_feature_size})));
  audio_embedding_ =
      stored(weight("audio_embedding.weight", {vocabulary_size, width}));
  text_positions_ = stored(
      mx::add(mx::multiply(sinusoids, weight("text_position_alpha", {1})),
              mx::add(weight("bert_projection.bias", {width}), first_bias)));
  audio_positions_ = stored(
      mx::add(mx::multiply(sinusoids, weight("audio_position_alpha", {1})),
              first_bias));
  head_weight_ = mx::transpose(
      stored(weight("semantic_head.weight", {vocabulary_size, width})));
  arrays.insert(arrays.end(),
                {text_embedding_, bert_weight_, audio_embedding_,
                 text_positions_, audio_positions_, head_weight_});
  mx::eval(arrays);
}

mx::array
SemanticDecoder::RunLayer(const DecoderLayer &layer, const mx::array &hidden,
                          int rows, int query_count, const KeyValueStore &store,
                          const std::optional<mx::array> &mask) const {
  const int width = config_.hidden_size;
  const int head_count = config_.head_count;
  const int head_width = config_.head_width;
  const int length = hidden.shape(0) / rows;
  static const auto pad_queries = mx::compile(PadQueriesGraph, true);
  static const auto biased_relu = mx::compile(BiasedReluGraph, true);
  const mx::array projected =
      mx::swapaxes(mx::reshape(Product(hidden, layer.projection),
                               {rows, length, head_count, 3 * head_width}),
                   1, 2);
  // Note (XXXXRT666): MLX has no fused attention for 32-wide heads. A key and
  // its value are stored side by side as one 64-wide vector that serves as
  // both: the query is zero over the value's half, and the value's half of the
  // output is the attention. The cache stays as small as with 32-wide heads.
  const mx::array queries = mx::reshape(
      pad_queries(
          {mx::expand_dims(mx::slice(projected, {0, 0, length - query_count, 0},
                                     {rows, head_count, length, head_width}),
                           3),
           layer.query_bias, query_padding_})[0],
      {rows, head_count, query_count, 2 * head_width});
  const mx::array keys_values =
      store(mx::slice(projected, {0, 0, 0, head_width},
                      {rows, head_count, length, 3 * head_width}));
  const mx::array attended = mx::slice(
      mx::fast::scaled_dot_product_attention(
          queries, keys_values, keys_values,
          1.0f / std::sqrt(static_cast<float>(head_width)), -1, "", mask),
      {0, 0, 0, head_width}, {rows, head_count, query_count, 2 * head_width});
  const mx::array residual =
      query_count == length
          ? hidden
          : mx::slice(hidden, {length - query_count, 0}, {length, width});
  const mx::array attention =
      mx::fast::layer_norm(AddProduct(residual,
                                      mx::reshape(mx::swapaxes(attended, 1, 2),
                                                  {rows * query_count, width}),
                                      layer.output),
                           layer.attention_norm_weight,
                           layer.attention_norm_bias, config_.norm_epsilon);
  const mx::array activated =
      biased_relu({Product(attention, layer.up), layer.up_bias})[0];
  return mx::fast::layer_norm(AddProduct(attention, activated, layer.down),
                              layer.feed_forward_norm_weight,
                              layer.feed_forward_norm_bias,
                              config_.norm_epsilon);
}

mx::array SemanticDecoder::Logits(const mx::array &hidden) const {
  return mx::astype(mx::matmul(hidden, head_weight_), mx::float32);
}

PrefilledRow SemanticDecoder::Prefill(const SemanticPrompt &prompt,
                                      const SemanticRow &row) const {
  const int width = config_.hidden_size;
  std::vector<int> phone_ids = prompt.phone_ids;
  phone_ids.insert(phone_ids.end(), row.phone_ids.begin(), row.phone_ids.end());
  const int phone_count = static_cast<int>(phone_ids.size());
  const int semantic_count = static_cast<int>(prompt.semantic_ids.size());
  const int length = phone_count + semantic_count;
  const mx::array phones =
      mx::array(phone_ids.data(), {phone_count}, mx::int32);
  const mx::array bert_features =
      mx::concatenate({prompt.bert_features, row.bert_features}, 0);
  const mx::array semantic_ids =
      mx::array(prompt.semantic_ids.data(), {semantic_count}, mx::int32);
  const mx::array text = mx::addmm(
      mx::add(mx::take(text_embedding_, phones, 0),
              mx::slice(text_positions_, {0, 0}, {phone_count, width})),
      mx::astype(bert_features, dtype_), bert_weight_);
  const mx::array audio =
      mx::add(mx::take(audio_embedding_, semantic_ids, 0),
              mx::slice(audio_positions_, {0, 0}, {semantic_count, width}));
  mx::array hidden = mx::concatenate({text, audio}, 0);
  // Phones attend to every phone, semantic ids to phones and earlier ids.
  const mx::array positions = mx::arange(0, length, mx::int32);
  const mx::array mask = mx::reshape(
      mx::less_equal(
          positions,
          mx::expand_dims(mx::maximum(positions, mx::array(phone_count - 1)),
                          1)),
      {1, 1, length, length});
  std::vector<mx::array> keys_values;
  const KeyValueStore store = [&](const mx::array &layer_keys_values) {
    keys_values.push_back(layer_keys_values);
    return layer_keys_values;
  };
  for (size_t layer = 0; layer + 1 < layers_.size(); ++layer) {
    hidden = RunLayer(layers_[layer], hidden, 1, length, store, mask);
  }
  // Only the last position is read, and it attends to the whole prompt.
  const mx::array last =
      RunLayer(layers_.back(), hidden, 1, 1, store, std::nullopt);
  return {Logits(last), std::move(keys_values), length};
}

mx::array SemanticDecoder::Decode(const mx::array &ids,
                                  const std::vector<int> &positions,
                                  std::vector<mx::array> &caches, int first,
                                  int end,
                                  const std::optional<mx::array> &mask) const {
  const int slot_count = static_cast<int>(positions.size());
  mx::array hidden = mx::add(
      mx::take(audio_embedding_, ids, 0),
      mx::take(audio_positions_,
               mx::array(positions.data(), {slot_count}, mx::int32), 0));
  for (size_t layer = 0; layer < layers_.size(); ++layer) {
    hidden = RunLayer(
        layers_[layer], hidden, slot_count, 1,
        [&](const mx::array &keys_values) {
          mx::array &cache = caches[layer];
          const mx::Shape stop = {slot_count, cache.shape(1), end + 1,
                                  cache.shape(3)};
          cache = mx::slice_update(cache, keys_values, {0, 0, end, 0}, stop);
          return mx::slice(cache, {0, 0, first, 0}, stop);
        },
        mask);
  }
  return Logits(hidden);
}

// Marks ids [slots, 1] seen and penalizes every seen id's logit. Inputs:
// logits and seen [slots, vocabulary], ids, 0 ... vocabulary - 1, the penalty.
std::vector<mx::array> PenalizeGraph(const std::vector<mx::array> &inputs) {
  const mx::array &logits = inputs[0];
  const mx::array &penalty = inputs[4];
  const mx::array seen =
      mx::logical_or(inputs[1], mx::equal(inputs[3], inputs[2]));
  const mx::array penalized =
      mx::where(mx::less(logits, mx::array(0.0f)),
                mx::multiply(logits, penalty), mx::divide(logits, penalty));
  return {seen, mx::where(seen, penalized, logits)};
}

// Logits at or above the pivot, over the temperature and with noise added.
// Inputs: logits [slots, vocabulary], pivots [slots, 1], the temperature, noise
// [slots, vocabulary].
std::vector<mx::array> PerturbGraph(const std::vector<mx::array> &inputs) {
  const mx::array &logits = inputs[0];
  return {mx::where(mx::greater_equal(logits, inputs[1]),
                    mx::add(mx::divide(logits, inputs[2]), inputs[3]),
                    mx::array(-std::numeric_limits<float>::infinity()))};
}

// The random key of a row's draw: a SplitMix64 step, so neighboring seeds and
// draws have unrelated keys.
uint64_t DrawKey(uint64_t seed, int draw) {
  uint64_t key = seed + (static_cast<uint64_t>(draw) + 1) * 0x9e3779b97f4a7c15;
  key = (key ^ (key >> 30)) * 0xbf58476d1ce4e5b9;
  key = (key ^ (key >> 27)) * 0x94d049bb133111eb;
  return key ^ (key >> 31);
}

// A queued draw: the ids [slots] and the most likely ids [slots], either of
// which may be the end, and the row in each slot, or -1.
struct SemanticDraw {
  mx::array ids;
  mx::array likeliest_ids;
  std::vector<int> slot_rows;
};

// The prompt's rows decoding together, one to a slot. Every row's keys and
// values end at the same cache position, so a step appends them all at once; a
// slot's unused positions before its row's start are masked.
class SemanticBatch {
public:
  // Keeps references to the decoder and the prompt.
  SemanticBatch(const SemanticDecoder &decoder, const SemanticPrompt &prompt,
                const SemanticSampling &sampling);

  int live_count() const;
  // Queues the row's prefill; the next step places it and draws its first id.
  void Admit(int row_index, const SemanticRow &row);
  // Queues one draw for every live row. A row that has its last draw queued
  // leaves the batch.
  SemanticDraw Step();
  // Drops a row that has stopped, if it is still in the batch.
  void Release(int row_index);

private:
  struct Slot {
    // -1 when empty.
    int row_index = -1;
    // Where the row's keys and values start in the cache.
    int start = 0;
    int draw_count = 0;
    int max_draw_count = 0;
    uint64_t seed = 0;
  };
  struct AdmittedRow {
    Slot slot;
    PrefilledRow prefilled;
  };

  int Capacity() const;
  // The first position a live row uses.
  int FirstPosition() const;
  // Rebuilds the batch with slot_count slots: the live rows first, their keys
  // and values ending at end, with room to grow.
  void Rearrange(int slot_count, int end);
  void PlaceAdmitted(mx::array &logits);
  void UpdateMask();
  void UpdateNoise();
  SemanticDraw Draw(const mx::array &logits);

  const SemanticDecoder &decoder_;
  const SemanticPrompt &prompt_;
  SemanticSampling sampling_;
  mx::array vocabulary_;
  mx::array penalty_;
  mx::array temperature_;
  std::vector<Slot> slots_;
  std::vector<AdmittedRow> admitted_;
  std::vector<mx::array> caches_;
  int end_ = 0;
  // Where each slot may attend, [slots, heads, 1, capacity]; absent when every
  // live row starts at the same position.
  std::optional<mx::array> mask_;
  bool is_mask_stale_ = true;
  // The last ids drawn [slots], not yet in seen_.
  mx::array ids_;
  // [slots, vocabulary].
  mx::array seen_;
  // Gumbel noise [slots, kNoiseSteps, vocabulary] and the next draw's step in
  // it, kNoiseSteps when the noise is used up or is not the slots' own.
  mx::array noise_;
  int noise_step_ = kNoiseSteps;
};

SemanticBatch::SemanticBatch(const SemanticDecoder &decoder,
                             const SemanticPrompt &prompt,
                             const SemanticSampling &sampling)
    : decoder_(decoder), prompt_(prompt), sampling_(sampling),
      vocabulary_(mx::arange(0, decoder.config().vocabulary_size, mx::uint32)),
      penalty_(mx::array(sampling.repetition_penalty)),
      temperature_(mx::array(std::max(sampling.temperature, kMinTemperature))),
      ids_(mx::zeros({0}, mx::uint32)),
      seen_(mx::zeros({0, decoder.config().vocabulary_size}, mx::bool_)),
      noise_(mx::array(0.0f)) {
  const DecoderConfig &config = decoder.config();
  caches_.assign(config.layer_count,
                 mx::zeros({0, config.head_count, 0, 2 * config.head_width},
                           decoder.dtype()));
}

int SemanticBatch::live_count() const {
  return static_cast<int>(
      admitted_.size() +
      std::count_if(slots_.begin(), slots_.end(),
                    [](const Slot &slot) { return slot.row_index >= 0; }));
}

int SemanticBatch::Capacity() const { return caches_.front().shape(2); }

int SemanticBatch::FirstPosition() const {
  int first = end_;
  for (const Slot &slot : slots_) {
    if (slot.row_index >= 0) {
      first = std::min(first, slot.start);
    } else {
    }
  }
  return first;
}

void SemanticBatch::Admit(int row_index, const SemanticRow &row) {
  Slot slot;
  slot.row_index = row_index;
  slot.max_draw_count = row.max_new_tokens;
  slot.seed = row.seed;
  admitted_.push_back({slot, decoder_.Prefill(prompt_, row)});
  // Started now, so the GPU works while the next rows' graphs are built.
  const PrefilledRow &prefilled = admitted_.back().prefilled;
  std::vector<mx::array> arrays = prefilled.keys_values;
  arrays.push_back(prefilled.logits);
  mx::async_eval(arrays);
}

void SemanticBatch::Release(int row_index) {
  for (Slot &slot : slots_) {
    if (slot.row_index == row_index) {
      slot.row_index = -1;
      is_mask_stale_ = true;
    } else {
    }
  }
}

void SemanticBatch::Rearrange(int slot_count, int end) {
  std::vector<int> kept;
  std::vector<Slot> slots;
  const int first = FirstPosition();
  const int shift = end - end_;
  for (size_t index = 0; index < slots_.size(); ++index) {
    if (slots_[index].row_index >= 0) {
      kept.push_back(static_cast<int>(index));
      slots.push_back(slots_[index]);
      slots.back().start += shift;
    } else {
    }
  }
  const int kept_count = static_cast<int>(kept.size());
  const mx::array kept_slots = mx::array(kept.data(), {kept_count}, mx::int32);
  // The kept slots of state, then zeros for the empty ones.
  const auto keep = [&](const mx::array &state) {
    mx::Shape shape = state.shape();
    shape[0] = slot_count;
    const mx::array empty = mx::zeros(shape, state.dtype());
    if (kept_count > 0) {
      shape[0] = kept_count;
      return mx::slice_update(empty, mx::take(state, kept_slots, 0),
                              mx::Shape(shape.size(), 0), shape);
    } else {
      return empty;
    }
  };
  ids_ = keep(ids_);
  seen_ = keep(seen_);
  const int capacity =
      (end + omni_common::kKvCacheStepTokens + kCapacityMultiple - 1) /
      kCapacityMultiple * kCapacityMultiple;
  for (mx::array &cache : caches_) {
    const int head_count = cache.shape(1);
    const int width = cache.shape(3);
    const mx::array moved =
        mx::zeros({slot_count, head_count, capacity, width}, cache.dtype());
    if (kept_count > 0) {
      const mx::array filled = mx::slice(
          cache, {0, 0, first, 0}, {cache.shape(0), head_count, end_, width});
      cache = mx::slice_update(
          moved,
          kept_count == cache.shape(0) ? filled
                                       : mx::take(filled, kept_slots, 0),
          {0, 0, first + shift, 0}, {kept_count, head_count, end, width});
    } else {
      cache = moved;
    }
  }
  slots.resize(slot_count);
  slots_ = std::move(slots);
  end_ = end;
  is_mask_stale_ = true;
  noise_step_ = kNoiseSteps;
}

void SemanticBatch::PlaceAdmitted(mx::array &logits) {
  const int vocabulary_size = decoder_.config().vocabulary_size;
  std::vector<uint8_t> prompt_seen(vocabulary_size, 0);
  for (const int id : prompt_.semantic_ids) {
    prompt_seen[id] = 1;
  }
  const mx::array seen =
      mx::array(prompt_seen.data(), {1, vocabulary_size}, mx::bool_);
  const mx::array last_id =
      mx::array({static_cast<uint32_t>(prompt_.semantic_ids.back())});
  int index = 0;
  for (AdmittedRow &admitted : admitted_) {
    while (slots_[index].row_index >= 0) {
      ++index;
    }
    const PrefilledRow &prefilled = admitted.prefilled;
    admitted.slot.start = end_ - prefilled.length;
    slots_[index] = admitted.slot;
    for (size_t layer = 0; layer < caches_.size(); ++layer) {
      mx::array &cache = caches_[layer];
      cache =
          mx::slice_update(cache, prefilled.keys_values[layer],
                           {index, 0, admitted.slot.start, 0},
                           {index + 1, cache.shape(1), end_, cache.shape(3)});
    }
    logits = mx::slice_update(logits, prefilled.logits, {index, 0},
                              {index + 1, vocabulary_size});
    seen_ =
        mx::slice_update(seen_, seen, {index, 0}, {index + 1, vocabulary_size});
    ids_ = mx::slice_update(ids_, last_id, {index}, {index + 1});
  }
  admitted_.clear();
  is_mask_stale_ = true;
  noise_step_ = kNoiseSteps;
}

void SemanticBatch::UpdateMask() {
  const int first = FirstPosition();
  const int slot_count = static_cast<int>(slots_.size());
  bool is_padded = false;
  std::vector<int> starts;
  for (const Slot &slot : slots_) {
    const bool is_live = slot.row_index >= 0;
    is_padded = is_padded || (is_live && slot.start != first);
    // An empty slot attends to nothing, which saves reading its cache.
    starts.push_back(is_live ? slot.start : Capacity());
  }
  if (is_padded) {
    const mx::array allowed = mx::greater_equal(
        mx::arange(0, Capacity(), mx::int32),
        mx::array(starts.data(), {slot_count, 1, 1, 1}, mx::int32));
    // Laid out for every head, so that attention does not copy it.
    mask_ = mx::contiguous(mx::broadcast_to(
        allowed, {slot_count, decoder_.config().head_count, 1, Capacity()}));
  } else {
    mask_ = std::nullopt;
  }
  is_mask_stale_ = false;
}

void SemanticBatch::UpdateNoise() {
  const int vocabulary_size = decoder_.config().vocabulary_size;
  const int slot_count = static_cast<int>(slots_.size());
  std::vector<uint32_t> keys;
  keys.reserve(2 * slot_count * kNoiseSteps);
  for (const Slot &slot : slots_) {
    for (int step = 0; step < kNoiseSteps; ++step) {
      const uint64_t key = DrawKey(slot.seed, slot.draw_count + step);
      keys.push_back(static_cast<uint32_t>(key >> 32));
      keys.push_back(static_cast<uint32_t>(key));
    }
  }
  const auto draw_noise = mx::vmap([vocabulary_size](const mx::array &key) {
    return mx::random::gumbel({vocabulary_size}, mx::float32, key);
  });
  noise_ =
      mx::reshape(draw_noise(mx::array(
                      keys.data(), {slot_count * kNoiseSteps, 2}, mx::uint32)),
                  {slot_count, kNoiseSteps, vocabulary_size});
  noise_step_ = 0;
}

SemanticDraw SemanticBatch::Draw(const mx::array &logits) {
  static const auto penalize = mx::compile(PenalizeGraph);
  static const auto perturb = mx::compile(PerturbGraph);
  const int slot_count = logits.shape(0);
  const int vocabulary_size = logits.shape(1);
  const std::vector<mx::array> penalized = penalize(
      {logits, seen_, mx::expand_dims(ids_, 1), vocabulary_, penalty_});
  seen_ = penalized[0];
  const mx::array likeliest_ids = mx::argmax(penalized[1], -1);
  const int top_k = std::clamp(sampling_.top_k, 1, vocabulary_size);
  if (top_k == 1) {
    ids_ = likeliest_ids;
  } else {
    const mx::array sorted = mx::sort(penalized[1], -1);
    const auto ranked = [&](int rank) {
      return mx::slice(sorted, {0, vocabulary_size - rank},
                       {slot_count, vocabulary_size - rank + 1});
    };
    mx::array pivots = ranked(top_k);
    if (sampling_.top_p < 1.0f) {
      const mx::array probabilities_from_top =
          mx::cumsum(mx::softmax(sorted, -1, true), -1, true);
      const mx::array nucleus_pivots = mx::min(
          mx::where(mx::less_equal(probabilities_from_top,
                                   mx::array(sampling_.top_p)),
                    sorted, mx::array(std::numeric_limits<float>::infinity())),
          -1, true);
      // The most likely id stays even when it alone exceeds top_p.
      pivots = mx::maximum(pivots, mx::minimum(nucleus_pivots, ranked(1)));
    } else {
    }
    const mx::array noise =
        mx::reshape(mx::slice(noise_, {0, noise_step_, 0},
                              {slot_count, noise_step_ + 1, vocabulary_size}),
                    {slot_count, vocabulary_size});
    ids_ = mx::argmax(
        perturb({penalized[1], pivots, temperature_, noise}).front(), -1);
  }
  ++noise_step_;
  SemanticDraw draw{ids_, likeliest_ids, {}};
  for (Slot &slot : slots_) {
    draw.slot_rows.push_back(slot.row_index);
    ++slot.draw_count;
    if (slot.row_index >= 0 && slot.draw_count == slot.max_draw_count) {
      slot.row_index = -1;
      is_mask_stale_ = true;
    } else {
    }
  }
  return draw;
}

SemanticDraw SemanticBatch::Step() {
  const int admitted_count = static_cast<int>(admitted_.size());
  const int placed_count = live_count() - admitted_count;
  const int slot_count = static_cast<int>(slots_.size());
  int longest = end_ - FirstPosition();
  for (const AdmittedRow &admitted : admitted_) {
    longest = std::max(longest, admitted.prefilled.length);
  }
  const int empty_count = slot_count - placed_count;
  const bool lacks_room =
      end_ >= Capacity() || longest > end_ || admitted_count > empty_count;
  const bool is_sparse = admitted_count == 0 && empty_count > 0 &&
                         empty_count * kPackingRatio >= slot_count;
  if (lacks_room || is_sparse) {
    Rearrange(placed_count + admitted_count, longest);
  } else {
  }

  mx::array logits = mx::zeros(
      {static_cast<int>(slots_.size()), decoder_.config().vocabulary_size},
      mx::float32);
  if (placed_count > 0) {
    if (is_mask_stale_) {
      UpdateMask();
    } else {
    }
    const int prompt_count = static_cast<int>(prompt_.semantic_ids.size());
    std::vector<int> positions;
    for (const Slot &slot : slots_) {
      positions.push_back(
          slot.row_index >= 0 ? prompt_count + slot.draw_count - 1 : 0);
    }
    const int first = FirstPosition();
    const std::optional<mx::array> mask =
        mask_.has_value()
            ? std::optional<mx::array>(
                  mx::slice(*mask_, {0, 0, 0, first},
                            {mask_->shape(0), mask_->shape(1), 1, end_ + 1}))
            : std::nullopt;
    logits = decoder_.Decode(ids_, positions, caches_, first, end_, mask);
    ++end_;
  } else {
  }
  if (admitted_count > 0) {
    PlaceAdmitted(logits);
  } else {
  }
  if (noise_step_ == kNoiseSteps) {
    UpdateNoise();
  } else {
  }
  SemanticDraw draw = Draw(logits);
  std::vector<mx::array> arrays = caches_;
  arrays.insert(arrays.end(), {draw.ids, draw.likeliest_ids, seen_});
  mx::async_eval(arrays);
  return draw;
}

bool AreKnownIds(const std::vector<int> &ids, int vocabulary_size) {
  return std::all_of(ids.begin(), ids.end(),
                     [&](int id) { return id >= 0 && id < vocabulary_size; });
}

void RequireValidPrompt(const SemanticPrompt &prompt,
                        const DecoderConfig &config) {
  const int phone_count = static_cast<int>(prompt.phone_ids.size());
  if (prompt.phone_ids.empty() || prompt.semantic_ids.empty() ||
      !AreKnownIds(prompt.phone_ids, config.phone_vocabulary_size) ||
      !AreKnownIds(prompt.semantic_ids, config.vocabulary_size)) {
    throw std::invalid_argument(
        "the reference needs phones and semantic ids the model knows");
  } else if (prompt.bert_features.shape() !=
             mx::Shape{phone_count, config.bert_feature_size}) {
    throw std::invalid_argument(
        "the reference needs one BERT feature per phone");
  } else {
  }
}

void RequireValidRow(const SemanticPrompt &prompt, const SemanticRow &row,
                     const DecoderConfig &config) {
  const int phone_count = static_cast<int>(row.phone_ids.size());
  if (!AreKnownIds(row.phone_ids, config.phone_vocabulary_size)) {
    throw std::invalid_argument("a sentence needs phones the model knows");
  } else if (row.bert_features.shape() !=
             mx::Shape{phone_count, config.bert_feature_size}) {
    throw std::invalid_argument("a sentence needs one BERT feature per phone");
  } else if (row.max_new_tokens < 1) {
    throw std::invalid_argument("max_new_tokens must be at least 1");
  } else if (prompt.phone_ids.size() + row.phone_ids.size() +
                 prompt.semantic_ids.size() +
                 static_cast<size_t>(row.max_new_tokens) >
             static_cast<size_t>(config.max_positions)) {
    throw std::invalid_argument(
        "a sentence's phones, reference and new tokens exceed the model's " +
        std::to_string(config.max_positions) + " positions");
  } else {
  }
}

} // namespace

struct SemanticModel::State {
  SemanticDecoder decoder;
};

SemanticModel::SemanticModel(const std::filesystem::path &directory,
                             mx::Dtype dtype, bool is_quantized)
    : state_(std::make_unique<State>(
          State{SemanticDecoder(directory, dtype, is_quantized)})) {}

SemanticModel::~SemanticModel() = default;

int SemanticModel::max_positions() const {
  return state_->decoder.config().max_positions;
}

void SemanticModel::Generate(
    const SemanticPrompt &prompt,
    const std::function<std::optional<SemanticRow>()> &next_row,
    const SemanticSampling &sampling, int max_batch,
    const std::function<void()> &check,
    const std::function<bool(size_t, SemanticOutput)> &on_finished) const {
  struct LiveRow {
    SemanticOutput output;
    size_t max_new_tokens = 0;
  };
  const DecoderConfig &config = state_->decoder.config();
  RequireValidPrompt(prompt, config);
  SemanticBatch batch(state_->decoder, prompt, sampling);
  // The rows not yet known to have stopped, by number.
  std::unordered_map<int, LiveRow> live_rows;
  int row_count = 0;
  bool has_next_row = true;
  std::optional<SemanticDraw> unread;
  do {
    check();
    while (has_next_row && batch.live_count() < std::max(max_batch, 1)) {
      const std::optional<SemanticRow> row = next_row();
      if (row.has_value()) {
        RequireValidRow(prompt, *row, config);
        batch.Admit(row_count, *row);
        live_rows[row_count].max_new_tokens =
            static_cast<size_t>(row->max_new_tokens);
        ++row_count;
      } else {
        has_next_row = false;
      }
    }
    // Note (XXXXRT666): each step is queued before the ids it starts from are
    // read, so the GPU never waits for the CPU. A row found to have stopped has
    // one more id drawn, which is ignored.
    const std::optional<SemanticDraw> queued =
        batch.live_count() > 0 ? std::optional<SemanticDraw>(batch.Step())
                               : std::nullopt;
    if (unread.has_value()) {
      mx::eval(unread->ids, unread->likeliest_ids);
      const uint32_t *ids = unread->ids.data<uint32_t>();
      const uint32_t *likeliest_ids = unread->likeliest_ids.data<uint32_t>();
      const uint32_t end_id = static_cast<uint32_t>(config.end_id);
      for (size_t slot = 0; slot < unread->slot_rows.size(); ++slot) {
        const int row = unread->slot_rows[slot];
        const auto live_row = live_rows.find(row);
        if (live_row == live_rows.end()) {
          continue;
        } else {
        }
        auto &[output, max_new_tokens] = live_row->second;
        bool is_finished = false;
        if (ids[slot] == end_id || likeliest_ids[slot] == end_id) {
          output.finish_reason = omni_common::FinishReason::kStop;
          is_finished = true;
        } else {
          output.semantic_ids.push_back(static_cast<int>(ids[slot]));
          output.finish_reason = omni_common::FinishReason::kLength;
          is_finished = output.semantic_ids.size() == max_new_tokens;
        }
        if (is_finished) {
          SemanticOutput finished = std::move(output);
          live_rows.erase(live_row);
          batch.Release(row);
          if (!on_finished(static_cast<size_t>(row), std::move(finished))) {
            return;
          } else {
          }
        } else {
        }
      }
    } else {
    }
    unread = queued;
  } while (unread.has_value());
}

} // namespace gpt_sovits
