// SPDX-License-Identifier: Apache-2.0
#include "cohere/cohere_model.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>

#include "common/audio.h"
#include "common/chunk_decoder.h"
#include "common/fastconformer.h"
#include "common/layers.h"
#include "nlohmann/json.hpp"

namespace cohere_transcribe {

namespace mx = mlx::core;
using omni_common::SplitHeads;

namespace {

constexpr int kFftSize = 512;
constexpr int kWindowLength = 400;
constexpr int kHopLength = 160;
constexpr float kPreEmphasis = 0.97f;
constexpr float kLayerNormEpsilon = 1e-5f;
constexpr float kBatchNormEpsilon = 1e-5f;
// Note (XXXXRT666): the decoder's layers and lm_head run in 8 bits, quantized
// at load; the encoder stays in float16, since its products are
// compute-bound.
constexpr int kQuantizationBits = 8;
constexpr int kQuantizationGroupSize = 64;
constexpr float kNormalizationEpsilon = 1e-5f;
constexpr int kSubsamplingStride = 2;

// The symmetric Hann window of kWindowLength, centered in kFftSize zeros.
mx::array CenteredHannWindow() {
  // Note (khazic): Swift's Float.pi: pi rounded toward zero, one step below
  // (float)M_PI.
  const float swift_pi = std::nextafter(static_cast<float>(M_PI), 0.0f);
  const float denominator = static_cast<float>(kWindowLength - 1);
  std::vector<float> window(kFftSize, 0.0f);
  const int left_padding = (kFftSize - kWindowLength) / 2;
  for (int n = 0; n < kWindowLength; ++n) {
    window[left_padding + n] =
        0.5f * (1.0f - std::cos(2.0f * swift_pi * static_cast<float>(n) /
                                denominator));
  }
  return mx::array(window.data(), {kFftSize}, mx::float32);
}

mx::array MelFilters(int mel_bin_count) {
  const std::vector<float> values =
      omni_common::MelFilterBank(mel_bin_count, kFftSize);
  return mx::array(values.data(), {kFftSize / 2 + 1, mel_bin_count},
                   mx::float32);
}

// Interleaved sin and cos [positions, channels] of positions [positions, 1]
// over the even channel indices.
mx::array Sinusoids(const mx::array &positions, int channels) {
  std::vector<int32_t> even_values(channels / 2);
  for (int i = 0; i < channels / 2; ++i)
    even_values[i] = 2 * i;
  const mx::array even_indices = mx::astype(
      mx::array(even_values.data(), {channels / 2}, mx::int32), mx::float32);
  const float scale = -std::log(10000.0f) / static_cast<float>(channels);
  const mx::array angles = mx::multiply(
      positions, mx::exp(mx::multiply(even_indices, mx::array(scale))));
  return mx::reshape(mx::stack({mx::sin(angles), mx::cos(angles)}, -1),
                     {positions.shape(0), channels});
}

// Sinusoids of the relative positions table_length - 1 down to
// -(table_length - 1), [1, 2 * table_length - 1, width].
mx::array RelativePositionTable(int table_length, int width) {
  const int position_count = 2 * table_length - 1;
  std::vector<float> position_values(position_count);
  for (int i = 0; i < position_count; ++i)
    position_values[i] = static_cast<float>(table_length - 1 - i);
  return mx::expand_dims(Sinusoids(mx::array(position_values.data(),
                                             {position_count, 1}, mx::float32),
                                   width),
                         0);
}

// Fixed sinusoids of the decoder positions scaled down by sqrt(width).
mx::array DecoderPositions(int length, int width) {
  return mx::divide(
      Sinusoids(
          mx::reshape(mx::astype(mx::arange(length, mx::int32), mx::float32),
                      {length, 1}),
          width),
      mx::array(static_cast<float>(std::sqrt(static_cast<double>(width)))));
}

CohereConfig ReadConfig(const std::filesystem::path &model_directory) {
  const nlohmann::json config =
      omni_common::ReadJson(model_directory / "config.json");
  if (config.contains("quantization") ||
      config.contains("quantization_config")) {
    throw std::runtime_error("quantized Cohere checkpoints are not served");
  } else {
  }
  const nlohmann::json &encoder = config.at("encoder");
  const nlohmann::json &decoder = config.at("transf_decoder").at("config_dict");
  return {encoder.at("d_model").get<int>(),
          encoder.at("n_heads").get<int>(),
          encoder.at("n_layers").get<int>(),
          encoder.at("conv_kernel_size").get<int>(),
          encoder.at("pos_emb_max_len").get<int>(),
          encoder.at("feat_in").get<int>(),
          decoder.at("hidden_size").get<int>(),
          decoder.at("num_attention_heads").get<int>(),
          decoder.at("num_layers").get<int>(),
          decoder.at("max_sequence_length").get<int>()};
}

// The checkpoint's weights, renamed and laid out channels-last, with each
// decoder layer's cross-attention projection split into queries and keys and
// values.
omni_common::WeightMap LoadWeights(const std::filesystem::path &model_directory,
                                   const CohereConfig &config) {
  omni_common::WeightMap weights;
  std::vector<std::filesystem::path> weight_files;
  for (const auto &entry :
       std::filesystem::directory_iterator(model_directory)) {
    if (entry.path().extension() == ".safetensors") {
      weight_files.push_back(entry.path());
    } else {
    }
  }
  if (weight_files.empty()) {
    throw std::runtime_error("no Cohere weights in " +
                             model_directory.string());
  } else {
  }
  for (const auto &path : weight_files) {
    auto [loaded, metadata] = mx::load_safetensors(path.string());
    for (auto &[raw_name, array] : loaded) {
      if (raw_name.rfind("preprocessor.", 0) == 0 ||
          raw_name.rfind("decoder.embedding.position_embedding", 0) == 0 ||
          (raw_name.size() > 20 &&
           raw_name.compare(raw_name.size() - 20, 20, ".num_batches_tracked") ==
               0)) {
        continue;
      } else {
      }
      // Note (khazic): encoder.subsampling.conv.N. is the subsampling's convN.
      std::string name = raw_name;
      const std::string subsampling_prefix = "encoder.subsampling.conv.";
      if (name.rfind(subsampling_prefix, 0) == 0) {
        name =
            "encoder.subsampling.conv" + name.substr(subsampling_prefix.size());
      } else {
      }
      // Note (khazic): channels-first convolution weights move their channels
      // last: a subsampling kernel is 3x3, or 1x1 for the pointwise conv3 and
      // conv6.
      const bool is_weight =
          name.size() > 7 && name.compare(name.size() - 7, 7, ".weight") == 0;
      const int subsampling_kernel =
          name == "encoder.subsampling.conv3.weight" ||
                  name == "encoder.subsampling.conv6.weight"
              ? 1
              : 3;
      if (is_weight && array.ndim() == 4 &&
          name.rfind("encoder.subsampling.conv", 0) == 0 &&
          array.shape(1) != subsampling_kernel &&
          array.shape(2) == subsampling_kernel &&
          array.shape(3) == subsampling_kernel) {
        array = mx::transpose(array, {0, 2, 3, 1});
      } else if (is_weight && array.ndim() == 3 &&
                 name.find(".conv.") != std::string::npos) {
        const bool is_channels_first =
            name.find("depthwise_conv") != std::string::npos
                ? array.shape(1) == 1 && array.shape(2) > 1
                : array.shape(2) == 1 && array.shape(1) > 1;
        if (is_channels_first) {
          array = mx::transpose(array, {0, 2, 1});
        } else {
        }
      } else {
      }
      weights.insert_or_assign(name, array);
    }
  }

  // Note (Jiaxin Deng): each step needs only the cross-attention queries; the
  // keys and values are projected once per request.
  const int width = config.decoder_width;
  for (int layer = 0; layer < config.decoder_layer_count; ++layer) {
    const std::string prefix =
        "decoder.core.layers." + std::to_string(layer) + ".second_sub_layer";
    for (const char *suffix : {".weight", ".bias"}) {
      const mx::array fused = weights.at(prefix + ".qkv_proj" + suffix);
      const int columns = fused.ndim() == 2 ? fused.shape(1) : 0;
      const auto rows = [&](int first, int last) {
        return fused.ndim() == 2 ? mx::slice(fused, {first, 0}, {last, columns})
                                 : mx::slice(fused, {first}, {last});
      };
      weights.insert_or_assign(prefix + ".query_proj" + suffix, rows(0, width));
      weights.insert_or_assign(prefix + ".key_value_proj" + suffix,
                               rows(width, 3 * width));
      weights.erase(prefix + ".qkv_proj" + suffix);
    }
  }
  omni_common::FoldBatchNorms(weights, "batch_norm", kBatchNormEpsilon);
  return weights;
}

} // namespace

CohereModel::CohereModel(const std::filesystem::path &model_directory)
    : config_(ReadConfig(model_directory)), hann_window_(CenteredHannWindow()),
      mel_filters_(MelFilters(config_.mel_bin_count)),
      relative_position_table_(RelativePositionTable(
          config_.relative_position_count, config_.encoder_width)),
      decoder_positions_(
          DecoderPositions(config_.max_sequence_length, config_.decoder_width)),
      checkpoint_(omni_common::QuantizedCheckpoint(
          LoadWeights(model_directory, config_), nlohmann::json::object(),
          kQuantizationGroupSize, [](const std::string &name) {
            return name.starts_with("decoder.core.layers.") ||
                           name == "lm_head.weight"
                       ? kQuantizationBits
                       : 0;
          })) {
  mx::async_eval({hann_window_, mel_filters_, relative_position_table_,
                  decoder_positions_});
}

mx::array CohereModel::RelativePositions(int length, mx::Dtype dtype) const {
  // Note (khazic): relative positions from length - 1 down to -(length - 1),
  // from the table built at load, or for longer input a table of its own.
  const mx::array table =
      length <= config_.relative_position_count
          ? relative_position_table_
          : RelativePositionTable(length, config_.encoder_width);
  const int center = table.shape(1) / 2 + 1;
  return mx::astype(mx::slice(table, {0, center - length, 0},
                              {1, center + length - 1, table.shape(2)}),
                    dtype);
}

mx::array CohereModel::EncoderSelfAttention(const mx::array &x,
                                            const mx::array &positions,
                                            const std::string &prefix) const {
  const int batch = x.shape(0);
  const int head_count = config_.encoder_head_count;
  const int head_width = config_.encoder_width / head_count;
  const std::vector<mx::array> parts =
      mx::split(checkpoint_.Linear(x, prefix + ".qkv_proj"), 3, -1);
  const mx::array queries = SplitHeads(parts[0], head_count);
  const mx::array keys = SplitHeads(parts[1], head_count);
  const mx::array values = SplitHeads(parts[2], head_count);
  const mx::array projected_positions = SplitHeads(
      checkpoint_.Linear(positions, prefix + ".pos_proj"), head_count);
  const mx::array content_queries = mx::add(
      queries,
      mx::expand_dims(checkpoint_.Weight(prefix + ".pos_bias_u"), {0, 2}));
  mx::array position_scores = mx::matmul(
      mx::add(queries, mx::expand_dims(
                           checkpoint_.Weight(prefix + ".pos_bias_v"), {0, 2})),
      mx::transpose(projected_positions, {0, 1, 3, 2}));
  // Note (khazic): relative shift: row i of [length, 2 * length - 1] scores
  // moves left by length - 1 - i, so column j is relative position j - i.
  const float scale = std::pow(static_cast<float>(head_width), -0.5f);
  // The scaled position scores ride in as the additive mask, so the fused
  // kernel adds them to the content scores before the softmax.
  position_scores =
      mx::multiply(omni_common::RelativeShift(position_scores, keys.shape(2)),
                   mx::array(scale, position_scores.dtype()));
  const mx::array attended = mx::fast::scaled_dot_product_attention(
      content_queries, keys, values, scale, /*window_size=*/-1, "array",
      position_scores);
  return checkpoint_.Linear(mx::reshape(mx::transpose(attended, {0, 2, 1, 3}),
                                        {batch, -1, head_count * head_width}),
                            prefix + ".out_proj");
}

mx::array CohereModel::EncoderLayer(const mx::array &x,
                                    const mx::array &positions,
                                    int layer) const {
  const std::string prefix = "encoder.layers." + std::to_string(layer);
  const mx::array half(0.5f, x.dtype());
  const auto feed_forward = [&](const mx::array &input,
                                const std::string &name) {
    return omni_common::ConformerFeedForward(checkpoint_, input,
                                             prefix + "." + name);
  };
  mx::array hidden = mx::add(
      x, mx::multiply(half, feed_forward(checkpoint_.LayerNorm(
                                             x, prefix + ".norm_feed_forward1",
                                             kLayerNormEpsilon),
                                         "feed_forward1")));
  hidden = mx::add(hidden,
                   EncoderSelfAttention(
                       checkpoint_.LayerNorm(hidden, prefix + ".norm_self_att",
                                             kLayerNormEpsilon),
                       positions, prefix + ".self_attn"));
  hidden =
      mx::add(hidden, omni_common::ConformerConvolution(
                          checkpoint_,
                          checkpoint_.LayerNorm(hidden, prefix + ".norm_conv",
                                                kLayerNormEpsilon),
                          prefix + ".conv"));
  hidden = mx::add(
      hidden, mx::multiply(
                  half, feed_forward(checkpoint_.LayerNorm(
                                         hidden, prefix + ".norm_feed_forward2",
                                         kLayerNormEpsilon),
                                     "feed_forward2")));
  return checkpoint_.LayerNorm(hidden, prefix + ".norm_out", kLayerNormEpsilon);
}

mx::array CohereModel::Encode(const std::vector<float> &samples) const {
  const int sample_count = static_cast<int>(samples.size());
  const mx::array audio(samples.data(), {sample_count}, mx::float32);
  mx::array emphasized = audio;
  if (sample_count > 1) {
    emphasized = mx::concatenate(
        {mx::slice(audio, {0}, {1}),
         mx::subtract(
             mx::slice(audio, {1}, {sample_count}),
             mx::multiply(mx::array(kPreEmphasis),
                          mx::slice(audio, {0}, {sample_count - 1})))});
  } else {
  }
  // Note (khazic): centered frames over zero padding of half an FFT on each
  // side.
  const mx::array padding = mx::zeros({kFftSize / 2}, mx::float32);
  const mx::array padded = mx::concatenate({padding, emphasized, padding});
  const int frame_count = 1 + (padded.shape(0) - kFftSize) / kHopLength;
  const mx::array frames =
      mx::as_strided(padded, {frame_count, kFftSize}, {kHopLength, 1}, 0);
  const mx::array power =
      mx::square(mx::abs(mx::fft::rfft(mx::multiply(frames, hann_window_), 1)));
  mx::array mel = mx::log(mx::add(mx::matmul(power, mel_filters_),
                                  mx::array(std::ldexp(1.0f, -24))));
  mel = mx::expand_dims(mx::transpose(mel, {1, 0}), 0);
  // Note (khazic): per-feature normalization over time.
  const mx::array mean = mx::mean(mel, std::vector<int>{2}, true);
  const mx::array deviation =
      mx::add(mx::sqrt(mx::var(mel, std::vector<int>{2}, true)),
              mx::array(kNormalizationEpsilon));
  const mx::array features = mx::divide(mx::subtract(mel, mean), deviation);

  // Note (khazic): subsampling on [batch, frames, mel_bins, 1] images.
  const std::string prefix = "encoder.subsampling.";
  const int channels = checkpoint_.Weight(prefix + "conv0.bias").shape(0);
  // Note (Jiaxin Deng): the encoder and decoder run in the weights' dtype; a
  // float32 input would promote every layer and cast every weight per call.
  mx::array x =
      mx::astype(mx::expand_dims(mx::transpose(features, {0, 2, 1}), -1),
                 checkpoint_.Weight(prefix + "conv0.weight").dtype());
  x = omni_common::Relu(
      checkpoint_.Conv2d(x, prefix + "conv0", kSubsamplingStride, 1, 1));
  x = checkpoint_.Conv2d(x, prefix + "conv2", kSubsamplingStride, 1, channels);
  x = omni_common::Relu(checkpoint_.Conv2d(x, prefix + "conv3", 1, 0, 1));
  x = checkpoint_.Conv2d(x, prefix + "conv5", kSubsamplingStride, 1, channels);
  x = omni_common::Relu(checkpoint_.Conv2d(x, prefix + "conv6", 1, 0, 1));
  x = mx::reshape(mx::transpose(x, {0, 1, 3, 2}),
                  {x.shape(0), x.shape(1), x.shape(3) * x.shape(2)});
  x = checkpoint_.Linear(x, prefix + "out");
  const mx::array positions = RelativePositions(x.shape(1), x.dtype());
  for (int layer = 0; layer < config_.encoder_layer_count; ++layer) {
    x = EncoderLayer(x, positions, layer);
  }
  return checkpoint_.Linear(x, "bridge_proj");
}

mx::array
CohereModel::DecoderAttention(const mx::array &queries, const mx::array &keys,
                              const mx::array &values,
                              const std::string &prefix, bool is_causal,
                              const std::optional<mx::array> &mask) const {
  const int batch = queries.shape(0);
  const int length = queries.shape(2);
  const float scale = std::pow(
      static_cast<float>(config_.decoder_width / config_.decoder_head_count),
      -0.5f);
  const mx::array attended =
      mask.has_value()
          ? mx::fast::scaled_dot_product_attention(queries, keys, values, scale,
                                                   /*window_size=*/-1, "array",
                                                   *mask)
          : mx::fast::scaled_dot_product_attention(queries, keys, values, scale,
                                                   /*window_size=*/-1,
                                                   is_causal ? "causal" : "");
  return checkpoint_.Linear(mx::reshape(mx::transpose(attended, {0, 2, 1, 3}),
                                        {batch, length, config_.decoder_width}),
                            prefix + ".out_proj");
}

mx::array CohereModel::Decode(const mx::array &token_ids, int start_position,
                              const mx::array &encoder_states,
                              const std::optional<mx::array> &encoder_mask,
                              std::vector<DecoderLayerCache> &caches) const {
  const int rows = token_ids.shape(0);
  const int length = token_ids.shape(1);
  const int width = config_.decoder_width;
  const int head_count = config_.decoder_head_count;
  std::vector<int32_t> position_values(length);
  for (int i = 0; i < length; ++i)
    position_values[i] = start_position + i;
  const mx::array positions = mx::reshape(
      mx::take(decoder_positions_,
               mx::array(position_values.data(), {length}, mx::int32), 0),
      {1, length, width});
  const mx::array &embedding_table =
      checkpoint_.Weight("decoder.embedding.token_embedding.weight");
  mx::array hidden = checkpoint_.LayerNorm(
      mx::add(mx::take(embedding_table, token_ids, 0),
              mx::astype(positions, embedding_table.dtype())),
      "decoder.embedding.layer_norm", kLayerNormEpsilon);
  for (int layer = 0; layer < config_.decoder_layer_count; ++layer) {
    const std::string prefix = "decoder.core.layers." + std::to_string(layer);
    DecoderLayerCache &cache = caches[layer];
    const std::vector<mx::array> self_parts =
        mx::split(checkpoint_.Linear(
                      checkpoint_.LayerNorm(hidden, prefix + ".layer_norm_1",
                                            kLayerNormEpsilon),
                      prefix + ".first_sub_layer.qkv_proj"),
                  3, -1);
    const auto [keys, values] = cache.self_attention.UpdateAndFetch(
        SplitHeads(self_parts[1], head_count),
        SplitHeads(self_parts[2], head_count));
    hidden = mx::add(hidden,
                     DecoderAttention(SplitHeads(self_parts[0], head_count),
                                      keys, values, prefix + ".first_sub_layer",
                                      length > 1, std::nullopt));
    if (!cache.cross_keys.has_value()) {
      const std::vector<mx::array> source_parts = mx::split(
          checkpoint_.Linear(encoder_states,
                             prefix + ".second_sub_layer.key_value_proj"),
          2, -1);
      cache.cross_keys = SplitHeads(source_parts[0], head_count);
      cache.cross_values = SplitHeads(source_parts[1], head_count);
    } else {
    }
    const mx::array cross_queries = checkpoint_.Linear(
        checkpoint_.LayerNorm(hidden, prefix + ".layer_norm_2",
                              kLayerNormEpsilon),
        prefix + ".second_sub_layer.query_proj");
    hidden =
        mx::add(hidden, DecoderAttention(SplitHeads(cross_queries, head_count),
                                         *cache.cross_keys, *cache.cross_values,
                                         prefix + ".second_sub_layer", false,
                                         encoder_mask));
    hidden = mx::add(
        hidden, checkpoint_.Linear(
                    omni_common::Relu(checkpoint_.Linear(
                        checkpoint_.LayerNorm(hidden, prefix + ".layer_norm_3",
                                              kLayerNormEpsilon),
                        prefix + ".third_sub_layer.dense_in")),
                    prefix + ".third_sub_layer.dense_out"));
  }
  hidden = checkpoint_.LayerNorm(hidden, "decoder.core.final_layer_norm",
                                 kLayerNormEpsilon);
  const mx::array last =
      mx::reshape(mx::slice(hidden, {0, length - 1, 0}, {rows, length, width}),
                  {rows, width});
  return checkpoint_.Linear(last, "lm_head");
}

std::vector<omni_common::ChunkTokens>
CohereModel::DecodeChunks(const std::vector<float> &samples,
                          const std::vector<std::pair<size_t, size_t>> &chunks,
                          const omni_common::ChunkDecodeOptions &options,
                          int end_of_text_id,
                          const std::atomic<bool> &cancel) const {
  const omni_common::ChunkModel model = {
      .encode = [&](const std::vector<float> &chunk) { return Encode(chunk); },
      .decode =
          [&](const mx::array &token_ids, int start_position,
              const mx::array &memory,
              const std::optional<mx::array> &memory_mask,
              std::vector<DecoderLayerCache> &caches) {
            return Decode(token_ids, start_position, memory, memory_mask,
                          caches);
          },
      .decoder_layer_count = config_.decoder_layer_count,
      .max_positions = config_.max_sequence_length,
      .end_of_text_id = end_of_text_id,
  };
  return omni_common::DecodeChunks(model, samples, chunks, options, cancel);
}

} // namespace cohere_transcribe
