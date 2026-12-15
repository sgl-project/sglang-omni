// SPDX-License-Identifier: Apache-2.0
#include "cohere2/cohere2_model.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "common/audio.h"
#include "common/fastconformer.h"
#include "common/layers.h"
#include "common/nemo_features.h"
#include "nlohmann/json.hpp"

namespace cohere2_transcribe {

namespace mx = mlx::core;

namespace {

constexpr int kHopLength = 160;
constexpr float kNormalizationEpsilon = 1e-5f;
constexpr float kBatchNormEpsilon = 1e-5f;
constexpr int kSubsamplingStride = 2;
constexpr int kQuantizationBits = 8;
constexpr int kQuantizationGroupSize = 64;

const std::string kDecoder = "transf_decoder._decoder.";

// NeMo's FilterbankFeatures as the reference configures it: 512-point FFT,
// 400-sample Hann window, 160-sample hop and 0.97 preemphasis.
omni_common::NemoProcessorConfig FrontEnd(int mel_bin_count) {
  omni_common::NemoProcessorConfig front_end;
  front_end.feature_size = mel_bin_count;
  return front_end;
}

Cohere2Config ReadConfig(const std::filesystem::path &model_directory) {
  const nlohmann::json config =
      omni_common::ReadJson(model_directory / "config.json");
  if (config.value("model_type", "") != "cohere_asr_v2") {
    throw std::runtime_error("not a Cohere Transcribe 2 checkpoint: " +
                             model_directory.string());
  } else if (config.contains("quantization") ||
             config.contains("quantization_config")) {
    throw std::runtime_error(
        "Cohere Transcribe 2 is served from the official bfloat16 "
        "checkpoint, quantized at load");
  } else {
  }
  const nlohmann::json &encoder = config.at("encoder_config");
  const nlohmann::json &decoder = config.at("decoder_config");
  Cohere2Config result;
  result.mel_bin_count = encoder.at("num_mel_bins").get<int>();
  result.subsampling_channels =
      encoder.at("subsampling_conv_channels").get<int>();
  result.encoder_width = encoder.at("hidden_size").get<int>();
  result.encoder_head_count = encoder.at("num_attention_heads").get<int>();
  result.encoder_layer_count = encoder.at("num_hidden_layers").get<int>();
  result.encoder_rope_theta =
      encoder.at("rope_parameters").at("rope_theta").get<float>();
  result.decoder_width = decoder.at("hidden_size").get<int>();
  result.decoder_head_count = decoder.at("num_attention_heads").get<int>();
  result.decoder_kv_head_count = decoder.at("num_key_value_heads").get<int>();
  result.decoder_head_width = decoder.at("head_dim").get<int>();
  result.decoder_layer_count = decoder.at("num_hidden_layers").get<int>();
  result.decoder_rope_theta =
      decoder.at("rope_parameters").at("rope_theta").get<float>();
  result.max_positions = decoder.at("max_position_embeddings").get<int>();
  result.vocabulary_size = decoder.at("vocab_size").get<int>();
  result.rms_norm_epsilon = encoder.at("rms_norm_eps").get<float>();
  result.decoder_start_token_id =
      config.at("decoder_start_token_id").get<int>();
  result.end_of_text_token_id = config.at("eos_token_id").get<int>();
  if (result.encoder_head_count <= 0 ||
      result.encoder_width % result.encoder_head_count != 0 ||
      result.decoder_head_count <= 0 || result.decoder_kv_head_count <= 0 ||
      result.decoder_head_count % result.decoder_kv_head_count != 0 ||
      result.decoder_head_width <= 0 || result.max_positions <= 0 ||
      result.vocabulary_size <= 0 ||
      encoder.at("subsampling_factor").get<int>() != 8 ||
      encoder.at("subsampling_act").get<std::string>() != "silu" ||
      !encoder.at("qk_norm").get<bool>() ||
      decoder.at("rms_norm_eps").get<float>() != result.rms_norm_epsilon ||
      !config.value("tie_word_embeddings", false)) {
    throw std::runtime_error("unexpected Cohere Transcribe 2 config in " +
                             model_directory.string());
  } else {
  }
  return result;
}

// The checkpoint's weights under their stored names, convolutions laid out
// channels-last, each batch norm folded into the depthwise convolution before
// it, and everything else in dtype. The front end's stored filters and the
// word-timestamp heads are dropped.
omni_common::WeightMap LoadWeights(const std::filesystem::path &model_directory,
                                   mx::Dtype dtype) {
  omni_common::WeightMap weights;
  for (auto &[name, stored] : omni_common::LoadSafetensors(model_directory)) {
    if (name.starts_with("preprocessor.") || name.starts_with("aux_ctc.") ||
        name.ends_with(".num_batches_tracked")) {
      continue;
    } else {
    }
    mx::array array = stored;
    if (array.ndim() == 4 && name.starts_with("encoder.pre_encode.conv.")) {
      // [out, in / groups, height, width] to [out, height, width, in /
      // groups].
      array = mx::transpose(array, {0, 2, 3, 1});
    } else if (array.ndim() == 3 && name.find(".conv.") != std::string::npos) {
      // [out, in / groups, kernel] to [out, kernel, in / groups].
      array = mx::transpose(array, {0, 2, 1});
    } else {
    }
    // Note (luwux): a batch norm and its convolution are folded in float32
    // first: the running variance need not fit float16.
    const bool is_folded =
        name.find(".conv.batch_norm.") != std::string::npos ||
        name.find(".conv.depthwise_conv.") != std::string::npos;
    if (!is_folded && mx::issubdtype(array.dtype(), mx::floating)) {
      array = mx::astype(array, dtype);
    } else {
    }
    weights.insert_or_assign(name, array);
  }
  if (weights.empty()) {
    throw std::runtime_error("no Cohere Transcribe 2 weights in " +
                             model_directory.string());
  } else {
  }
  omni_common::FoldBatchNorms(weights, "batch_norm", kBatchNormEpsilon);
  for (auto &[name, array] : weights) {
    if (name.find(".conv.depthwise_conv.") != std::string::npos) {
      array = mx::astype(array, dtype);
    } else {
    }
  }
  return weights;
}

// [batch, heads, length, width] to [batch, length, heads * width].
mx::array MergeHeads(const mx::array &x) {
  return mx::reshape(mx::transpose(x, {0, 2, 1, 3}),
                     {x.shape(0), x.shape(2), x.shape(1) * x.shape(3)});
}

// [batch, length, heads * width] to [batch, heads, length, width].
mx::array SplitHeads(const mx::array &x, int head_count) {
  return mx::transpose(mx::reshape(x, {x.shape(0), x.shape(1), head_count,
                                       x.shape(2) / head_count}),
                       {0, 2, 1, 3});
}

} // namespace

Cohere2Model::Cohere2Model(const std::filesystem::path &model_directory,
                           mx::Dtype dtype, int encoder_bits)
    : config_(ReadConfig(model_directory)), dtype_(dtype),
      features_(FrontEnd(config_.mel_bin_count)),
      checkpoint_(omni_common::QuantizedCheckpoint(
          LoadWeights(model_directory, dtype), nlohmann::json::object(),
          kQuantizationGroupSize, [encoder_bits](const std::string &name) {
            if (name.starts_with(kDecoder + "layers.") ||
                name == kDecoder + "embedding.token_embedding.weight") {
              return kQuantizationBits;
            } else if (name.starts_with("encoder.layers.")) {
              return encoder_bits;
            } else {
              return 0;
            }
          })) {
  if (encoder_bits != 0 && encoder_bits != 8) {
    throw std::invalid_argument("encoder bits must be 0 or 8");
  } else {
  }
}

mx::array Cohere2Model::Features(const std::vector<float> &input) const {
  std::vector<float> samples = input;
  if (samples.size() < static_cast<size_t>(kHopLength)) {
    samples.resize(kHopLength, 0.0f);
  } else {
  }
  // Note (luwux): the reference counts samples / hop frames as valid and masks
  // the one after them; the masked frame equals the zero padding every
  // convolution adds past the end, so it is left out instead.
  const int frame_count = static_cast<int>(samples.size()) / kHopLength;
  const mx::array mel =
      mx::transpose(mx::slice(mx::squeeze(features_(samples), 0), {0, 0},
                              {config_.mel_bin_count, frame_count}));
  // Note (khazic): per-feature normalization over time.
  // Note (luwux): the variance is the unbiased one, as the reference divides
  // by frames - 1; a single frame has none and gets a zero deviation.
  const mx::array mean = mx::mean(mel, std::vector<int>{0}, true);
  const mx::array deviation =
      frame_count > 1
          ? mx::sqrt(mx::var(mel, std::vector<int>{0}, true, /*ddof=*/1))
          : mx::zeros_like(mean);
  return mx::expand_dims(
      mx::divide(mx::subtract(mel, mean),
                 mx::add(deviation, mx::array(kNormalizationEpsilon))),
      0);
}

mx::array Cohere2Model::Subsample(const mx::array &features) const {
  const std::string prefix = "encoder.pre_encode.conv.";
  const int channels = config_.subsampling_channels;
  // [batch, frames, mel_bins] as one-channel images [batch, frames,
  // mel_bins, 1].
  mx::array x = mx::expand_dims(mx::astype(features, dtype_), -1);
  x = omni_common::Silu(
      checkpoint_.Conv2d(x, prefix + "0", kSubsamplingStride, 1, 1));
  x = checkpoint_.Conv2d(x, prefix + "2", kSubsamplingStride, 1, channels);
  x = omni_common::Silu(checkpoint_.Conv2d(x, prefix + "3", 1, 0, 1));
  x = checkpoint_.Conv2d(x, prefix + "5", kSubsamplingStride, 1, channels);
  x = omni_common::Silu(checkpoint_.Conv2d(x, prefix + "6", 1, 0, 1));
  // Channel-major flattening within each time step, as PyTorch's.
  x = mx::reshape(mx::transpose(x, {0, 1, 3, 2}),
                  {x.shape(0), x.shape(1), x.shape(3) * x.shape(2)});
  return checkpoint_.Linear(x, "encoder.pre_encode.out");
}

mx::array Cohere2Model::NormedHeads(const mx::array &x, int head_count,
                                    const std::string &norm) const {
  const mx::array heads = mx::reshape(
      x, {x.shape(0), x.shape(1), head_count, x.shape(2) / head_count});
  return mx::transpose(
      checkpoint_.RmsNorm(heads, norm, config_.rms_norm_epsilon), {0, 2, 1, 3});
}

mx::array Cohere2Model::FeedForward(const mx::array &x,
                                    const std::string &prefix) const {
  return checkpoint_.Linear(
      omni_common::Swiglu(checkpoint_.Linear(x, prefix + ".gate_proj"),
                          checkpoint_.Linear(x, prefix + ".up_proj")),
      prefix + ".down_proj");
}

mx::array Cohere2Model::EncoderAttention(const mx::array &x,
                                         const std::string &prefix) const {
  const int head_count = config_.encoder_head_count;
  const int head_width = config_.encoder_width / head_count;
  const auto rope = [&](const mx::array &heads) {
    return mx::fast::rope(heads, head_width, /*traditional=*/false,
                          config_.encoder_rope_theta, 1.0f, 0);
  };
  const mx::array queries =
      rope(NormedHeads(checkpoint_.Linear(x, prefix + ".linear_q"), head_count,
                       prefix + ".q_norm"));
  const mx::array keys =
      rope(NormedHeads(checkpoint_.Linear(x, prefix + ".linear_k"), head_count,
                       prefix + ".k_norm"));
  const mx::array values =
      SplitHeads(checkpoint_.Linear(x, prefix + ".linear_v"), head_count);
  const mx::array attended = mx::fast::scaled_dot_product_attention(
      queries, keys, values, std::pow(static_cast<float>(head_width), -0.5f));
  return checkpoint_.Linear(MergeHeads(attended), prefix + ".linear_out");
}

mx::array Cohere2Model::EncoderLayer(const mx::array &x, int layer) const {
  const std::string prefix = "encoder.layers." + std::to_string(layer);
  const float eps = config_.rms_norm_epsilon;
  const mx::array half = omni_common::Scalar(0.5f, x);
  mx::array hidden = mx::add(
      x, mx::multiply(half,
                      FeedForward(checkpoint_.RmsNorm(
                                      x, prefix + ".norm_feed_forward1", eps),
                                  prefix + ".feed_forward1")));
  hidden = mx::add(
      hidden, EncoderAttention(
                  checkpoint_.RmsNorm(hidden, prefix + ".norm_self_att", eps),
                  prefix + ".self_attn"));
  hidden = mx::add(hidden,
                   omni_common::ConformerConvolution(
                       checkpoint_,
                       checkpoint_.RmsNorm(hidden, prefix + ".norm_conv", eps),
                       prefix + ".conv"));
  return mx::add(
      hidden,
      mx::multiply(half,
                   FeedForward(checkpoint_.RmsNorm(
                                   hidden, prefix + ".norm_feed_forward2", eps),
                               prefix + ".feed_forward2")));
}

mx::array Cohere2Model::EncoderOutput(const mx::array &x) const {
  return checkpoint_.RmsNorm(x, "encoder.final_norm", config_.rms_norm_epsilon);
}

mx::array Cohere2Model::Bridge(const mx::array &encoded) const {
  return checkpoint_.Linear(encoded, kDecoder + "encoder_bridge");
}

mx::array Cohere2Model::Encode(const std::vector<float> &samples) const {
  mx::array x = Subsample(Features(samples));
  for (int layer = 0; layer < config_.encoder_layer_count; ++layer) {
    x = EncoderLayer(x, layer);
  }
  return Bridge(EncoderOutput(x));
}

mx::array Cohere2Model::Decode(const mx::array &token_ids, int start_position,
                               const mx::array &memory,
                               const std::optional<mx::array> &memory_mask,
                               std::vector<DecoderLayerCache> &caches) const {
  const int rows = token_ids.shape(0);
  const int length = token_ids.shape(1);
  const int head_count = config_.decoder_head_count;
  const int kv_head_count = config_.decoder_kv_head_count;
  const int head_width = config_.decoder_head_width;
  const float eps = config_.rms_norm_epsilon;
  const float scale = std::pow(static_cast<float>(head_width), -0.5f);
  const auto rope = [&](const mx::array &heads) {
    return mx::fast::rope(heads, head_width, /*traditional=*/false,
                          config_.decoder_rope_theta, 1.0f, start_position);
  };
  mx::array hidden =
      checkpoint_.Embed(token_ids, kDecoder + "embedding.token_embedding");
  for (int layer = 0; layer < config_.decoder_layer_count; ++layer) {
    const std::string prefix = kDecoder + "layers." + std::to_string(layer);
    DecoderLayerCache &cache = caches[layer];

    // Grouped-query self-attention: 8 query heads share 4 key/value heads,
    // which the fused kernel broadcasts.
    const std::string self = prefix + ".self_attention";
    const mx::array normed =
        checkpoint_.RmsNorm(hidden, prefix + ".self_norm", eps);
    const mx::array queries =
        rope(NormedHeads(checkpoint_.Linear(normed, self + ".q_proj"),
                         head_count, self + ".q_norm"));
    const auto [keys, values] = cache.self_attention.UpdateAndFetch(
        rope(NormedHeads(checkpoint_.Linear(normed, self + ".k_proj"),
                         kv_head_count, self + ".k_norm")),
        SplitHeads(checkpoint_.Linear(normed, self + ".v_proj"),
                   kv_head_count));
    const mx::array attended = mx::fast::scaled_dot_product_attention(
        queries, keys, values, scale, /*window_size=*/-1,
        length > 1 ? "causal" : "");
    hidden = mx::add(
        hidden, checkpoint_.Linear(MergeHeads(attended), self + ".o_proj"));

    // Cross-attention over the encoder memory, without positions; its keys
    // and values are projected once per request.
    const std::string cross = prefix + ".cross_attention";
    if (!cache.cross_keys.has_value()) {
      cache.cross_keys =
          NormedHeads(checkpoint_.Linear(memory, cross + ".k_proj"), head_count,
                      cross + ".k_norm");
      cache.cross_values =
          SplitHeads(checkpoint_.Linear(memory, cross + ".v_proj"), head_count);
    } else {
    }
    const mx::array cross_queries =
        NormedHeads(checkpoint_.Linear(checkpoint_.RmsNorm(
                                           hidden, prefix + ".cross_norm", eps),
                                       cross + ".q_proj"),
                    head_count, cross + ".q_norm");
    const mx::array cross_attended =
        memory_mask.has_value()
            ? mx::fast::scaled_dot_product_attention(
                  cross_queries, *cache.cross_keys, *cache.cross_values, scale,
                  /*window_size=*/-1, "array", *memory_mask)
            : mx::fast::scaled_dot_product_attention(
                  cross_queries, *cache.cross_keys, *cache.cross_values, scale);
    hidden = mx::add(hidden, checkpoint_.Linear(MergeHeads(cross_attended),
                                                cross + ".o_proj"));

    hidden = mx::add(hidden, FeedForward(checkpoint_.RmsNorm(
                                             hidden, prefix + ".ffn_norm", eps),
                                         prefix + ".ffn"));
  }
  hidden = checkpoint_.RmsNorm(hidden, kDecoder + "final_norm", eps);
  const mx::array last = mx::reshape(
      mx::slice(hidden, {0, length - 1, 0}, {rows, length, hidden.shape(2)}),
      {rows, hidden.shape(2)});
  return checkpoint_.TiedProjection(last,
                                    kDecoder + "embedding.token_embedding");
}

} // namespace cohere2_transcribe
