// SPDX-License-Identifier: Apache-2.0
#include "haru/haru_model.h"

#include <cmath>
#include <limits>

namespace haru {

namespace mx = mlx::core;

namespace {

// AudioProjector's RMS norm epsilon.
constexpr float kAudioProjectorEps = 1e-6f;

// The gated norm's output: silu(gate) * normed in float32, in hidden's dtype.
std::vector<mx::array>
PreciseSwigluGraph(const std::vector<mx::array> &inputs) {
  const mx::array gate = mx::astype(inputs[1], mx::float32);
  const mx::array activated = mx::multiply(gate, mx::sigmoid(gate));
  return {
      mx::astype(mx::multiply(activated, mx::astype(inputs[2], mx::float32)),
                 inputs[0].dtype())};
}

mx::array PreciseSwiglu(const mx::array &hidden, const mx::array &gate,
                        const mx::array &normed) {
  static const auto compiled = mx::compile(PreciseSwigluGraph, true);
  return compiled({hidden, gate, normed})[0];
}

std::vector<mx::array> DecayGraph(const std::vector<mx::array> &inputs) {
  const mx::array &a_log = inputs[0];
  // The sum is computed in float32: softplus(a.astype(fp32) + dt_bias).
  const mx::array shifted = mx::add(mx::astype(inputs[1], mx::float32),
                                    mx::astype(inputs[2], mx::float32));
  const mx::array softplus =
      mx::logaddexp(shifted, mx::array(0.0f, mx::float32));
  return {mx::exp(mx::multiply(
      mx::negative(mx::exp(mx::astype(a_log, mx::float32))), softplus))};
}

// The gated delta rule's per-step decay exp(-exp(A_log) * softplus(a +
// dt_bias)).
mx::array Decay(const mx::array &a_log, const mx::array &a,
                const mx::array &dt_bias) {
  static const auto compiled = mx::compile(DecayGraph, true);
  return compiled({a_log, a, dt_bias})[0];
}

mx::array SliceLast(const mx::array &x, int begin, int end) {
  mx::Shape start(x.ndim(), 0);
  mx::Shape stop = x.shape();
  start.back() = begin;
  stop.back() = end;
  return mx::slice(x, start, stop);
}

mx::array SliceAxis(const mx::array &x, int axis, int begin, int end) {
  mx::Shape start(x.ndim(), 0);
  mx::Shape stop = x.shape();
  start[axis] = begin;
  stop[axis] = end;
  return mx::slice(x, start, stop);
}

constexpr int kQuantizationGroupSize = 64;
constexpr int kQuantizationBits = 8;
constexpr int kSilenceFrames = 16;

// Joins the projections of one input into a single matrix per group, so each
// group takes one matmul.
void FuseProjections(omni_common::WeightMap &weights, int layer_count) {
  const auto fuse = [&](const std::string &module, const std::string &fused,
                        const std::vector<std::string> &projections) {
    if (!weights.contains(module + projections.front() + ".weight")) {
      return;
    } else {
    }
    std::vector<mx::array> parts;
    for (const std::string &projection : projections) {
      const auto stored = weights.extract(module + projection + ".weight");
      parts.push_back(stored.mapped());
    }
    weights.insert_or_assign(module + fused + ".weight",
                             mx::concatenate(parts, 0));
  };
  for (int layer = 0; layer < layer_count; ++layer) {
    const std::string prefix = "lm.layers." + std::to_string(layer);
    fuse(prefix + ".linear_attn.", "in_proj",
         {"in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"});
    fuse(prefix + ".self_attn.", "qkv", {"q_proj", "k_proj", "v_proj"});
    fuse(prefix + ".mlp.", "gate_up", {"gate_proj", "up_proj"});
  }
}

omni_common::WeightMap LoadWeights(const std::filesystem::path &model_directory,
                                   int layer_count) {
  omni_common::WeightMap weights =
      omni_common::LoadSafetensors(model_directory);
  PrepareCodecWeights(weights);
  std::vector<mx::array> prepared;
  for (auto &[name, weight] : weights) {
    if (name.ends_with(".conv1d.weight")) {
      // Stored as [out, in, kernel]; MLX convolves with [out, kernel, in].
      weight = mx::contiguous(mx::transpose(weight, {0, 2, 1}));
      prepared.push_back(weight);
    } else if (name.starts_with("codec.")) {
      prepared.push_back(weight);
    } else {
    }
  }
  mx::eval(prepared);
  FuseProjections(weights, layer_count);
  return weights;
}

// The latent the codec settles on for digital silence.
mx::array SilenceLatent(const VibeVoiceCodec &codec, const HaruConfig &config) {
  VibeVoiceCodec::State state = codec.InitEncoderState();
  const mx::array latents = codec.Encode(
      mx::zeros({kSilenceFrames * config.frame_samples}, mx::float32), state);
  const mx::array silence_latent = mx::take(latents, kSilenceFrames - 1, 0);
  mx::eval(silence_latent);
  return silence_latent;
}

// Added to the logits to keep a forced text token out of PAD, EOP and EOS.
mx::array SpeechTokenMask(const HaruConfig &config) {
  std::vector<float> mask(static_cast<size_t>(config.lm.vocab_size), 0.0f);
  for (const int token :
       {config.pad_token_id, config.eop_token_id, config.eos_token_id}) {
    if (token >= 0) {
      mask[static_cast<size_t>(token)] =
          -std::numeric_limits<float>::infinity();
    } else {
    }
  }
  return mx::array(mask.data(), {config.lm.vocab_size}, mx::float32);
}

} // namespace

HaruModel::HaruModel(const std::filesystem::path &model_directory)
    : HaruModel(model_directory,
                omni_common::ReadJson(model_directory / "config.json")) {}

HaruModel::HaruModel(const std::filesystem::path &model_directory,
                     const nlohmann::json &parameters)
    : config_(HaruConfig::FromDict(parameters)),
      checkpoint_(omni_common::QuantizedCheckpoint(
          LoadWeights(model_directory, config_.lm.num_layers()), parameters,
          kQuantizationGroupSize,
          [](const std::string &name) {
            return name.starts_with("lm.") ? kQuantizationBits : 0;
          })),
      layer_count_(config_.lm.num_layers()),
      rotary_dims_(static_cast<int>(config_.lm.head_dim *
                                    config_.lm.partial_rotary_factor)),
      latent_scale_(
          mx::astype(checkpoint_.Weight("latent_scale"), mx::float32)),
      latent_bias_(mx::astype(checkpoint_.Weight("latent_bias"), mx::float32)),
      codec_(checkpoint_, config_.codec), head_(checkpoint_, config_.head),
      silence_latent_(SilenceLatent(codec_, config_)),
      speech_token_mask_(SpeechTokenMask(config_)) {
  for (const std::string &kind : config_.lm.layer_types) {
    linear_layers_.push_back(kind == kLinear);
  }
  for (int layer = 0; layer < layer_count_; ++layer) {
    const std::string prefix = "lm.layers." + std::to_string(layer);
    if (linear_layers_[layer]) {
      compiled_linear_layers_.push_back(
          mx::compile([this, prefix](const std::vector<mx::array> &inputs) {
            return LinearLayer(inputs, prefix);
          }));
      compiled_attention_projects_.emplace_back();
      compiled_attention_finishes_.emplace_back();
    } else {
      compiled_linear_layers_.emplace_back();
      compiled_attention_projects_.push_back(
          mx::compile([this, prefix](const std::vector<mx::array> &inputs) {
            return AttentionProject(inputs[0], prefix);
          }));
      compiled_attention_finishes_.push_back(
          mx::compile([this, prefix](const std::vector<mx::array> &inputs) {
            return std::vector<mx::array>{
                AttentionFinish(inputs[0], inputs[1], inputs[2], prefix)};
          }));
    }
  }
}

std::vector<LayerCache> HaruModel::NewCaches() const {
  std::vector<LayerCache> caches(layer_count_);
  for (int layer = 0; layer < layer_count_; ++layer) {
    if (linear_layers_[layer]) {
      caches[layer].convolution_state = mx::zeros(
          {1, config_.lm.linear_conv_kernel_dim - 1, config_.lm.conv_dim()},
          checkpoint_.Weight("lm.norm.weight").dtype());
      caches[layer].recurrent_state = mx::zeros(
          {1, config_.lm.linear_num_value_heads,
           config_.lm.linear_value_head_dim, config_.lm.linear_key_head_dim},
          mx::float32);
    } else {
    }
  }
  return caches;
}

mx::array HaruModel::NormGain(const std::string &prefix) const {
  return mx::add(
      mx::astype(checkpoint_.Weight(prefix + ".weight"), mx::float32),
      mx::array(1.0f, mx::float32));
}

mx::array HaruModel::Fp32Norm(const mx::array &x, const std::string &prefix,
                              float eps) const {
  return mx::astype(
      mx::fast::rms_norm(mx::astype(x, mx::float32), NormGain(prefix), eps),
      x.dtype());
}

mx::array HaruModel::AudioProject(const mx::array &latents,
                                  const std::string &prefix) const {
  const mx::array scaled = mx::multiply(
      mx::add(mx::astype(latents, mx::float32), latent_bias_), latent_scale_);
  const mx::Dtype dtype = checkpoint_.Weight(prefix + ".fc1.weight").dtype();
  const mx::array h =
      checkpoint_.Linear(mx::astype(scaled, dtype), prefix + ".fc1");
  const mx::array normed =
      // AudioProjector's RMS norm epsilon.
      mx::fast::rms_norm(h, checkpoint_.Weight(prefix + ".norm.weight"),
                         kAudioProjectorEps);
  return checkpoint_.Linear(normed, prefix + ".fc2");
}

mx::array HaruModel::Embed(const mx::array &tokens,
                           const std::optional<mx::array> &model_latents,
                           const std::optional<mx::array> &user_latents,
                           const std::optional<mx::array> &model_mask,
                           const std::optional<mx::array> &user_mask) const {
  mx::array x = checkpoint_.Embed(tokens, "lm.embed_tokens");
  const auto add_stream = [&](const std::optional<mx::array> &latents,
                              const std::optional<mx::array> &mask,
                              const std::string &prefix) {
    if (!latents.has_value()) {
      return;
    } else {
    }
    mx::array y = AudioProject(*latents, prefix);
    if (mask.has_value()) {
      y = mx::multiply(y, mx::expand_dims(mx::astype(*mask, y.dtype()), -1));
    } else {
    }
    x = mx::add(x, y);
  };
  add_stream(model_latents, model_mask, "model_audio_proj");
  add_stream(user_latents, user_mask, "user_audio_proj");
  return x;
}

std::vector<mx::array>
HaruModel::GatedDeltaForward(const mx::array &x, const std::string &prefix,
                             const mx::array &convolution_state,
                             const mx::array &recurrent_state) const {
  const int batch = x.shape(0);
  const int time = x.shape(1);
  const int key_dim = config_.lm.key_dim();
  const int convolution_dim = config_.lm.conv_dim();
  const int value_heads = config_.lm.linear_num_value_heads;
  const int value_head_dim = config_.lm.linear_value_head_dim;
  const int key_head_dim = config_.lm.linear_key_head_dim;
  const int kernel = config_.lm.linear_conv_kernel_dim;

  const int value_dim = config_.lm.value_dim();
  const mx::array projections = checkpoint_.Linear(x, prefix + ".in_proj");
  const mx::array qkv = SliceLast(projections, 0, convolution_dim);
  const mx::array z = mx::reshape(
      SliceLast(projections, convolution_dim, convolution_dim + value_dim),
      {batch, time, value_heads, value_head_dim});
  const mx::array b = SliceLast(projections, convolution_dim + value_dim,
                                convolution_dim + value_dim + value_heads);
  const mx::array a =
      SliceLast(projections, convolution_dim + value_dim + value_heads,
                convolution_dim + value_dim + 2 * value_heads);

  const mx::array convolution_input =
      mx::concatenate({convolution_state, qkv}, 1);
  const int kept = kernel - 1;
  const mx::array next_convolution_state = mx::contiguous(
      SliceAxis(convolution_input, 1, convolution_input.shape(1) - kept,
                convolution_input.shape(1)));
  const mx::array convolved = omni_common::Silu(checkpoint_.Conv1d(
      convolution_input, prefix + ".conv1d", 1, 0, 1, convolution_dim));

  const double inverse_scale = std::pow(key_head_dim, -0.5);
  const float l2_norm_eps =
      static_cast<float>(1e-6 * std::pow(inverse_scale, 2));
  mx::array q =
      mx::reshape(SliceLast(convolved, 0, key_dim),
                  {batch, time, config_.lm.linear_num_key_heads, key_head_dim});
  mx::array k =
      mx::reshape(SliceLast(convolved, key_dim, 2 * key_dim),
                  {batch, time, config_.lm.linear_num_key_heads, key_head_dim});
  const mx::array v =
      mx::reshape(SliceLast(convolved, 2 * key_dim, convolution_dim),
                  {batch, time, value_heads, value_head_dim});
  q = mx::multiply(omni_common::Scalar(std::pow(inverse_scale, 2), q.dtype()),
                   mx::fast::rms_norm(q, std::nullopt, l2_norm_eps));
  k = mx::multiply(omni_common::Scalar(inverse_scale, k.dtype()),
                   mx::fast::rms_norm(k, std::nullopt, l2_norm_eps));

  const mx::array beta = mx::sigmoid(b);
  const mx::array decay = Decay(checkpoint_.Weight(prefix + ".A_log"), a,
                                checkpoint_.Weight(prefix + ".dt_bias"));
  const std::vector<mx::array> updated =
      mx::fast::gated_delta_update(q, k, v, decay, beta, recurrent_state);
  const mx::array normed = mx::fast::rms_norm(
      updated[0], checkpoint_.Weight(prefix + ".norm.weight"),
      config_.lm.rms_norm_eps);
  const mx::array gated = PreciseSwiglu(updated[0], z, normed);
  return {checkpoint_.Linear(mx::reshape(gated, {batch, time, -1}),
                             prefix + ".out_proj"),
          next_convolution_state, updated[1]};
}

std::vector<mx::array>
HaruModel::LinearLayer(const std::vector<mx::array> &inputs,
                       const std::string &prefix) const {
  const mx::array &hidden = inputs[0];
  const mx::array normed =
      Fp32Norm(hidden, prefix + ".input_layernorm", config_.lm.rms_norm_eps);
  std::vector<mx::array> mixed =
      GatedDeltaForward(normed, prefix + ".linear_attn", inputs[1], inputs[2]);
  const mx::array residual = mx::add(hidden, mixed[0]);
  return {mx::add(residual,
                  MLP(Fp32Norm(residual, prefix + ".post_attention_layernorm",
                               config_.lm.rms_norm_eps),
                      prefix + ".mlp")),
          mixed[1], mixed[2]};
}

std::vector<mx::array>
HaruModel::AttentionProject(const mx::array &hidden,
                            const std::string &layer_prefix) const {
  const std::string prefix = layer_prefix + ".self_attn";
  const mx::array x = Fp32Norm(hidden, layer_prefix + ".input_layernorm",
                               config_.lm.rms_norm_eps);
  const int batch = x.shape(0);
  const int time = x.shape(1);
  const int heads = config_.lm.num_attention_heads;
  const int kv_heads = config_.lm.num_key_value_heads;
  const int head_dim = config_.lm.head_dim;
  const int query_width = heads * head_dim;
  const int key_value_width = kv_heads * head_dim;
  const mx::array stacked = checkpoint_.Linear(x, prefix + ".qkv");
  const mx::array projected =
      mx::reshape(SliceLast(stacked, 0, 2 * query_width),
                  {batch, time, heads, 2 * head_dim});
  mx::array queries = SliceLast(projected, 0, head_dim);
  const mx::array gate = mx::reshape(
      SliceLast(projected, head_dim, 2 * head_dim), {batch, time, -1});
  queries = mx::transpose(
      Fp32Norm(queries, prefix + ".q_norm", config_.lm.rms_norm_eps),
      {0, 2, 1, 3});
  mx::array keys = mx::transpose(
      Fp32Norm(mx::reshape(SliceLast(stacked, 2 * query_width,
                                     2 * query_width + key_value_width),
                           {batch, time, kv_heads, head_dim}),
               prefix + ".k_norm", config_.lm.rms_norm_eps),
      {0, 2, 1, 3});
  const mx::array values = mx::transpose(
      mx::reshape(SliceLast(stacked, 2 * query_width + key_value_width,
                            2 * query_width + 2 * key_value_width),
                  {batch, time, kv_heads, head_dim}),
      {0, 2, 1, 3});
  return {queries, keys, values, gate};
}

mx::array HaruModel::AttentionFinish(const mx::array &x,
                                     const mx::array &attended,
                                     const mx::array &gate,
                                     const std::string &prefix) const {
  const int batch = x.shape(0);
  const int time = x.shape(1);
  const mx::array output =
      mx::reshape(mx::transpose(attended, {0, 2, 1, 3}), {batch, time, -1});
  const mx::array residual =
      mx::add(x, checkpoint_.Linear(mx::multiply(output, mx::sigmoid(gate)),
                                    prefix + ".self_attn.o_proj"));
  return mx::add(residual,
                 MLP(Fp32Norm(residual, prefix + ".post_attention_layernorm",
                              config_.lm.rms_norm_eps),
                     prefix + ".mlp"));
}

mx::array HaruModel::MLP(const mx::array &x, const std::string &prefix) const {
  const int intermediate = config_.lm.intermediate_size;
  const mx::array gate_up = checkpoint_.Linear(x, prefix + ".gate_up");
  const mx::array gate = SliceLast(gate_up, 0, intermediate);
  const mx::array up = SliceLast(gate_up, intermediate, 2 * intermediate);
  return checkpoint_.Linear(mx::multiply(omni_common::Silu(gate), up),
                            prefix + ".down_proj");
}

mx::array HaruModel::Backbone(const mx::array &embeddings,
                              std::vector<LayerCache> &caches) const {
  mx::array hidden = embeddings;
  // Only the one-position shape repeats, so a prompt runs uncompiled.
  const bool is_compiled = embeddings.shape(1) == 1;
  const float attention_scale = static_cast<float>(
      std::pow(static_cast<double>(config_.lm.head_dim), -0.5));
  for (int layer = 0; layer < layer_count_; ++layer) {
    const std::string prefix = "lm.layers." + std::to_string(layer);
    LayerCache &cache = caches[layer];
    if (linear_layers_[layer]) {
      const std::vector<mx::array> inputs = {hidden, *cache.convolution_state,
                                             *cache.recurrent_state};
      const std::vector<mx::array> outputs =
          is_compiled ? compiled_linear_layers_[layer](inputs)
                      : LinearLayer(inputs, prefix);
      hidden = outputs[0];
      cache.convolution_state = outputs[1];
      cache.recurrent_state = outputs[2];
    } else {
      const std::vector<mx::array> projected =
          is_compiled ? compiled_attention_projects_[layer]({hidden})
                      : AttentionProject(hidden, prefix);
      const int offset = cache.attention.offset();
      const mx::array queries =
          mx::fast::rope(projected[0], rotary_dims_, false,
                         config_.lm.rope_theta, 1.0f, offset);
      const mx::array keys =
          mx::fast::rope(projected[1], rotary_dims_, false,
                         config_.lm.rope_theta, 1.0f, offset);
      const auto [cached_keys, cached_values] =
          cache.attention.UpdateAndFetch(keys, projected[2]);
      const mx::array attended = mx::fast::scaled_dot_product_attention(
          queries, cached_keys, cached_values, attention_scale,
          /*window_size=*/-1, is_compiled ? "" : "causal");
      hidden = is_compiled
                   ? compiled_attention_finishes_[layer](
                         {hidden, attended, projected[3]})[0]
                   : AttentionFinish(hidden, attended, projected[3], prefix);
    }
  }
  return Fp32Norm(hidden, "lm.norm", config_.lm.rms_norm_eps);
}

mx::array HaruModel::Logits(const mx::array &hidden) const {
  return mx::astype(checkpoint_.TiedProjection(hidden, "lm.embed_tokens"),
                    mx::float32);
}

mx::array HaruModel::LogitsFp32(const mx::array &hidden,
                                const mx::array &tokens) const {
  const mx::array rows =
      mx::astype(checkpoint_.Embed(tokens, "lm.embed_tokens"), mx::float32);
  return mx::matmul(mx::astype(hidden, mx::float32), mx::transpose(rows));
}

mx::array HaruModel::UnscaleLatents(const mx::array &normalized) const {
  return mx::subtract(
      mx::divide(mx::astype(normalized, mx::float32), latent_scale_),
      latent_bias_);
}

} // namespace haru
