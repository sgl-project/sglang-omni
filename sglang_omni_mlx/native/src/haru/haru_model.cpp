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

// The gated delta rule, as one Metal kernel: one thread per state row, the
// row's keys spread over a SIMD group. Kept identical to the reference
// implementation so both paths round the same way.
const char kGatedDeltaSource[] = R"MSL(
    auto n = thread_position_in_grid.z;
    auto b_idx = n / Hv;
    auto hv_idx = n % Hv;
    auto hk_idx = hv_idx / (Hv / Hk);
    constexpr int n_per_t = Dk / 32;

    auto q_ = q + b_idx * T * Hk * Dk + hk_idx * Dk;
    auto k_ = k + b_idx * T * Hk * Dk + hk_idx * Dk;

    auto v_ = v + b_idx * T * Hv * Dv + hv_idx * Dv;
    y += b_idx * T * Hv * Dv + hv_idx * Dv;

    auto dk_idx = thread_position_in_threadgroup.x;
    auto dv_idx = thread_position_in_grid.y;

    auto i_state = state_in + (n * Dv + dv_idx) * Dk;
    auto o_state = state_out + (n * Dv + dv_idx) * Dk;

    float state[n_per_t];
    for (int i = 0; i < n_per_t; ++i) {
      auto s_idx = n_per_t * dk_idx + i;
      state[i] = static_cast<float>(i_state[s_idx]);
    }

    auto g_ = g + b_idx * T * Hv;
    auto beta_ = beta + b_idx * T * Hv;

    for (int t = 0; t < T; ++t) {
      float kv_mem = 0.0f;
      for (int i = 0; i < n_per_t; ++i) {
        auto s_idx = n_per_t * dk_idx + i;
        state[i] = state[i] * g_[hv_idx];
        kv_mem += state[i] * k_[s_idx];
      }
      kv_mem = simd_sum(kv_mem);

      auto delta = (v_[dv_idx] - kv_mem) * beta_[hv_idx];

      float out = 0.0f;
      for (int i = 0; i < n_per_t; ++i) {
        auto s_idx = n_per_t * dk_idx + i;
        state[i] = state[i] + k_[s_idx] * delta;
        out += state[i] * q_[s_idx];
      }
      out = simd_sum(out);
      if (thread_index_in_simdgroup == 0) {
        y[dv_idx] = static_cast<InT>(out);
      }
      q_ += Hk * Dk;
      k_ += Hk * Dk;
      v_ += Hv * Dv;
      y += Hv * Dv;
      g_ += Hv;
      beta_ += Hv;
    }
    for (int i = 0; i < n_per_t; ++i) {
      auto s_idx = n_per_t * dk_idx + i;
      o_state[s_idx] = static_cast<StT>(state[i]);
    }
)MSL";

mx::fast::CustomKernelFunction GatedDeltaKernel() {
  static const auto kernel = mx::fast::metal_kernel(
      "haru_gated_delta_rule", {"q", "k", "v", "g", "beta", "state_in"},
      {"y", "state_out"}, kGatedDeltaSource);
  return kernel;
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

// The checkpoint stores the projections one by one; a single wide matrix per
// layer is what the matmul is fed, so the split rows stay contiguous.
void FuseProjections(omni_common::WeightMap &weights) {
  std::vector<std::string> prefixes;
  const std::string suffix = ".mlp.gate_proj.weight";
  for (const auto &[name, weight] : weights) {
    if (name.size() > suffix.size() &&
        name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0) {
      prefixes.push_back(name.substr(0, name.size() - suffix.size()));
    } else {
    }
  }
  const auto fuse = [&](const std::string &target,
                        const std::vector<std::string> &parts) {
    std::vector<mx::array> pieces;
    for (const std::string &part : parts) {
      if (weights.find(part) == weights.end()) {
        return;
      } else {
        pieces.push_back(weights.at(part));
      }
    }
    mx::array fused = mx::concatenate(pieces, 0);
    mx::eval(fused);
    for (const std::string &part : parts) {
      weights.erase(part);
    }
    weights.insert_or_assign(target, fused);
  };
  for (const std::string &prefix : prefixes) {
    fuse(prefix + ".linear_attn.in_proj.weight",
         {prefix + ".linear_attn.in_proj_qkv.weight",
          prefix + ".linear_attn.in_proj_z.weight",
          prefix + ".linear_attn.in_proj_b.weight",
          prefix + ".linear_attn.in_proj_a.weight"});
    fuse(prefix + ".self_attn.qkv.weight",
         {prefix + ".self_attn.q_proj.weight",
          prefix + ".self_attn.k_proj.weight",
          prefix + ".self_attn.v_proj.weight"});
    fuse(prefix + ".mlp.gate_up.weight",
         {prefix + ".mlp.gate_proj.weight", prefix + ".mlp.up_proj.weight"});
  }
}

omni_common::WeightMap
LoadWeights(const std::filesystem::path &model_directory) {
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
  FuseProjections(weights);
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
          LoadWeights(model_directory), parameters, kQuantizationGroupSize,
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
      linear_steps_.push_back(
          mx::compile([this, prefix](const std::vector<mx::array> &inputs) {
            return GatedDeltaStep(inputs, prefix);
          }));
      attention_projects_.emplace_back();
      attention_finishes_.emplace_back();
    } else {
      linear_steps_.emplace_back();
      attention_projects_.push_back(
          mx::compile([this, prefix](const std::vector<mx::array> &inputs) {
            const mx::array normed =
                Fp32Norm(inputs[0], prefix + ".input_layernorm",
                         config_.lm.rms_norm_eps);
            return AttentionProject(normed, prefix + ".self_attn");
          }));
      attention_finishes_.push_back(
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
  const mx::array state = recurrent_state;
  std::vector<mx::array> updated;
  if (mx::is_available(mx::Device(mx::Device::gpu))) {
    updated = GatedDeltaKernel()(
        {q, k, v, decay, beta, state},
        {mx::Shape{batch, time, value_heads, value_head_dim}, state.shape()},
        {q.dtype(), state.dtype()},
        std::make_tuple(32, value_head_dim, batch * value_heads),
        std::make_tuple(32, 4, 1),
        {{"InT", q.dtype()},
         {"StT", state.dtype()},
         {"Dk", key_head_dim},
         {"Dv", value_head_dim},
         {"Hk", config_.lm.linear_num_key_heads},
         {"Hv", value_heads},
         {"T", time}},
        std::nullopt, false, mx::default_stream(mx::default_device()));
  } else {
    updated = mx::fast::gated_delta_update(q, k, v, decay, beta, state);
  }
  const mx::array normed = mx::fast::rms_norm(
      updated[0], checkpoint_.Weight(prefix + ".norm.weight"),
      config_.lm.rms_norm_eps);
  const mx::array gated = PreciseSwiglu(updated[0], z, normed);
  return {checkpoint_.Linear(mx::reshape(gated, {batch, time, -1}),
                             prefix + ".out_proj"),
          next_convolution_state, updated[1]};
}

mx::array HaruModel::GatedDeltaLayer(const mx::array &x,
                                     const std::string &prefix,
                                     LayerCache &cache) const {
  const int batch = x.shape(0);
  const int value_heads = config_.lm.linear_num_value_heads;
  const int value_head_dim = config_.lm.linear_value_head_dim;
  const int key_head_dim = config_.lm.linear_key_head_dim;
  const int kernel = config_.lm.linear_conv_kernel_dim;
  const mx::array convolution_state =
      cache.convolution_state.has_value()
          ? *cache.convolution_state
          : mx::zeros({batch, kernel - 1, config_.lm.conv_dim()}, x.dtype());
  const mx::array recurrent_state =
      cache.recurrent_state.has_value()
          ? *cache.recurrent_state
          : mx::zeros({batch, value_heads, value_head_dim, key_head_dim},
                      mx::float32);
  std::vector<mx::array> out =
      GatedDeltaForward(x, prefix, convolution_state, recurrent_state);
  cache.convolution_state = out[1];
  cache.recurrent_state = out[2];
  return out[0];
}

std::vector<mx::array>
HaruModel::GatedDeltaStep(const std::vector<mx::array> &inputs,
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
HaruModel::AttentionProject(const mx::array &x,
                            const std::string &prefix) const {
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

mx::array HaruModel::AttentionLayer(const mx::array &x,
                                    const std::string &prefix,
                                    omni_common::KVCache &cache) const {
  const int batch = x.shape(0);
  const int time = x.shape(1);
  const int head_dim = config_.lm.head_dim;
  std::vector<mx::array> projected = AttentionProject(x, prefix);
  mx::array queries = projected[0];
  mx::array keys = projected[1];
  const mx::array &values = projected[2];
  const mx::array &gate = projected[3];
  queries = mx::fast::rope(queries, rotary_dims_, false, config_.lm.rope_theta,
                           1.0f, cache.offset());
  keys = mx::fast::rope(keys, rotary_dims_, false, config_.lm.rope_theta, 1.0f,
                        cache.offset());
  const auto [cached_keys, cached_values] = cache.UpdateAndFetch(keys, values);
  const mx::array attended = mx::fast::scaled_dot_product_attention(
      queries, cached_keys, cached_values,
      static_cast<float>(std::pow(static_cast<double>(head_dim), -0.5)),
      /*window_size=*/-1, time > 1 ? "causal" : "");
  const mx::array output =
      mx::reshape(mx::transpose(attended, {0, 2, 1, 3}), {batch, time, -1});
  return checkpoint_.Linear(mx::multiply(output, mx::sigmoid(gate)),
                            prefix + ".o_proj");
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
  const bool single = embeddings.shape(1) == 1;
  for (int layer = 0; layer < layer_count_; ++layer) {
    const std::string prefix = "lm.layers." + std::to_string(layer);
    if (linear_layers_[layer]) {
      if (single) {
        std::vector<mx::array> out =
            linear_steps_[layer]({hidden, *caches[layer].convolution_state,
                                  *caches[layer].recurrent_state});
        hidden = out[0];
        caches[layer].convolution_state = out[1];
        caches[layer].recurrent_state = out[2];
      } else {
        const mx::array normed = Fp32Norm(hidden, prefix + ".input_layernorm",
                                          config_.lm.rms_norm_eps);
        const mx::array mixed =
            GatedDeltaLayer(normed, prefix + ".linear_attn", caches[layer]);
        const mx::array residual = mx::add(hidden, mixed);
        hidden =
            mx::add(residual,
                    MLP(Fp32Norm(residual, prefix + ".post_attention_layernorm",
                                 config_.lm.rms_norm_eps),
                        prefix + ".mlp"));
      }
    } else {
      if (single) {
        std::vector<mx::array> projected = attention_projects_[layer]({hidden});
        mx::array queries = projected[0];
        mx::array keys = projected[1];
        const mx::array &values = projected[2];
        const mx::array &gate = projected[3];
        queries =
            mx::fast::rope(queries, rotary_dims_, false, config_.lm.rope_theta,
                           1.0f, caches[layer].attention.offset());
        keys = mx::fast::rope(keys, rotary_dims_, false, config_.lm.rope_theta,
                              1.0f, caches[layer].attention.offset());
        const auto [cached_keys, cached_values] =
            caches[layer].attention.UpdateAndFetch(keys, values);
        const mx::array attended = mx::fast::scaled_dot_product_attention(
            queries, cached_keys, cached_values,
            static_cast<float>(
                std::pow(static_cast<double>(config_.lm.head_dim), -0.5)),
            /*window_size=*/-1, "");
        hidden = attention_finishes_[layer]({hidden, attended, gate})[0];
      } else {
        const mx::array normed = Fp32Norm(hidden, prefix + ".input_layernorm",
                                          config_.lm.rms_norm_eps);
        const mx::array mixed = AttentionLayer(normed, prefix + ".self_attn",
                                               caches[layer].attention);
        const mx::array residual = mx::add(hidden, mixed);
        hidden =
            mx::add(residual,
                    MLP(Fp32Norm(residual, prefix + ".post_attention_layernorm",
                                 config_.lm.rms_norm_eps),
                        prefix + ".mlp"));
      }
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
