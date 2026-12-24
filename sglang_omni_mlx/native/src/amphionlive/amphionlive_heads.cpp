// SPDX-License-Identifier: Apache-2.0
#include "amphionlive/amphionlive_heads.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace amphionlive {

namespace mx = mlx::core;

namespace {

constexpr float kLayerNormEps = 1e-5f;
constexpr float kOpenUserNormEps = 1e-6f;
constexpr int kFusionLayers = 2;
constexpr int kFusionHeads = 8;

std::vector<int> DistributeLookbacks(int total_lookback, int num_layers) {
  std::vector<int> out;
  out.reserve(static_cast<size_t>(num_layers));
  for (int i = 0; i < num_layers; ++i) {
    out.push_back(total_lookback / num_layers +
                  (i < (total_lookback % num_layers) ? 1 : 0));
  }
  return out;
}

std::vector<int> ComputeLayerOutputLengths(const std::vector<int> &lookbacks,
                                           int output_tokens) {
  int rem = output_tokens;
  std::vector<int> lengths;
  lengths.reserve(lookbacks.size());
  for (auto it = lookbacks.rbegin(); it != lookbacks.rend(); ++it) {
    lengths.push_back(rem);
    rem += *it;
  }
  std::reverse(lengths.begin(), lengths.end());
  return lengths;
}

// Build additive relative bias mask [1, heads, q_len, k_len] from
// relative_bias [heads, lookback + 1].
mx::array BuildBandedBiasMask(const mx::array &relative_bias, int seq_len,
                              int q_len, int k_start, int lookback,
                              mx::Dtype dtype) {
  const int k_len = seq_len - k_start;
  const int q_start = seq_len - q_len;
  const int heads = relative_bias.shape(0);

  std::vector<int32_t> dist_idx(static_cast<size_t>(q_len) * k_len, 0);
  std::vector<float> valid_mask(static_cast<size_t>(q_len) * k_len, 0.0f);
  bool any_masked = false;
  for (int qi = 0; qi < q_len; ++qi) {
    const int q_pos = q_start + qi;
    for (int ki = 0; ki < k_len; ++ki) {
      const int k_pos = k_start + ki;
      const int dist = q_pos - k_pos;
      const size_t idx = static_cast<size_t>(qi) * k_len + ki;
      if (dist < 0 || dist > lookback) {
        dist_idx[idx] = 0;
        valid_mask[idx] = -std::numeric_limits<float>::infinity();
        any_masked = true;
      } else {
        dist_idx[idx] = dist;
        valid_mask[idx] = 0.0f;
      }
    }
  }
  const mx::array idx_arr(dist_idx.data(), {q_len * k_len}, mx::int32);
  // relative_bias: [heads, lookback+1] -> take along axis 1 -> [heads, q*k]
  mx::array bias = mx::reshape(mx::take(relative_bias, idx_arr, 1),
                               {1, heads, q_len, k_len});
  bias = mx::astype(bias, dtype);
  if (any_masked) {
    const mx::array m = mx::astype(
        mx::array(valid_mask.data(), {1, 1, q_len, k_len}, mx::float32), dtype);
    bias = mx::add(bias, m);
  }
  return bias;
}

struct ScopedLoadTimeQuantization {
  bool prev;
  explicit ScopedLoadTimeQuantization(bool enable)
      : prev(omni_common::LoadTimeQuantization()) {
    omni_common::SetLoadTimeQuantization(enable);
  }
  ~ScopedLoadTimeQuantization() { omni_common::SetLoadTimeQuantization(prev); }
};

omni_common::Checkpoint LoadDuplexHeadsCheckpoint(const AmphionLiveConfig &cfg,
                                                  const RuntimeOptions &options,
                                                  mx::Dtype target_dtype) {
  omni_common::WeightMap weights;
  const auto merged_path = cfg.model_dir / "duplex_heads.safetensors";
  if (!std::filesystem::is_regular_file(merged_path)) {
    throw std::runtime_error("Missing duplex_heads.safetensors in " +
                             cfg.model_dir.string());
  }
  auto [loaded, meta] = mx::load_safetensors(merged_path.string());
  for (auto &[k, v] : loaded) {
    weights.insert_or_assign(k, v);
  }

  std::vector<mx::array> eval_list;
  for (auto &[k, v] : weights) {
    // Keep text_rms and tiny scalar parameters in float32 if stored as fp32,
    // cast weights to target_dtype (matching PyTorch autocast bf16 behavior).
    if (k == "fusion.text_rms") {
      v = mx::astype(v, mx::float32);
    } else if (mx::issubdtype(v.dtype(), mx::floating) &&
               v.dtype() != target_dtype) {
      v = mx::astype(v, target_dtype);
    }
    eval_list.push_back(v);
  }
  mx::eval(eval_list);
  nlohmann::json ckpt_cfg = nlohmann::json::object();
  if (options.heads_bits > 0) {
    const int bits = options.heads_bits;
    ScopedLoadTimeQuantization guard(true);
    return omni_common::QuantizedCheckpoint(
        std::move(weights), ckpt_cfg, options.group_size,
        [bits](const std::string &name) -> int {
          // Quantize large 2D linear layers in window transformers &
          // projectors, keeping control_head / control_embedding / readout.3 /
          // norms lossless.
          if (name.starts_with("fusion.window_transformer.") ||
              name.starts_with("audio_yield_head.layers.") ||
              name.starts_with("audio_proj.fc") ||
              name == "fusion.carrier_proj.weight" ||
              name == "fusion.user_proj.weight" ||
              name == "fusion.up_proj.weight" ||
              name == "audio_yield_head.audio_proj.1.weight" ||
              name == "audio_yield_head.thinker_proj.1.weight" ||
              name == "audio_yield_head.readout.1.weight") {
            return bits;
          }
          return 0;
        });
  }
  return omni_common::Checkpoint(std::move(weights), ckpt_cfg);
}

} // namespace

DuplexHeads::DuplexHeads(const AmphionLiveConfig &config,
                         const RuntimeOptions &options,
                         mx::Dtype backbone_dtype)
    : config_(config), dtype_(backbone_dtype),
      checkpoint_(LoadDuplexHeadsCheckpoint(config, options, backbone_dtype)) {
  fusion_lookbacks_ = DistributeLookbacks(
      std::max(0, config_.fusion_window_frames - 1), kFusionLayers);

  // Precompute steady-state 1-token fusion masks for O(1) cached steps.
  for (size_t i = 0; i < fusion_lookbacks_.size(); ++i) {
    const std::string prefix = "fusion.window_transformer." + std::to_string(i);
    const mx::array &rb = checkpoint_.Weight(prefix + ".relative_bias");
    mx::array step1 = BuildBandedBiasMask(rb, fusion_lookbacks_[i] + 1, 1, 0,
                                          fusion_lookbacks_[i], dtype_);
    mx::eval(step1);
    cached_fusion_step1_masks_.push_back(std::move(step1));
  }

  if (config_.yield_audio.has_value()) {
    const auto &ya = *config_.yield_audio;
    yield_lookbacks_ =
        DistributeLookbacks(std::max(0, ya.window_frames - 1), ya.num_layers);
    if (ya.banded) {
      for (size_t i = 0; i < yield_lookbacks_.size(); ++i) {
        const std::string prefix =
            "audio_yield_head.layers." + std::to_string(i);
        const mx::array &rb = checkpoint_.Weight(prefix + ".relative_bias");
        mx::array step1 = BuildBandedBiasMask(rb, yield_lookbacks_[i] + 1, 1, 0,
                                              yield_lookbacks_[i], dtype_);
        mx::eval(step1);
        cached_yield_step1_masks_.push_back(std::move(step1));
      }
    }
  }
}

BandedWindowCache DuplexHeads::NewFusionCache() const {
  BandedWindowCache c;
  c.keys.resize(fusion_lookbacks_.size());
  c.values.resize(fusion_lookbacks_.size());
  c.initialized = false;
  return c;
}

BandedWindowCache DuplexHeads::NewYieldCache() const {
  BandedWindowCache c;
  c.keys.resize(yield_lookbacks_.size());
  c.values.resize(yield_lookbacks_.size());
  c.initialized = true; // yield head has no left window_pad
  return c;
}

mx::array DuplexHeads::WindowPad() const {
  return checkpoint_.Weight("fusion.window_pad");
}

mx::array DuplexHeads::ProjectUser(const mx::array &encoder_frames) const {
  const mx::array x = mx::astype(encoder_frames, dtype_);
  const mx::array normed =
      checkpoint_.LayerNorm(x, "audio_proj.norm", kLayerNormEps);
  const mx::array h = checkpoint_.Linear(normed, "audio_proj.fc1");
  return checkpoint_.Linear(omni_common::Gelu(h), "audio_proj.fc2");
}

mx::array DuplexHeads::ControlEmbedding(int slot) const {
  const mx::array idx = mx::array({slot}, {1, 1}, mx::int32);
  return mx::astype(checkpoint_.Embed(idx, "control_embedding"), dtype_);
}

mx::array DuplexHeads::RunBandedLayerCached(
    const mx::array &x, const std::string &prefix, int num_heads, int lookback,
    int output_tokens, std::optional<mx::array> &cache_k,
    std::optional<mx::array> &cache_v, const mx::array &step1_mask) const {
  const int b = x.shape(0);
  const int t = x.shape(1);
  const int dim = x.shape(2);
  const int head_dim = dim / num_heads;

  const mx::array normed =
      checkpoint_.LayerNorm(x, prefix + ".norm1", kLayerNormEps);
  const mx::array qkv = mx::reshape(checkpoint_.Linear(normed, prefix + ".qkv"),
                                    {b, t, 3, num_heads, head_dim});
  const auto parts = mx::split(qkv, 3, 2);
  mx::array q_all = mx::transpose(mx::squeeze(parts[0], 2), {0, 2, 1, 3});
  const mx::array k_new = mx::transpose(mx::squeeze(parts[1], 2), {0, 2, 1, 3});
  const mx::array v_new = mx::transpose(mx::squeeze(parts[2], 2), {0, 2, 1, 3});

  mx::array k =
      cache_k.has_value() ? mx::concatenate({*cache_k, k_new}, 2) : k_new;
  mx::array v =
      cache_v.has_value() ? mx::concatenate({*cache_v, v_new}, 2) : v_new;
  const int total_k = k.shape(2);
  if (lookback > 0) {
    const int keep = std::min(total_k, lookback);
    cache_k = mx::slice(k, {0, 0, total_k - keep, 0},
                        {b, num_heads, total_k, head_dim});
    cache_v = mx::slice(v, {0, 0, total_k - keep, 0},
                        {b, num_heads, total_k, head_dim});
  }

  const int q_len =
      (output_tokens > 0 && output_tokens < t) ? output_tokens : t;
  const mx::array q = (q_len < t) ? mx::slice(q_all, {0, 0, t - q_len, 0},
                                              {b, num_heads, t, head_dim})
                                  : q_all;

  mx::array mask = step1_mask;
  if (q_len == 1 && total_k <= lookback + 1) {
    if (total_k < lookback + 1) {
      mask = mx::slice(step1_mask, {0, 0, 0, (lookback + 1) - total_k},
                       {1, num_heads, 1, lookback + 1});
    }
  } else {
    mask = BuildBandedBiasMask(checkpoint_.Weight(prefix + ".relative_bias"),
                               total_k, q_len, 0, lookback, dtype_);
  }

  const float scale =
      static_cast<float>(std::pow(static_cast<double>(head_dim), -0.5));
  const mx::array attn = mx::fast::scaled_dot_product_attention(
      q, k, v, scale, /*window_size=*/-1, "array", mask);
  const mx::array attn_flat =
      mx::reshape(mx::transpose(attn, {0, 2, 1, 3}), {b, q_len, dim});

  const mx::array residual =
      (q_len < t) ? mx::slice(x, {0, t - q_len, 0}, {b, t, dim}) : x;
  const mx::array attended =
      mx::add(residual, checkpoint_.Linear(attn_flat, prefix + ".out_proj"));
  const mx::array ffn = checkpoint_.Linear(
      omni_common::Gelu(checkpoint_.Linear(
          checkpoint_.LayerNorm(attended, prefix + ".norm2", kLayerNormEps),
          prefix + ".linear1")),
      prefix + ".linear2");
  return mx::add(attended, ffn);
}

mx::array DuplexHeads::RunFusionWindowCached(const mx::array &projected_frames,
                                             BandedWindowCache &cache) const {
  const int steps = projected_frames.shape(1);
  if (!cache.initialized) {
    const int left_pad = fusion_history_frames();
    mx::array states = projected_frames;
    if (left_pad > 0) {
      const mx::array pad = mx::broadcast_to(
          mx::reshape(WindowPad(), {1, 1, config_.fusion_dim}),
          {projected_frames.shape(0), left_pad, config_.fusion_dim});
      states = mx::concatenate({pad, projected_frames}, 1);
    }
    const auto layer_lens = ComputeLayerOutputLengths(fusion_lookbacks_, steps);
    for (size_t i = 0; i < fusion_lookbacks_.size(); ++i) {
      const std::string prefix =
          "fusion.window_transformer." + std::to_string(i);
      states = RunBandedLayerCached(
          states, prefix, kFusionHeads, fusion_lookbacks_[i], layer_lens[i],
          cache.keys[i], cache.values[i], cached_fusion_step1_masks_[i]);
    }
    cache.initialized = true;
    return states;
  }

  mx::array states = projected_frames;
  for (size_t i = 0; i < fusion_lookbacks_.size(); ++i) {
    const std::string prefix = "fusion.window_transformer." + std::to_string(i);
    states = RunBandedLayerCached(
        states, prefix, kFusionHeads, fusion_lookbacks_[i], steps,
        cache.keys[i], cache.values[i], cached_fusion_step1_masks_[i]);
  }
  return states;
}

mx::array DuplexHeads::FuseCached(const mx::array &text_embeddings,
                                  const mx::array &user_embeddings,
                                  const mx::array &is_closed_slot,
                                  BandedWindowCache &cache) const {
  const mx::array closed_mask = mx::expand_dims(is_closed_slot, -1);
  const mx::array carrier =
      mx::where(closed_mask, user_embeddings, text_embeddings);
  const mx::array projected =
      mx::add(checkpoint_.Linear(carrier, "fusion.carrier_proj"),
              checkpoint_.Linear(user_embeddings, "fusion.user_proj"));
  const mx::array window_out = RunFusionWindowCached(projected, cache);

  mx::array open_user =
      mx::where(closed_mask, mx::zeros_like(user_embeddings), user_embeddings);
  if (config_.open_user_norm) {
    const mx::array ou_f32 = mx::astype(open_user, mx::float32);
    const mx::array rms =
        mx::sqrt(mx::add(mx::mean(mx::square(ou_f32), -1, true),
                         mx::array(kOpenUserNormEps, mx::float32)));
    const mx::array text_rms = checkpoint_.Weight("fusion.text_rms");
    open_user =
        mx::astype(mx::multiply(ou_f32, mx::divide(text_rms, rms)), dtype_);
  }

  const mx::array up = checkpoint_.Linear(
      checkpoint_.LayerNorm(window_out, "fusion.norm", kLayerNormEps),
      "fusion.up_proj");
  return mx::add(mx::add(carrier, mx::multiply(checkpoint_.Weight(
                                                   "fusion.open_user_scale"),
                                               open_user)),
                 mx::multiply(checkpoint_.Weight("fusion.residual_scale"), up));
}

mx::array DuplexHeads::FuseOpenTextCached(const mx::array &text_embeddings,
                                          BandedWindowCache &cache) const {
  const mx::array all_proj =
      checkpoint_.Linear(text_embeddings, "fusion.carrier_proj");
  const mx::array window_out = RunFusionWindowCached(all_proj, cache);
  const mx::array up = checkpoint_.Linear(
      checkpoint_.LayerNorm(window_out, "fusion.norm", kLayerNormEps),
      "fusion.up_proj");
  return mx::add(text_embeddings,
                 mx::multiply(checkpoint_.Weight("fusion.residual_scale"), up));
}

mx::array
DuplexHeads::ScoreLegacyAndResidual(const mx::array &hidden_11h,
                                    const mx::array &audio_ctx_11d) const {
  const mx::array h = mx::astype(hidden_11h, dtype_);
  const mx::array ctrl = checkpoint_.Linear(h, "control_head"); // [1, 1, 5]
  const mx::array legacy = mx::astype(
      mx::slice(ctrl, {0, 0, kYieldControlSlot}, {1, 1, kYieldControlSlot + 1}),
      mx::float32);
  const mx::array thinker_ctx = checkpoint_.Linear(
      checkpoint_.LayerNorm(h, "audio_yield_head.thinker_proj.0",
                            kLayerNormEps),
      "audio_yield_head.thinker_proj.1");
  const mx::array combined = mx::concatenate({thinker_ctx, audio_ctx_11d}, -1);
  const mx::array r0 = checkpoint_.LayerNorm(
      combined, "audio_yield_head.readout.0", kLayerNormEps);
  const mx::array r1 =
      omni_common::Gelu(checkpoint_.Linear(r0, "audio_yield_head.readout.1"));
  const mx::array residual = mx::astype(
      checkpoint_.Linear(r1, "audio_yield_head.readout.3"), mx::float32);
  return mx::reshape(mx::add(legacy, residual), {});
}

mx::array
DuplexHeads::ReadoutYieldLogitCached(const mx::array &hidden_state,
                                     const mx::array &encoder_frame,
                                     BandedWindowCache &cache, bool text_frame,
                                     const std::string &readout) const {
  const mx::array h_11h =
      mx::reshape(mx::astype(hidden_state, dtype_), {1, 1, -1});
  if (!config_.yield_audio.has_value()) {
    const mx::array ctrl = checkpoint_.Linear(h_11h, "control_head");
    return mx::reshape(mx::astype(mx::slice(ctrl, {0, 0, kYieldControlSlot},
                                            {1, 1, kYieldControlSlot + 1}),
                                  mx::float32),
                       {});
  }

  const auto &ya = *config_.yield_audio;
  const mx::array enc_11d =
      mx::reshape(mx::astype(encoder_frame, dtype_), {1, 1, ya.audio_dim});
  mx::array states = checkpoint_.Linear(
      checkpoint_.LayerNorm(enc_11d, "audio_yield_head.audio_proj.0",
                            kLayerNormEps),
      "audio_yield_head.audio_proj.1");

  if (!ya.banded) {
    throw std::runtime_error(
        "Non-banded CausalAudioYieldHead is not yet implemented");
  }
  for (size_t i = 0; i < yield_lookbacks_.size(); ++i) {
    const std::string prefix = "audio_yield_head.layers." + std::to_string(i);
    states = RunBandedLayerCached(
        states, prefix, ya.num_heads, yield_lookbacks_[i], 1, cache.keys[i],
        cache.values[i], cached_yield_step1_masks_[i]);
  }
  const mx::array real_logit = ScoreLegacyAndResidual(h_11h, states);
  if (readout == "real" || !text_frame || !ya.null_hidden) {
    return real_logit;
  }
  const mx::array null_h = mx::reshape(
      checkpoint_.Weight("audio_yield_head.null_hidden"), {1, 1, -1});
  const mx::array null_logit = ScoreLegacyAndResidual(null_h, states);
  if (readout == "null") {
    return null_logit;
  }
  return mx::maximum(real_logit, null_logit);
}

} // namespace amphionlive
