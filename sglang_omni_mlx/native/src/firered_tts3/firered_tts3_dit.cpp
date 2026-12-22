// SPDX-License-Identifier: Apache-2.0
#include "firered_tts3/firered_tts3_dit.h"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace firered_tts3 {

namespace mx = mlx::core;

namespace {

constexpr float kNormEps = 1e-6f;
constexpr float kRopeBase = 10000.0f;
constexpr float kTimestepScale = 1000.0f;

std::string JoinPrefix(const std::string &prefix, const std::string &suffix) {
  return prefix.empty() ? suffix : prefix + "." + suffix;
}

mx::Dtype LinearInputDtype(const omni_common::Checkpoint &checkpoint,
                           const std::string &linear_prefix) {
  if (checkpoint.Has(linear_prefix + ".scales")) {
    return checkpoint.Weight(linear_prefix + ".scales").dtype();
  } else {
    return checkpoint.Weight(linear_prefix + ".weight").dtype();
  }
}

void RequireLinearShape(const omni_common::Checkpoint &checkpoint,
                        const std::string &prefix, int out_features,
                        int in_features, bool require_bias) {
  if (!checkpoint.Has(prefix + ".scales")) {
    checkpoint.RequireShape(prefix + ".weight", {out_features, in_features});
  } else {
    (void)checkpoint.Weight(prefix + ".weight");
  }
  if (require_bias || checkpoint.Has(prefix + ".bias")) {
    checkpoint.RequireShape(prefix + ".bias", {out_features});
  } else {
  }
}

void ValidateAttentionWeights(const omni_common::Checkpoint &checkpoint,
                              const std::string &prefix, int hidden_size) {
  if (checkpoint.Has(prefix + ".to_qkv.weight")) {
    RequireLinearShape(checkpoint, prefix + ".to_qkv", 3 * hidden_size,
                       hidden_size, true);
  } else {
    RequireLinearShape(checkpoint, prefix + ".to_q", hidden_size, hidden_size,
                       true);
    RequireLinearShape(checkpoint, prefix + ".to_k", hidden_size, hidden_size,
                       true);
    RequireLinearShape(checkpoint, prefix + ".to_v", hidden_size, hidden_size,
                       true);
  }
  RequireLinearShape(checkpoint, prefix + ".to_out.0", hidden_size, hidden_size,
                     true);
}

void ValidateFeedForwardWeights(const omni_common::Checkpoint &checkpoint,
                                const std::string &prefix, int hidden_size,
                                int intermediate_size) {
  RequireLinearShape(checkpoint, prefix + ".ff.0.0", intermediate_size,
                     hidden_size, true);
  RequireLinearShape(checkpoint, prefix + ".ff.2", hidden_size,
                     intermediate_size, true);
}

mx::array Modulate(const mx::array &x, const mx::array &shift,
                   const mx::array &scale) {
  return mx::add(mx::multiply(x, mx::add(omni_common::Scalar(1.0f, x), scale)),
                 shift);
}

// Unfolds [batch, length, channels] with odd kernel_size and symmetric padding
// into [batch, length, kernel_size * channels] matching Conv1d weights reshaped
// from [out, kernel_size, in] to [out, kernel_size * in].
mx::array Unfold1d(const mx::array &x, int kernel_size) {
  if (kernel_size == 1) {
    return x;
  } else {
  }
  const int batch = x.shape(0);
  const int length = x.shape(1);
  const int channels = x.shape(2);
  const int pad = (kernel_size - 1) / 2;
  const mx::array zeros = mx::zeros({batch, pad, channels}, x.dtype());
  const mx::array padded = mx::concatenate({zeros, x, zeros}, 1);
  std::vector<mx::array> taps;
  taps.reserve(static_cast<size_t>(kernel_size));
  for (int k = 0; k < kernel_size; ++k) {
    taps.push_back(mx::slice(padded, {0, k, 0}, {batch, k + length, channels}));
  }
  return mx::concatenate(taps, 2);
}

// Bidirectional multi-head self-attention with traditional RoPE (base 10000).
mx::array BidirectionalAttention(const omni_common::Checkpoint &checkpoint,
                                 const mx::array &x, const std::string &prefix,
                                 int num_heads) {
  const int batch = x.shape(0);
  const int length = x.shape(1);
  const int width = x.shape(2);
  const int head_dim = width / num_heads;
  const float scale =
      static_cast<float>(std::pow(static_cast<double>(head_dim), -0.5));

  mx::array queries = x;
  mx::array keys = x;
  mx::array values = x;
  if (checkpoint.Has(prefix + ".to_qkv.weight")) {
    const std::vector<mx::array> qkv =
        mx::split(checkpoint.Linear(x, prefix + ".to_qkv"), 3, -1);
    queries = omni_common::SplitHeads(qkv[0], num_heads);
    keys = omni_common::SplitHeads(qkv[1], num_heads);
    values = omni_common::SplitHeads(qkv[2], num_heads);
  } else {
    queries = omni_common::SplitHeads(checkpoint.Linear(x, prefix + ".to_q"),
                                      num_heads);
    keys = omni_common::SplitHeads(checkpoint.Linear(x, prefix + ".to_k"),
                                   num_heads);
    values = omni_common::SplitHeads(checkpoint.Linear(x, prefix + ".to_v"),
                                     num_heads);
  }

  queries = mx::fast::rope(queries, head_dim, /*traditional=*/true, kRopeBase,
                           /*scale=*/1.0f, /*offset=*/0);
  keys = mx::fast::rope(keys, head_dim, /*traditional=*/true, kRopeBase,
                        /*scale=*/1.0f, /*offset=*/0);

  const mx::array attended = mx::fast::scaled_dot_product_attention(
      queries, keys, values, scale, /*window_size=*/-1, "");
  const mx::array merged = mx::reshape(mx::transpose(attended, {0, 2, 1, 3}),
                                       {batch, length, width});
  return checkpoint.Linear(merged, prefix + ".to_out.0");
}

mx::array FeedForward(const omni_common::Checkpoint &checkpoint,
                      const mx::array &x, const std::string &prefix) {
  return checkpoint.Linear(
      omni_common::TanhGelu(checkpoint.Linear(x, prefix + ".ff.0.0")),
      prefix + ".ff.2");
}

mx::array SinusFrequencies(int freq_dim) {
  const int half = freq_dim / 2;
  const float step =
      static_cast<float>(-std::log(10000.0) / static_cast<double>(half - 1));
  return mx::exp(mx::multiply(mx::astype(mx::arange(half), mx::float32),
                              mx::array(step, mx::float32)));
}

bool IsDitConvWeight(const std::string &name, const std::string &dit_prefix) {
  const std::string blocks_prefix = JoinPrefix(dit_prefix, "blocks.");
  if (!name.starts_with(blocks_prefix)) {
    return false;
  } else {
  }
  return name.ends_with(".conv.block.0.weight") ||
         name.ends_with(".conv.block.2.weight");
}

} // namespace

SidePathConfig SidePathConfig::FromJson(const nlohmann::json &config) {
  SidePathConfig parsed;
  parsed.hidden_size = config.value("hidden_size", parsed.hidden_size);
  parsed.redae_dim = config.value("redae_dim", parsed.redae_dim);
  parsed.patch_size = config.value("patch_size", parsed.patch_size);
  parsed.num_history_patches =
      config.value("num_history_patches", parsed.num_history_patches);

  parsed.patch_encoder_hidden_size = config.value(
      "patch_encoder_hidden_size", parsed.patch_encoder_hidden_size);
  parsed.patch_encoder_mlp_ratio =
      config.value("patch_encoder_mlp_ratio", parsed.patch_encoder_mlp_ratio);
  parsed.patch_encoder_depth =
      config.value("patch_encoder_depth", parsed.patch_encoder_depth);
  parsed.patch_encoder_num_heads =
      config.value("patch_encoder_num_heads", parsed.patch_encoder_num_heads);

  parsed.dit_hidden_size =
      config.value("dit_hidden_size", parsed.dit_hidden_size);
  parsed.dit_mlp_ratio = config.value("dit_mlp_ratio", parsed.dit_mlp_ratio);
  parsed.dit_depth = config.value("dit_depth", parsed.dit_depth);
  parsed.dit_num_heads = config.value("dit_num_heads", parsed.dit_num_heads);
  parsed.dit_in_channels =
      config.value("dit_in_channels", parsed.dit_in_channels);
  parsed.dit_time_freq_dim =
      config.value("dit_time_freq_dim", parsed.dit_time_freq_dim);
  parsed.dit_conv_kernel_size =
      config.value("dit_conv_kernel_size", parsed.dit_conv_kernel_size);

  if (config.contains("spk_in_dim") && !config.at("spk_in_dim").is_null()) {
    parsed.spk_in_dim = config.at("spk_in_dim").get<int>();
  } else {
    parsed.spk_in_dim = std::nullopt;
  }
  parsed.redae_scale = config.value("redae_scale", parsed.redae_scale);
  parsed.Validate();
  return parsed;
}

void SidePathConfig::Validate() const {
  if (hidden_size <= 0 || redae_dim <= 0 || patch_size <= 0 ||
      num_history_patches < 0) {
    throw std::invalid_argument(
        "SidePathConfig core latent/patch dimensions are invalid");
  } else if (patch_encoder_hidden_size <= 0 || patch_encoder_mlp_ratio <= 0 ||
             patch_encoder_depth <= 0 || patch_encoder_num_heads <= 0 ||
             patch_encoder_hidden_size % patch_encoder_num_heads != 0 ||
             (patch_encoder_hidden_size / patch_encoder_num_heads) % 2 != 0) {
    throw std::invalid_argument(
        "SidePathConfig patch_encoder dimensions are invalid");
  } else if (dit_hidden_size <= 0 || dit_mlp_ratio <= 0 || dit_depth <= 0 ||
             dit_num_heads <= 0 || dit_hidden_size % dit_num_heads != 0 ||
             (dit_hidden_size / dit_num_heads) % 2 != 0) {
    throw std::invalid_argument("SidePathConfig DiT dimensions are invalid");
  } else if (dit_time_freq_dim < 4 || dit_time_freq_dim % 2 != 0) {
    throw std::invalid_argument(
        "SidePathConfig dit_time_freq_dim must be an even integer >= 4");
  } else if (dit_conv_kernel_size <= 0 || dit_conv_kernel_size % 2 != 1) {
    throw std::invalid_argument(
        "SidePathConfig dit_conv_kernel_size must be a positive odd integer");
  } else if (spk_in_dim.has_value() && *spk_in_dim <= 0) {
    throw std::invalid_argument("SidePathConfig spk_in_dim must be positive");
  } else if (dit_in_channels !=
             redae_dim + dit_hidden_size + spk_in_dim.value_or(0)) {
    throw std::invalid_argument(
        "SidePathConfig dit_in_channels must equal redae_dim + dit_hidden_size "
        "+ spk_in_dim");
  } else if (redae_scale <= 0.0f) {
    throw std::invalid_argument("SidePathConfig redae_scale must be positive");
  } else {
  }
}

void FuseAttentionQkv(omni_common::WeightMap &weights,
                      const std::string &module_prefix) {
  const std::string blocks_prefix = JoinPrefix(module_prefix, "blocks.");
  const std::string q_suffix = ".attn.to_q.weight";
  std::vector<std::string> attn_prefixes;
  for (const auto &entry : weights) {
    const std::string &name = entry.first;
    if (name.starts_with(blocks_prefix) && name.ends_with(q_suffix)) {
      attn_prefixes.push_back(
          name.substr(0, name.size() - std::string(".to_q.weight").size()));
    } else {
    }
  }
  for (const std::string &attn : attn_prefixes) {
    const std::string qw = attn + ".to_q.weight";
    const std::string kw = attn + ".to_k.weight";
    const std::string vw = attn + ".to_v.weight";
    const std::string qb = attn + ".to_q.bias";
    const std::string kb = attn + ".to_k.bias";
    const std::string vb = attn + ".to_v.bias";
    if (!weights.contains(kw) || !weights.contains(vw) ||
        !weights.contains(qb) || !weights.contains(kb) ||
        !weights.contains(vb)) {
      continue;
    } else {
    }
    weights.insert_or_assign(
        attn + ".to_qkv.weight",
        mx::concatenate({weights.at(qw), weights.at(kw), weights.at(vw)}, 0));
    weights.insert_or_assign(
        attn + ".to_qkv.bias",
        mx::concatenate({weights.at(qb), weights.at(kb), weights.at(vb)}, 0));
    weights.erase(qw);
    weights.erase(kw);
    weights.erase(vw);
    weights.erase(qb);
    weights.erase(kb);
    weights.erase(vb);
  }
}

omni_common::WeightMap
PrepareSidePathWeights(omni_common::WeightMap weights,
                       const std::string &dit_prefix,
                       const std::string &patch_encoder_prefix) {
  for (auto &[name, array] : weights) {
    if (IsDitConvWeight(name, dit_prefix)) {
      if (array.ndim() != 3) {
        throw std::invalid_argument(
            "expected rank-3 PyTorch Conv1d weight for " + name);
      } else {
      }
      const int out_channels = array.shape(0);
      const int in_channels = array.shape(1);
      const int kernel = array.shape(2);
      // Transpose [out, in, kernel] -> [out, kernel, in] and flatten to 2D
      // [out, kernel * in] so Conv1d executes via fast GEMM / quantized_matmul.
      array = mx::reshape(mx::transpose(array, {0, 2, 1}),
                          {out_channels, kernel * in_channels});
    } else {
    }
  }
  FuseAttentionQkv(weights, dit_prefix);
  if (!patch_encoder_prefix.empty()) {
    FuseAttentionQkv(weights, patch_encoder_prefix);
  } else {
  }
  return weights;
}

std::vector<float> CosineTimestepSpan(int n_timesteps) {
  if (n_timesteps <= 0) {
    throw std::invalid_argument("n_timesteps must be positive");
  } else {
  }
  std::vector<float> span(static_cast<size_t>(n_timesteps + 1));
  for (int i = 0; i <= n_timesteps; ++i) {
    const double frac =
        static_cast<double>(i) / static_cast<double>(n_timesteps);
    span[static_cast<size_t>(i)] =
        static_cast<float>(1.0 - std::cos(frac * 0.5 * M_PI));
  }
  return span;
}

PatchEncoder::PatchEncoder(const omni_common::Checkpoint &checkpoint,
                           SidePathConfig config, std::string prefix)
    : checkpoint_(checkpoint), config_([&] {
        config.Validate();
        return config;
      }()),
      prefix_(std::move(prefix)),
      input_dtype_(config_.redae_dim != config_.patch_encoder_hidden_size
                       ? LinearInputDtype(checkpoint_, Name("in_proj"))
                       : checkpoint_.Weight(Name("cls_tok")).dtype()),
      has_in_proj_(config_.redae_dim != config_.patch_encoder_hidden_size) {
  const int hidden = config_.patch_encoder_hidden_size;
  const int intermediate = hidden * config_.patch_encoder_mlp_ratio;
  checkpoint_.RequireShape(Name("cls_tok"), {1, 1, hidden});
  if (has_in_proj_) {
    RequireLinearShape(checkpoint_, Name("in_proj"), hidden, config_.redae_dim,
                       true);
  } else {
  }
  for (int block = 0; block < config_.patch_encoder_depth; ++block) {
    const std::string block_prefix = Name("blocks." + std::to_string(block));
    checkpoint_.RequireShape(block_prefix + ".norm1.weight", {hidden});
    ValidateAttentionWeights(checkpoint_, block_prefix + ".attn", hidden);
    checkpoint_.RequireShape(block_prefix + ".norm2.weight", {hidden});
    ValidateFeedForwardWeights(checkpoint_, block_prefix + ".mlp", hidden,
                               intermediate);
  }
  checkpoint_.RequireShape(Name("out_proj.norm_final.weight"), {hidden});
  RequireLinearShape(checkpoint_, Name("out_proj.linear"), config_.hidden_size,
                     hidden, true);
}

std::string PatchEncoder::Name(const std::string &suffix) const {
  return JoinPrefix(prefix_, suffix);
}

mx::array PatchEncoder::Block(const mx::array &x, int block_index) const {
  const std::string block_prefix =
      Name("blocks." + std::to_string(block_index));
  const mx::array normed_attn =
      checkpoint_.RmsNorm(x, block_prefix + ".norm1", kNormEps);
  mx::array hidden =
      mx::add(x, BidirectionalAttention(checkpoint_, normed_attn,
                                        block_prefix + ".attn",
                                        config_.patch_encoder_num_heads));
  const mx::array normed_mlp =
      checkpoint_.RmsNorm(hidden, block_prefix + ".norm2", kNormEps);
  return mx::add(hidden,
                 FeedForward(checkpoint_, normed_mlp, block_prefix + ".mlp"));
}

mx::array PatchEncoder::Encode(const mx::array &latents) const {
  if (latents.ndim() != 3) {
    throw std::invalid_argument(
        "PatchEncoder::Encode expects rank-3 [batch, length, redae_dim] input");
  } else if (latents.shape(0) <= 0 || latents.shape(1) <= 0 ||
             latents.shape(1) % config_.patch_size != 0 ||
             latents.shape(2) != config_.redae_dim) {
    throw std::invalid_argument(
        "PatchEncoder::Encode input shape is incompatible with config");
  } else {
  }
  const int batch = latents.shape(0);
  const int patches_per_row = latents.shape(1) / config_.patch_size;
  const int total_patches = batch * patches_per_row;
  const int hidden_size = config_.patch_encoder_hidden_size;

  mx::array hidden = mx::astype(latents, input_dtype_);
  if (has_in_proj_) {
    hidden = checkpoint_.Linear(hidden, Name("in_proj"));
  } else {
  }
  hidden =
      mx::reshape(hidden, {total_patches, config_.patch_size, hidden_size});
  const mx::array cls_tok = mx::broadcast_to(
      mx::astype(checkpoint_.Weight(Name("cls_tok")), hidden.dtype()),
      {total_patches, 1, hidden_size});
  hidden = mx::concatenate({cls_tok, hidden}, 1);

  for (int block = 0; block < config_.patch_encoder_depth; ++block) {
    hidden = Block(hidden, block);
  }
  // Pointwise out_proj only needs position 0 (the prepended CLS token).
  const mx::array cls_hidden =
      mx::slice(hidden, {0, 0, 0}, {total_patches, 1, hidden_size});
  const mx::array projected = checkpoint_.Linear(
      checkpoint_.RmsNorm(cls_hidden, Name("out_proj.norm_final"), kNormEps),
      Name("out_proj.linear"));
  return mx::reshape(projected, {batch, patches_per_row, config_.hidden_size});
}

DiT::DiT(const omni_common::Checkpoint &checkpoint, SidePathConfig config,
         std::string prefix)
    : checkpoint_(checkpoint), config_([&] {
        config.Validate();
        return config;
      }()),
      prefix_(std::move(prefix)),
      input_dtype_(LinearInputDtype(checkpoint_, Name("in_proj"))),
      sin_frequencies_(SinusFrequencies(config_.dit_time_freq_dim)) {
  const int hidden = config_.dit_hidden_size;
  const int intermediate = hidden * config_.dit_mlp_ratio;
  const int kernel = config_.dit_conv_kernel_size;

  RequireLinearShape(checkpoint_, Name("in_proj"), hidden,
                     config_.dit_in_channels, true);
  RequireLinearShape(checkpoint_, Name("t_embedder.time_mlp.0"), hidden,
                     config_.dit_time_freq_dim, true);
  RequireLinearShape(checkpoint_, Name("t_embedder.time_mlp.2"), hidden, hidden,
                     true);

  for (int block = 0; block < config_.dit_depth; ++block) {
    const std::string block_prefix = Name("blocks." + std::to_string(block));
    checkpoint_.RequireShape(block_prefix + ".norm1.weight", {hidden});
    ValidateAttentionWeights(checkpoint_, block_prefix + ".attn", hidden);
    checkpoint_.RequireShape(block_prefix + ".norm2.weight", {hidden});
    RequireLinearShape(checkpoint_, block_prefix + ".conv.block.0", hidden,
                       kernel * hidden, true);
    RequireLinearShape(checkpoint_, block_prefix + ".conv.block.2", hidden,
                       kernel * hidden, true);
    checkpoint_.RequireShape(block_prefix + ".norm3.weight", {hidden});
    ValidateFeedForwardWeights(checkpoint_, block_prefix + ".mlp", hidden,
                               intermediate);
    RequireLinearShape(checkpoint_, block_prefix + ".adaLN_modulation.1",
                       9 * hidden, hidden, true);
  }
  RequireLinearShape(checkpoint_, Name("final_layer.adaLN_modulation.1"),
                     2 * hidden, hidden, true);
  RequireLinearShape(checkpoint_, Name("final_layer.linear"), config_.redae_dim,
                     hidden, true);
  mx::async_eval(sin_frequencies_);

  // Compile the single-step Euler integration graphs so all elementwise
  // modulation, gating, CFG, and unfold ops fuse across repeated Euler steps.
  compiled_cfg_step_ = mx::compile(
      [this](const std::vector<mx::array> &inputs) -> std::vector<mx::array> {
        return {EulerStepImpl(inputs[1], inputs[0], inputs[2], inputs[3],
                              inputs[4], inputs[5], inputs[6], inputs[7])};
      });
  compiled_nocfg_step_ = mx::compile(
      [this](const std::vector<mx::array> &inputs) -> std::vector<mx::array> {
        return {EulerStepImpl(inputs[1], inputs[0], inputs[2], inputs[2],
                              inputs[3], inputs[4], inputs[5], std::nullopt)};
      });
}

std::string DiT::Name(const std::string &suffix) const {
  return JoinPrefix(prefix_, suffix);
}

mx::array DiT::TimestepEmbedding(const mx::array &timesteps) const {
  const mx::array flat_t =
      mx::reshape(mx::astype(timesteps, mx::float32), {-1});
  const mx::array angles = mx::multiply(
      mx::expand_dims(
          mx::multiply(flat_t, mx::array(kTimestepScale, mx::float32)), 1),
      mx::expand_dims(sin_frequencies_, 0));
  const mx::array sinusoidal = mx::astype(
      mx::concatenate({mx::sin(angles), mx::cos(angles)}, -1), input_dtype_);
  return checkpoint_.Linear(omni_common::Silu(checkpoint_.Linear(
                                sinusoidal, Name("t_embedder.time_mlp.0"))),
                            Name("t_embedder.time_mlp.2"));
}

mx::array DiT::Block(const mx::array &x, const mx::array &modulation,
                     int block_index) const {
  const std::string block_prefix =
      Name("blocks." + std::to_string(block_index));
  const int kernel = config_.dit_conv_kernel_size;

  // Match dit.py's 9-way AdaLN split: attention (0..2), MLP (3..5), conv
  // (6..8), while executing attention -> conv -> MLP.
  const std::vector<mx::array> parts = mx::split(modulation, 9, -1);
  const mx::array &attn_shift = parts[0];
  const mx::array &attn_scale = parts[1];
  const mx::array &attn_gate = parts[2];
  const mx::array &mlp_shift = parts[3];
  const mx::array &mlp_scale = parts[4];
  const mx::array &mlp_gate = parts[5];
  const mx::array &conv_shift = parts[6];
  const mx::array &conv_scale = parts[7];
  const mx::array &conv_gate = parts[8];

  const mx::array attn_in =
      Modulate(checkpoint_.RmsNorm(x, block_prefix + ".norm1", kNormEps),
               attn_shift, attn_scale);
  mx::array hidden =
      mx::add(x, mx::multiply(attn_gate,
                              BidirectionalAttention(checkpoint_, attn_in,
                                                     block_prefix + ".attn",
                                                     config_.dit_num_heads)));

  const mx::array conv_in =
      Modulate(checkpoint_.RmsNorm(hidden, block_prefix + ".norm2", kNormEps),
               conv_shift, conv_scale);
  const mx::array conv_mid = omni_common::Mish(checkpoint_.Linear(
      Unfold1d(conv_in, kernel), block_prefix + ".conv.block.0"));
  const mx::array conv_out = checkpoint_.Linear(Unfold1d(conv_mid, kernel),
                                                block_prefix + ".conv.block.2");
  hidden = mx::add(hidden, mx::multiply(conv_gate, conv_out));

  const mx::array mlp_in =
      Modulate(checkpoint_.RmsNorm(hidden, block_prefix + ".norm3", kNormEps),
               mlp_shift, mlp_scale);
  const mx::array mlp_out =
      FeedForward(checkpoint_, mlp_in, block_prefix + ".mlp");
  return mx::add(hidden, mx::multiply(mlp_gate, mlp_out));
}

mx::array DiT::FinalLayer(const mx::array &x,
                          const mx::array &modulation) const {
  const std::vector<mx::array> parts = mx::split(modulation, 2, -1);
  const mx::array &shift = parts[0];
  const mx::array &scale = parts[1];
  mx::array normalized =
      shift.shape(0) == 1
          ? omni_common::ModulatedLayerNorm(x, shift, scale, kNormEps)
          : Modulate(
                mx::fast::layer_norm(x, std::nullopt, std::nullopt, kNormEps),
                shift, scale);
  return checkpoint_.Linear(normalized, Name("final_layer.linear"));
}

mx::array
DiT::ForwardWithModulations(const mx::array &x,
                            const std::vector<mx::array> &block_modulations,
                            const mx::array &final_modulation) const {
  mx::array hidden =
      checkpoint_.Linear(mx::astype(x, input_dtype_), Name("in_proj"));
  for (int block = 0; block < config_.dit_depth; ++block) {
    hidden =
        Block(hidden, block_modulations[static_cast<size_t>(block)], block);
  }
  return FinalLayer(hidden, final_modulation);
}

mx::array DiT::Forward(const mx::array &x, const mx::array &timesteps) const {
  if (x.ndim() != 3 || x.shape(0) <= 0 || x.shape(1) <= 0 ||
      x.shape(2) != config_.dit_in_channels) {
    throw std::invalid_argument(
        "DiT::Forward expects [batch, length, dit_in_channels] input");
  } else {
  }
  const mx::array flat_t = mx::reshape(timesteps, {-1});
  if (flat_t.shape(0) != 1 && flat_t.shape(0) != x.shape(0)) {
    throw std::invalid_argument(
        "DiT::Forward timestep count must be 1 or match batch size");
  } else {
  }
  const mx::array activated = omni_common::Silu(TimestepEmbedding(flat_t));
  std::vector<mx::array> block_modulations;
  block_modulations.reserve(static_cast<size_t>(config_.dit_depth));
  for (int block = 0; block < config_.dit_depth; ++block) {
    const std::string mod_prefix =
        Name("blocks." + std::to_string(block) + ".adaLN_modulation.1");
    block_modulations.push_back(
        mx::expand_dims(checkpoint_.Linear(activated, mod_prefix), 1));
  }
  const mx::array final_modulation = mx::expand_dims(
      checkpoint_.Linear(activated, Name("final_layer.adaLN_modulation.1")), 1);
  return ForwardWithModulations(x, block_modulations, final_modulation);
}

FlowSchedule DiT::PrecomputeSchedule(int n_timesteps) const {
  FlowSchedule schedule{CosineTimestepSpan(n_timesteps),
                        {},
                        mx::zeros({0}, input_dtype_),
                        mx::zeros({0}, input_dtype_)};
  const mx::array step_times(schedule.t_span.data(), {n_timesteps},
                             mx::float32);
  const mx::array activated = omni_common::Silu(TimestepEmbedding(step_times));
  schedule.block_modulations.reserve(static_cast<size_t>(config_.dit_depth));
  for (int block = 0; block < config_.dit_depth; ++block) {
    const std::string mod_prefix =
        Name("blocks." + std::to_string(block) + ".adaLN_modulation.1");
    schedule.block_modulations.push_back(
        checkpoint_.Linear(activated, mod_prefix));
  }
  schedule.stacked_block_modulations =
      mx::expand_dims(mx::stack(schedule.block_modulations, 1), 2);
  schedule.final_modulation =
      checkpoint_.Linear(activated, Name("final_layer.adaLN_modulation.1"));
  mx::async_eval(
      {schedule.stacked_block_modulations, schedule.final_modulation});
  return schedule;
}

mx::array
DiT::EulerStepImpl(const std::optional<mx::array> &history_fp32,
                   const mx::array &patch_state, const mx::array &cond_fp32,
                   const mx::array &zero_cond, const mx::array &step_block_mods,
                   const mx::array &step_final_mod, const mx::array &dt,
                   const std::optional<mx::array> &cfg_scale) const {
  const int batch = patch_state.shape(0);
  const int history_len = history_fp32.has_value() ? history_fp32->shape(1) : 0;
  const int total_len = history_len + config_.patch_size;
  const mx::array flow_state =
      history_fp32.has_value()
          ? mx::concatenate({*history_fp32, patch_state}, 1)
          : patch_state;
  const mx::array cond_in = mx::concatenate({flow_state, cond_fp32}, 2);
  const mx::array dit_in =
      cfg_scale.has_value()
          ? mx::concatenate(
                {cond_in, mx::concatenate({flow_state, zero_cond}, 2)}, 0)
          : cond_in;

  const std::vector<mx::array> step_blocks =
      mx::split(step_block_mods, config_.dit_depth, 0);
  const mx::array velocity = mx::astype(
      ForwardWithModulations(dit_in, step_blocks, step_final_mod), mx::float32);
  mx::array guided_velocity = velocity;
  if (cfg_scale.has_value()) {
    const std::vector<mx::array> halves = mx::split(velocity, 2, 0);
    guided_velocity = mx::subtract(
        mx::multiply(mx::add(mx::array(1.0f, mx::float32), *cfg_scale),
                     halves[0]),
        mx::multiply(*cfg_scale, halves[1]));
  } else {
  }
  const mx::array tail_velocity =
      mx::slice(guided_velocity, {0, history_len, 0},
                {batch, total_len, config_.redae_dim});
  return mx::add(patch_state, mx::multiply(dt, tail_velocity));
}

mx::array DiT::SamplePatch(const std::optional<mx::array> &history_latents,
                           const mx::array &initial_noise,
                           const mx::array &conditioning,
                           const FlowSchedule &schedule,
                           float guidance_scale) const {
  if (schedule.steps() <= 0 ||
      static_cast<int>(schedule.block_modulations.size()) !=
          config_.dit_depth) {
    throw std::invalid_argument(
        "DiT::SamplePatch requires a valid precomputed FlowSchedule");
  } else if (initial_noise.ndim() != 3 || initial_noise.shape(0) <= 0 ||
             initial_noise.shape(1) != config_.patch_size ||
             initial_noise.shape(2) != config_.redae_dim) {
    throw std::invalid_argument(
        "DiT::SamplePatch initial_noise must be [batch, patch_size, "
        "redae_dim]");
  } else {
  }
  const int batch = initial_noise.shape(0);
  int history_len = 0;
  std::optional<mx::array> history_fp32;
  if (history_latents.has_value() && history_latents->shape(1) > 0) {
    if (history_latents->ndim() != 3 || history_latents->shape(0) != batch ||
        history_latents->shape(2) != config_.redae_dim) {
      throw std::invalid_argument(
          "DiT::SamplePatch history_latents shape mismatch");
    } else {
    }
    history_len = history_latents->shape(1);
    history_fp32 = mx::astype(*history_latents, mx::float32);
  } else {
  }
  const int total_len = history_len + config_.patch_size;
  if (conditioning.ndim() != 3 || conditioning.shape(0) != batch ||
      conditioning.shape(1) != total_len ||
      conditioning.shape(2) != config_.ConditioningDim()) {
    throw std::invalid_argument(
        "DiT::SamplePatch conditioning must be [batch, history_len + "
        "patch_size, dit_in_channels - redae_dim]");
  } else {
  }

  const mx::array cond_fp32 = mx::astype(conditioning, mx::float32);
  const mx::array zero_cond = mx::zeros_like(cond_fp32);
  mx::array patch_state = mx::astype(initial_noise, mx::float32);
  const bool use_cfg = guidance_scale != 0.0f;
  const mx::array cfg_arr(guidance_scale, mx::float32);
  const int mod_width = 9 * config_.dit_hidden_size;
  const int final_width = schedule.final_modulation.shape(1);

  for (int step = 0; step < schedule.steps(); ++step) {
    const float dt = schedule.t_span[static_cast<size_t>(step + 1)] -
                     schedule.t_span[static_cast<size_t>(step)];
    const mx::array dt_arr(dt, mx::float32);
    const mx::array step_block_mods = mx::reshape(
        mx::slice(schedule.stacked_block_modulations, {step, 0, 0, 0},
                  {step + 1, config_.dit_depth, 1, mod_width}),
        {config_.dit_depth, 1, mod_width});
    const mx::array step_final_mod =
        mx::reshape(mx::slice(schedule.final_modulation, {step, 0},
                              {step + 1, final_width}),
                    {1, 1, final_width});

    if (history_fp32.has_value()) {
      if (use_cfg) {
        patch_state = compiled_cfg_step_({patch_state, *history_fp32, cond_fp32,
                                          zero_cond, step_block_mods,
                                          step_final_mod, dt_arr, cfg_arr})[0];
      } else {
        patch_state =
            compiled_nocfg_step_({patch_state, *history_fp32, cond_fp32,
                                  step_block_mods, step_final_mod, dt_arr})[0];
      }
    } else {
      patch_state = EulerStepImpl(
          std::nullopt, patch_state, cond_fp32, zero_cond, step_block_mods,
          step_final_mod, dt_arr,
          use_cfg ? std::optional<mx::array>(cfg_arr) : std::nullopt);
    }
    mx::async_eval(patch_state);
  }
  return patch_state;
}

mx::array DiT::SamplePatch(const std::optional<mx::array> &history_latents,
                           const mx::array &initial_noise,
                           const mx::array &conditioning, int n_timesteps,
                           float guidance_scale) const {
  const FlowSchedule schedule = PrecomputeSchedule(n_timesteps);
  return SamplePatch(history_latents, initial_noise, conditioning, schedule,
                     guidance_scale);
}

SidePathHeads::SidePathHeads(const omni_common::Checkpoint &checkpoint,
                             SidePathConfig config)
    : checkpoint_(checkpoint), config_([&] {
        config.Validate();
        return config;
      }()),
      dit_head_dtype_(LinearInputDtype(checkpoint_, "dit_head")),
      stop_head_dtype_(LinearInputDtype(checkpoint_, "stop_head")) {
  RequireLinearShape(checkpoint_, "dit_head", config_.dit_hidden_size,
                     config_.hidden_size, true);
  RequireLinearShape(checkpoint_, "stop_head", 1, config_.hidden_size, true);
  if (config_.spk_in_dim.has_value()) {
    const int spk_dim = *config_.spk_in_dim;
    RequireLinearShape(checkpoint_, "spk_proj_llm", config_.hidden_size,
                       spk_dim, true);
    RequireLinearShape(checkpoint_, "spk_proj_dit", spk_dim, spk_dim, true);
    spk_llm_dtype_ = LinearInputDtype(checkpoint_, "spk_proj_llm");
    spk_dit_dtype_ = LinearInputDtype(checkpoint_, "spk_proj_dit");
  } else {
  }
}

mx::array SidePathHeads::ProjectDitConditioning(
    const mx::array &backbone_window,
    const std::optional<mx::array> &speaker_dit_embedding) const {
  if (backbone_window.ndim() != 3 || backbone_window.shape(0) <= 0 ||
      backbone_window.shape(1) <= 0 ||
      backbone_window.shape(2) != config_.hidden_size) {
    throw std::invalid_argument(
        "ProjectDitConditioning expects [batch, window, hidden_size] input");
  } else {
  }
  const mx::array projected =
      mx::astype(checkpoint_.Linear(
                     mx::astype(backbone_window, dit_head_dtype_), "dit_head"),
                 mx::float32);
  const mx::array repeated = mx::repeat(projected, config_.patch_size, 1);
  if (config_.spk_in_dim.has_value()) {
    if (!speaker_dit_embedding.has_value()) {
      throw std::invalid_argument(
          "ProjectDitConditioning requires speaker_dit_embedding when "
          "spk_in_dim is configured");
    } else if (speaker_dit_embedding->ndim() != 2 ||
               speaker_dit_embedding->shape(0) != repeated.shape(0) ||
               speaker_dit_embedding->shape(1) != *config_.spk_in_dim) {
      throw std::invalid_argument(
          "speaker_dit_embedding must be [batch, spk_in_dim]");
    } else {
    }
    const mx::array speaker_expanded = mx::broadcast_to(
        mx::expand_dims(mx::astype(*speaker_dit_embedding, mx::float32), 1),
        {repeated.shape(0), repeated.shape(1), *config_.spk_in_dim});
    return mx::concatenate({repeated, speaker_expanded}, -1);
  } else if (speaker_dit_embedding.has_value()) {
    throw std::invalid_argument(
        "speaker_dit_embedding was provided for a model without spk_in_dim");
  } else {
    return repeated;
  }
}

mx::array
SidePathHeads::ProjectSpeakerForLlm(const mx::array &speaker_embedding) const {
  if (!config_.spk_in_dim.has_value() || !spk_llm_dtype_.has_value()) {
    throw std::runtime_error("checkpoint has no spk_proj_llm");
  } else if (speaker_embedding.ndim() != 2 ||
             speaker_embedding.shape(1) != *config_.spk_in_dim) {
    throw std::invalid_argument(
        "ProjectSpeakerForLlm expects [batch, spk_in_dim] input");
  } else {
  }
  return checkpoint_.Linear(mx::astype(speaker_embedding, *spk_llm_dtype_),
                            "spk_proj_llm");
}

mx::array
SidePathHeads::ProjectSpeakerForDit(const mx::array &speaker_embedding) const {
  if (!config_.spk_in_dim.has_value() || !spk_dit_dtype_.has_value()) {
    throw std::runtime_error("checkpoint has no spk_proj_dit");
  } else if (speaker_embedding.ndim() != 2 ||
             speaker_embedding.shape(1) != *config_.spk_in_dim) {
    throw std::invalid_argument(
        "ProjectSpeakerForDit expects [batch, spk_in_dim] input");
  } else {
  }
  return mx::astype(
      checkpoint_.Linear(mx::astype(speaker_embedding, *spk_dit_dtype_),
                         "spk_proj_dit"),
      mx::float32);
}

float SidePathHeads::StopProbability(const mx::array &last_hidden) const {
  if ((last_hidden.ndim() != 2 && last_hidden.ndim() != 3) ||
      last_hidden.shape(-1) != config_.hidden_size) {
    throw std::invalid_argument(
        "StopProbability expects [..., hidden_size] input");
  } else {
  }
  const mx::array flat = mx::reshape(mx::astype(last_hidden, stop_head_dtype_),
                                     {-1, config_.hidden_size});
  const mx::array last_row = mx::slice(flat, {flat.shape(0) - 1, 0},
                                       {flat.shape(0), config_.hidden_size});
  const mx::array prob = mx::sigmoid(
      mx::astype(checkpoint_.Linear(last_row, "stop_head"), mx::float32));
  mx::eval(prob);
  return prob.item<float>();
}

bool SidePathHeads::ShouldStop(const mx::array &last_hidden, int patch_count,
                               int min_patches, int max_patches,
                               float stop_threshold) const {
  if (patch_count >= max_patches) {
    return true;
  } else if (patch_count < min_patches) {
    return false;
  } else {
    return StopProbability(last_hidden) >= stop_threshold;
  }
}

} // namespace firered_tts3
