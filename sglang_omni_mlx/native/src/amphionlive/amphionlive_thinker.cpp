// SPDX-License-Identifier: Apache-2.0
#include "amphionlive/amphionlive_thinker.h"
#include "amphionlive/amphionlive_kernels.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace amphionlive {

namespace mx = mlx::core;

namespace {

std::vector<mx::array>
PreciseSwigluGraph(const std::vector<mx::array> &inputs) {
  const mx::array gate = mx::astype(inputs[1], mx::float32);
  const mx::array activated = mx::multiply(gate, mx::sigmoid(gate));
  return {
      mx::astype(mx::multiply(activated, mx::astype(inputs[2], mx::float32)),
                 inputs[0].dtype())};
}

mx::array PreciseSwiglu(const mx::array &ref, const mx::array &gate,
                        const mx::array &normed, bool compile) {
  if (compile) {
    static const auto compiled = mx::compile(PreciseSwigluGraph, true);
    return compiled({ref, gate, normed})[0];
  }
  return PreciseSwigluGraph({ref, gate, normed})[0];
}

std::vector<mx::array> DecayGraph(const std::vector<mx::array> &inputs) {
  const mx::array &a_log = inputs[0];
  const mx::array shifted = mx::add(mx::astype(inputs[1], mx::float32),
                                    mx::astype(inputs[2], mx::float32));
  const mx::array softplus =
      mx::logaddexp(shifted, mx::array(0.0f, mx::float32));
  return {mx::exp(mx::multiply(
      mx::negative(mx::exp(mx::astype(a_log, mx::float32))), softplus))};
}

mx::array ComputeDecay(const mx::array &a_log, const mx::array &a,
                       const mx::array &dt_bias, bool compile) {
  if (compile) {
    static const auto compiled = mx::compile(DecayGraph, true);
    return compiled({a_log, a, dt_bias})[0];
  }
  return DecayGraph({a_log, a, dt_bias})[0];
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

bool IsHeadOrExtraFile(const std::string &filename) {
  return filename == "heads.safetensors" ||
         filename == "audio_proj.safetensors" ||
         filename == "duplex_heads.safetensors";
}

bool ShouldSkipBackboneWeight(const std::string &name) {
  return name.starts_with("audio_proj.") ||
         name.starts_with("audio_yield_head.") ||
         name.starts_with("control_embedding.") ||
         name.starts_with("control_head.") || name.starts_with("fusion.") ||
         name.starts_with("mtp.") || name.starts_with("visual.");
}

struct LoadedBackbone {
  omni_common::Checkpoint checkpoint;
  bool has_separate_lm_head = false;
  bool has_output_projection = false;
  bool norm_gain_pre_added = false;
  bool fused_qkv = false;
  bool fused_gdn = false;
  bool fused_mlp = false;
};

LoadedBackbone LoadThinkerBackbone(const AmphionLiveConfig &cfg,
                                   const RuntimeOptions &options) {
  const auto model_cfg_json =
      omni_common::ReadJson(cfg.thinker_dir / "config.json");
  const bool is_prequantized = model_cfg_json.contains("quantization") &&
                               !model_cfg_json.at("quantization").is_null();

  // Gather backbone safetensors shards (excluding heads / audio_proj files).
  std::vector<std::filesystem::path> shard_files;
  for (const auto &entry :
       std::filesystem::directory_iterator(cfg.thinker_dir)) {
    if (entry.path().extension() == ".safetensors" &&
        !IsHeadOrExtraFile(entry.path().filename().string())) {
      shard_files.push_back(entry.path());
    }
  }
  if (shard_files.empty()) {
    throw std::runtime_error("No backbone .safetensors files in " +
                             cfg.thinker_dir.string());
  }
  std::sort(shard_files.begin(), shard_files.end());

  const bool is_hybrid = cfg.backbone.is_hybrid();
  const bool want_quant =
      !is_prequantized && (options.mlp_bits > 0 || options.attn_bits > 0 ||
                           options.lm_head_bits > 0);
  const bool can_fuse = options.fuse_projections && !is_prequantized;
  const bool can_fuse_prequant = options.fuse_projections && is_prequantized;
  // Auto-detect whether Qwen3.5 RMSNorm weights already have +1.0 baked in
  // (mlx-lm converted checkpoints like AmphionLive-1.0-9B-MLX-4bit bake +1.0,
  // so input_layernorm mean is ~1.0; raw HF checkpoints have mean ~0.0).
  bool pre_add_gain = is_hybrid && options.pre_add_norm_gain;
  bool norms_already_shifted = false;

  omni_common::WeightMap weights;
  nlohmann::json quant_layers = nlohmann::json::object();
  int largest_bits = 0;

  auto quantize_and_store = [&](const std::string &prefix, const mx::array &w,
                                int bits) {
    if (bits > 0 && w.ndim() == 2 && mx::issubdtype(w.dtype(), mx::floating) &&
        w.shape(1) % options.group_size == 0) {
      const auto parts = mx::quantize(w, options.group_size, bits);
      mx::async_eval(parts);
      weights.insert_or_assign(prefix + ".weight", parts[0]);
      weights.insert_or_assign(prefix + ".scales", parts[1]);
      weights.insert_or_assign(prefix + ".biases", parts[2]);
      quant_layers[prefix] = {{"group_size", options.group_size},
                              {"bits", bits}};
      largest_bits = std::max(largest_bits, bits);
    } else {
      mx::async_eval(w);
      weights.insert_or_assign(prefix + ".weight", w);
    }
  };

  auto bits_for_weight = [&](const std::string &name) -> int {
    if (!want_quant) {
      return 0;
    }
    if (name == "lm_head.weight") {
      return options.lm_head_bits;
    }
    if (name.find(".mlp.") != std::string::npos) {
      return options.mlp_bits;
    }
    if (name.find(".self_attn.") != std::string::npos ||
        name.find(".linear_attn.") != std::string::npos) {
      return options.attn_bits;
    }
    return 0;
  };

  // Load shard by shard; if fusing is disabled, quantize immediately per shard
  // so peak RAM during loading stays tiny (critical for 9B BF16 on 32 GB Mac!).
  omni_common::WeightMap pending_fuse;
  for (const auto &shard : shard_files) {
    auto [loaded, meta] = mx::load_safetensors(shard.string());
    for (auto &[raw_name, arr] : loaded) {
      if (ShouldSkipBackboneWeight(raw_name)) {
        continue;
      }
      std::string name = raw_name;
      if (name.starts_with("language_model.")) {
        name = name.substr(std::string("language_model.").size());
      } else if (is_hybrid && name.starts_with("model.language_model.")) {
        name =
            "model." + name.substr(std::string("model.language_model.").size());
      }
      if (is_hybrid && name.ends_with(".linear_attn.conv1d.weight") &&
          arr.ndim() == 3 && arr.shape(1) == 1 && arr.shape(2) > 1) {
        // PyTorch [out, 1, kernel] -> MLX [out, kernel, 1]
        // (MLX-LM pre-converted checkpoints already have [out, kernel, 1]!)
        arr = mx::contiguous(mx::transpose(arr, {0, 2, 1}));
      }
      // Defer Qwen3.5 +1.0 norm shift until after shard loop so we can
      // auto-detect whether mlx-lm already baked +1.0 into the checkpoint!

      // Hold weights that will be concatenated for projection fusion
      if (can_fuse && name.ends_with(".weight") &&
          (name.ends_with(".mlp.gate_proj.weight") ||
           name.ends_with(".mlp.up_proj.weight") ||
           name.ends_with(".self_attn.q_proj.weight") ||
           name.ends_with(".self_attn.k_proj.weight") ||
           name.ends_with(".self_attn.v_proj.weight") ||
           name.ends_with(".linear_attn.in_proj_qkv.weight") ||
           name.ends_with(".linear_attn.in_proj_z.weight") ||
           name.ends_with(".linear_attn.in_proj_b.weight") ||
           name.ends_with(".linear_attn.in_proj_a.weight"))) {
        pending_fuse.insert_or_assign(name, arr);
        continue;
      }

      if (name.ends_with(".weight")) {
        const int bits = bits_for_weight(name);
        if (bits > 0) {
          const std::string prefix = name.substr(0, name.size() - 7);
          quantize_and_store(prefix, arr, bits);
          continue;
        }
      }
      mx::async_eval(arr);
      weights.insert_or_assign(name, arr);
    }

    // Flush any complete fuse groups as soon as their partner weights arrive,
    // keeping peak RAM minimal across shards!
    if (can_fuse && !pending_fuse.empty()) {
      for (int layer = 0; layer < cfg.backbone.num_hidden_layers; ++layer) {
        const std::string lp = "model.layers." + std::to_string(layer);
        // 1) Fuse MLP gate_proj + up_proj -> gate_up_proj
        {
          const std::string gp = lp + ".mlp.gate_proj.weight";
          const std::string up = lp + ".mlp.up_proj.weight";
          if (pending_fuse.count(gp) && pending_fuse.count(up)) {
            mx::array merged =
                mx::concatenate({pending_fuse.at(gp), pending_fuse.at(up)}, 0);
            pending_fuse.erase(gp);
            pending_fuse.erase(up);
            quantize_and_store(lp + ".mlp.gate_up_proj", merged,
                               options.mlp_bits);
          }
        }
        // 2) Fuse Full-Attn q_proj + k_proj + v_proj -> qkv_proj
        {
          const std::string qp = lp + ".self_attn.q_proj.weight";
          const std::string kp = lp + ".self_attn.k_proj.weight";
          const std::string vp = lp + ".self_attn.v_proj.weight";
          if (pending_fuse.count(qp) && pending_fuse.count(kp) &&
              pending_fuse.count(vp)) {
            mx::array merged = mx::concatenate(
                {pending_fuse.at(qp), pending_fuse.at(kp), pending_fuse.at(vp)},
                0);
            pending_fuse.erase(qp);
            pending_fuse.erase(kp);
            pending_fuse.erase(vp);
            quantize_and_store(lp + ".self_attn.qkv_proj", merged,
                               options.attn_bits);
          }
        }
        // 3) Fuse GDN in_proj_qkv + in_proj_z + in_proj_b + in_proj_a
        {
          const std::string p1 = lp + ".linear_attn.in_proj_qkv.weight";
          const std::string p2 = lp + ".linear_attn.in_proj_z.weight";
          const std::string p3 = lp + ".linear_attn.in_proj_b.weight";
          const std::string p4 = lp + ".linear_attn.in_proj_a.weight";
          if (pending_fuse.count(p1) && pending_fuse.count(p2) &&
              pending_fuse.count(p3) && pending_fuse.count(p4)) {
            mx::array merged =
                mx::concatenate({pending_fuse.at(p1), pending_fuse.at(p2),
                                 pending_fuse.at(p3), pending_fuse.at(p4)},
                                0);
            pending_fuse.erase(p1);
            pending_fuse.erase(p2);
            pending_fuse.erase(p3);
            pending_fuse.erase(p4);
            quantize_and_store(lp + ".linear_attn.in_proj_all", merged,
                               options.attn_bits);
          }
        }
      }
    }
  }

  // Put back any unfused leftovers cleanly
  for (auto &[name, arr] : pending_fuse) {
    if (name.ends_with(".weight")) {
      const int bits = bits_for_weight(name);
      if (bits > 0) {
        quantize_and_store(name.substr(0, name.size() - 7), arr, bits);
        continue;
      }
    }
    mx::async_eval(arr);
    weights.insert_or_assign(name, arr);
  }
  pending_fuse.clear();

  // Auto-detect Qwen3.5 RMSNorm +1.0 offset & pre-shift if needed!
  if (is_hybrid && weights.count("model.layers.0.input_layernorm.weight")) {
    const mx::array m = mx::mean(mx::astype(
        weights.at("model.layers.0.input_layernorm.weight"), mx::float32));
    mx::eval(m);
    norms_already_shifted = (m.item<float>() > 0.5f);
    if (norms_already_shifted) {
      pre_add_gain = true; // weights already equal (w + 1.0)!
    } else if (pre_add_gain) {
      std::vector<mx::array> norm_evals;
      for (auto &[name, arr] : weights) {
        if (name == "model.norm.weight" ||
            name.ends_with(".input_layernorm.weight") ||
            name.ends_with(".post_attention_layernorm.weight") ||
            name.ends_with(".self_attn.q_norm.weight") ||
            name.ends_with(".self_attn.k_norm.weight")) {
          arr = mx::astype(mx::add(mx::astype(arr, mx::float32),
                                   mx::array(1.0f, mx::float32)),
                           arr.dtype());
          norm_evals.push_back(arr);
        }
      }
      if (!norm_evals.empty()) {
        mx::eval(norm_evals);
      }
    }
  }

  // Bit-exact load-time fusion for pre-quantized MLX checkpoints (e.g. official
  // AmphionLive-1.0-{1.7B,9B}-MLX-4bit): concatenate (weight, scales, biases)
  // along axis 0 (N output dim) — zero dequantization, zero precision loss!
  if (can_fuse_prequant) {
    auto fuse_quant_group = [&](const std::vector<std::string> &srcs,
                                const std::string &dst) {
      for (const auto &s : srcs) {
        if (!weights.count(s + ".weight") || !weights.count(s + ".scales")) {
          return;
        }
      }
      const bool all_biases =
          std::all_of(srcs.begin(), srcs.end(), [&](const std::string &s) {
            return weights.count(s + ".biases") > 0;
          });
      std::vector<mx::array> ws, ss, bs;
      ws.reserve(srcs.size());
      ss.reserve(srcs.size());
      bs.reserve(srcs.size());
      for (const auto &s : srcs) {
        ws.push_back(weights.at(s + ".weight"));
        ss.push_back(weights.at(s + ".scales"));
        if (all_biases) {
          bs.push_back(weights.at(s + ".biases"));
        }
      }
      mx::array w_cat = mx::concatenate(ws, 0);
      mx::array s_cat = mx::concatenate(ss, 0);
      std::vector<mx::array> evals = {w_cat, s_cat};
      std::optional<mx::array> b_cat;
      if (all_biases) {
        b_cat = mx::concatenate(bs, 0);
        evals.push_back(*b_cat);
      }
      mx::eval(evals);
      for (const auto &s : srcs) {
        weights.erase(s + ".weight");
        weights.erase(s + ".scales");
        weights.erase(s + ".biases");
      }
      weights.insert_or_assign(dst + ".weight", std::move(w_cat));
      weights.insert_or_assign(dst + ".scales", std::move(s_cat));
      if (b_cat.has_value()) {
        weights.insert_or_assign(dst + ".biases", std::move(*b_cat));
      }
    };

    for (int layer = 0; layer < cfg.backbone.num_hidden_layers; ++layer) {
      const std::string lp = "model.layers." + std::to_string(layer);
      fuse_quant_group({lp + ".mlp.gate_proj", lp + ".mlp.up_proj"},
                       lp + ".mlp.gate_up_proj");
      fuse_quant_group({lp + ".self_attn.q_proj", lp + ".self_attn.k_proj",
                        lp + ".self_attn.v_proj"},
                       lp + ".self_attn.qkv_proj");
      fuse_quant_group(
          {lp + ".linear_attn.in_proj_qkv", lp + ".linear_attn.in_proj_z",
           lp + ".linear_attn.in_proj_b", lp + ".linear_attn.in_proj_a"},
          lp + ".linear_attn.in_proj_all");
    }
  }

  const bool has_separate_lm_head = weights.count("lm_head.weight") > 0;
  bool has_output_projection = false;
  // For tied embeddings (Qwen3 1.7B / 4B), create a separate quantized
  // output_projection copy if lm_head_bits > 0 while preserving lossless
  // embed_tokens lookup (per PR #4189).
  if (!has_separate_lm_head && !is_prequantized && options.lm_head_bits > 0 &&
      weights.count("model.embed_tokens.weight")) {
    quantize_and_store("output_projection",
                       weights.at("model.embed_tokens.weight"),
                       options.lm_head_bits);
    has_output_projection = true;
  }

  nlohmann::json final_cfg = model_cfg_json;
  if (!is_prequantized && largest_bits > 0) {
    quant_layers["group_size"] = options.group_size;
    quant_layers["bits"] = largest_bits;
    final_cfg["quantization"] = std::move(quant_layers);
  }

  bool fused_mlp = weights.count("model.layers.0.mlp.gate_up_proj.weight") > 0;
  bool fused_qkv = false;
  bool fused_gdn = false;
  for (int layer = 0; layer < cfg.backbone.num_hidden_layers; ++layer) {
    const std::string lp = "model.layers." + std::to_string(layer);
    if (weights.count(lp + ".self_attn.qkv_proj.weight")) {
      fused_qkv = true;
    }
    if (weights.count(lp + ".linear_attn.in_proj_all.weight")) {
      fused_gdn = true;
    }
  }

  return LoadedBackbone{omni_common::Checkpoint(std::move(weights), final_cfg),
                        has_separate_lm_head,
                        has_output_projection,
                        pre_add_gain,
                        fused_qkv,
                        fused_gdn,
                        fused_mlp};
}

} // namespace

ThinkerModel::ThinkerModel(const AmphionLiveConfig &config,
                           const RuntimeOptions &options)
    : config_(config), options_(options),
      checkpoint_(omni_common::WeightMap{}, nlohmann::json::object()) {
  LoadedBackbone loaded = LoadThinkerBackbone(config, options);
  checkpoint_ = std::move(loaded.checkpoint);
  has_separate_lm_head_ = loaded.has_separate_lm_head;
  has_output_projection_ = loaded.has_output_projection;
  norm_gain_pre_added_ = loaded.norm_gain_pre_added;
  fused_qkv_ = loaded.fused_qkv;
  fused_gdn_ = loaded.fused_gdn;
  fused_mlp_ = loaded.fused_mlp;

  // Infer activation dtype from embed_tokens (or scales if pre-quantized)
  if (checkpoint_.Has("model.embed_tokens.scales")) {
    dtype_ = checkpoint_.Weight("model.embed_tokens.scales").dtype();
  } else {
    dtype_ = checkpoint_.Weight("model.embed_tokens.weight").dtype();
  }
  rotary_dims_ = static_cast<int>(config_.backbone.head_dim *
                                  config_.backbone.partial_rotary_factor);
  is_linear_layer_.reserve(
      static_cast<size_t>(config_.backbone.num_hidden_layers));
  for (const std::string &kind : config_.backbone.layer_types) {
    is_linear_layer_.push_back(kind == "linear_attention");
  }

  // Pre-extract the 3 closed-slot control rows [pad, im_start, tool_open]
  // from lm_head / output_projection / embed_tokens (~6 KB vs 572 MB!).
  {
    const std::string lm_prefix =
        has_separate_lm_head_ ? "lm_head"
                              : (has_output_projection_ ? "output_projection"
                                                        : "model.embed_tokens");
    const mx::array ctrl_ids({config_.pad_token_id, config_.im_start_token_id,
                              config_.tool_open_token_id},
                             {3}, mx::int32);
    control_lm_w_ = mx::contiguous(
        mx::take(checkpoint_.Weight(lm_prefix + ".weight"), ctrl_ids, 0));
    std::vector<mx::array> evals = {*control_lm_w_};
    if (checkpoint_.Has(lm_prefix + ".scales")) {
      const auto &q = checkpoint_.Quantization(lm_prefix);
      control_lm_bits_ = q.bits;
      control_lm_gs_ = q.group_size;
      control_lm_mode_ = q.mode;
      control_lm_s_ = mx::contiguous(
          mx::take(checkpoint_.Weight(lm_prefix + ".scales"), ctrl_ids, 0));
      evals.push_back(*control_lm_s_);
      if (checkpoint_.Has(lm_prefix + ".biases")) {
        control_lm_b_ = mx::contiguous(
            mx::take(checkpoint_.Weight(lm_prefix + ".biases"), ctrl_ids, 0));
        evals.push_back(*control_lm_b_);
      }
    }
    mx::eval(evals);
  }
}

std::vector<ThinkerLayerCache> ThinkerModel::NewCaches() const {
  const auto &b = config_.backbone;
  std::vector<ThinkerLayerCache> caches(
      static_cast<size_t>(b.num_hidden_layers));
  for (int layer = 0; layer < b.num_hidden_layers; ++layer) {
    if (is_linear_layer_[layer]) {
      caches[layer].conv_state =
          mx::zeros({1, b.linear_conv_kernel_dim - 1, b.conv_dim()}, dtype_);
      caches[layer].recurrent_state =
          mx::zeros({1, b.linear_num_value_heads, b.linear_value_head_dim,
                     b.linear_key_head_dim},
                    mx::float32);
    }
  }
  return caches;
}

mx::array ThinkerModel::EmbedTokens(const mx::array &ids) const {
  return checkpoint_.Embed(ids, "model.embed_tokens");
}

mx::array ThinkerModel::EmbedTokenIds(const std::vector<int> &ids) const {
  const mx::array arr(ids.data(), {1, static_cast<int>(ids.size())}, mx::int32);
  return EmbedTokens(arr);
}

mx::array ThinkerModel::LinearT1(const mx::array &x,
                                 const std::string &prefix) const {
  // Empirical M5 roofline finding: inside the 32-layer pipelined graph, MLX's
  // built-in qmv_fast achieves 34.9 ms backbone (vs 36.7 ms for custom R4V8),
  // whereas our custom FusedQ4LmHeadArgmax beats MLX on the 248,320-row lm_head
  // by -1.84 ms (4.15 ms vs 5.98 ms delta) by avoiding the 1 MB logits
  // write+read!
  return checkpoint_.Linear(x, prefix);
}

mx::array ThinkerModel::RmsNorm(const mx::array &x,
                                const std::string &prefix) const {
  if (config_.backbone.is_hybrid()) {
    return Qwen35Norm(x, prefix);
  }
  return checkpoint_.RmsNorm(x, prefix, config_.backbone.rms_norm_eps);
}

mx::array ThinkerModel::Qwen35Norm(const mx::array &x,
                                   const std::string &prefix) const {
  if (norm_gain_pre_added_) {
    // Weight already equals (w + 1.0) — run mx::fast::rms_norm directly with
    // zero extra casts or elementwise adds!
    return mx::fast::rms_norm(x, checkpoint_.Weight(prefix + ".weight"),
                              config_.backbone.rms_norm_eps);
  }
  const mx::array gain =
      mx::add(mx::astype(checkpoint_.Weight(prefix + ".weight"), mx::float32),
              mx::array(1.0f, mx::float32));
  return mx::astype(mx::fast::rms_norm(mx::astype(x, mx::float32), gain,
                                       config_.backbone.rms_norm_eps),
                    x.dtype());
}

mx::array
ThinkerModel::GatedDeltaLayer(const mx::array &x, const std::string &prefix,
                              ThinkerLayerCache &cache,
                              ThinkerLayerCache *checkpoint1_out) const {
  const auto &b = config_.backbone;
  const int batch = x.shape(0);
  const int time = x.shape(1);
  const int key_dim = b.key_dim();
  const int value_dim = b.value_dim();
  const int conv_dim = b.conv_dim();
  const int v_heads = b.linear_num_value_heads;
  const int v_dim = b.linear_value_head_dim;
  const int k_heads = b.linear_num_key_heads;
  const int k_dim = b.linear_key_head_dim;
  const int kernel = b.linear_conv_kernel_dim;

  const bool can_fuse_gdn_t1 =
      checkpoint1_out == nullptr && options_.fused_metal_kernels &&
      batch == 1 && time == 1 && fused_gdn_ && kernel == 4 && k_dim == v_dim &&
      checkpoint_.Has(prefix + ".in_proj_all.weight");
  if (can_fuse_gdn_t1) {
    const mx::array all = checkpoint_.Linear(x, prefix + ".in_proj_all");
    const mx::array prev_conv = cache.conv_state.has_value()
                                    ? *cache.conv_state
                                    : mx::zeros({1, 3, conv_dim}, x.dtype());
    const auto pre = FusedGdnPreStepT1(
        all, prev_conv, checkpoint_.Weight(prefix + ".conv1d.weight"),
        checkpoint_.Weight(prefix + ".A_log"),
        checkpoint_.Weight(prefix + ".dt_bias"), k_heads, v_heads, k_dim);
    cache.conv_state = pre.next_conv;
    const mx::array state =
        cache.recurrent_state.has_value()
            ? *cache.recurrent_state
            : mx::zeros({1, v_heads, v_dim, k_dim}, mx::float32);
    const std::vector<mx::array> updated = mx::fast::gated_delta_update(
        pre.q, pre.k, pre.v, pre.decay, pre.beta, state);
    cache.recurrent_state = updated[1];
    const mx::array post = FusedGdnPostRmsSwigluT1(
        updated[0], all, checkpoint_.Weight(prefix + ".norm.weight"), conv_dim,
        v_heads, v_dim, b.rms_norm_eps);
    return LinearT1(post, prefix + ".out_proj");
  }

  mx::array qkv = mx::zeros({1}, dtype_);
  mx::array z = mx::zeros({1}, dtype_);
  mx::array b_in = mx::zeros({1}, dtype_);
  mx::array a_in = mx::zeros({1}, dtype_);

  if (fused_gdn_ && checkpoint_.Has(prefix + ".in_proj_all.weight")) {
    const mx::array all = checkpoint_.Linear(x, prefix + ".in_proj_all");
    qkv = SliceLast(all, 0, conv_dim);
    z = mx::reshape(SliceLast(all, conv_dim, conv_dim + value_dim),
                    {batch, time, v_heads, v_dim});
    b_in = SliceLast(all, conv_dim + value_dim, conv_dim + value_dim + v_heads);
    a_in = SliceLast(all, conv_dim + value_dim + v_heads,
                     conv_dim + value_dim + 2 * v_heads);
  } else {
    qkv = checkpoint_.Linear(x, prefix + ".in_proj_qkv");
    z = mx::reshape(checkpoint_.Linear(x, prefix + ".in_proj_z"),
                    {batch, time, v_heads, v_dim});
    b_in = checkpoint_.Linear(x, prefix + ".in_proj_b");
    a_in = checkpoint_.Linear(x, prefix + ".in_proj_a");
  }

  const mx::array prev_conv =
      cache.conv_state.has_value()
          ? *cache.conv_state
          : mx::zeros({batch, kernel - 1, conv_dim}, x.dtype());
  const mx::array conv_input = mx::concatenate({prev_conv, qkv}, 1);
  const int kept = kernel - 1;
  if (checkpoint1_out != nullptr && time >= 2) {
    checkpoint1_out->conv_state =
        mx::contiguous(SliceAxis(conv_input, 1, 1, 1 + kept));
  }
  cache.conv_state = mx::contiguous(SliceAxis(
      conv_input, 1, conv_input.shape(1) - kept, conv_input.shape(1)));
  const mx::array convolved = omni_common::Silu(
      checkpoint_.Conv1d(conv_input, prefix + ".conv1d", 1, 0, 1, conv_dim));

  const double inv_scale = std::pow(k_dim, -0.5);
  const float l2_eps = static_cast<float>(1e-6 * inv_scale * inv_scale);
  mx::array q = mx::reshape(SliceLast(convolved, 0, key_dim),
                            {batch, time, k_heads, k_dim});
  mx::array k = mx::reshape(SliceLast(convolved, key_dim, 2 * key_dim),
                            {batch, time, k_heads, k_dim});
  const mx::array v = mx::reshape(SliceLast(convolved, 2 * key_dim, conv_dim),
                                  {batch, time, v_heads, v_dim});
  q = mx::multiply(omni_common::Scalar(inv_scale * inv_scale, q.dtype()),
                   mx::fast::rms_norm(q, std::nullopt, l2_eps));
  k = mx::multiply(omni_common::Scalar(inv_scale, k.dtype()),
                   mx::fast::rms_norm(k, std::nullopt, l2_eps));

  const mx::array beta = mx::sigmoid(b_in);
  const mx::array decay = ComputeDecay(
      checkpoint_.Weight(prefix + ".A_log"), a_in,
      checkpoint_.Weight(prefix + ".dt_bias"), options_.compile_ops);
  const mx::array state =
      cache.recurrent_state.has_value()
          ? *cache.recurrent_state
          : mx::zeros({batch, v_heads, v_dim, k_dim}, mx::float32);

  mx::array gdu_y = mx::zeros({1}, dtype_);
  if (checkpoint1_out != nullptr && time >= 2) {
#if defined(MLX_VERSION_NUMERIC) && MLX_VERSION_NUMERIC >= 34000
    // MLX >= 0.34.0 native single-call gated_delta_update with state_at=1:
    // returns state [2, B, Hv, Dv, Dk] in ONE kernel launch (no split/concat)!
    const std::vector<mx::array> updated = mx::fast::gated_delta_update(
        q, k, v, decay, beta, state, std::nullopt, /*state_at=*/1);
    const mx::Shape s_shape = state.shape();
    checkpoint1_out->recurrent_state = mx::reshape(
        mx::slice(updated[1], {0, 0, 0, 0, 0},
                  {1, s_shape[0], s_shape[1], s_shape[2], s_shape[3]}),
        s_shape);
    cache.recurrent_state = mx::reshape(
        mx::slice(updated[1], {1, 0, 0, 0, 0},
                  {2, s_shape[0], s_shape[1], s_shape[2], s_shape[3]}),
        s_shape);
    gdu_y = updated[0];
#else
    // Split recurrence into [0:1] -> state_at_1 and [1:T] -> state_at_T.
    // Zero extra weight reads; works on MLX 0.32.5 (Standard & NAX)!
    const auto u0 = mx::fast::gated_delta_update(
        SliceAxis(q, 1, 0, 1), SliceAxis(k, 1, 0, 1), SliceAxis(v, 1, 0, 1),
        SliceAxis(decay, 1, 0, 1), SliceAxis(beta, 1, 0, 1), state);
    checkpoint1_out->recurrent_state = u0[1];
    const auto u1 = mx::fast::gated_delta_update(
        SliceAxis(q, 1, 1, time), SliceAxis(k, 1, 1, time),
        SliceAxis(v, 1, 1, time), SliceAxis(decay, 1, 1, time),
        SliceAxis(beta, 1, 1, time), u0[1]);
    cache.recurrent_state = u1[1];
    gdu_y = mx::concatenate({u0[0], u1[0]}, 1);
#endif
  } else {
    const std::vector<mx::array> updated =
        mx::fast::gated_delta_update(q, k, v, decay, beta, state);
    cache.recurrent_state = updated[1];
    gdu_y = updated[0];
  }

  const mx::array normed = mx::fast::rms_norm(
      gdu_y, checkpoint_.Weight(prefix + ".norm.weight"), b.rms_norm_eps);
  const mx::array gated = PreciseSwiglu(gdu_y, z, normed, options_.compile_ops);
  return checkpoint_.Linear(mx::reshape(gated, {batch, time, -1}),
                            prefix + ".out_proj");
}

mx::array ThinkerModel::FullAttentionLayer(const mx::array &x,
                                           const std::string &prefix,
                                           omni_common::KVCache &cache) const {
  const auto &b = config_.backbone;
  const int batch = x.shape(0);
  const int time = x.shape(1);
  const int heads = b.num_attention_heads;
  const int kv_heads = b.num_key_value_heads;
  const int head_dim = b.head_dim;
  const int q_proj_out = heads * head_dim * (b.attn_output_gate ? 2 : 1);
  const int kv_proj_out = kv_heads * head_dim;

  const bool can_fuse_attn_t1 = options_.fused_metal_kernels && batch == 1 &&
                                time == 1 && fused_qkv_ && b.has_qk_norm &&
                                checkpoint_.Has(prefix + ".qkv_proj.weight");
  if (can_fuse_attn_t1) {
    const mx::array qkv = checkpoint_.Linear(x, prefix + ".qkv_proj");
    const bool add_one = config_.backbone.is_hybrid() && !norm_gain_pre_added_;
    const auto prep = FusedAttnPrepT1(
        qkv, checkpoint_.Weight(prefix + ".q_norm.weight"),
        checkpoint_.Weight(prefix + ".k_norm.weight"), heads, kv_heads,
        head_dim, rotary_dims_, b.rope_theta, cache.offset(), b.rms_norm_eps,
        b.attn_output_gate, add_one);
    const auto [cached_k, cached_v] = cache.UpdateAndFetch(prep.k, prep.v);
    const float scale =
        static_cast<float>(std::pow(static_cast<double>(head_dim), -0.5));
    const mx::array attended = mx::fast::scaled_dot_product_attention(
        prep.q, cached_k, cached_v, scale, /*window_size=*/-1, "");
    mx::array output = b.attn_output_gate
                           ? FusedAttnOutputGateT1(attended, prep.gate)
                           : mx::reshape(attended, {1, 1, heads * head_dim});
    return LinearT1(output, prefix + ".o_proj");
  }

  mx::array q_raw = mx::zeros({1}, dtype_);
  mx::array k_raw = mx::zeros({1}, dtype_);
  mx::array v_raw = mx::zeros({1}, dtype_);

  if (fused_qkv_ && checkpoint_.Has(prefix + ".qkv_proj.weight")) {
    const mx::array qkv = checkpoint_.Linear(x, prefix + ".qkv_proj");
    q_raw = SliceLast(qkv, 0, q_proj_out);
    k_raw = SliceLast(qkv, q_proj_out, q_proj_out + kv_proj_out);
    v_raw =
        SliceLast(qkv, q_proj_out + kv_proj_out, q_proj_out + 2 * kv_proj_out);
  } else {
    q_raw = checkpoint_.Linear(x, prefix + ".q_proj");
    k_raw = checkpoint_.Linear(x, prefix + ".k_proj");
    v_raw = checkpoint_.Linear(x, prefix + ".v_proj");
  }

  mx::array queries = mx::zeros({1}, dtype_);
  std::optional<mx::array> gate;
  if (b.attn_output_gate) {
    const mx::array q_reshaped =
        mx::reshape(q_raw, {batch, time, heads, 2 * head_dim});
    queries = SliceLast(q_reshaped, 0, head_dim);
    gate = mx::reshape(SliceLast(q_reshaped, head_dim, 2 * head_dim),
                       {batch, time, -1});
  } else {
    queries = mx::reshape(q_raw, {batch, time, heads, head_dim});
  }
  mx::array keys = mx::reshape(k_raw, {batch, time, kv_heads, head_dim});
  const mx::array values = mx::transpose(
      mx::reshape(v_raw, {batch, time, kv_heads, head_dim}), {0, 2, 1, 3});

  if (b.has_qk_norm) {
    queries = RmsNorm(queries, prefix + ".q_norm");
    keys = RmsNorm(keys, prefix + ".k_norm");
  }
  queries = mx::transpose(queries, {0, 2, 1, 3});
  keys = mx::transpose(keys, {0, 2, 1, 3});

  queries = mx::fast::rope(queries, rotary_dims_, false, b.rope_theta, 1.0f,
                           cache.offset());
  keys = mx::fast::rope(keys, rotary_dims_, false, b.rope_theta, 1.0f,
                        cache.offset());
  const auto [cached_k, cached_v] = cache.UpdateAndFetch(keys, values);

  const float scale =
      static_cast<float>(std::pow(static_cast<double>(head_dim), -0.5));
  const mx::array attended = mx::fast::scaled_dot_product_attention(
      queries, cached_k, cached_v, scale, /*window_size=*/-1,
      time > 1 ? "causal" : "");
  mx::array output =
      mx::reshape(mx::transpose(attended, {0, 2, 1, 3}), {batch, time, -1});
  if (gate.has_value()) {
    output = mx::multiply(output, mx::sigmoid(*gate));
  }
  return checkpoint_.Linear(output, prefix + ".o_proj");
}

mx::array ThinkerModel::MlpLayer(const mx::array &x,
                                 const std::string &prefix) const {
  if (fused_mlp_ && checkpoint_.Has(prefix + ".gate_up_proj.weight")) {
    const mx::array gu = checkpoint_.Linear(x, prefix + ".gate_up_proj");
    if (options_.fused_metal_kernels) {
      return LinearT1(FusedSwigluSplit(gu), prefix + ".down_proj");
    }
    const int inter = config_.backbone.intermediate_size;
    const mx::array gate = SliceLast(gu, 0, inter);
    const mx::array up = SliceLast(gu, inter, 2 * inter);
    return LinearT1(omni_common::Swiglu(gate, up), prefix + ".down_proj");
  }
  const mx::array gate = checkpoint_.Linear(x, prefix + ".gate_proj");
  const mx::array up = checkpoint_.Linear(x, prefix + ".up_proj");
  return LinearT1(omni_common::Swiglu(gate, up), prefix + ".down_proj");
}

mx::array ThinkerModel::Logits(const mx::array &normed_hidden) const {
  mx::array raw = mx::zeros({1}, dtype_);
  if (has_separate_lm_head_) {
    raw = checkpoint_.Linear(normed_hidden, "lm_head");
  } else if (has_output_projection_) {
    raw = checkpoint_.Linear(normed_hidden, "output_projection");
  } else {
    raw = checkpoint_.TiedProjection(normed_hidden, "model.embed_tokens");
  }
  return mx::reshape(mx::astype(raw, mx::float32),
                     {config_.backbone.vocab_size});
}

mx::array ThinkerModel::ArgmaxLogits(const mx::array &normed_hidden,
                                     int bias_idx, float bias_val) const {
  const std::string lm_prefix =
      has_separate_lm_head_ ? "lm_head"
                            : (has_output_projection_ ? "output_projection"
                                                      : "model.embed_tokens");
  if (options_.custom_qmv_q4 && normed_hidden.shape(-1) % 256 == 0 &&
      checkpoint_.Has(lm_prefix + ".scales") &&
      checkpoint_.Has(lm_prefix + ".biases") &&
      !checkpoint_.Has(lm_prefix + ".bias")) {
    const auto &q = checkpoint_.Quantization(lm_prefix);
    if (q.bits == 4 && q.group_size == 64 && q.mode == "affine") {
      return FusedQ4LmHeadArgmax(
          normed_hidden, checkpoint_.Weight(lm_prefix + ".weight"),
          checkpoint_.Weight(lm_prefix + ".scales"),
          checkpoint_.Weight(lm_prefix + ".biases"), bias_idx, bias_val);
    }
  }
  mx::array logits = Logits(normed_hidden);
  if (bias_idx >= 0 && bias_val != 0.0f) {
    const mx::array idx = mx::array({bias_idx}, {1}, mx::int32);
    const mx::array updated = mx::add(mx::take(logits, idx, 0),
                                      mx::array({bias_val}, {1}, mx::float32));
    logits = mx::put_along_axis(logits, idx, updated, 0);
  }
  return mx::argmax(logits, -1);
}

mx::array
ThinkerModel::ArgmaxLogitsBatch(const mlx::core::array &normed_hiddens) const {
  mx::array raw = mx::zeros({1}, dtype_);
  if (has_separate_lm_head_) {
    raw = checkpoint_.Linear(normed_hiddens, "lm_head");
  } else if (has_output_projection_) {
    raw = checkpoint_.Linear(normed_hiddens, "output_projection");
  } else {
    raw = checkpoint_.TiedProjection(normed_hiddens, "model.embed_tokens");
  }
  return mx::reshape(mx::argmax(mx::astype(raw, mx::float32), -1),
                     {normed_hiddens.shape(1)});
}

mx::array ThinkerModel::ControlLogits(const mx::array &normed_hidden) const {
  mx::array raw = mx::zeros({1}, dtype_);
  if (control_lm_bits_ > 0 && control_lm_s_.has_value()) {
    raw = mx::quantized_matmul(
        normed_hidden, *control_lm_w_, *control_lm_s_, control_lm_b_,
        /*transpose=*/true, control_lm_gs_, control_lm_bits_, control_lm_mode_);
  } else {
    raw = mx::matmul(normed_hidden, mx::transpose(*control_lm_w_));
  }
  return mx::reshape(mx::astype(raw, mx::float32), {3});
}

ThinkerForwardResult
ThinkerModel::ForwardLast(const mx::array &embeddings,
                          std::vector<ThinkerLayerCache> &caches,
                          bool compute_logits) const {
  const int layers = config_.backbone.num_hidden_layers;
  const int seq_len = embeddings.shape(1);
  const bool is_long_prefill = seq_len > 32;
  mx::array hidden = mx::astype(embeddings, dtype_);

  // Ultra-low-dispatch T=1 decode path: fuses every (residual_add + rms_norm)
  // pair across layers AND final norm into 1 Metal kernel per sublayer!
  const bool use_fused_add_norm =
      options_.fused_metal_kernels && embeddings.shape(0) == 1 &&
      seq_len == 1 && (!config_.backbone.is_hybrid() || norm_gain_pre_added_);
  if (use_fused_add_norm) {
    const float eps = config_.backbone.rms_norm_eps;
    mx::array normed = RmsNorm(hidden, "model.layers.0.input_layernorm");
    for (int layer = 0; layer < layers; ++layer) {
      const std::string prefix = "model.layers." + std::to_string(layer);
      const mx::array mixed =
          is_linear_layer_[layer]
              ? GatedDeltaLayer(normed, prefix + ".linear_attn", caches[layer])
              : FullAttentionLayer(normed, prefix + ".self_attn",
                                   caches[layer].attention);
      const auto post = FusedAddRmsNormT1(
          hidden, mixed,
          checkpoint_.Weight(prefix + ".post_attention_layernorm.weight"), eps);
      const mx::array mlp_out = MlpLayer(post.normed, prefix + ".mlp");
      const std::string next_norm_key =
          (layer + 1 < layers) ? ("model.layers." + std::to_string(layer + 1) +
                                  ".input_layernorm.weight")
                               : "model.norm.weight";
      const auto next = FusedAddRmsNormT1(
          post.residual, mlp_out, checkpoint_.Weight(next_norm_key), eps);
      hidden = next.residual;
      normed = next.normed;
    }
    const mx::array last_normed = mx::reshape(normed, {1, hidden.shape(2)});
    const mx::array last_logits =
        compute_logits ? Logits(last_normed) : mx::zeros({0}, mx::float32);
    return {last_normed, last_logits};
  }

  for (int layer = 0; layer < layers; ++layer) {
    const std::string prefix = "model.layers." + std::to_string(layer);
    const mx::array layer_in = hidden;
    const mx::array normed = RmsNorm(hidden, prefix + ".input_layernorm");
    const mx::array mixed =
        is_linear_layer_[layer]
            ? GatedDeltaLayer(normed, prefix + ".linear_attn", caches[layer])
            : FullAttentionLayer(normed, prefix + ".self_attn",
                                 caches[layer].attention);
    const mx::array residual = mx::add(hidden, mixed);
    hidden = mx::add(
        residual,
        MlpLayer(RmsNorm(residual, prefix + ".post_attention_layernorm"),
                 prefix + ".mlp"));
    // Cut graph per layer during long prefills to bound peak activation memory
    if (is_long_prefill) {
      mx::async_eval(hidden);
      mx::eval(layer_in);
    }
  }
  // Only apply final RMSNorm & lm_head to the last token!
  const mx::array last_raw =
      mx::slice(hidden, {0, seq_len - 1, 0}, {1, seq_len, hidden.shape(2)});
  const mx::array last_normed =
      mx::reshape(RmsNorm(last_raw, "model.norm"), {1, hidden.shape(2)});
  const mx::array last_logits =
      compute_logits ? Logits(last_normed) : mx::zeros({0}, mx::float32);
  return {last_normed, last_logits};
}

ThinkerCheckpoint1Result ThinkerModel::ForwardWithCheckpoint1(
    const mx::array &embeddings, std::vector<ThinkerLayerCache> &caches) const {
  const int layers = config_.backbone.num_hidden_layers;
  const int seq_len = embeddings.shape(1);
  mx::array hidden = mx::astype(embeddings, dtype_);
  std::vector<ThinkerLayerCache> gdn_ckpt1(static_cast<size_t>(layers));

  for (int layer = 0; layer < layers; ++layer) {
    const std::string prefix = "model.layers." + std::to_string(layer);
    const mx::array normed = RmsNorm(hidden, prefix + ".input_layernorm");
    const mx::array mixed =
        is_linear_layer_[layer]
            ? GatedDeltaLayer(normed, prefix + ".linear_attn", caches[layer],
                              &gdn_ckpt1[layer])
            : FullAttentionLayer(normed, prefix + ".self_attn",
                                 caches[layer].attention);
    const mx::array residual = mx::add(hidden, mixed);
    hidden = mx::add(
        residual,
        MlpLayer(RmsNorm(residual, prefix + ".post_attention_layernorm"),
                 prefix + ".mlp"));
  }

  const mx::array first_raw =
      mx::slice(hidden, {0, 0, 0}, {1, 1, hidden.shape(2)});
  const mx::array last_raw =
      mx::slice(hidden, {0, seq_len - 1, 0}, {1, seq_len, hidden.shape(2)});
  const mx::array both_normed =
      RmsNorm(mx::concatenate({first_raw, last_raw}, 1), "model.norm");
  const mx::array first_normed =
      mx::reshape(mx::slice(both_normed, {0, 0, 0}, {1, 1, hidden.shape(2)}),
                  {1, hidden.shape(2)});
  const mx::array last_normed =
      mx::reshape(mx::slice(both_normed, {0, 1, 0}, {1, 2, hidden.shape(2)}),
                  {1, hidden.shape(2)});
  return {first_normed, last_normed, std::move(gdn_ckpt1)};
}

void ThinkerModel::RollbackToCheckpoint1(
    std::vector<ThinkerLayerCache> &caches,
    std::vector<ThinkerLayerCache> &&gdn_checkpoint1, int total_tokens) const {
  const int layers = config_.backbone.num_hidden_layers;
  for (int layer = 0; layer < layers; ++layer) {
    if (is_linear_layer_[layer]) {
      caches[layer].conv_state = std::move(gdn_checkpoint1[layer].conv_state);
      caches[layer].recurrent_state =
          std::move(gdn_checkpoint1[layer].recurrent_state);
    } else if (total_tokens > 1) {
      caches[layer].attention.Trim(total_tokens - 1);
    }
  }
}

mx::array
ThinkerModel::ForwardAllHidden(const mx::array &embeddings,
                               std::vector<ThinkerLayerCache> &caches) const {
  const int layers = config_.backbone.num_hidden_layers;
  mx::array hidden = mx::astype(embeddings, dtype_);
  for (int layer = 0; layer < layers; ++layer) {
    const std::string prefix = "model.layers." + std::to_string(layer);
    const mx::array normed = RmsNorm(hidden, prefix + ".input_layernorm");
    const mx::array mixed =
        is_linear_layer_[layer]
            ? GatedDeltaLayer(normed, prefix + ".linear_attn", caches[layer])
            : FullAttentionLayer(normed, prefix + ".self_attn",
                                 caches[layer].attention);
    const mx::array residual = mx::add(hidden, mixed);
    hidden = mx::add(
        residual,
        MlpLayer(RmsNorm(residual, prefix + ".post_attention_layernorm"),
                 prefix + ".mlp"));
  }
  return RmsNorm(hidden, "model.norm");
}

void ThinkerModel::ProfileSingleTokenStep(int kv_len, int iters) const {
  const auto &b = config_.backbone;
  auto caches = NewCaches();
  // Seed caches with kv_len tokens so Full-Attn SDPA reflects real context!
  if (kv_len > 0) {
    const mx::array seed = mx::zeros({1, kv_len, b.hidden_size}, dtype_);
    auto s = ForwardLast(seed, caches, false);
    mx::eval(s.last_hidden);
  }
  const mx::array x1 = mx::zeros({1, 1, b.hidden_size}, dtype_);
  mx::eval(x1);

  auto time_fn = [&](auto &&fn, int warmup, int n) -> double {
    for (int i = 0; i < warmup; ++i) {
      fn();
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n; ++i) {
      fn();
    }
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t0)
               .count() /
           static_cast<double>(n);
  };

  // 1) Whole-step fused graph (no inter-layer syncs)
  const double full_step_ms = time_fn(
      [&]() {
        auto r = ForwardLast(x1, caches, false);
        const mx::array tok = ArgmaxLogits(r.last_hidden);
        mx::eval({r.last_hidden, tok});
        for (int l = 0; l < b.num_hidden_layers; ++l) {
          if (!is_linear_layer_[l]) {
            caches[l].attention.Trim(1);
          }
        }
      },
      5, iters);

  const double no_lm_head_ms = time_fn(
      [&]() {
        auto r = ForwardLast(x1, caches, false);
        mx::eval(r.last_hidden);
        for (int l = 0; l < b.num_hidden_layers; ++l) {
          if (!is_linear_layer_[l]) {
            caches[l].attention.Trim(1);
          }
        }
      },
      5, iters);

  const mx::array h1 = mx::zeros({1, b.hidden_size}, dtype_);
  mx::eval(h1);
  const double lm_head_ms = time_fn(
      [&]() {
        const mx::array tok = ArgmaxLogits(h1);
        mx::eval(tok);
      },
      5, iters);
  const double ctrl_lm_ms = time_fn(
      [&]() {
        const mx::array cl = ControlLogits(h1);
        mx::eval(cl);
      },
      5, iters);

  std::cout << std::fixed << std::setprecision(3);
  std::cout << "\n=== Thinker C=1 T=1 & Multi-Token Profile (kv_len=" << kv_len
            << ", iters=" << iters << ") ===\n";
  std::cout << "  Full step (backbone+lm_head+argmax): " << full_step_ms
            << " ms\n";
  std::cout << "  Backbone only (no lm_head):          " << no_lm_head_ms
            << " ms\n";
  std::cout << "  lm_head + argmax standalone:         " << lm_head_ms
            << " ms (delta=" << (full_step_ms - no_lm_head_ms) << " ms)\n";
  std::cout << "  ControlLogits (3-row closed-slot):   " << ctrl_lm_ms
            << " ms\n";

  // Multi-token scaling (critical for T=2 spec, T=5/6 header, T=8 tool, T=250
  // prefill & NAX A/B!)
  std::cout
      << "  --- Multi-Token Backbone Scaling (no lm_head / +last argmax) ---\n";
  for (int t_len : {2, 5, 6, 8, 64, 250}) {
    const mx::array xt = mx::zeros({1, t_len, b.hidden_size}, dtype_);
    mx::eval(xt);
    const int t_iters = (t_len >= 64) ? 5 : std::min(iters, 15);
    const int t_warm = (t_len >= 64) ? 2 : 3;
    const double t_bb = time_fn(
        [&]() {
          auto c_copy = caches;
          auto r = ForwardLast(xt, c_copy, false);
          mx::eval(r.last_hidden);
        },
        t_warm, t_iters);
    double t_ckpt1 = 0.0;
    if (t_len == 2 || t_len == 6) {
      t_ckpt1 = time_fn(
          [&]() {
            auto c_copy = caches;
            auto r = ForwardWithCheckpoint1(xt, c_copy);
            mx::eval({r.first_hidden, r.last_hidden});
          },
          t_warm, t_iters);
    }
    std::cout << "    T=" << std::setw(3) << t_len << ": backbone=" << t_bb
              << " ms (" << (t_bb / t_len) << " ms/tok)";
    if (t_ckpt1 > 0.0) {
      std::cout << " | ckpt1=" << t_ckpt1 << " ms";
    }
    std::cout << "\n";
  }

  // Find first linear (GDN) and first full-attention layer
  int lin_idx = -1, attn_idx = -1;
  for (int l = 0; l < b.num_hidden_layers; ++l) {
    if (is_linear_layer_[l] && lin_idx < 0)
      lin_idx = l;
    if (!is_linear_layer_[l] && attn_idx < 0)
      attn_idx = l;
  }

  if (lin_idx >= 0) {
    const std::string lp = "model.layers." + std::to_string(lin_idx);
    const std::string gp = lp + ".linear_attn";
    const int n_lin = static_cast<int>(
        std::count(is_linear_layer_.begin(), is_linear_layer_.end(), true));
    auto c = caches[lin_idx];

    const double gdn_whole_ms = time_fn(
        [&]() {
          const mx::array n = RmsNorm(x1, lp + ".input_layernorm");
          const mx::array m = GatedDeltaLayer(n, gp, c);
          mx::eval(m);
        },
        5, iters);
    const double gdn_mlp_ms = time_fn(
        [&]() {
          const mx::array n = RmsNorm(x1, lp + ".post_attention_layernorm");
          const mx::array m = MlpLayer(n, lp + ".mlp");
          mx::eval(m);
        },
        5, iters);

    // Sub-op breakdown of 1 GDN layer
    const double in_proj_ms = time_fn(
        [&]() {
          if (fused_gdn_ && checkpoint_.Has(gp + ".in_proj_all.weight")) {
            mx::eval(checkpoint_.Linear(x1, gp + ".in_proj_all"));
          } else {
            mx::eval({checkpoint_.Linear(x1, gp + ".in_proj_qkv"),
                      checkpoint_.Linear(x1, gp + ".in_proj_z"),
                      checkpoint_.Linear(x1, gp + ".in_proj_b"),
                      checkpoint_.Linear(x1, gp + ".in_proj_a")});
          }
        },
        5, iters);
    const mx::array dummy_q = mx::zeros(
        {1, 1, b.linear_num_key_heads, b.linear_key_head_dim}, dtype_);
    const mx::array dummy_k = dummy_q;
    const mx::array dummy_v = mx::zeros(
        {1, 1, b.linear_num_value_heads, b.linear_value_head_dim}, dtype_);
    const mx::array dummy_g =
        mx::ones({1, 1, b.linear_num_value_heads}, mx::float32);
    const mx::array dummy_b =
        mx::ones({1, 1, b.linear_num_value_heads}, dtype_);
    const mx::array dummy_s = *c.recurrent_state;
    mx::eval({dummy_q, dummy_k, dummy_v, dummy_g, dummy_b, dummy_s});
    const double gdu_ms = time_fn(
        [&]() {
          auto u = mx::fast::gated_delta_update(dummy_q, dummy_k, dummy_v,
                                                dummy_g, dummy_b, dummy_s);
          mx::eval(u);
        },
        5, iters);
    const double out_proj_ms =
        time_fn([&]() { mx::eval(checkpoint_.Linear(x1, gp + ".out_proj")); },
                5, iters);

    std::cout << "  --- GDN Layer (x" << n_lin << ") ---\n";
    std::cout << "    1x GDN block:    " << gdn_whole_ms << " ms  (x" << n_lin
              << " = " << gdn_whole_ms * n_lin << " ms)\n";
    std::cout << "      in_proj:       " << in_proj_ms << " ms  (x" << n_lin
              << " = " << in_proj_ms * n_lin << " ms)\n";
    std::cout << "      gated_delta:   " << gdu_ms << " ms  (x" << n_lin
              << " = " << gdu_ms * n_lin << " ms)\n";
    std::cout << "      out_proj:      " << out_proj_ms << " ms  (x" << n_lin
              << " = " << out_proj_ms * n_lin << " ms)\n";
    std::cout << "      misc/glue:     "
              << std::max(0.0, gdn_whole_ms - in_proj_ms - gdu_ms - out_proj_ms)
              << " ms  (x" << n_lin << " = "
              << std::max(0.0,
                          gdn_whole_ms - in_proj_ms - gdu_ms - out_proj_ms) *
                     n_lin
              << " ms)\n";
    std::cout << "    1x MLP block:    " << gdn_mlp_ms << " ms  (x"
              << b.num_hidden_layers << " = "
              << gdn_mlp_ms * b.num_hidden_layers << " ms)\n";
  }

  if (attn_idx >= 0) {
    const std::string lp = "model.layers." + std::to_string(attn_idx);
    const std::string ap = lp + ".self_attn";
    const int n_attn = static_cast<int>(
        std::count(is_linear_layer_.begin(), is_linear_layer_.end(), false));

    const double attn_whole_ms = time_fn(
        [&]() {
          const mx::array n = RmsNorm(x1, lp + ".input_layernorm");
          const mx::array m =
              FullAttentionLayer(n, ap, caches[attn_idx].attention);
          mx::eval(m);
          caches[attn_idx].attention.Trim(1);
        },
        5, iters);
    const double attn_mlp_ms = time_fn(
        [&]() {
          const mx::array n = RmsNorm(x1, lp + ".post_attention_layernorm");
          const mx::array m = MlpLayer(n, lp + ".mlp");
          mx::eval(m);
        },
        5, iters);
    const double qkv_ms = time_fn(
        [&]() {
          if (fused_qkv_ && checkpoint_.Has(ap + ".qkv_proj.weight")) {
            mx::eval(checkpoint_.Linear(x1, ap + ".qkv_proj"));
          } else {
            mx::eval({checkpoint_.Linear(x1, ap + ".q_proj"),
                      checkpoint_.Linear(x1, ap + ".k_proj"),
                      checkpoint_.Linear(x1, ap + ".v_proj")});
          }
        },
        5, iters);
    const double o_proj_ms = time_fn(
        [&]() { mx::eval(checkpoint_.Linear(x1, ap + ".o_proj")); }, 5, iters);

    std::cout << "  --- Full-Attn Layer (x" << n_attn << ") ---\n";
    std::cout << "    1x Attn block:   " << attn_whole_ms << " ms  (x" << n_attn
              << " = " << attn_whole_ms * n_attn << " ms)\n";
    std::cout << "      qkv_proj:      " << qkv_ms << " ms  (x" << n_attn
              << " = " << qkv_ms * n_attn << " ms)\n";
    std::cout << "      o_proj:        " << o_proj_ms << " ms  (x" << n_attn
              << " = " << o_proj_ms * n_attn << " ms)\n";
    std::cout << "      sdpa+rope+qk:  "
              << std::max(0.0, attn_whole_ms - qkv_ms - o_proj_ms) << " ms  (x"
              << n_attn << " = "
              << std::max(0.0, attn_whole_ms - qkv_ms - o_proj_ms) * n_attn
              << " ms)\n";
    if (lin_idx < 0) {
      std::cout << "    1x MLP block:    " << attn_mlp_ms << " ms  (x"
                << b.num_hidden_layers << " = "
                << attn_mlp_ms * b.num_hidden_layers << " ms)\n";
    }
  }
  std::cout << "====================================================\n"
            << std::flush;
}

} // namespace amphionlive
