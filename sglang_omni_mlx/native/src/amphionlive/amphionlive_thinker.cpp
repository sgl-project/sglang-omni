// SPDX-License-Identifier: Apache-2.0
#include "amphionlive/amphionlive_thinker.h"

#include <algorithm>
#include <cmath>
#include <utility>

namespace amphionlive {

namespace mx = mlx::core;

using omni_common::SliceAxis;
using omni_common::SliceLast;

namespace {

constexpr int kQuantizationBits = 4;
constexpr int kQuantizationGroupSize = 64;
// Longer prompts are evaluated layer by layer to bound activation memory.
constexpr int kLayerwisePromptLength = 32;
constexpr const char *kEmbedding = "model.embed_tokens";
constexpr const char *kControlRows = "control_rows";

// The projections of one input that run as one matrix.
struct FusedLayer {
  std::string module;
  std::string fused;
  std::vector<std::string> parts;
};

const FusedLayer kFusedMlp = {
    ".mlp.", "gate_up_proj", {"gate_proj", "up_proj"}};
const FusedLayer kFusedAttention = {
    ".self_attn.", "qkv_proj", {"q_proj", "k_proj", "v_proj"}};
const FusedLayer kFusedGatedDelta = {
    ".linear_attn.",
    "in_proj_all",
    {"in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"}};

std::string LayerPrefix(int layer) {
  return "model.layers." + std::to_string(layer);
}

// A weight's or layer's name without the multimodal wrapper's prefix.
std::string BackboneName(const std::string &name) {
  if (name.starts_with("language_model.")) {
    return name.substr(std::string("language_model.").size());
  } else if (name.starts_with("model.language_model.")) {
    return "model." + name.substr(std::string("model.language_model.").size());
  } else {
    return name;
  }
}

bool IsBackboneWeight(const std::string &name) {
  return name.starts_with("model.layers.") ||
         name.starts_with("model.embed_tokens.") ||
         name.starts_with("model.norm.") || name.starts_with("lm_head.");
}

bool IsZeroCentredNorm(const std::string &name) {
  return name == "model.norm.weight" ||
         name.ends_with(".input_layernorm.weight") ||
         name.ends_with(".post_attention_layernorm.weight") ||
         name.ends_with(".self_attn.q_norm.weight") ||
         name.ends_with(".self_attn.k_norm.weight");
}

// Joins layer's parts into its fused matrix, stored or quantized alike; parts
// quantized differently stay apart.
void Fuse(omni_common::WeightMap &weights, nlohmann::json &quantization,
          const std::string &layer, const FusedLayer &fusion) {
  const std::string module = layer + fusion.module;
  const auto layer_quantization = [&](const std::string &part) {
    return quantization.value(module + part, nlohmann::json());
  };
  const std::string &first = fusion.parts.front();
  for (const std::string &part : fusion.parts) {
    if (!weights.contains(module + part + ".weight") ||
        weights.contains(module + part + ".bias") ||
        weights.contains(module + part + ".scales") !=
            weights.contains(module + first + ".scales") ||
        layer_quantization(part) != layer_quantization(first)) {
      return;
    } else {
    }
  }
  for (const char *field : {".weight", ".scales", ".biases"}) {
    if (!weights.contains(module + first + field)) {
      continue;
    } else {
    }
    std::vector<mx::array> parts;
    for (const std::string &part : fusion.parts) {
      const auto stored = weights.extract(module + part + field);
      parts.push_back(stored.mapped());
    }
    weights.insert_or_assign(module + fusion.fused + field,
                             mx::concatenate(parts, 0));
  }
  if (!layer_quantization(first).is_null()) {
    quantization[module + fusion.fused] = layer_quantization(first);
  } else {
  }
}

omni_common::Checkpoint LoadBackbone(const AmphionLiveConfig &config) {
  nlohmann::json parameters =
      omni_common::ReadJson(config.thinker_dir / "config.json");
  nlohmann::json quantization = nlohmann::json::object();
  const bool is_quantized = parameters.contains("quantization") &&
                            !parameters.at("quantization").is_null();
  if (is_quantized) {
    for (const auto &[name, value] : parameters.at("quantization").items()) {
      quantization[BackboneName(name)] = value;
    }
  } else {
  }

  omni_common::WeightMap weights;
  for (const auto &[stored_name, array] :
       omni_common::LoadSafetensors(config.thinker_dir)) {
    const std::string name = BackboneName(stored_name);
    if (!IsBackboneWeight(name)) {
      continue;
    } else if (name.ends_with(".conv1d.weight") && array.shape(1) == 1) {
      // Stored as [out, 1, kernel]; MLX convolves with [out, kernel, 1], as
      // converted checkpoints already have it.
      weights.insert_or_assign(name,
                               mx::contiguous(mx::transpose(array, {0, 2, 1})));
    } else {
      weights.insert_or_assign(name, array);
    }
  }
  if (config.backbone.is_hybrid()) {
    // Qwen3.5 stores its norm gains minus one; a checkpoint mlx-lm converted
    // has the one added.
    mx::array gain = mx::mean(mx::astype(
        weights.at("model.layers.0.input_layernorm.weight"), mx::float32));
    if (gain.item<float>() < 0.5f) {
      for (auto &[name, weight] : weights) {
        if (IsZeroCentredNorm(name)) {
          // In float32: bfloat16 only resolves 1/128 near 1.
          weight = mx::add(mx::astype(weight, mx::float32),
                           mx::array(1.0f, mx::float32));
        } else {
        }
      }
    } else {
    }
  } else {
  }
  for (int layer = 0; layer < config.backbone.num_hidden_layers; ++layer) {
    for (const FusedLayer *fusion :
         {&kFusedMlp, &kFusedAttention, &kFusedGatedDelta}) {
      Fuse(weights, quantization, LayerPrefix(layer), *fusion);
    }
  }
  if (is_quantized) {
    parameters["quantization"] = quantization;
  } else if (!weights.contains("lm_head.weight")) {
    // The tied output projection is quantized apart from the embedding table,
    // which stays as stored.
    weights.insert_or_assign("lm_head.weight",
                             weights.at(std::string(kEmbedding) + ".weight"));
  } else {
  }
  return omni_common::QuantizedCheckpoint(
      std::move(weights), parameters, kQuantizationGroupSize,
      [](const std::string &name) {
        return name.starts_with(kEmbedding) ? 0 : kQuantizationBits;
      });
}

omni_common::Checkpoint ControlRows(const omni_common::Checkpoint &checkpoint,
                                    const std::string &layer,
                                    const AmphionLiveConfig &config) {
  const mx::array ids =
      mx::array({config.pad_token_id, config.im_start_token_id,
                 config.tool_open_token_id});
  omni_common::WeightMap rows;
  for (const char *field : {".weight", ".scales", ".biases"}) {
    if (checkpoint.Has(layer + field)) {
      rows.insert_or_assign(std::string(kControlRows) + field,
                            mx::take(checkpoint.Weight(layer + field), ids, 0));
    } else {
    }
  }
  nlohmann::json parameters = nlohmann::json::object();
  if (checkpoint.Has(layer + ".scales")) {
    const omni_common::QuantizationConfig &quantization =
        checkpoint.Quantization(layer);
    parameters["quantization"] = {{"group_size", quantization.group_size},
                                  {"bits", quantization.bits},
                                  {"mode", quantization.mode}};
  } else {
  }
  return omni_common::Checkpoint(std::move(rows), parameters);
}

} // namespace

ThinkerModel::ThinkerModel(const AmphionLiveConfig &config)
    : backbone_(config.backbone),
      gated_delta_{
          backbone_.linear_num_key_heads,   backbone_.linear_key_head_dim,
          backbone_.linear_num_value_heads, backbone_.linear_value_head_dim,
          backbone_.linear_conv_kernel_dim, backbone_.rms_norm_eps},
      checkpoint_(LoadBackbone(config)),
      output_layer_(checkpoint_.Has("lm_head.weight") ? "lm_head" : kEmbedding),
      control_rows_(ControlRows(checkpoint_, output_layer_, config)),
      dtype_(checkpoint_
                 .Weight(std::string(kEmbedding) +
                         (checkpoint_.Has(std::string(kEmbedding) + ".scales")
                              ? ".scales"
                              : ".weight"))
                 .dtype()),
      rotary_dims_(static_cast<int>(backbone_.head_dim *
                                    backbone_.partial_rotary_factor)) {}

std::vector<ThinkerLayerCache> ThinkerModel::NewCaches() const {
  std::vector<ThinkerLayerCache> caches(backbone_.num_hidden_layers);
  for (int layer = 0; layer < backbone_.num_hidden_layers; ++layer) {
    if (backbone_.is_linear_layer(layer)) {
      caches[layer].gated_delta =
          omni_common::ZeroGatedDeltaState(gated_delta_, 1, dtype_);
    } else {
    }
  }
  return caches;
}

mx::array ThinkerModel::EmbedTokenIds(const std::vector<int> &ids) const {
  return checkpoint_.Embed(
      mx::array(ids.data(), {1, static_cast<int>(ids.size())}, mx::int32),
      kEmbedding);
}

mx::array ThinkerModel::RmsNorm(const mx::array &x,
                                const std::string &prefix) const {
  // Computed in float32 where the gain is; see LoadBackbone.
  return mx::astype(checkpoint_.RmsNorm(x, prefix, backbone_.rms_norm_eps),
                    x.dtype());
}

std::vector<mx::array>
ThinkerModel::Project(const mx::array &x, const std::string &module,
                      const std::string &fused,
                      const std::vector<std::string> &parts,
                      const std::vector<int> &widths) const {
  std::vector<mx::array> projections;
  if (checkpoint_.Has(module + fused + ".weight")) {
    const mx::array joined = checkpoint_.Linear(x, module + fused);
    int begin = 0;
    for (const int width : widths) {
      projections.push_back(SliceLast(joined, begin, begin + width));
      begin += width;
    }
  } else {
    for (const std::string &part : parts) {
      projections.push_back(checkpoint_.Linear(x, module + part));
    }
  }
  return projections;
}

omni_common::GatedDeltaOutput
ThinkerModel::GatedDeltaLayer(const mx::array &x, const std::string &prefix,
                              const omni_common::GatedDeltaState &state,
                              bool keep_first_state) const {
  const std::vector<mx::array> projected =
      Project(x, prefix + kFusedGatedDelta.module, kFusedGatedDelta.fused,
              kFusedGatedDelta.parts,
              {gated_delta_.convolution_dim(), gated_delta_.value_dim(),
               gated_delta_.value_head_count, gated_delta_.value_head_count});
  return omni_common::GatedDelta(checkpoint_, prefix + ".linear_attn",
                                 gated_delta_,
                                 {projected[0], projected[1], projected[2],
                                  mx::astype(projected[3], mx::float32)},
                                 state, keep_first_state);
}

mx::array ThinkerModel::AttentionLayer(const mx::array &x,
                                       const std::string &prefix,
                                       omni_common::KVCache &cache) const {
  const int time = x.shape(1);
  const int heads = backbone_.num_attention_heads;
  const int key_value_heads = backbone_.num_key_value_heads;
  const int head_dim = backbone_.head_dim;
  // Qwen3.5's queries carry an output gate beside each head.
  const int query_dim = backbone_.attn_output_gate ? 2 * head_dim : head_dim;
  const std::string attention = prefix + ".self_attn";
  const std::vector<mx::array> projected =
      Project(x, prefix + kFusedAttention.module, kFusedAttention.fused,
              kFusedAttention.parts,
              {heads * query_dim, key_value_heads * head_dim,
               key_value_heads * head_dim});
  const mx::array query_and_gate =
      mx::reshape(projected[0], {1, time, heads, query_dim});
  const auto rotate = [&](const mx::array &normed) {
    return mx::fast::rope(mx::transpose(normed, {0, 2, 1, 3}), rotary_dims_,
                          false, backbone_.rope_theta, 1.0f, cache.offset());
  };
  const mx::array queries = rotate(
      RmsNorm(SliceLast(query_and_gate, 0, head_dim), attention + ".q_norm"));
  const mx::array keys = rotate(
      RmsNorm(mx::reshape(projected[1], {1, time, key_value_heads, head_dim}),
              attention + ".k_norm"));
  const mx::array values =
      omni_common::SplitHeads(projected[2], key_value_heads);
  const auto [cached_keys, cached_values] = cache.UpdateAndFetch(keys, values);
  mx::array output =
      omni_common::MergeHeads(mx::fast::scaled_dot_product_attention(
          queries, cached_keys, cached_values,
          static_cast<float>(std::pow(static_cast<double>(head_dim), -0.5)),
          /*window_size=*/-1, time > 1 ? "causal" : ""));
  if (backbone_.attn_output_gate) {
    const mx::array gate =
        mx::reshape(SliceLast(query_and_gate, head_dim, 2 * head_dim),
                    {1, time, heads * head_dim});
    output = mx::multiply(output, mx::sigmoid(gate));
  } else {
  }
  return checkpoint_.Linear(output, attention + ".o_proj");
}

mx::array ThinkerModel::MlpLayer(const mx::array &x,
                                 const std::string &prefix) const {
  const std::vector<mx::array> projected =
      Project(x, prefix + kFusedMlp.module, kFusedMlp.fused, kFusedMlp.parts,
              {backbone_.intermediate_size, backbone_.intermediate_size});
  return checkpoint_.Linear(omni_common::Swiglu(projected[0], projected[1]),
                            prefix + ".mlp.down_proj");
}

mx::array ThinkerModel::RunLayers(
    const mx::array &embeddings, std::vector<ThinkerLayerCache> &caches,
    std::vector<std::optional<omni_common::GatedDeltaState>> *first_states)
    const {
  mx::array hidden = mx::astype(embeddings, dtype_);
  for (int layer = 0; layer < backbone_.num_hidden_layers; ++layer) {
    const std::string prefix = LayerPrefix(layer);
    const mx::array normed = RmsNorm(hidden, prefix + ".input_layernorm");
    mx::array mixed = normed;
    if (backbone_.is_linear_layer(layer)) {
      omni_common::GatedDeltaOutput output = GatedDeltaLayer(
          normed, prefix, *caches[layer].gated_delta, first_states != nullptr);
      caches[layer].gated_delta = output.state;
      if (first_states != nullptr) {
        (*first_states)[layer] = output.first_state;
      } else {
      }
      mixed = output.hidden;
    } else {
      mixed = AttentionLayer(normed, prefix, caches[layer].attention);
    }
    const mx::array residual = mx::add(hidden, mixed);
    hidden = mx::add(
        residual,
        MlpLayer(RmsNorm(residual, prefix + ".post_attention_layernorm"),
                 prefix));
    if (embeddings.shape(1) > kLayerwisePromptLength) {
      mx::eval(hidden);
    } else {
    }
  }
  return hidden;
}

mx::array
ThinkerModel::ForwardLast(const mx::array &embeddings,
                          std::vector<ThinkerLayerCache> &caches) const {
  const mx::array hidden = RunLayers(embeddings, caches, nullptr);
  const int length = hidden.shape(1);
  return mx::squeeze(
      RmsNorm(SliceAxis(hidden, 1, length - 1, length), "model.norm"), 1);
}

ThinkerSpeculation
ThinkerModel::ForwardSpeculative(const mx::array &embeddings,
                                 std::vector<ThinkerLayerCache> &caches) const {
  std::vector<std::optional<omni_common::GatedDeltaState>> first_states(
      backbone_.num_hidden_layers);
  const mx::array hidden = RunLayers(embeddings, caches, &first_states);
  const int length = hidden.shape(1);
  const mx::array normed =
      RmsNorm(mx::concatenate({SliceAxis(hidden, 1, 0, 1),
                               SliceAxis(hidden, 1, length - 1, length)},
                              1),
              "model.norm");
  return {mx::squeeze(SliceAxis(normed, 1, 0, 1), 1),
          mx::squeeze(SliceAxis(normed, 1, 1, 2), 1), std::move(first_states),
          length};
}

void ThinkerModel::RollbackToFirst(
    const ThinkerSpeculation &speculation,
    std::vector<ThinkerLayerCache> &caches) const {
  for (int layer = 0; layer < backbone_.num_hidden_layers; ++layer) {
    if (backbone_.is_linear_layer(layer)) {
      caches[layer].gated_delta = speculation.first_states[layer];
    } else {
      caches[layer].attention.Trim(speculation.length - 1);
    }
  }
}

mx::array ThinkerModel::NextToken(const mx::array &hidden, int biased_token,
                                  float bias) const {
  mx::array logits = mx::reshape(
      mx::astype(checkpoint_.Linear(hidden, output_layer_), mx::float32), {-1});
  if (biased_token >= 0) {
    const mx::array token = mx::array({biased_token});
    logits = mx::put_along_axis(
        logits, token,
        mx::add(mx::take(logits, token, 0), mx::array(bias, mx::float32)), 0);
  } else {
  }
  return mx::argmax(logits);
}

mx::array ThinkerModel::ControlLogits(const mx::array &hidden) const {
  return mx::reshape(
      mx::astype(control_rows_.Linear(hidden, kControlRows), mx::float32), {3});
}

} // namespace amphionlive
