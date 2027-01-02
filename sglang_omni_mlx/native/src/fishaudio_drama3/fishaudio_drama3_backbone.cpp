// SPDX-License-Identifier: Apache-2.0
// Drama 3's backbone: gated delta and gated attention layers, each followed by
// a mixture of experts, over frame embeddings.
#include <cmath>
#include <optional>
#include <vector>

#include "common/kv_cache.h"
#include "fishaudio_drama3/fishaudio_drama3_model.h"

namespace fishaudio_drama3 {

namespace mx = mlx::core;

using omni_common::SliceLast;

namespace {

constexpr const char *kBackbone = "backbone.model";
// Expert gathers sort their rows once a call routes this many.
constexpr int kSortedExpertRows = 64;

} // namespace

mx::array Drama3Model::Fp32Norm(const mx::array &x, const std::string &prefix,
                                float eps) const {
  return mx::astype(mx::fast::rms_norm(mx::astype(x, mx::float32),
                                       checkpoint_.Weight(prefix + ".weight"),
                                       eps),
                    x.dtype());
}

mx::array Drama3Model::Embed(const mx::array &frames) const {
  const mx::array text =
      checkpoint_.Embed(mx::squeeze(SliceLast(frames, 0, 1), -1),
                        std::string(kBackbone) + ".embed_tokens");
  const mx::array summed =
      mx::add(text, EmbeddingSum(frames, 1, 1 + backbone_codebook_count_));
  const mx::array mixed = mx::multiply(
      summed, omni_common::Scalar(
                  std::pow(1.0 + backbone_codebook_count_, -0.5), summed));
  const mx::array is_semantic =
      mx::expand_dims(IsSemantic(mx::squeeze(SliceLast(frames, 0, 1), -1)), -1);
  return mx::where(is_semantic, mixed, text);
}

mx::array Drama3Model::GatedDeltaLayer(const mx::array &x,
                                       const std::string &prefix,
                                       LayerCache &cache) const {
  const omni_common::GatedDeltaState state =
      cache.gated_delta.has_value() ? *cache.gated_delta
                                    : omni_common::ZeroGatedDeltaState(
                                          gated_delta_, x.shape(0), x.dtype());
  const omni_common::GatedDeltaOutput output =
      omni_common::GatedDelta(checkpoint_, prefix, gated_delta_,
                              {checkpoint_.Linear(x, prefix + ".in_proj_qkv"),
                               checkpoint_.Linear(x, prefix + ".in_proj_z"),
                               checkpoint_.Linear(x, prefix + ".in_proj_b"),
                               checkpoint_.Linear(x, prefix + ".in_proj_a")},
                              state);
  cache.gated_delta = output.state;
  return output.hidden;
}

mx::array Drama3Model::AttentionLayer(const mx::array &x,
                                      const std::string &prefix,
                                      omni_common::KVCache &cache) const {
  const int batch = x.shape(0);
  const int time = x.shape(1);
  const mx::array projected =
      mx::reshape(checkpoint_.Linear(x, prefix + ".q_proj"),
                  {batch, time, attention_head_count_, 2 * head_dim_});
  mx::array queries = SliceLast(projected, 0, head_dim_);
  const mx::array gate = mx::reshape(
      SliceLast(projected, head_dim_, 2 * head_dim_), {batch, time, -1});
  queries = mx::transpose(Fp32Norm(queries, prefix + ".q_norm", rms_norm_eps_),
                          {0, 2, 1, 3});
  mx::array keys = mx::transpose(
      Fp32Norm(mx::reshape(checkpoint_.Linear(x, prefix + ".k_proj"),
                           {batch, time, key_value_head_count_, head_dim_}),
               prefix + ".k_norm", rms_norm_eps_),
      {0, 2, 1, 3});
  const mx::array values = mx::transpose(
      mx::reshape(checkpoint_.Linear(x, prefix + ".v_proj"),
                  {batch, time, key_value_head_count_, head_dim_}),
      {0, 2, 1, 3});
  queries = mx::fast::rope(queries, rotary_dims_, false, rope_theta_, 1.0f,
                           cache.offset());
  keys = mx::fast::rope(keys, rotary_dims_, false, rope_theta_, 1.0f,
                        cache.offset());
  const auto [cached_keys, cached_values] = cache.UpdateAndFetch(keys, values);
  const mx::array attended = mx::fast::scaled_dot_product_attention(
      queries, cached_keys, cached_values,
      static_cast<float>(std::pow(static_cast<double>(head_dim_), -0.5)),
      /*window_size=*/-1, time > 1 ? "causal" : "");
  const mx::array output =
      mx::reshape(mx::transpose(attended, {0, 2, 1, 3}), {batch, time, -1});
  return checkpoint_.Linear(mx::multiply(output, mx::sigmoid(gate)),
                            prefix + ".o_proj");
}

mx::array Drama3Model::MixtureOfExperts(const mx::array &x,
                                        const std::string &prefix,
                                        const std::atomic<bool> &cancel) const {
  const mx::array gates = mx::softmax(checkpoint_.Linear(x, prefix + ".gate"),
                                      std::vector<int>{-1}, true);
  const mx::array experts =
      SliceLast(mx::argpartition(gates, expert_count_ - experts_per_token_, -1),
                expert_count_ - experts_per_token_, expert_count_);
  mx::array scores = mx::take_along_axis(gates, experts, -1);
  scores = mx::divide(scores, mx::sum(scores, -1, true));

  mx::array combined = x;
  if (expert_cache_) {
    combined = expert_cache_->Routed(x, experts, scores, prefix + ".switch_mlp",
                                     checkpoint_, &cancel);
  } else {
    // Rows [..., 1, 1, dim] per token, each gathered by its experts; once
    // enough rows route, they are sorted by expert so weights stream in order.
    const std::string switch_prefix = prefix + ".switch_mlp";
    const bool is_sorted = experts.size() >= kSortedExpertRows;
    mx::array rows = mx::expand_dims(x, {-2, -3});
    mx::array expert_ids = experts;
    std::optional<mx::array> inverse_order;
    if (is_sorted) {
      const mx::array flat_experts = mx::flatten(experts);
      const mx::array order = mx::argsort(flat_experts);
      inverse_order = mx::argsort(order);
      rows = mx::take(
          mx::flatten(rows, 0, -3),
          mx::floor_divide(order, mx::array(experts_per_token_, order.dtype())),
          0);
      expert_ids = mx::take(flat_experts, order);
    } else {
    }
    const auto expert_linear = [&](const mx::array &input,
                                   const std::string &name) {
      const std::string weight_prefix = switch_prefix + "." + name;
      const omni_common::QuantizationConfig &quantization =
          checkpoint_.Quantization(weight_prefix);
      return mx::gather_qmm(
          input, checkpoint_.Weight(weight_prefix + ".weight"),
          checkpoint_.Weight(weight_prefix + ".scales"),
          checkpoint_.Weight(weight_prefix + ".biases"), std::nullopt,
          expert_ids, true, quantization.group_size, quantization.bits,
          quantization.mode, std::nullopt, is_sorted);
    };
    const mx::array up = expert_linear(rows, "up_proj");
    const mx::array gate = expert_linear(rows, "gate_proj");
    mx::array routed = expert_linear(Swiglu(gate, up), "down_proj");
    if (is_sorted) {
      mx::Shape unsorted_shape = experts.shape();
      unsorted_shape.push_back(routed.shape(-2));
      unsorted_shape.push_back(routed.shape(-1));
      routed = mx::reshape(mx::take(routed, *inverse_order, 0), unsorted_shape);
    } else {
    }
    routed = mx::squeeze(routed, -2);
    combined = mx::sum(mx::multiply(routed, mx::expand_dims(scores, -1)), -2);
  }

  const std::string shared_prefix = prefix + ".shared_expert";
  const mx::array shared = checkpoint_.Linear(
      Swiglu(checkpoint_.Linear(x, shared_prefix + ".gate_proj"),
             checkpoint_.Linear(x, shared_prefix + ".up_proj")),
      shared_prefix + ".down_proj");
  const mx::array shared_gated = mx::multiply(
      mx::sigmoid(checkpoint_.Linear(x, prefix + ".shared_expert_gate")),
      shared);
  return mx::add(combined, shared_gated);
}

mx::array Drama3Model::Backbone(const mx::array &embeddings,
                                std::vector<LayerCache> &caches,
                                const std::atomic<bool> &cancel) const {
  mx::array hidden = embeddings;
  for (int layer = 0; layer < layer_count_; ++layer) {
    const std::string prefix =
        std::string(kBackbone) + ".layers." + std::to_string(layer);
    const bool is_linear = (layer + 1) % 4 != 0;
    const mx::array normed =
        Fp32Norm(hidden, prefix + ".input_layernorm", rms_norm_eps_);
    const mx::array mixed =
        is_linear
            ? GatedDeltaLayer(normed, prefix + ".linear_attn", caches[layer])
            : AttentionLayer(normed, prefix + ".self_attn",
                             caches[layer].attention);
    const mx::array residual = mx::add(hidden, mixed);
    hidden = mx::add(
        residual, MixtureOfExperts(
                      Fp32Norm(residual, prefix + ".post_attention_layernorm",
                               rms_norm_eps_),
                      prefix + ".mlp", cancel));
  }
  return Fp32Norm(hidden, std::string(kBackbone) + ".norm", rms_norm_eps_);
}

} // namespace fishaudio_drama3
