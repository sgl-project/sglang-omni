// SPDX-License-Identifier: Apache-2.0
#include "haru/haru_head.h"

#include <cmath>

namespace haru {

namespace mx = mlx::core;

namespace {

constexpr int kFrequencyDim = 256;
// The ScalarEmbed sinusoidal frequency base.
constexpr float kFrequencyBase = 10000.0f;

// x sliced to [begin, end) along its last axis.
mx::array SliceLast(const mx::array &x, int begin, int end) {
  mx::Shape start(x.ndim(), 0);
  mx::Shape stop = x.shape();
  start.back() = begin;
  stop.back() = end;
  return mx::slice(x, start, stop);
}

// rms norm computed in float32 with no gain, back in x's dtype.
mx::array HeadRmsNorm(const mx::array &x, float eps) {
  return mx::astype(
      mx::fast::rms_norm(mx::astype(x, mx::float32), std::nullopt, eps),
      x.dtype());
}

// The sinusoidal frequency basis [128], shared by every scalar embedding.
mx::array Frequencies() {
  const int half = kFrequencyDim / 2;
  const mx::array index = mx::arange(0, half, mx::float32);
  return mx::exp(mx::multiply(
      mx::array(-std::log(kFrequencyBase), mx::float32),
      mx::divide(index, mx::array(static_cast<float>(half), mx::float32))));
}

} // namespace

MeanFlowHead::MeanFlowHead(const omni_common::Checkpoint &checkpoint,
                           const HeadConfig &config)
    : checkpoint_(checkpoint), config_(config),
      dtype_(checkpoint.Weight("head.cond_proj.weight").dtype()),
      frequencies_(Frequencies()),
      time_embedding_(ScalarEmbed("head.t_embed", mx::array(0.0f, dtype_))),
      interval_embedding_(ScalarEmbed(
          "head.dt_embed", mx::array(config.interval_embed, dtype_))),
      step_embedding_(ScalarEmbed("head.h_embed",
                                  mx::array(1.0f / config.num_steps, dtype_))) {
  mx::eval({time_embedding_, interval_embedding_, step_embedding_});
  sample_ = mx::compile([this](const std::vector<mx::array> &inputs) {
    return std::vector<mx::array>{SampleGraph(inputs[0], inputs[1], inputs[2])};
  });
}

mx::array MeanFlowHead::ScalarEmbed(const std::string &prefix,
                                    const mx::array &value) const {
  const mx::array angles = mx::multiply(value, frequencies_); // [128]
  const mx::array features =
      mx::astype(mx::concatenate({mx::cos(angles), mx::sin(angles)}, -1),
                 dtype_); // [256]
  const mx::array h = checkpoint_.Linear(features, prefix + ".fc1");
  return checkpoint_.Linear(omni_common::Silu(h), prefix + ".fc2");
}

mx::array MeanFlowHead::Velocity(const mx::array &z, const mx::array &c) const {
  const int hidden = config_.hidden_size;
  mx::array x = checkpoint_.Linear(z, "head.latent_proj");
  const mx::array conditioned = omni_common::Silu(c);
  for (int i = 0; i < config_.num_layers; ++i) {
    const std::string prefix = "head.layers." + std::to_string(i);
    const mx::array modulation =
        checkpoint_.Linear(conditioned, prefix + ".ada"); // [B, 3*H]
    const mx::array shift = SliceLast(modulation, 0, hidden);
    const mx::array scale = SliceLast(modulation, hidden, 2 * hidden);
    const mx::array gate = SliceLast(modulation, 2 * hidden, 3 * hidden);
    const mx::array h =
        mx::multiply(HeadRmsNorm(x, config_.norm_eps),
                     checkpoint_.Weight(prefix + ".norm.weight"));
    const mx::array modulated = mx::add(
        mx::multiply(h,
                     mx::add(omni_common::Scalar(1.0f, scale.dtype()), scale)),
        shift);
    const mx::array ffn = checkpoint_.Linear(
        mx::multiply(omni_common::Silu(checkpoint_.Linear(
                         modulated, prefix + ".ffn.gate_proj")),
                     checkpoint_.Linear(modulated, prefix + ".ffn.up_proj")),
        prefix + ".ffn.down_proj");
    x = mx::add(x, mx::multiply(gate, ffn));
  }
  const mx::array final_modulation =
      checkpoint_.Linear(conditioned, "head.final.ada"); // [B, 2*H]
  const mx::array shift = SliceLast(final_modulation, 0, hidden);
  const mx::array scale = SliceLast(final_modulation, hidden, 2 * hidden);
  const mx::array out = mx::add(
      mx::multiply(HeadRmsNorm(x, config_.norm_eps),
                   mx::add(omni_common::Scalar(1.0f, scale.dtype()), scale)),
      shift);
  return checkpoint_.Linear(out, "head.final.proj");
}

mx::array MeanFlowHead::Sample(const mx::array &hidden, const mx::array &noise,
                               float guidance) const {
  return sample_({hidden, noise, mx::array(1.0f - 1.0f / guidance, dtype_)})[0];
}

mx::array MeanFlowHead::SampleGraph(const mx::array &hidden,
                                    const mx::array &noise,
                                    const mx::array &guidance_strength) const {
  const float step_size = 1.0f / config_.num_steps;
  mx::array conditioning =
      mx::add(checkpoint_.Linear(hidden, "head.cond_proj"), time_embedding_);
  conditioning = mx::add(conditioning, interval_embedding_);
  conditioning = mx::add(conditioning, step_embedding_);
  conditioning =
      mx::add(conditioning, ScalarEmbed("head.omega_embed", guidance_strength));
  // Float32 noise would promote every matmul of the velocity network.
  mx::array latents = mx::astype(noise, dtype_);
  for (int step = 0; step < config_.num_steps; ++step) {
    latents = mx::add(
        latents, mx::multiply(omni_common::Scalar(step_size, latents.dtype()),
                              Velocity(latents, conditioning)));
  }
  return latents;
}

} // namespace haru
