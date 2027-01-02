// SPDX-License-Identifier: Apache-2.0
#include "common/gated_delta.h"

#include <cmath>

namespace omni_common {

namespace mx = mlx::core;

namespace {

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
  const mx::array shifted = mx::add(inputs[1], inputs[2]);
  const mx::array softplus =
      mx::logaddexp(shifted, mx::array(0, shifted.dtype()));
  return {mx::exp(mx::multiply(
      mx::negative(mx::exp(mx::astype(inputs[0], mx::float32))), softplus))};
}

// The gated delta rule's per-step decay exp(-exp(A_log) * softplus(alpha +
// dt_bias)).
mx::array Decay(const mx::array &a_log, const mx::array &alpha,
                const mx::array &dt_bias) {
  static const auto compiled = mx::compile(DecayGraph, true);
  return compiled({a_log, alpha, dt_bias})[0];
}

} // namespace

GatedDeltaState ZeroGatedDeltaState(const GatedDeltaConfig &config, int batch,
                                    mx::Dtype dtype) {
  return {mx::zeros({batch, config.convolution_kernel_size - 1,
                     config.convolution_dim()},
                    dtype),
          mx::zeros({batch, config.value_head_count, config.value_head_dim,
                     config.key_head_dim},
                    mx::float32)};
}

GatedDeltaOutput GatedDelta(const Checkpoint &checkpoint,
                            const std::string &prefix,
                            const GatedDeltaConfig &config,
                            const GatedDeltaProjections &projections,
                            const GatedDeltaState &state,
                            bool keep_first_state) {
  const int batch = projections.qkv.shape(0);
  const int time = projections.qkv.shape(1);
  const int key_dim = config.key_dim();
  const int convolution_dim = config.convolution_dim();
  const int kept = config.convolution_kernel_size - 1;

  const mx::array convolution_input =
      mx::concatenate({state.convolution, projections.qkv}, 1);
  const auto convolution_state = [&](int consumed) {
    return mx::contiguous(
        SliceAxis(convolution_input, 1, consumed, consumed + kept));
  };
  const mx::array convolved = Silu(checkpoint.Conv1d(
      convolution_input, prefix + ".conv1d", 1, 0, 1, convolution_dim));

  const double inverse_scale = std::pow(config.key_head_dim, -0.5);
  // RMS normalization averages squares; L2 normalization sums them.
  const float l2_norm_eps =
      static_cast<float>(1e-6 * std::pow(inverse_scale, 2));
  mx::array q =
      mx::reshape(SliceLast(convolved, 0, key_dim),
                  {batch, time, config.key_head_count, config.key_head_dim});
  mx::array k =
      mx::reshape(SliceLast(convolved, key_dim, 2 * key_dim),
                  {batch, time, config.key_head_count, config.key_head_dim});
  const mx::array v = mx::reshape(
      SliceLast(convolved, 2 * key_dim, convolution_dim),
      {batch, time, config.value_head_count, config.value_head_dim});
  q = mx::multiply(Scalar(std::pow(inverse_scale, 2), q.dtype()),
                   mx::fast::rms_norm(q, std::nullopt, l2_norm_eps));
  k = mx::multiply(Scalar(inverse_scale, k.dtype()),
                   mx::fast::rms_norm(k, std::nullopt, l2_norm_eps));
  const mx::array beta = mx::sigmoid(projections.beta);
  const mx::array decay =
      Decay(checkpoint.Weight(prefix + ".A_log"), projections.alpha,
            checkpoint.Weight(prefix + ".dt_bias"));

  const auto update = [&](int begin, int end, const mx::array &recurrent) {
    const auto positions = [&](const mx::array &x) {
      return begin == 0 && end == time ? x : SliceAxis(x, 1, begin, end);
    };
    return mx::fast::gated_delta_update(positions(q), positions(k),
                                        positions(v), positions(decay),
                                        positions(beta), recurrent);
  };
  std::optional<GatedDeltaState> first_state;
  mx::array hidden = projections.qkv;
  mx::array recurrent = state.recurrent;
  if (keep_first_state && time > 1) {
    const std::vector<mx::array> first = update(0, 1, state.recurrent);
    const std::vector<mx::array> rest = update(1, time, first[1]);
    first_state = GatedDeltaState{convolution_state(1), first[1]};
    hidden = mx::concatenate({first[0], rest[0]}, 1);
    recurrent = rest[1];
  } else {
    const std::vector<mx::array> updated = update(0, time, state.recurrent);
    hidden = updated[0];
    recurrent = updated[1];
  }

  const mx::array normed = mx::fast::rms_norm(
      hidden, checkpoint.Weight(prefix + ".norm.weight"), config.norm_eps);
  const mx::array gate =
      mx::reshape(projections.gate, {batch, time, config.value_head_count,
                                     config.value_head_dim});
  return {checkpoint.Linear(mx::reshape(PreciseSwiglu(hidden, gate, normed),
                                        {batch, time, -1}),
                            prefix + ".out_proj"),
          {convolution_state(time), recurrent},
          first_state};
}

} // namespace omni_common
