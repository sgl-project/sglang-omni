// SPDX-License-Identifier: Apache-2.0
// Qwen3.5's Gated DeltaNet layer, shared by the hybrid backbones.
#pragma once

#include <optional>
#include <string>
#include <vector>

#include "common/layers.h"
#include "mlx/mlx.h"

namespace omni_common {

struct GatedDeltaConfig {
  int key_head_count = 0;
  int key_head_dim = 0;
  int value_head_count = 0;
  int value_head_dim = 0;
  int convolution_kernel_size = 0;
  float norm_eps = 1e-6f;

  int key_dim() const { return key_head_count * key_head_dim; }
  int value_dim() const { return value_head_count * value_head_dim; }
  // Width of the convolution: queries, keys and values.
  int convolution_dim() const { return 2 * key_dim() + value_dim(); }
};

// What the layer keeps between calls.
struct GatedDeltaState {
  mlx::core::array convolution; // [batch, kernel - 1, convolution_dim]
  mlx::core::array recurrent;   // [batch, Hv, Dv, Dk] float32
};

GatedDeltaState ZeroGatedDeltaState(const GatedDeltaConfig &config, int batch,
                                    mlx::core::Dtype dtype);

// The input's projections [batch, time, ...]; a checkpoint may store them
// apart or as one matrix.
struct GatedDeltaProjections {
  mlx::core::array qkv;   // convolution_dim
  mlx::core::array gate;  // value_dim
  mlx::core::array beta;  // value_head_count
  mlx::core::array alpha; // value_head_count, in the dtype its sum with
                          // dt_bias is computed in
};

struct GatedDeltaOutput {
  mlx::core::array hidden;
  GatedDeltaState state;
  // The state after the first position, when asked for.
  std::optional<GatedDeltaState> first_state;
};

// Runs prefix's layer, .out_proj included, from state. With keep_first_state,
// the state after position 0 is returned too, so a caller can drop the later
// positions.
GatedDeltaOutput GatedDelta(const Checkpoint &checkpoint,
                            const std::string &prefix,
                            const GatedDeltaConfig &config,
                            const GatedDeltaProjections &projections,
                            const GatedDeltaState &state,
                            bool keep_first_state = false);

} // namespace omni_common
