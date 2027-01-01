// SPDX-License-Identifier: Apache-2.0
// The token sampler the TTS models share.
#pragma once

#include "mlx/mlx.h"

namespace omni_common {

// One sampler's settings; temperature 0 or below is greedy, top_k 0 and top_p
// 1 are off.
struct SamplerConfig {
  float temperature = 0.0f;
  int top_k = 0;
  float top_p = 1.0f;
};

// A token [1, 1] from the last logits [1, vocabulary] and Gumbel noise of
// their shape: temperature, top-k, top-p, then a Gumbel-max draw, which is a
// categorical draw, in the reference samplers' order.
mlx::core::array SampleToken(const mlx::core::array &last_logits,
                             const SamplerConfig &sampler,
                             const mlx::core::array &noise);

} // namespace omni_common
