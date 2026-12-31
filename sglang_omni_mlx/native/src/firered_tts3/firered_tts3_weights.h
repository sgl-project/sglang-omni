// SPDX-License-Identifier: Apache-2.0
// Weight lookups the FireRedTTS3 modules share.
#pragma once

#include <string>

#include "common/layers.h"
#include "mlx/mlx.h"

namespace firered_tts3 {

inline std::string JoinPrefix(const std::string &prefix,
                              const std::string &suffix) {
  return prefix.empty() ? suffix : prefix + "." + suffix;
}

// The dtype prefix's layer computes in, whether or not it is quantized.
inline mlx::core::Dtype LayerDtype(const omni_common::Checkpoint &checkpoint,
                                   const std::string &prefix) {
  const bool is_quantized = checkpoint.Has(prefix + ".scales");
  return checkpoint.Weight(prefix + (is_quantized ? ".scales" : ".weight"))
      .dtype();
}

// Throws std::invalid_argument unless prefix's linear layer has these sizes.
inline void RequireLinearShape(const omni_common::Checkpoint &checkpoint,
                               const std::string &prefix, int out_features,
                               int in_features, bool require_bias) {
  if (!checkpoint.Has(prefix + ".scales")) {
    checkpoint.RequireShape(prefix + ".weight", {out_features, in_features});
  } else {
  }
  if (require_bias || checkpoint.Has(prefix + ".bias")) {
    checkpoint.RequireShape(prefix + ".bias", {out_features});
  } else {
  }
}

} // namespace firered_tts3
