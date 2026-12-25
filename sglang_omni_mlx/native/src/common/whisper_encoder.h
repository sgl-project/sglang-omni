// SPDX-License-Identifier: Apache-2.0
// The Whisper audio encoder MOSS-Transcribe-Diarize, ARK-ASR and AuK's
// Qwen2.5-Omni audio tower share: the checkpoint's conv weights in MLX's
// layout, and one encoder layer. Each model keeps its own positions (MOSS's
// learned table, ARK-ASR's rotary, AuK's sinusoids) and adapter.
#pragma once

#include <optional>
#include <string>

#include "common/layers.h"
#include "mlx/mlx.h"

namespace omni_common {

// The checkpoint keeps PyTorch's Conv1d layout [out, in, kernel]; MLX takes
// [out, kernel, in]. Transposes the 3-dim weights under prefix + ".conv".
WeightMap WhisperConvMlxLayout(WeightMap weights, const std::string &prefix);

// One pre-norm encoder layer: self-attention with a residual, then a GELU MLP
// with a residual, under prefix + ".layers.N". With rotary_query_key the
// queries and keys get rotary positions over the first half of each head in
// adjacent pairs (ARK-ASR); MOSS adds its learned positions before the layers
// and passes false. key_mask, when set, is [batch, 1, 1, length]: the keys
// each row attends to, boolean, for windows padded to one length, or what to
// add to each key's scores.
mlx::core::array WhisperEncoderLayer(
    const Checkpoint &checkpoint, const mlx::core::array &x,
    const std::string &layer_prefix, int head_count, bool rotary_query_key,
    const std::optional<mlx::core::array> &key_mask = std::nullopt);

} // namespace omni_common
