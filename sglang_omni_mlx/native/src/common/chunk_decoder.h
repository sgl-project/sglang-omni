// SPDX-License-Identifier: Apache-2.0
// Long audio decoded in batches of chunks by an encoder-decoder model whose
// decoder attends to each chunk's encoder output.
#pragma once

#include <atomic>
#include <cstddef>
#include <functional>
#include <optional>
#include <utility>
#include <vector>

#include "common/chunk_tokens.h"
#include "common/kv_cache.h"
#include "mlx/mlx.h"

namespace omni_common {

// The model DecodeChunks runs.
struct ChunkModel {
  // 16 kHz samples to the memory the decoder attends to, [1, frames, width].
  std::function<mlx::core::array(const std::vector<float> &samples)> encode;
  // Token ids [rows, length] placed from start_position on, to the logits of
  // each row's last position [rows, vocabulary]. memory_mask, additive [rows,
  // 1, 1, frames], hides the memory frames past a shorter row's.
  std::function<mlx::core::array(
      const mlx::core::array &token_ids, int start_position,
      const mlx::core::array &memory,
      const std::optional<mlx::core::array> &memory_mask,
      std::vector<DecoderLayerCache> &caches)>
      decode;
  int decoder_layer_count = 0;
  int max_positions = 0;
  int end_of_text_id = 0;
};

// The tokens of each of chunks, [start, end) sample ranges, decoded eight at a
// time as rows of one batch; the chunks after a spent budget are left out.
// Throws GenerationCancelled once cancel is set.
std::vector<ChunkTokens>
DecodeChunks(const ChunkModel &model, const std::vector<float> &samples,
             const std::vector<std::pair<size_t, size_t>> &chunks,
             const ChunkDecodeOptions &options,
             const std::atomic<bool> &cancel);

} // namespace omni_common
