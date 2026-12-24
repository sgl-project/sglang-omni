// SPDX-License-Identifier: Apache-2.0
// Per-layer key/value cache shared by the native decoders.
#pragma once

#include <optional>
#include <utility>
#include <vector>

#include "mlx/mlx.h"

namespace omni_common {

// Positions a cache grows by when it runs out of room.
inline constexpr int kKvCacheStepTokens = 256;

// Per-layer key/value cache that grows in fixed steps, or retains the newest
// window_size - 1 positions across calls when constructed with a positive
// sliding window while offset() keeps tracking cumulative positions for RoPE.
// Keys and values may differ in head width, as in MLA.
class KVCache {
public:
  explicit KVCache(int window_size = -1);

  std::pair<mlx::core::array, mlx::core::array>
  UpdateAndFetch(const mlx::core::array &keys, const mlx::core::array &values);
  // Drops the newest token_count positions; the next update overwrites them.
  // Only valid on an unbounded cache (window_size == -1).
  void Trim(int token_count);
  // Keeps the batch rows at indices, int32 [rows], in their order.
  void KeepRows(const mlx::core::array &rows);
  int offset() const { return offset_; }
  int window_size() const { return window_size_; }
  // The cache's buffers, to evaluate; empty before the first update.
  std::vector<mlx::core::array> Arrays() const;
  // The filled keys and values, [batch, kv_heads, length, head_dim].
  std::pair<mlx::core::array, mlx::core::array> Filled() const;

private:
  std::optional<mlx::core::array> keys_;
  std::optional<mlx::core::array> values_;
  int offset_ = 0;
  int window_size_ = -1;
};

} // namespace omni_common
