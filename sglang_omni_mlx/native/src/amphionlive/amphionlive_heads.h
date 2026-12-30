// SPDX-License-Identifier: Apache-2.0
// AmphionLive's duplex heads: the user audio projector, the fusion of user
// audio with the Thinker's tokens, and the head that yields to the user. Both
// window transformers keep each layer's keys and values, so a step runs only
// its new positions.
#pragma once

#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "amphionlive/amphionlive_config.h"
#include "common/layers.h"
#include "mlx/mlx.h"

namespace amphionlive {

struct BandedWindowCache {
  // Per-layer sliding K/V cache: [1, num_heads, cached_len, head_dim]
  // where cached_len <= lookbacks[layer].
  std::vector<std::optional<mlx::core::array>> keys;
  std::vector<std::optional<mlx::core::array>> values;
  bool initialized = false;
};

class DuplexHeads {
public:
  DuplexHeads(const AmphionLiveConfig &config, mlx::core::Dtype backbone_dtype);

  // Project raw encoder frame(s) [..., encoder_dim] -> [..., hidden_size]
  // in backbone_dtype.
  mlx::core::array ProjectUser(const mlx::core::array &encoder_frames) const;

  // Control embedding row for slot (0 = YIELD_CONTROL_SLOT): [1, 1, H]
  mlx::core::array ControlEmbedding(int slot) const;

  BandedWindowCache NewFusionCache() const;
  BandedWindowCache NewYieldCache() const;

  // The Thinker's input for text and user embeddings [1, T, H]; a closed slot
  // (is_closed_slot [1, T]) drops its text. A new cache starts from a window
  // of padding.
  mlx::core::array FuseCached(const mlx::core::array &text_embeddings,
                              const mlx::core::array &user_embeddings,
                              const mlx::core::array &is_closed_slot,
                              BandedWindowCache &cache) const;

  // As FuseCached for open slots without user audio.
  mlx::core::array FuseOpenTextCached(const mlx::core::array &text_embeddings,
                                      BandedWindowCache &cache) const;

  // The logit that the reply should yield to the user, from one position's
  // hidden state and encoder frame.
  mlx::core::array
  ReadoutYieldLogitCached(const mlx::core::array &hidden_state,
                          const mlx::core::array &encoder_frame,
                          BandedWindowCache &cache, bool text_frame,
                          const std::string &readout) const;

  int fusion_history_frames() const {
    return std::max(0, config_.fusion_window_frames - 1);
  }
  mlx::core::array WindowPad() const;

private:
  mlx::core::array
  RunBandedLayerCached(const mlx::core::array &x, const std::string &prefix,
                       int num_heads, int lookback, int output_tokens,
                       std::optional<mlx::core::array> &cache_k,
                       std::optional<mlx::core::array> &cache_v,
                       const mlx::core::array &step1_mask) const;
  mlx::core::array
  RunFusionWindowCached(const mlx::core::array &projected_frames,
                        BandedWindowCache &cache) const;
  mlx::core::array
  ScoreLegacyAndResidual(const mlx::core::array &hidden_11h,
                         const mlx::core::array &audio_ctx_11d) const;

  AmphionLiveConfig config_;
  mlx::core::Dtype dtype_;
  omni_common::Checkpoint checkpoint_;

  std::vector<int> fusion_lookbacks_;
  std::vector<int> yield_lookbacks_;
  // The attention masks of a single new position, [1, heads, 1, lookback + 1].
  std::vector<mlx::core::array> cached_fusion_step1_masks_;
  std::vector<mlx::core::array> cached_yield_step1_masks_;
};

} // namespace amphionlive
