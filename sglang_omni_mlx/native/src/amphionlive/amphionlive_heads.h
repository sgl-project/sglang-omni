// SPDX-License-Identifier: Apache-2.0
// DuplexHeads on MLX: AudioProjector, UserChannelFusion (causal banded window
// transformer), control_embedding/control_head, and CausalAudioYieldHead.
// Supports both exact stateless windowed evaluation AND O(1)-token per-layer
// Causal Banded KV-Cache (10x-14.5x FLOP reduction, mathematically identical!).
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
  DuplexHeads(const AmphionLiveConfig &config, const RuntimeOptions &options,
              mlx::core::Dtype backbone_dtype);

  // Project raw encoder frame(s) [..., encoder_dim] -> [..., hidden_size]
  // in backbone_dtype.
  mlx::core::array ProjectUser(const mlx::core::array &encoder_frames) const;

  // Control embedding row for slot (0 = YIELD_CONTROL_SLOT): [1, 1, H]
  mlx::core::array ControlEmbedding(int slot) const;

  // Create fresh empty per-session causal KV caches for fusion and yield heads.
  BandedWindowCache NewFusionCache() const;
  BandedWindowCache NewYieldCache() const;

  // Stateless windowed Fusion (exact reference path):
  std::pair<mlx::core::array, mlx::core::array>
  Fuse(const mlx::core::array &text_embeddings,
       const mlx::core::array &user_embeddings,
       const mlx::core::array &is_closed_slot,
       const std::optional<mlx::core::array> &history) const;

  // Cached O(T) Fusion (10x fewer FLOPs on T=1 steady-state steps!):
  // When cache.initialized == false, automatically left-pads with
  // fusion_history_frames() window_pad tokens and seeds all layer KV caches.
  mlx::core::array FuseCached(const mlx::core::array &text_embeddings,
                              const mlx::core::array &user_embeddings,
                              const mlx::core::array &is_closed_slot,
                              BandedWindowCache &cache) const;

  // Stateless FuseOpenText (no user audio).
  struct OpenTextFusion {
    mlx::core::array fused;
    mlx::core::array projected;
    mlx::core::array history;
  };
  OpenTextFusion
  FuseOpenText(const mlx::core::array &text_embeddings,
               const std::optional<mlx::core::array> &history) const;

  // Cached O(T) FuseOpenText (no user audio).
  mlx::core::array FuseOpenTextCached(const mlx::core::array &text_embeddings,
                                      BandedWindowCache &cache) const;

  // Stateless yield readout (exact reference path):
  std::pair<mlx::core::array, std::optional<mlx::core::array>>
  ReadoutYieldLogit(const mlx::core::array &hidden_state,
                    const mlx::core::array &encoder_frame,
                    const std::optional<mlx::core::array> &audio_history,
                    bool text_frame, const std::string &readout) const;

  // Cached O(1) yield readout (14.5x fewer FLOPs per 80 ms frame!):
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
  RunBandedLayer(const mlx::core::array &x, const std::string &prefix,
                 int num_heads, int lookback, int output_tokens,
                 const std::optional<mlx::core::array> &precomputed_mask) const;
  mlx::core::array
  RunBandedLayerCached(const mlx::core::array &x, const std::string &prefix,
                       int num_heads, int lookback, int output_tokens,
                       std::optional<mlx::core::array> &cache_k,
                       std::optional<mlx::core::array> &cache_v,
                       const mlx::core::array &step1_mask) const;
  mlx::core::array RunFusionWindow(const mlx::core::array &projected_frames,
                                   int output_tokens,
                                   int left_pad_frames) const;
  mlx::core::array
  RunFusionWindowCached(const mlx::core::array &projected_frames,
                        BandedWindowCache &cache) const;
  mlx::core::array
  ScoreLegacyAndResidual(const mlx::core::array &hidden_11h,
                         const mlx::core::array &audio_ctx_11d) const;

  AmphionLiveConfig config_;
  RuntimeOptions options_;
  mlx::core::Dtype dtype_;
  omni_common::Checkpoint checkpoint_;

  std::vector<int> fusion_lookbacks_;
  std::vector<int> yield_lookbacks_;
  // Precomputed masks for stateless steady-state (full window)
  std::vector<mlx::core::array> steady_fusion_masks_;
  std::vector<mlx::core::array> steady_yield_masks_;
  // Precomputed 1-query masks [1, H, 1, lookback+1] for cached O(1) steps!
  std::vector<mlx::core::array> cached_fusion_step1_masks_;
  std::vector<mlx::core::array> cached_yield_step1_masks_;
};

} // namespace amphionlive
