// SPDX-License-Identifier: Apache-2.0
// Unified AmphionLive Thinker backbone on MLX:
// - Qwen3.5 Hybrid (24 Gated DeltaNet + 8 Full-Attn, 9B)
// - Qwen3 Dense (28/36 Full-Attn, 1.7B / 4B)
// Supports mixed-bit load-time quantization, pre-quantized MLX checkpoints,
// fused QKV / Gate+Up / GDN projections, and pre-added Qwen3.5 RMSNorm gains.
#pragma once

#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "amphionlive/amphionlive_config.h"
#include "common/kv_cache.h"
#include "common/layers.h"
#include "mlx/mlx.h"

namespace amphionlive {

struct ThinkerLayerCache {
  // Full-attention layer cache
  omni_common::KVCache attention;
  // Linear-attention (Gated DeltaNet) layer state
  std::optional<mlx::core::array> conv_state;      // [1, kernel-1, conv_dim]
  std::optional<mlx::core::array> recurrent_state; // [1, n_v, d_v, d_k] fp32
};

struct ThinkerForwardResult {
  // Last token normed hidden state [1, hidden_size] (backbone dtype)
  mlx::core::array last_hidden;
  // Last token logits [vocab_size] (float32)
  mlx::core::array last_logits;
};

struct ThinkerCheckpoint1Result {
  // Final normed hidden state of token 0 [1, hidden_size]
  mlx::core::array first_hidden;
  // Final normed hidden state of token T-1 [1, hidden_size]
  mlx::core::array last_hidden;
  // Exact per-layer GDN (conv_state, recurrent_state) snapshots right after
  // token 0! (For Full-Attention layers, caller rolls back via Trim(T - 1).)
  std::vector<ThinkerLayerCache> gdn_checkpoint1;
};

class ThinkerModel {
public:
  ThinkerModel(const AmphionLiveConfig &config, const RuntimeOptions &options);

  std::vector<ThinkerLayerCache> NewCaches() const;

  // Token IDs [1, T] -> embeddings [1, T, hidden_size] in backbone dtype.
  mlx::core::array EmbedTokens(const mlx::core::array &ids) const;
  mlx::core::array EmbedTokenIds(const std::vector<int> &ids) const;

  // Run all layers over pre-fused embeddings [1, T, hidden_size], advancing
  // caches. Returns the normed hidden state of the LAST token [1, H] and
  // optionally computes its logits [vocab_size] in float32.
  ThinkerForwardResult ForwardLast(const mlx::core::array &embeddings,
                                   std::vector<ThinkerLayerCache> &caches,
                                   bool compute_logits = true) const;

  // Single weight-scan multi-token forward (T >= 2) that advances `caches` to
  // t=T while ALSO saving the exact t=1 GDN checkpoint (for lossless T=2
  // closed-slot speculation and T=6 speculative header co-prefill!).
  ThinkerCheckpoint1Result
  ForwardWithCheckpoint1(const mlx::core::array &embeddings,
                         std::vector<ThinkerLayerCache> &caches) const;

  // Roll back `caches` from t=T to t=1 using `gdn_checkpoint1` (restores GDN
  // states and Trims Full-Attention KV caches by T - 1).
  void RollbackToCheckpoint1(std::vector<ThinkerLayerCache> &caches,
                             std::vector<ThinkerLayerCache> &&gdn_checkpoint1,
                             int total_tokens) const;

  // Run all layers over [1, T, H] and return ALL T final normed hidden states
  // [1, T, H] (used for lossless XML structural speculative verification!).
  mlx::core::array
  ForwardAllHidden(const mlx::core::array &embeddings,
                   std::vector<ThinkerLayerCache> &caches) const;

  // Project a single normed hidden state [1, H] to [vocab_size] float32 logits.
  mlx::core::array Logits(const mlx::core::array &normed_hidden) const;

  // Project a single normed hidden state [1, H] to greedy argmax token ID
  // (scalar int32), with optional single-token bias/mask. Uses fused custom
  // 4-bit QMV+Argmax kernel when custom_qmv_q4 is enabled.
  mlx::core::array ArgmaxLogits(const mlx::core::array &normed_hidden,
                                int bias_idx = -1, float bias_val = 0.0f) const;

  // Project [1, T, H] normed hidden states -> [T] int32 greedy argmax tokens.
  mlx::core::array
  ArgmaxLogitsBatch(const mlx::core::array &normed_hiddens) const;

  // Ultra-fast 3-row closed-slot control projection [pad, im_start, tool_open]
  // (~6 KB vs 572 MB full lm_head -> 0.005 ms vs 5.0 ms!). Returns [3] float32.
  mlx::core::array ControlLogits(const mlx::core::array &normed_hidden) const;

  // Print detailed per-op microsecond breakdown for a C=1, T=1 decode step
  // AND multi-token scaling (T=1, 2, 5, 6, 8, 250).
  void ProfileSingleTokenStep(int kv_len = 256, int iters = 30) const;

  mlx::core::Dtype dtype() const { return dtype_; }
  const BackboneConfig &backbone_config() const { return config_.backbone; }
  bool is_hybrid() const { return config_.backbone.is_hybrid(); }

private:
  mlx::core::array LinearT1(const mlx::core::array &x,
                            const std::string &prefix) const;
  mlx::core::array RmsNorm(const mlx::core::array &x,
                           const std::string &prefix) const;
  mlx::core::array Qwen35Norm(const mlx::core::array &x,
                              const std::string &prefix) const;
  mlx::core::array
  GatedDeltaLayer(const mlx::core::array &x, const std::string &prefix,
                  ThinkerLayerCache &cache,
                  ThinkerLayerCache *checkpoint1_out = nullptr) const;
  mlx::core::array FullAttentionLayer(const mlx::core::array &x,
                                      const std::string &prefix,
                                      omni_common::KVCache &cache) const;
  mlx::core::array MlpLayer(const mlx::core::array &x,
                            const std::string &prefix) const;

  AmphionLiveConfig config_;
  RuntimeOptions options_;
  omni_common::Checkpoint checkpoint_;
  mlx::core::Dtype dtype_ = mlx::core::bfloat16;
  int rotary_dims_ = 0;
  std::vector<bool> is_linear_layer_;
  bool has_separate_lm_head_ = false;
  bool has_output_projection_ = false;
  bool norm_gain_pre_added_ = false;
  bool fused_qkv_ = false;
  bool fused_gdn_ = false;
  bool fused_mlp_ = false;

  // Pre-extracted 3-row control lm_head [pad, im_start, tool_open]
  std::optional<mlx::core::array> control_lm_w_;
  std::optional<mlx::core::array> control_lm_s_;
  std::optional<mlx::core::array> control_lm_b_;
  int control_lm_bits_ = 0;
  int control_lm_gs_ = 64;
  std::string control_lm_mode_ = "affine";
};

} // namespace amphionlive
