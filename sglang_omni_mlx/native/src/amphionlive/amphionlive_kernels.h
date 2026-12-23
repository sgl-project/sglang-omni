// SPDX-License-Identifier: Apache-2.0
// Custom fused Metal kernels (via mx::fast::metal_kernel) engineered for C=1,
// T=1 80 ms full-duplex decoding on Apple Silicon:
// - FusedAddRmsNorm: residual add + FP32-accurate RMSNorm in 1 dispatch
// - FusedSwigluSplit: split(gate_up) + SiLU * up in 1 dispatch (zero slice
// copy)
// - FusedGdnPreStepT1: conv_state shift + causal depthwise Conv1d(k=4) + SiLU +
//   Q/K L2-norm + beta + decay in 1 dispatch (replaces 15 ops/layer x 24
//   layers!)
// - FusedGdnPostRmsSwigluT1: RMSNorm(gdu_out, w) * SiLU(z) in 1 dispatch
// - FusedAttnPrepT1: QKV deinterleave + Q/K RMSNorm + partial/full RoPE +
//   head transpose in 1 dispatch (replaces 16 ops/layer!)
#pragma once

#include <utility>
#include <vector>

#include "mlx/mlx.h"

namespace amphionlive {

struct AddRmsNormOut {
  mlx::core::array residual; // [1, 1, H]
  mlx::core::array normed;   // [1, 1, H]
};

// Computes residual = x + y, normed = rms_norm(residual, weight, eps) in one
// Metal threadgroup pass (T=1, B=1). Supports bf16/fp16/fp32 weights (including
// pre-added fp32 Qwen3.5 gains).
AddRmsNormOut FusedAddRmsNormT1(const mlx::core::array &x,
                                const mlx::core::array &y,
                                const mlx::core::array &weight, float eps);

// Computes silu(gu[..., :I]) * gu[..., I:] in 1 pass (zero SliceLast copies).
mlx::core::array FusedSwigluSplit(const mlx::core::array &gate_up);

struct GdnPreStepOut {
  mlx::core::array q;         // [1, 1, n_k, d_k]
  mlx::core::array k;         // [1, 1, n_k, d_k]
  mlx::core::array v;         // [1, 1, n_v, d_v]
  mlx::core::array next_conv; // [1, 3, conv_dim]
  mlx::core::array decay;     // [1, 1, n_v] float32
  mlx::core::array beta;      // [1, 1, n_v]
};

// Single-kernel GDN pre-recurrence for C=1, T=1, kernel_dim=4, d_k=d_v=128:
// all: [1, 1, conv_dim + value_dim + 2*n_v] (from fused in_proj_all)
// prev_conv: [1, 3, conv_dim]
// conv_w: [conv_dim, 4, 1] (MLX conv1d layout)
// a_log: [n_v], dt_bias: [n_v]
GdnPreStepOut FusedGdnPreStepT1(const mlx::core::array &all,
                                const mlx::core::array &prev_conv,
                                const mlx::core::array &conv_w,
                                const mlx::core::array &a_log,
                                const mlx::core::array &dt_bias, int n_k,
                                int n_v, int head_dim);

// Single-kernel GDN post-recurrence for C=1, T=1, d_v=128:
// gdu_out: [1, 1, n_v, 128]
// all: [1, 1, conv_dim + value_dim + 2*n_v] (reads z directly from
// [conv_dim..]) norm_w: [128] Returns [1, 1, n_v * 128] ready for out_proj.
mlx::core::array FusedGdnPostRmsSwigluT1(const mlx::core::array &gdu_out,
                                         const mlx::core::array &all,
                                         const mlx::core::array &norm_w,
                                         int conv_dim, int n_v, int head_dim,
                                         float eps);

struct AttnPrepOut {
  mlx::core::array q;    // [1, n_heads, 1, head_dim]
  mlx::core::array k;    // [1, n_kv_heads, 1, head_dim]
  mlx::core::array v;    // [1, n_kv_heads, 1, head_dim]
  mlx::core::array gate; // [1, 1, n_heads * head_dim] (empty if !has_gate)
};

// Single-kernel Full-Attention T=1 prep from fused qkv_proj output:
// Deinterleaves Q (and optional output gate), applies Q/K RMSNorm (with
// optional pre-added fp32 gain), applies non-traditional RoPE at `offset` over
// `rotary_dims`, and writes [1, H, 1, D] Q/K/V directly!
AttnPrepOut FusedAttnPrepT1(const mlx::core::array &qkv_all,
                            const mlx::core::array &q_norm_w,
                            const mlx::core::array &k_norm_w, int n_heads,
                            int n_kv_heads, int head_dim, int rotary_dims,
                            float rope_theta, int offset, float eps,
                            bool has_gate, bool add_one_to_norm);

// Fused transpose(attended [1, H, 1, D]) * sigmoid(gate [1, 1, H*D]) -> [1, 1,
// H*D].
mlx::core::array FusedAttnOutputGateT1(const mlx::core::array &attended,
                                       const mlx::core::array &gate);

// Specialized low-register affine 4-bit (group_size=64) QMV for C=1, T=1
// (R=4 rows/SIMD, V=8 weights/lane, 128 threads/TG -> 16 rows/TG, ~122.5 GB/s
// on Apple M5 lm_head and +5% faster on down_proj vs generic MLX qmv_fast).
// Requires K % 256 == 0, x shape [1, 1, K] or [1, K], w uint32 [N, K/8].
mlx::core::array FusedQmvQ4G64(const mlx::core::array &x,
                               const mlx::core::array &w,
                               const mlx::core::array &scales,
                               const mlx::core::array &biases);

// Fused 4-bit (group_size=64) lm_head QMV + optional single-index bias/mask
// + two-stage GPU argmax: avoids writing & re-reading the 1 MB float32 logits
// buffer and eliminates put_along_axis scatter! Returns scalar int32 token id.
// Pass bias_idx < 0 for no bias; pass bias_val = -inf to mask out bias_idx.
mlx::core::array FusedQ4LmHeadArgmax(const mlx::core::array &x,
                                     const mlx::core::array &w,
                                     const mlx::core::array &scales,
                                     const mlx::core::array &biases,
                                     int bias_idx = -1, float bias_val = 0.0f);

} // namespace amphionlive
