// SPDX-License-Identifier: Apache-2.0
#include "amphionlive/amphionlive_kernels.h"

#include <cmath>
#include <stdexcept>
#include <string>

#include "mlx/fast.h"

namespace amphionlive {

namespace mx = mlx::core;

namespace {

// ---------------------------------------------------------------------------
// 1. FusedAddRmsNormT1: sum = x + y; out = rms_norm(sum, w, 1e-6f) in 1 kernel
//    Zero per-layer host buffer allocation!
const mx::fast::CustomKernelFunction &GetAddRmsNormKernel() {
  static const auto kernel = mx::fast::metal_kernel(
      "amphion_add_rms_norm_t1", {"x", "y", "w"}, {"residual", "normed"},
      R"metal(
        constexpr uint kThreads = 256;
        uint tid = thread_position_in_threadgroup.x;
        uint simd_lane = thread_index_in_simdgroup;
        uint simd_id = simdgroup_index_in_threadgroup;

        threadgroup float shared_sq[8];
        float local_sq = 0.0f;
        for (uint i = tid; i < HIDDEN_DIM; i += kThreads) {
          T s_t = T(float(x[i]) + float(y[i]));
          residual[i] = s_t;
          float s = float(s_t);
          local_sq += s * s;
        }
        float sg_sum = simd_sum(local_sq);
        if (simd_lane == 0) {
          shared_sq[simd_id] = sg_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0) {
          float v = (simd_lane < 8) ? shared_sq[simd_lane] : 0.0f;
          v = simd_sum(v);
          if (simd_lane == 0) {
            shared_sq[0] = metal::rsqrt(v / float(HIDDEN_DIM) + 1e-6f);
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = shared_sq[0];
        for (uint i = tid; i < HIDDEN_DIM; i += kThreads) {
          float s = float(residual[i]);
          normed[i] = T(s * inv_rms * float(w[i]));
        }
      )metal");
  return kernel;
}

// ---------------------------------------------------------------------------
// 2. FusedSwigluSplit: out[i] = silu(gu[i]) * gu[i + I]
// ---------------------------------------------------------------------------
const mx::fast::CustomKernelFunction &GetSwigluSplitKernel() {
  static const auto kernel =
      mx::fast::metal_kernel("amphion_swiglu_split", {"gu"}, {"out"},
                             R"metal(
        uint gid = thread_position_in_grid.x;
        if (gid >= INTER_DIM) return;
        uint row = thread_position_in_grid.y;
        uint base = row * (2 * INTER_DIM);
        float g = float(gu[base + gid]);
        float u = float(gu[base + INTER_DIM + gid]);
        float sig = 1.0f / (1.0f + metal::exp(-g));
        out[row * INTER_DIM + gid] = T((g * sig) * u);
      )metal");
  return kernel;
}

// ---------------------------------------------------------------------------
// 3. FusedGdnPreStepT1: shift conv_state + causal depthwise conv1d(k=4) + SiLU
//    + Q/K L2-norm + beta + decay in ONE single Metal dispatch!
// ---------------------------------------------------------------------------
const mx::fast::CustomKernelFunction &GetGdnPreStepKernel() {
  static const auto kernel = mx::fast::metal_kernel(
      "amphion_gdn_pre_step_t1",
      {"all_in", "prev_conv", "conv_w", "a_log", "dt_bias"},
      {"q_out", "k_out", "v_out", "next_conv", "decay_out", "beta_out"},
      R"metal(
        uint tg = threadgroup_position_in_grid.x;
        uint d = thread_position_in_threadgroup.x;
        uint simd_lane = thread_index_in_simdgroup;
        uint simd_id = simdgroup_index_in_threadgroup;
        constexpr uint kNumWarps = HEAD_DIM / 32;
        threadgroup float shared_sq[8];

        uint c = tg * HEAD_DIM + d;
        T p0 = prev_conv[c];
        T p1 = prev_conv[CONV_DIM + c];
        T p2 = prev_conv[2 * CONV_DIM + c];
        T p3 = all_in[c];

        // Update conv_state ring (shift left by 1)
        next_conv[c] = p1;
        next_conv[CONV_DIM + c] = p2;
        next_conv[2 * CONV_DIM + c] = p3;

        // 4-tap depthwise conv1d + SiLU
        uint wbase = c * 4;
        float y = float(p0) * float(conv_w[wbase + 0])
                + float(p1) * float(conv_w[wbase + 1])
                + float(p2) * float(conv_w[wbase + 2])
                + float(p3) * float(conv_w[wbase + 3]);
        float silu_y = y / (1.0f + metal::exp(-y));

        if (tg < 2 * N_K) {
          float val = float(T(silu_y));
          float sg_sum = simd_sum(val * val);
          if (simd_lane == 0) {
            shared_sq[simd_id] = sg_sum;
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (simd_id == 0) {
            float v = (simd_lane < kNumWarps) ? shared_sq[simd_lane] : 0.0f;
            v = simd_sum(v);
            if (simd_lane == 0) {
              float inv_scale = metal::rsqrt(float(HEAD_DIM));
              float l2_eps = 1e-6f * inv_scale * inv_scale;
              float inv_rms = metal::rsqrt(v / float(HEAD_DIM) + l2_eps);
              shared_sq[0] = (tg < N_K) ? (inv_rms * inv_scale * inv_scale)
                                        : (inv_rms * inv_scale);
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          T res = T(val * shared_sq[0]);
          if (tg < N_K) {
            q_out[tg * HEAD_DIM + d] = res;
          } else {
            k_out[(tg - N_K) * HEAD_DIM + d] = res;
          }
        } else {
          uint vh = tg - 2 * N_K;
          v_out[vh * HEAD_DIM + d] = T(silu_y);
          if (d == 0) {
            uint b_off = CONV_DIM + VALUE_DIM;
            uint a_off = b_off + N_V;
            float b_val = float(all_in[b_off + vh]);
            beta_out[vh] = T(1.0f / (1.0f + metal::exp(-b_val)));
            float shifted = float(all_in[a_off + vh]) + float(dt_bias[vh]);
            float softplus = (shifted > 20.0f)
                                 ? shifted
                                 : ((shifted < -20.0f)
                                        ? metal::exp(shifted)
                                        : metal::log(1.0f + metal::exp(shifted)));
            decay_out[vh] = metal::exp(-metal::exp(float(a_log[vh])) * softplus);
          }
        }
      )metal");
  return kernel;
}

// ---------------------------------------------------------------------------
// 4. FusedGdnPostRmsSwigluT1: RMSNorm(y, norm_w, 1e-6f) * SiLU(z)
const mx::fast::CustomKernelFunction &GetGdnPostKernel() {
  static const auto kernel =
      mx::fast::metal_kernel("amphion_gdn_post_rms_swiglu_t1",
                             {"gdu_out", "all_in", "norm_w"}, {"out"},
                             R"metal(
        uint h = threadgroup_position_in_grid.x;
        uint d = thread_position_in_threadgroup.x;
        uint simd_lane = thread_index_in_simdgroup;
        uint simd_id = simdgroup_index_in_threadgroup;
        constexpr uint kNumWarps = HEAD_DIM / 32;
        threadgroup float shared_sq[8];

        uint idx = h * HEAD_DIM + d;
        float val = float(gdu_out[idx]);
        float sg_sum = simd_sum(val * val);
        if (simd_lane == 0) {
          shared_sq[simd_id] = sg_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0) {
          float v = (simd_lane < kNumWarps) ? shared_sq[simd_lane] : 0.0f;
          v = simd_sum(v);
          if (simd_lane == 0) {
            shared_sq[0] = metal::rsqrt(v / float(HEAD_DIM) + 1e-6f);
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float normed = val * shared_sq[0] * float(norm_w[d]);
        float zv = float(all_in[CONV_DIM + idx]);
        float gate = zv / (1.0f + metal::exp(-zv));
        out[idx] = T(gate * normed);
      )metal");
  return kernel;
}

// ---------------------------------------------------------------------------
// 5. FusedAttnPrepT1: QKV split + optional gate + Q/K RMSNorm + RoPE + layout
//    params[0] = offset, params[1] = log_theta, params[2] = eps
// ---------------------------------------------------------------------------
const mx::fast::CustomKernelFunction &GetAttnPrepKernel() {
  static const auto kernel = mx::fast::metal_kernel(
      "amphion_attn_prep_t1", {"qkv_all", "q_norm_w", "k_norm_w", "params"},
      {"q_out", "k_out", "v_out", "gate_out"},
      R"metal(
        uint tg = threadgroup_position_in_grid.x;
        uint d = thread_position_in_threadgroup.x;
        uint simd_lane = thread_index_in_simdgroup;
        uint simd_id = simdgroup_index_in_threadgroup;
        constexpr uint kNumWarps = HEAD_DIM / 32;
        threadgroup float shared_sq[16];
        threadgroup float shared_norm[HEAD_DIM];

        constexpr uint kQProjOut = N_HEADS * HEAD_DIM * (HAS_GATE ? 2 : 1);
        constexpr uint kKvProjOut = N_KV_HEADS * HEAD_DIM;
        constexpr uint kHalfRot = ROTARY_DIMS / 2;
        float pos = params[0];
        float log_theta = params[1];
        float eps = params[2];

        if (tg < N_HEADS) {
          uint h = tg;
          uint src_q = HAS_GATE ? (h * 2 * HEAD_DIM + d) : (h * HEAD_DIM + d);
          if (HAS_GATE) {
            gate_out[h * HEAD_DIM + d] = qkv_all[h * 2 * HEAD_DIM + HEAD_DIM + d];
          }
          float val = float(qkv_all[src_q]);
          float sg_sum = simd_sum(val * val);
          if (simd_lane == 0) shared_sq[simd_id] = sg_sum;
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (simd_id == 0) {
            float v = (simd_lane < kNumWarps) ? shared_sq[simd_lane] : 0.0f;
            v = simd_sum(v);
            if (simd_lane == 0) {
              shared_sq[0] = metal::rsqrt(v / float(HEAD_DIM) + eps);
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          float w = float(q_norm_w[d]) + (ADD_ONE ? 1.0f : 0.0f);
          float normed = float(T(val * shared_sq[0] * w));
          shared_norm[d] = normed;
          threadgroup_barrier(mem_flags::mem_threadgroup);

          float out_v = normed;
          if (d < ROTARY_DIMS) {
            uint pair = (d < kHalfRot) ? d : (d - kHalfRot);
            float inv_freq = metal::exp(-float(2 * pair) * log_theta / float(ROTARY_DIMS));
            float ang = pos * inv_freq;
            float cs = metal::cos(ang);
            float sn = metal::sin(ang);
            float x1 = shared_norm[pair];
            float x2 = shared_norm[pair + kHalfRot];
            out_v = (d < kHalfRot) ? (x1 * cs - x2 * sn) : (x2 * cs + x1 * sn);
          }
          q_out[h * HEAD_DIM + d] = T(out_v);
        } else if (tg < N_HEADS + N_KV_HEADS) {
          uint kh = tg - N_HEADS;
          float val = float(qkv_all[kQProjOut + kh * HEAD_DIM + d]);
          float sg_sum = simd_sum(val * val);
          if (simd_lane == 0) shared_sq[simd_id] = sg_sum;
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (simd_id == 0) {
            float v = (simd_lane < kNumWarps) ? shared_sq[simd_lane] : 0.0f;
            v = simd_sum(v);
            if (simd_lane == 0) {
              shared_sq[0] = metal::rsqrt(v / float(HEAD_DIM) + eps);
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          float w = float(k_norm_w[d]) + (ADD_ONE ? 1.0f : 0.0f);
          float normed = float(T(val * shared_sq[0] * w));
          shared_norm[d] = normed;
          threadgroup_barrier(mem_flags::mem_threadgroup);

          float out_v = normed;
          if (d < ROTARY_DIMS) {
            uint pair = (d < kHalfRot) ? d : (d - kHalfRot);
            float inv_freq = metal::exp(-float(2 * pair) * log_theta / float(ROTARY_DIMS));
            float ang = pos * inv_freq;
            float cs = metal::cos(ang);
            float sn = metal::sin(ang);
            float x1 = shared_norm[pair];
            float x2 = shared_norm[pair + kHalfRot];
            out_v = (d < kHalfRot) ? (x1 * cs - x2 * sn) : (x2 * cs + x1 * sn);
          }
          k_out[kh * HEAD_DIM + d] = T(out_v);
        } else {
          uint vh = tg - (N_HEADS + N_KV_HEADS);
          v_out[vh * HEAD_DIM + d] =
              qkv_all[kQProjOut + kKvProjOut + vh * HEAD_DIM + d];
        }
      )metal");
  return kernel;
}

// ---------------------------------------------------------------------------
// 6. FusedAttnOutputGateT1: attended [1,H,1,D] * sigmoid(gate [1,1,H*D])
// ---------------------------------------------------------------------------
const mx::fast::CustomKernelFunction &GetAttnOutputGateKernel() {
  static const auto kernel = mx::fast::metal_kernel(
      "amphion_attn_output_gate_t1", {"attended", "gate"}, {"out"},
      R"metal(
        uint gid = thread_position_in_grid.x;
        if (gid >= TOTAL_DIM) return;
        float a = float(attended[gid]);
        float g = float(gate[gid]);
        out[gid] = T(a / (1.0f + metal::exp(-g)));
      )metal");
  return kernel;
}

// ---------------------------------------------------------------------------
// 7. FusedQmvQ4G64: Low-register affine 4-bit (group_size=64) QMV for C=1 T=1
//    R=4 rows/SIMD, V=8 weights/lane, 4 SIMDs/TG (128 threads, 16 rows/TG).
//    Exploits sum_i x_i*(s*q_i + b) = s*sum(x_i*q_i) + b*sum(x_i) with
//    compile-time K_DIM unrolling (requires K_DIM % 256 == 0).
// ---------------------------------------------------------------------------
const mx::fast::CustomKernelFunction &GetQmvQ4G64Kernel() {
  static const auto kernel = mx::fast::metal_kernel(
      "amphion_qmv_q4_g64_r4v8", {"x", "w", "scales", "biases"}, {"out"},
      R"metal(
        uint tg_row = threadgroup_position_in_grid.x * 16;
        uint sg = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint row0 = tg_row + sg * 4;
        if (row0 >= N_DIM) return;

        constexpr uint kPackedK = K_DIM / 8;
        constexpr uint kGroups = K_DIM / 64;
        uint g_lane = lane >> 3;

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint k = 0; k < K_DIM; k += 256) {
          uint col = k + lane * 8;
          uint pk = col >> 3;
          uint g = (k >> 6) + g_lane;

          float xv0 = float(x[col + 0]), xv1 = float(x[col + 1]);
          float xv2 = float(x[col + 2]), xv3 = float(x[col + 3]);
          float xv4 = float(x[col + 4]), xv5 = float(x[col + 5]);
          float xv6 = float(x[col + 6]), xv7 = float(x[col + 7]);
          float xsum = (xv0 + xv1) + (xv2 + xv3) + (xv4 + xv5) + (xv6 + xv7);

          #pragma unroll
          for (uint r = 0; r < 4; ++r) {
            uint row = min(row0 + r, uint(N_DIM - 1));
            uint q = w[row * kPackedK + pk];
            float d = float(q & 0xFu) * xv0
                    + float((q >> 4) & 0xFu) * xv1
                    + float((q >> 8) & 0xFu) * xv2
                    + float((q >> 12) & 0xFu) * xv3
                    + float((q >> 16) & 0xFu) * xv4
                    + float((q >> 20) & 0xFu) * xv5
                    + float((q >> 24) & 0xFu) * xv6
                    + float((q >> 28) & 0xFu) * xv7;
            uint sg_idx = row * kGroups + g;
            acc[r] = metal::fma(float(scales[sg_idx]), d,
                                metal::fma(float(biases[sg_idx]), xsum, acc[r]));
          }
        }
        #pragma unroll
        for (uint r = 0; r < 4; ++r) {
          float s = simd_sum(acc[r]);
          if (lane == 0 && (row0 + r) < N_DIM) {
            out[row0 + r] = T(s);
          }
        }
      )metal");
  return kernel;
}

// ---------------------------------------------------------------------------
// 8. FusedQ4LmHeadArgmax: Stage 1 (R4V8 QMV + optional bias + TG argmax ->
//    partial_vals[num_tg], partial_idxs[num_tg]) + Stage 2 (final argmax).
//    Eliminates 1 MB float32 logits write+read AND put_along_axis scatter!
// ---------------------------------------------------------------------------
const mx::fast::CustomKernelFunction &GetQ4LmHeadStage1Kernel() {
  static const auto kernel = mx::fast::metal_kernel(
      "amphion_q4_lmhead_argmax_s1",
      {"x", "w", "scales", "biases", "bias_params"}, {"part_val", "part_idx"},
      R"metal(
        uint tg_id = threadgroup_position_in_grid.x;
        uint tg_row = tg_id * 16;
        uint sg = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint row0 = tg_row + sg * 4;

        constexpr uint kPackedK = K_DIM / 8;
        constexpr uint kGroups = K_DIM / 64;
        uint g_lane = lane >> 3;

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (row0 < N_DIM) {
          for (uint k = 0; k < K_DIM; k += 256) {
            uint col = k + lane * 8;
            uint pk = col >> 3;
            uint g = (k >> 6) + g_lane;

            float xv0 = float(x[col + 0]), xv1 = float(x[col + 1]);
            float xv2 = float(x[col + 2]), xv3 = float(x[col + 3]);
            float xv4 = float(x[col + 4]), xv5 = float(x[col + 5]);
            float xv6 = float(x[col + 6]), xv7 = float(x[col + 7]);
            float xsum = (xv0 + xv1) + (xv2 + xv3) + (xv4 + xv5) + (xv6 + xv7);

            #pragma unroll
            for (uint r = 0; r < 4; ++r) {
              uint row = min(row0 + r, uint(N_DIM - 1));
              uint q = w[row * kPackedK + pk];
              float d = float(q & 0xFu) * xv0
                      + float((q >> 4) & 0xFu) * xv1
                      + float((q >> 8) & 0xFu) * xv2
                      + float((q >> 12) & 0xFu) * xv3
                      + float((q >> 16) & 0xFu) * xv4
                      + float((q >> 20) & 0xFu) * xv5
                      + float((q >> 24) & 0xFu) * xv6
                      + float((q >> 28) & 0xFu) * xv7;
              uint sg_idx = row * kGroups + g;
              acc[r] = metal::fma(float(scales[sg_idx]), d,
                                  metal::fma(float(biases[sg_idx]), xsum, acc[r]));
            }
          }
        }

        int b_idx = int(bias_params[0]);
        float b_val = bias_params[1];

        threadgroup float sg_best_val[4];
        threadgroup int sg_best_idx[4];

        float best_v = -INFINITY;
        int best_i = 0;
        #pragma unroll
        for (uint r = 0; r < 4; ++r) {
          float s = simd_sum(acc[r]);
          if (lane == 0) {
            uint row = row0 + r;
            if (row < N_DIM) {
              // Match bf16->fp32 rounding of Checkpoint::Linear + bias
              float v = float(T(s));
              if (int(row) == b_idx) {
                v += b_val;
              }
              if (v > best_v || (v == best_v && int(row) < best_i)) {
                best_v = v;
                best_i = int(row);
              }
            }
          }
        }
        if (lane == 0) {
          sg_best_val[sg] = best_v;
          sg_best_idx[sg] = best_i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0 && lane == 0) {
          float tv = sg_best_val[0];
          int ti = sg_best_idx[0];
          for (uint i = 1; i < 4; ++i) {
            if (sg_best_val[i] > tv ||
                (sg_best_val[i] == tv && sg_best_idx[i] < ti)) {
              tv = sg_best_val[i];
              ti = sg_best_idx[i];
            }
          }
          part_val[tg_id] = tv;
          part_idx[tg_id] = ti;
        }
      )metal");
  return kernel;
}

const mx::fast::CustomKernelFunction &GetArgmaxStage2Kernel() {
  static const auto kernel = mx::fast::metal_kernel(
      "amphion_argmax_stage2", {"part_val", "part_idx"}, {"best_idx"},
      R"metal(
        constexpr uint kThreads = 256;
        uint tid = thread_position_in_threadgroup.x;
        uint simd_lane = thread_index_in_simdgroup;
        uint simd_id = simdgroup_index_in_threadgroup;

        float best_v = -INFINITY;
        int best_i = 0;
        for (uint i = tid; i < NUM_PARTS; i += kThreads) {
          float v = part_val[i];
          int idx = part_idx[i];
          if (v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
          }
        }
        // SIMD reduction
        for (uint offset = 16; offset > 0; offset >>= 1) {
          float ov = simd_shuffle_down(best_v, offset);
          int oi = simd_shuffle_down(best_i, offset);
          if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
          }
        }
        threadgroup float sh_v[8];
        threadgroup int sh_i[8];
        if (simd_lane == 0) {
          sh_v[simd_id] = best_v;
          sh_i[simd_id] = best_i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
          float fv = sh_v[0];
          int fi = sh_i[0];
          for (uint s = 1; s < 8; ++s) {
            if (sh_v[s] > fv || (sh_v[s] == fv && sh_i[s] < fi)) {
              fv = sh_v[s];
              fi = sh_i[s];
            }
          }
          best_idx[0] = fi;
        }
      )metal");
  return kernel;
}

} // namespace

AddRmsNormOut FusedAddRmsNormT1(const mx::array &x, const mx::array &y,
                                const mx::array &weight, float /*eps*/) {
  const int hidden = x.shape(-1);
  const mx::Dtype dt = x.dtype();
  const auto outs = GetAddRmsNormKernel()(
      {x, y, weight}, {x.shape(), x.shape()}, {dt, dt}, {256, 1, 1},
      {256, 1, 1}, {{"T", dt}, {"HIDDEN_DIM", hidden}}, std::nullopt, false,
      {});
  return {outs[0], outs[1]};
}

mx::array FusedSwigluSplit(const mx::array &gate_up) {
  const int inter = gate_up.shape(-1) / 2;
  const int rows = static_cast<int>(gate_up.size() / gate_up.shape(-1));
  mx::Shape out_shape = gate_up.shape();
  out_shape.back() = inter;
  const mx::Dtype dt = gate_up.dtype();
  const int grid_x = ((inter + 255) / 256) * 256;
  const auto outs = GetSwigluSplitKernel()(
      {gate_up}, {out_shape}, {dt}, {grid_x, rows, 1}, {256, 1, 1},
      {{"T", dt}, {"INTER_DIM", inter}}, std::nullopt, false, {});
  return outs[0];
}

GdnPreStepOut FusedGdnPreStepT1(const mx::array &all,
                                const mx::array &prev_conv,
                                const mx::array &conv_w, const mx::array &a_log,
                                const mx::array &dt_bias, int n_k, int n_v,
                                int head_dim) {
  const int key_dim = n_k * head_dim;
  const int value_dim = n_v * head_dim;
  const int conv_dim = 2 * key_dim + value_dim;
  const int n_groups = 2 * n_k + n_v;
  const mx::Dtype dt = all.dtype();
  const auto outs =
      GetGdnPreStepKernel()({all, prev_conv, conv_w, a_log, dt_bias},
                            {{1, 1, n_k, head_dim},
                             {1, 1, n_k, head_dim},
                             {1, 1, n_v, head_dim},
                             {1, 3, conv_dim},
                             {1, 1, n_v},
                             {1, 1, n_v}},
                            {dt, dt, dt, dt, mx::float32, dt},
                            {n_groups * head_dim, 1, 1}, {head_dim, 1, 1},
                            {{"T", dt},
                             {"N_K", n_k},
                             {"N_V", n_v},
                             {"HEAD_DIM", head_dim},
                             {"CONV_DIM", conv_dim},
                             {"VALUE_DIM", value_dim}},
                            std::nullopt, false, {});
  return {outs[0], outs[1], outs[2], outs[3], outs[4], outs[5]};
}

mx::array FusedGdnPostRmsSwigluT1(const mx::array &gdu_out,
                                  const mx::array &all, const mx::array &norm_w,
                                  int conv_dim, int n_v, int head_dim,
                                  float /*eps*/) {
  const mx::Dtype dt = gdu_out.dtype();
  const auto outs = GetGdnPostKernel()(
      {gdu_out, all, norm_w}, {{1, 1, n_v * head_dim}}, {dt},
      {n_v * head_dim, 1, 1}, {head_dim, 1, 1},
      {{"T", dt}, {"HEAD_DIM", head_dim}, {"CONV_DIM", conv_dim}}, std::nullopt,
      false, {});
  return outs[0];
}

AttnPrepOut FusedAttnPrepT1(const mx::array &qkv_all, const mx::array &q_norm_w,
                            const mx::array &k_norm_w, int n_heads,
                            int n_kv_heads, int head_dim, int rotary_dims,
                            float rope_theta, int offset, float eps,
                            bool has_gate, bool add_one_to_norm) {
  const mx::Dtype dt = qkv_all.dtype();
  const float pvals[3] = {static_cast<float>(offset), std::log(rope_theta),
                          eps};
  const mx::array params(pvals, {3}, mx::float32);
  const int n_groups = n_heads + 2 * n_kv_heads;
  const mx::Shape gate_shape =
      has_gate ? mx::Shape{1, 1, n_heads * head_dim} : mx::Shape{1};
  const auto outs = GetAttnPrepKernel()(
      {qkv_all, q_norm_w, k_norm_w, params},
      {{1, n_heads, 1, head_dim},
       {1, n_kv_heads, 1, head_dim},
       {1, n_kv_heads, 1, head_dim},
       gate_shape},
      {dt, dt, dt, dt}, {n_groups * head_dim, 1, 1}, {head_dim, 1, 1},
      {{"T", dt},
       {"N_HEADS", n_heads},
       {"N_KV_HEADS", n_kv_heads},
       {"HEAD_DIM", head_dim},
       {"ROTARY_DIMS", rotary_dims},
       {"HAS_GATE", has_gate ? 1 : 0},
       {"ADD_ONE", add_one_to_norm ? 1 : 0}},
      std::nullopt, false, {});
  return {outs[0], outs[1], outs[2], outs[3]};
}

mx::array FusedAttnOutputGateT1(const mx::array &attended,
                                const mx::array &gate) {
  const int total_dim = static_cast<int>(gate.size());
  const mx::Dtype dt = attended.dtype();
  const int grid_x = ((total_dim + 255) / 256) * 256;
  const auto outs = GetAttnOutputGateKernel()(
      {attended, gate}, {gate.shape()}, {dt}, {grid_x, 1, 1}, {256, 1, 1},
      {{"T", dt}, {"TOTAL_DIM", total_dim}}, std::nullopt, false, {});
  return outs[0];
}

mx::array FusedQmvQ4G64(const mx::array &x, const mx::array &w,
                        const mx::array &scales, const mx::array &biases) {
  const int n_dim = w.shape(0);
  const int k_dim = x.shape(-1);
  mx::Shape out_shape = x.shape();
  out_shape.back() = n_dim;
  const mx::Dtype dt = x.dtype();
  const int num_tgs = (n_dim + 15) / 16;
  const auto outs = GetQmvQ4G64Kernel()(
      {x, w, scales, biases}, {out_shape}, {dt}, {num_tgs * 128, 1, 1},
      {128, 1, 1}, {{"T", dt}, {"N_DIM", n_dim}, {"K_DIM", k_dim}},
      std::nullopt, false, {});
  return outs[0];
}

mx::array FusedQ4LmHeadArgmax(const mx::array &x, const mx::array &w,
                              const mx::array &scales, const mx::array &biases,
                              int bias_idx, float bias_val) {
  const int n_dim = w.shape(0);
  const int k_dim = x.shape(-1);
  const mx::Dtype dt = x.dtype();
  const int num_tgs = (n_dim + 15) / 16;
  const float bparams[2] = {static_cast<float>(bias_idx), bias_val};
  const mx::array b_arr(bparams, {2}, mx::float32);
  const auto s1 = GetQ4LmHeadStage1Kernel()(
      {x, w, scales, biases, b_arr}, {{num_tgs}, {num_tgs}},
      {mx::float32, mx::int32}, {num_tgs * 128, 1, 1}, {128, 1, 1},
      {{"T", dt}, {"N_DIM", n_dim}, {"K_DIM", k_dim}}, std::nullopt, false, {});
  const auto s2 = GetArgmaxStage2Kernel()(
      {s1[0], s1[1]}, {{1}}, {mx::int32}, {256, 1, 1}, {256, 1, 1},
      {{"NUM_PARTS", num_tgs}}, std::nullopt, false, {});
  return mx::reshape(s2[0], {});
}

} // namespace amphionlive
