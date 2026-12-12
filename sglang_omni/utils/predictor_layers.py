# SPDX-License-Identifier: Apache-2.0
"""The fused layers of the Qwen3 talker's code predictor, shared by Qwen3-Omni and Qwen3-TTS.

The exact add-norm, for the plain path: the residual add and the RMSNorm in one launch,
bit for bit torch's bf16 add followed by the default RMSNorm kernel (the sum rounded to
bf16, the kernel's reduction reproduced: one warp per row, lane t holding columns 8t + 256b + j, a
sequential per-lane fold in (b, j) order, a butterfly with offsets 1, 2, 4, 8, 16, an
approximate rsqrt, x * rstd * w rounded once); its equality test guards it.

The fused layer, for plain bf16 weights on one rank on CUDA: four kernels, launched
five times per decoder layer. attention_inputs norms the rows, projects them to qkv,
norms and rotates q and k, writes q to a buffer and k and v into the rows' cache slots.
decode_attention attends each row's q over its cache slots up to its own position.
o_proj_add and down_add multiply by the projection and add the residual. mlp_up norms
the residual, projects it to gate and up and applies silu(gate) * up. Every bf16
rounding sits where Qwen3-Omni's plain path rounds. Qwen3-TTS's plain path rounds later
at two boundaries: its o_proj adds the residual before its one rounding, and its add-norm
after down normalizes the fp32 sum of the residual and the projection while storing the
sum in bf16, where the fused path normalizes the stored bf16 residual. Beyond those
roundings, what differs is the GEMMs' fp32 accumulation order (K blocks on the tensor
cores, fp32 split partials summed in index order, so deterministic), the norm's row scale
applied to the accumulated product instead of to the input, the attention's softmax
weights rounded to bf16 before their product with the values and normalized after it,
and libdevice's exp in the softmax and the activation. Rows never mix, so a row's result
does not depend on the batch.

One program covers a launch's rows, so the launch reads each weight once, as the GEMM it
replaces does. FusedPredictorLayers owns the launches' buffers, runs the layer loop, and
covers passes of up to MAX_FUSED_ROWS rows; larger passes keep the plain path.

On GPUs with programmatic dependent launch, each fused launch releases its dependents after
its weight loop (decode_attention after its store), and a fused launch that follows one
starts early and waits for it before reading anything, so its launch latency hides under
the predecessor's tail.

The module imports where Triton is unavailable; the resolvers then keep the plain path.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from sglang.kernels.jit.utils import is_arch_support_pdl
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.layers.rotary_embedding.base import RotaryEmbedding
from sglang.srt.runtime_context import get_exec

from sglang_omni.platforms import current_platform
from sglang_omni.vendor.sglang.distributed import get_group_rank_size

try:  # keep the module importable where Triton is unavailable
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice
    from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait

    HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None
    tl = None
    libdevice = None
    gdc_launch_dependents = None
    gdc_wait = None
    HAS_TRITON = False

HIDDEN_SIZE = 1024
LANES = 32
VEC = 8
VEC_BLOCKS = HIDDEN_SIZE // (LANES * VEC)
# note (ratish): the accumulation group of every projection but gate_up; it must divide
# the head so an o_proj K block never crosses a head of the attention output.
BLOCK_K = 128
# note (ratish): one MMA n-tile; the head launch uses the head as its tile.
BLOCK_N = 32
# note (ratish): the gate_up launch has no split, so its wider K block keeps the
# per-block cost of the norm scale small.
MLP_BLOCK_K = 256
MIN_BLOCK_M = 16
# note (ratish): above 64 rows the qkv launch's fp32 accumulators, the rows' square and
# their head, exceed 255 registers per thread; a second program rereads the weights.
MAX_FUSED_ROWS = 64
# note (ratish): one MMA m-tile holds a row group's tokens by a kv head's q heads, so the
# attention runs fused where the opening pair's two tokens by that group fit in it.
ATTENTION_ROWS = 16
NUM_WARPS = 4
# note (ratish): the 16-row block runs faster on two warps; wider blocks spill there.
QKV_SMALL_BLOCK_WARPS = 2
NUM_STAGES = 3
# note (ratish): a launch whose tiles over NUM_STAGES exceed the GPU's shared memory per block, as the 64-row qkv and gate_up blocks do on SM 8.6, 8.9 and 12.x, pipelines this many.
REDUCED_NUM_STAGES = 2
CODEBOOK_SAMPLE_BLOCK_K = 64
CODEBOOK_SAMPLE_VOCAB_SIZE = 2048
UINT32_MASK = 0xFFFFFFFF


if HAS_TRITON:

    @triton.jit
    def butterfly_sum(lane_partials):
        """Sum 32 lane partials pairing lane i with i ^ 1, then i ^ 2, up to i ^ 16."""
        partials = tl.sum(tl.reshape(lane_partials, [16, 2]), 1)
        partials = tl.sum(tl.reshape(partials, [8, 2]), 1)
        partials = tl.sum(tl.reshape(partials, [4, 2]), 1)
        partials = tl.sum(tl.reshape(partials, [2, 2]), 1)
        return tl.sum(partials, 0)

    @triton.jit
    def add_rmsnorm_rounded_kernel(
        X,
        RESIDUAL,
        WEIGHT,
        eps,
        HIDDEN: tl.constexpr,
        BLOCKS: tl.constexpr,
        LANE_VEC: tl.constexpr,
    ):
        row = tl.program_id(0)
        lane = tl.arange(0, 32)
        j = tl.arange(0, LANE_VEC)
        row_base = row * HIDDEN
        acc = tl.zeros([32], dtype=tl.float32)
        for block in tl.static_range(BLOCKS):
            # One 16-byte vector per lane; the lane's eight squares are then added in
            # element order, each through a masked sum, which is exact.
            col = LANE_VEC * lane[:, None] + 32 * LANE_VEC * block + j[None, :]
            total = tl.load(X + row_base + col).to(tl.float32) + tl.load(
                RESIDUAL + row_base + col
            ).to(tl.float32)
            rounded = total.to(tl.bfloat16)
            tl.store(RESIDUAL + row_base + col, rounded)
            value = rounded.to(tl.float32)
            squares = value * value
            for element in tl.static_range(LANE_VEC):
                acc += tl.sum(tl.where(j[None, :] == element, squares, 0.0), 1)
        sum_sq = butterfly_sum(acc)
        rstd = libdevice.rsqrt(sum_sq / HIDDEN + eps)
        block = tl.arange(0, BLOCKS)
        j = tl.arange(0, LANE_VEC)
        col = (
            LANE_VEC * lane[:, None, None]
            + 32 * LANE_VEC * block[None, :, None]
            + j[None, None, :]
        )
        value = tl.load(RESIDUAL + row_base + col).to(tl.float32)
        weight = tl.load(WEIGHT + col).to(tl.float32)
        tl.store(X + row_base + col, (value * rstd * (weight + 0.0)).to(tl.bfloat16))

    @triton.jit
    def row_offsets(stride_row, stride_t, T: tl.constexpr, BLOCK_M: tl.constexpr):
        """Offsets of the rows laid out (row group, token) major."""
        rm = tl.arange(0, BLOCK_M)
        return rm // T * stride_row + rm % T * stride_t

    @triton.jit
    def diagonal(square):
        """The diagonal of a [BLOCK_M, BLOCK_M] tile as a [BLOCK_M] vector."""
        rm = tl.arange(0, square.shape[0])
        return tl.sum(tl.where(rm[:, None] == rm[None, :], square, 0.0), 1)

    @triton.jit
    def scaled_tile(x, NORM_W, k0, BLOCK_K: tl.constexpr):
        """The input tile times the norm weight, rounded to bf16 for the MMA."""
        rk = tl.arange(0, BLOCK_K)
        w = tl.load(NORM_W + k0 + rk).to(tl.float32)
        return (x.to(tl.float32) * w[None, :]).to(tl.bfloat16)

    @triton.jit
    def weight_tile(W, cols, k0, K: tl.constexpr, BLOCK_K: tl.constexpr):
        rk = tl.arange(0, BLOCK_K)
        return tl.load(W + cols[:, None] * K + (k0 + rk)[None, :])

    @triton.jit
    def norm_qkv_rope_store_kernel(
        X,
        x_stride_row,
        x_stride_t,
        rows,
        NORM_W,
        norm_eps,
        W,
        Q_OUT,
        QN_W,
        KN_W,
        qk_eps,
        COS_SIN,
        POS,
        K_CACHE,
        V_CACHE,
        cache_stride_row,
        cache_stride_slot,
        cache_stride_head,
        PARTIALS,
        SUM_SQ_PARTIALS,
        COUNTERS,
        T: tl.constexpr,
        K: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        NUM_Q_HEADS: tl.constexpr,
        NUM_KV_HEADS: tl.constexpr,
        SPLIT: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        USE_GDC: tl.constexpr,
    ):
        """One program per head and K split: the weighted input against the head's qkv
        columns over the split's K range, with the rows' sum of squares alongside; the
        last program of the head sums the partials, applies the norm scale, then norms
        and rotates q and k; q to Q_OUT, k and v to the row's slot."""
        if USE_GDC:
            gdc_wait()
        else:
            pass
        head = tl.program_id(0)
        pid_s = tl.program_id(1)
        HALF: tl.constexpr = HEAD_DIM // 2
        N_TOTAL: tl.constexpr = (NUM_Q_HEADS + 2 * NUM_KV_HEADS) * HEAD_DIM
        BLOCKS_PER_SPLIT: tl.constexpr = K // BLOCK_K // SPLIT
        rm = tl.arange(0, BLOCK_M)
        rh = tl.arange(0, HALF)
        rk = tl.arange(0, BLOCK_K)
        row_mask = rm < rows
        rows_off = row_offsets(x_stride_row, x_stride_t, T, BLOCK_M)
        lo_cols = head * HEAD_DIM + rh
        hi_cols = lo_cols + HALF
        square = tl.zeros([BLOCK_M, BLOCK_M], dtype=tl.float32)
        acc_lo = tl.zeros([BLOCK_M, HALF], dtype=tl.float32)
        acc_hi = tl.zeros([BLOCK_M, HALF], dtype=tl.float32)
        for block in range(pid_s * BLOCKS_PER_SPLIT, (pid_s + 1) * BLOCKS_PER_SPLIT):
            k0 = block * BLOCK_K
            x = tl.load(
                X + rows_off[:, None] + (k0 + rk)[None, :],
                mask=row_mask[:, None],
                other=0.0,
            )
            square = tl.dot(x, tl.trans(x), square)
            scaled = scaled_tile(x, NORM_W, k0, BLOCK_K)
            acc_lo = tl.dot(
                scaled, tl.trans(weight_tile(W, lo_cols, k0, K, BLOCK_K)), acc_lo
            )
            acc_hi = tl.dot(
                scaled, tl.trans(weight_tile(W, hi_cols, k0, K, BLOCK_K)), acc_hi
            )
        if USE_GDC:
            gdc_launch_dependents()
        else:
            pass
        sum_sq = diagonal(square)
        if SPLIT > 1:
            partial_rows = (pid_s * BLOCK_M + rm)[:, None] * N_TOTAL
            tl.store(PARTIALS + partial_rows + lo_cols[None, :], acc_lo)
            tl.store(PARTIALS + partial_rows + hi_cols[None, :], acc_hi)
            tl.store(SUM_SQ_PARTIALS + pid_s * BLOCK_M + rm, sum_sq)
            tl.debug_barrier()
            arrived = tl.atomic_add(COUNTERS + head, 1, sem="acq_rel", scope="gpu")
            is_last = arrived == SPLIT - 1
        else:
            is_last = pid_s == 0
        if is_last:
            if SPLIT > 1:
                acc_lo = tl.zeros([BLOCK_M, HALF], dtype=tl.float32)
                acc_hi = tl.zeros([BLOCK_M, HALF], dtype=tl.float32)
                sum_sq = tl.zeros([BLOCK_M], dtype=tl.float32)
                for split in tl.static_range(SPLIT):
                    partial_rows = (split * BLOCK_M + rm)[:, None] * N_TOTAL
                    acc_lo += tl.load(
                        PARTIALS + partial_rows + lo_cols[None, :], cache_modifier=".cg"
                    )
                    acc_hi += tl.load(
                        PARTIALS + partial_rows + hi_cols[None, :], cache_modifier=".cg"
                    )
                    sum_sq += tl.load(
                        SUM_SQ_PARTIALS + split * BLOCK_M + rm, cache_modifier=".cg"
                    )
                tl.atomic_xchg(COUNTERS + head, 0)
            else:
                pass
            rstd = libdevice.rsqrt(sum_sq / K + norm_eps)
            lo = (acc_lo * rstd[:, None]).to(tl.bfloat16).to(tl.float32)
            hi = (acc_hi * rstd[:, None]).to(tl.bfloat16).to(tl.float32)
            pos = tl.load(POS + rm, mask=row_mask, other=0)
            cache_rows = rm // T * cache_stride_row + pos * cache_stride_slot
            if head < NUM_Q_HEADS + NUM_KV_HEADS:
                if head < NUM_Q_HEADS:
                    w_lo = tl.load(QN_W + rh).to(tl.float32)
                    w_hi = tl.load(QN_W + HALF + rh).to(tl.float32)
                else:
                    w_lo = tl.load(KN_W + rh).to(tl.float32)
                    w_hi = tl.load(KN_W + HALF + rh).to(tl.float32)
                head_sum_sq = tl.sum(lo * lo, 1) + tl.sum(hi * hi, 1)
                head_rstd = libdevice.rsqrt(head_sum_sq / HEAD_DIM + qk_eps)
                lo = (lo * head_rstd[:, None] * w_lo[None, :]).to(tl.bfloat16)
                hi = (hi * head_rstd[:, None] * w_hi[None, :]).to(tl.bfloat16)
                lo = lo.to(tl.float32)
                hi = hi.to(tl.float32)
                cos = tl.load(COS_SIN + pos[:, None] * HEAD_DIM + rh[None, :])
                sin = tl.load(COS_SIN + pos[:, None] * HEAD_DIM + HALF + rh[None, :])
                out_lo = (lo * cos - hi * sin).to(tl.bfloat16)
                out_hi = (lo * sin + hi * cos).to(tl.bfloat16)
                if head < NUM_Q_HEADS:
                    q_rows = rm * (NUM_Q_HEADS * HEAD_DIM)
                    tl.store(
                        Q_OUT + q_rows[:, None] + lo_cols[None, :],
                        out_lo,
                        mask=row_mask[:, None],
                    )
                    tl.store(
                        Q_OUT + q_rows[:, None] + hi_cols[None, :],
                        out_hi,
                        mask=row_mask[:, None],
                    )
                else:
                    slots = cache_rows + (head - NUM_Q_HEADS) * cache_stride_head
                    tl.store(
                        K_CACHE + slots[:, None] + rh[None, :],
                        out_lo,
                        mask=row_mask[:, None],
                    )
                    tl.store(
                        K_CACHE + slots[:, None] + HALF + rh[None, :],
                        out_hi,
                        mask=row_mask[:, None],
                    )
            else:
                v_head = head - NUM_Q_HEADS - NUM_KV_HEADS
                slots = cache_rows + v_head * cache_stride_head
                tl.store(
                    V_CACHE + slots[:, None] + rh[None, :],
                    lo.to(tl.bfloat16),
                    mask=row_mask[:, None],
                )
                tl.store(
                    V_CACHE + slots[:, None] + HALF + rh[None, :],
                    hi.to(tl.bfloat16),
                    mask=row_mask[:, None],
                )
        else:
            pass

    @triton.jit
    def decode_attention_kernel(
        Q,
        K_CACHE,
        V_CACHE,
        cache_stride_row,
        cache_stride_slot,
        cache_stride_head,
        OUT,
        end,
        scale,
        T: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        NUM_Q_HEADS: tl.constexpr,
        NUM_KV_HEADS: tl.constexpr,
        Q_ROW_STRIDE: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_S: tl.constexpr,
        USE_GDC: tl.constexpr,
    ):
        """One program per row group and kv head: the group's T tokens by the kv head's
        q heads as the rows of one MMA tile against its cache slots, the token t seeing
        the slots below end - T + t + 1; scores and softmax in fp32, the unnormalized
        weights rounded to bf16 for the product with the values, then divided by their
        fp32 sum; Q's rows Q_ROW_STRIDE elements apart, OUT's rows packed."""
        row_group = tl.program_id(0)
        kv_head = tl.program_id(1)
        GROUP: tl.constexpr = NUM_Q_HEADS // NUM_KV_HEADS
        if USE_GDC:
            gdc_wait()
        else:
            pass
        rq = tl.arange(0, BLOCK_Q)
        rs = tl.arange(0, BLOCK_S)
        rd = tl.arange(0, HEAD_DIM)
        token = rq // GROUP
        is_query = rq < T * GROUP
        q_offsets = (
            (row_group * T + token)[:, None] * Q_ROW_STRIDE
            + (kv_head * GROUP + rq % GROUP)[:, None] * HEAD_DIM
            + rd[None, :]
        )
        out_offsets = (
            (row_group * T + token)[:, None] * (NUM_Q_HEADS * HEAD_DIM)
            + (kv_head * GROUP + rq % GROUP)[:, None] * HEAD_DIM
            + rd[None, :]
        )
        cache_offsets = (
            row_group * cache_stride_row
            + kv_head * cache_stride_head
            + rs[:, None] * cache_stride_slot
            + rd[None, :]
        )
        q = tl.load(Q + q_offsets, mask=is_query[:, None], other=0.0)
        k = tl.load(K_CACHE + cache_offsets, mask=(rs < end)[:, None], other=0.0)
        v = tl.load(V_CACHE + cache_offsets, mask=(rs < end)[:, None], other=0.0)
        scores = tl.dot(q, tl.trans(k)) * scale
        visible = rs[None, :] < end - T + token[:, None] + 1
        scores = tl.where(visible, scores, float("-inf"))
        weights = libdevice.exp(scores - tl.max(scores, 1)[:, None])
        attended = tl.dot(weights.to(tl.bfloat16), v) / tl.sum(weights, 1)[:, None]
        tl.store(OUT + out_offsets, attended.to(tl.bfloat16), mask=is_query[:, None])
        # note (ratish): released after the store, so o_proj's waiting programs do not hold
        # the SM slots the attention's later waves need.
        if USE_GDC:
            gdc_launch_dependents()
        else:
            pass

    @triton.jit
    def gemv_add_kernel(
        X,
        x_stride_row,
        x_stride_t,
        x_stride_h,
        rows,
        W,
        RES_IN,
        res_in_stride,
        RES_OUT,
        PARTIALS,
        COUNTERS,
        T: tl.constexpr,
        D: tl.constexpr,
        K: tl.constexpr,
        N: tl.constexpr,
        SPLIT: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        USE_GDC: tl.constexpr,
    ):
        """One program per output tile and K split: X against the tile's weight rows
        over the split's K range; the last program of the tile sums the partials in
        index order, rounds the product, then writes the rounded sum with RES_IN."""
        if USE_GDC:
            gdc_wait()
        else:
            pass
        pid_n = tl.program_id(0)
        pid_s = tl.program_id(1)
        HEADS_PER_SPLIT: tl.constexpr = K // D // SPLIT
        rm = tl.arange(0, BLOCK_M)
        rk = tl.arange(0, BLOCK_K)
        row_mask = rm < rows
        rows_off = row_offsets(x_stride_row, x_stride_t, T, BLOCK_M)
        cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        for head in range(pid_s * HEADS_PER_SPLIT, (pid_s + 1) * HEADS_PER_SPLIT):
            for kk in tl.static_range(0, D, BLOCK_K):
                k0 = head * D + kk
                x = tl.load(
                    X + rows_off[:, None] + (head * x_stride_h + kk + rk)[None, :],
                    mask=row_mask[:, None],
                    other=0.0,
                )
                acc = tl.dot(x, tl.trans(weight_tile(W, cols, k0, K, BLOCK_K)), acc)
        if USE_GDC:
            gdc_launch_dependents()
        else:
            pass
        if SPLIT > 1:
            partial_offsets = (pid_s * BLOCK_M + rm)[:, None] * N + cols[None, :]
            tl.store(PARTIALS + partial_offsets, acc)
            tl.debug_barrier()
            arrived = tl.atomic_add(COUNTERS + pid_n, 1, sem="acq_rel", scope="gpu")
            is_last = arrived == SPLIT - 1
        else:
            is_last = pid_s == 0
        if is_last:
            if SPLIT > 1:
                acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
                for split in tl.static_range(SPLIT):
                    acc += tl.load(
                        PARTIALS + (split * BLOCK_M + rm)[:, None] * N + cols[None, :],
                        cache_modifier=".cg",
                    )
                tl.atomic_xchg(COUNTERS + pid_n, 0)
            else:
                pass
            product = acc.to(tl.bfloat16).to(tl.float32)
            residual = tl.load(
                RES_IN + rm[:, None] * res_in_stride + cols[None, :],
                mask=row_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            tl.store(
                RES_OUT + rm[:, None] * N + cols[None, :],
                (product + residual).to(tl.bfloat16),
                mask=row_mask[:, None],
            )
        else:
            pass

    @triton.jit
    def norm_gate_up_silu_kernel(
        X,
        x_stride_row,
        x_stride_t,
        rows,
        NORM_W,
        norm_eps,
        W,
        OUT,
        T: tl.constexpr,
        K: tl.constexpr,
        INTERMEDIATE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        USE_GDC: tl.constexpr,
    ):
        """One program per activation tile: the weighted input against the tile's gate
        and up rows in one dot with the rows' sum of squares alongside, the norm scale
        applied to both products, both rounded, then silu(gate) * up rounded once."""
        if USE_GDC:
            gdc_wait()
        else:
            pass
        pid = tl.program_id(0)
        rm = tl.arange(0, BLOCK_M)
        rk = tl.arange(0, BLOCK_K)
        rn = tl.arange(0, 2 * BLOCK_N)
        row_mask = rm < rows
        rows_off = row_offsets(x_stride_row, x_stride_t, T, BLOCK_M)
        gate_cols = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        # note (ratish): the tile's gate rows then its up rows as one weight tile, so the
        # scaled input feeds a single dot; the pinned Triton rebuilds an operand per dot.
        stacked_cols = pid * BLOCK_N + tl.where(
            rn < BLOCK_N, rn, INTERMEDIATE - BLOCK_N + rn
        )
        square = tl.zeros([BLOCK_M, BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, 2 * BLOCK_N], dtype=tl.float32)
        for block in range(0, K // BLOCK_K):
            k0 = block * BLOCK_K
            x = tl.load(
                X + rows_off[:, None] + (k0 + rk)[None, :],
                mask=row_mask[:, None],
                other=0.0,
            )
            square = tl.dot(x, tl.trans(x), square)
            scaled = scaled_tile(x, NORM_W, k0, BLOCK_K)
            acc = tl.dot(
                scaled, tl.trans(weight_tile(W, stacked_cols, k0, K, BLOCK_K)), acc
            )
        if USE_GDC:
            gdc_launch_dependents()
        else:
            pass
        rstd = libdevice.rsqrt(diagonal(square) / K + norm_eps)
        products = (acc * rstd[:, None]).to(tl.bfloat16).to(tl.float32)
        gate, up = tl.split(
            tl.permute(tl.reshape(products, [BLOCK_M, 2, BLOCK_N]), [0, 2, 1])
        )
        activated = gate / (1.0 + libdevice.exp(-gate)) * up
        offsets = rm[:, None] * INTERMEDIATE + gate_cols[None, :]
        tl.store(OUT + offsets, activated.to(tl.bfloat16), mask=row_mask[:, None])

    @triton.jit
    def rotl32_triton(value, shift: tl.constexpr):
        value_u64 = value.to(tl.uint64)
        return ((value_u64 << shift) | (value_u64 >> (32 - shift))) & 0xFFFFFFFF

    @triton.jit
    def murmur3_mix_triton(hash_value: tl.uint32, key_word: tl.uint32) -> tl.uint32:
        key_word = (key_word * 0xCC9E2D51) & 0xFFFFFFFF
        key_word = rotl32_triton(key_word, 15)
        key_word = (key_word * 0x1B873593) & 0xFFFFFFFF
        hash_value ^= key_word
        hash_value = rotl32_triton(hash_value, 13)
        return (hash_value * 5 + 0xE6546B64) & 0xFFFFFFFF

    @triton.jit
    def fmix32_triton(hash_value: tl.uint32) -> tl.uint32:
        hash_value ^= hash_value >> 16
        hash_value = (hash_value * 0x85EBCA6B) & 0xFFFFFFFF
        hash_value ^= hash_value >> 13
        hash_value = (hash_value * 0xC2B2AE35) & 0xFFFFFFFF
        return hash_value ^ (hash_value >> 16)

    @triton.jit
    def gumbel_from_hash_triton(hash_value: tl.uint32):
        # note (sglang-omni): matches SGLang multinomial_with_seed float64 endpoint clamping.
        uniform = hash_value.to(tl.float64) / 4294967295.0
        log_uniform = tl.log(uniform)
        log_uniform = tl.maximum(log_uniform, -1.7976931348623157e308)
        log_uniform = tl.minimum(log_uniform, -2.3283064365386963e-10)
        return -tl.log(-log_uniform)

    @triton.jit
    def codebook_sample_step_kernel(
        LOGITS,
        logits_stride,
        EMBEDDING,
        CODES,
        codes_stride,
        CODEBOOK_INPUT,
        SUMMED,
        summed_stride,
        TOP_KS,
        TOP_PS,
        SEEDS,
        POSITIONS,
        VOCAB: tl.constexpr,
        HIDDEN: tl.constexpr,
        BLOCK_K: tl.constexpr,
        USE_GDC: tl.constexpr,
    ):
        """One program per row: select a code by argmax (when top_k <= 1) or seeded
        top-k/top-p sampling, write it, gather its embedding as the next pass input,
        and accumulate into the summed embedding."""
        row = tl.program_id(0)
        vocab = tl.arange(0, VOCAB)
        logits = tl.load(LOGITS + row * logits_stride + vocab).to(tl.float32)
        is_nan = logits != logits
        score_bits = tl.where(is_nan, 0x7FC00000, logits.to(tl.uint32, bitcast=True))
        one_vocab = tl.full(vocab.shape, 1, tl.uint32)
        high_bit_vocab = one_vocab << 31
        all_ones_vocab = high_bit_vocab | (high_bit_vocab - one_vocab)
        ordered_score_bits = score_bits ^ tl.where(
            (score_bits >> 31) != 0,
            all_ones_vocab,
            high_bit_vocab,
        )
        packed = (ordered_score_bits.to(tl.uint64) << 32) | (
            all_ones_vocab - vocab.to(tl.uint32)
        ).to(tl.uint64)
        top_packed = tl.topk(packed, k=BLOCK_K)

        ranks = tl.arange(0, BLOCK_K)
        one_rank = tl.full(ranks.shape, 1, tl.uint32)
        high_bit_rank = one_rank << 31
        all_ones_rank = high_bit_rank | (high_bit_rank - one_rank)
        ordered_top_score_bits = (top_packed >> 32).to(tl.uint32)
        top_score_bits = ordered_top_score_bits ^ tl.where(
            (ordered_top_score_bits >> 31) != 0,
            high_bit_rank,
            all_ones_rank,
        )
        sorted_scores = top_score_bits.to(tl.float32, bitcast=True)
        sorted_token_ids = all_ones_rank - (
            top_packed & all_ones_rank.to(tl.uint64)
        ).to(tl.uint32)
        first_token_id = tl.max(
            tl.where(ranks == 0, sorted_token_ids.to(tl.int64), 0),
            axis=0,
        )

        top_k = tl.load(TOP_KS + row)
        keep_top_k = ranks < top_k
        masked_scores = tl.where(keep_top_k, sorted_scores, -float("inf"))
        max_score = tl.max(masked_scores, axis=0)
        probs = tl.exp(masked_scores - max_score)
        probs = probs / tl.sum(probs, axis=0)

        top_p = tl.load(TOP_PS + row).to(tl.float32)
        active_top_p = (top_p > 0.0) & (top_p < 1.0)
        cdf = tl.cumsum(probs, axis=0)
        remove = (cdf - probs >= top_p) & active_top_p & (ranks != 0)
        keep_top_k = keep_top_k & ~remove
        logprobs = tl.where(keep_top_k, tl.log(probs), -float("inf"))

        seed = tl.load(SEEDS + row).to(tl.uint64)
        position = tl.load(POSITIONS + row).to(tl.uint32)
        column = ranks.to(tl.uint32)

        hash_value: tl.uint32 = 0
        hash_value = murmur3_mix_triton(hash_value, (seed & 0xFFFFFFFF).to(tl.uint32))
        hash_value = murmur3_mix_triton(
            hash_value, ((seed >> 32) & 0xFFFFFFFF).to(tl.uint32)
        )
        hash_value = murmur3_mix_triton(hash_value, position)
        hash_value = murmur3_mix_triton(hash_value, column)
        hash_value ^= 16
        hash_value = fmix32_triton(hash_value)

        gumbel = gumbel_from_hash_triton(hash_value)
        sampled_scores = logprobs.to(tl.float64) + gumbel
        max_sampled_score = tl.max(sampled_scores, axis=0)
        candidates = tl.where(sampled_scores == max_sampled_score, ranks, BLOCK_K)
        sampled_rank = tl.min(candidates, axis=0)
        sampled_token_id = tl.max(
            tl.where(ranks == sampled_rank, sorted_token_ids.to(tl.int64), 0),
            axis=0,
        )
        code = tl.where(top_k <= 1, first_token_id, sampled_token_id)

        tl.store(CODES + row * codes_stride, code.to(tl.int64))
        hidden = tl.arange(0, HIDDEN)
        embedding = tl.load(EMBEDDING + code * HIDDEN + hidden)
        tl.store(CODEBOOK_INPUT + row * HIDDEN + hidden, embedding)
        summed = tl.load(SUMMED + row * summed_stride + hidden).to(tl.float32)
        tl.store(
            SUMMED + row * summed_stride + hidden,
            (summed + embedding.to(tl.float32)).to(tl.bfloat16),
        )
        if USE_GDC:
            gdc_launch_dependents()
        else:
            pass

else:
    pass


def supports_exact_add_rmsnorm(
    hidden_size: int, dtype: torch.dtype, device: torch.device
) -> bool:
    """The kernel reproduces flashinfer's tree for the predictor's shape only."""
    return (
        HAS_TRITON
        and hidden_size == HIDDEN_SIZE
        and dtype == torch.bfloat16
        and device.type == "cuda"
        and current_platform.is_cuda()
    )


def supports_decode_attention(
    num_q_heads: int, num_kv_heads: int, dtype: torch.dtype
) -> bool:
    """decode_attention runs with Triton on CUDA over bf16 caches, where the opening pair's
    two tokens by a kv head's q heads fit its attention tile."""
    return (
        HAS_TRITON
        and current_platform.is_cuda()
        and dtype == torch.bfloat16
        and 2 * (num_q_heads // num_kv_heads) <= ATTENTION_ROWS
    )


def add_rmsnorm_rounded(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """In place: residual becomes bf16(x + residual), x becomes RMSNorm(residual) * weight.

    Returns (normed, residual) with sglang's residual norm contract.
    """
    rows = x.shape[0]
    add_rmsnorm_rounded_kernel[(rows,)](
        x,
        residual,
        weight,
        eps,
        HIDDEN=HIDDEN_SIZE,
        BLOCKS=VEC_BLOCKS,
        LANE_VEC=VEC,
        num_warps=1,
        enable_fp_fusion=False,
    )
    return x, residual


@dataclass(frozen=True)
class PredictorLayerShape:
    """The predictor layer's dimensions and the K split of its residual launches."""

    hidden_size: int
    head_dim: int
    num_q_heads: int
    num_kv_heads: int
    intermediate_size: int
    split_qkv: int
    split_hidden: int


def is_plain_bf16_linear(linear: torch.nn.Module) -> bool:
    """Unquantized, bias free, bf16 and whole on this rank: the launches read the
    weight as stored and add the residual without a reduction across ranks."""
    return (
        isinstance(linear.quant_method, UnquantizedLinearMethod)
        and linear.bias is None
        and linear.weight.dtype == torch.bfloat16
        and linear.weight.is_contiguous()
        and get_group_rank_size(linear.tp_group)[1] == 1
    )


def split_count(output_tiles: int, k_blocks: int, sm_count: int) -> int:
    """The power-of-two K split whose program count lands nearest the SM count."""
    candidates = [split for split in (1, 2, 4, 8) if k_blocks % split == 0]
    return min(candidates, key=lambda split: abs(output_tiles * split - sm_count))


def resolve_predictor_layer_shape(
    code_predictor: torch.nn.Module, predictor_len: int, device: torch.device
) -> PredictorLayerShape | None:
    """Plain bf16 layers with a neox rope on an fp32 cache and dimensions the blocks
    divide; None keeps the plain path."""
    if device.type != "cuda" or not HAS_TRITON:
        return None
    else:
        pass
    layers = code_predictor.model.layers
    attention = layers[0].self_attn
    mlp = layers[0].mlp
    hidden_size = attention.hidden_size
    intermediate_size = mlp.down_proj.weight.shape[1]
    dims_divide = (
        attention.head_dim % BLOCK_K == 0
        and hidden_size % BLOCK_K == 0
        and hidden_size % BLOCK_N == 0
        and hidden_size % MLP_BLOCK_K == 0
        and intermediate_size % BLOCK_K == 0
        and intermediate_size % BLOCK_N == 0
        and 2 * (attention.num_heads // attention.num_kv_heads) <= ATTENTION_ROWS
    )
    if not dims_divide:
        return None
    else:
        pass
    for layer in layers:
        attention = layer.self_attn
        rope = attention.rotary_emb
        linears = (
            attention.qkv_proj,
            attention.o_proj,
            layer.mlp.gate_up_proj,
            layer.mlp.down_proj,
        )
        rope_matches = (
            type(rope) is RotaryEmbedding
            and not rope.use_fallback_kernel
            and rope.is_neox_style
            and rope.rotary_dim == attention.head_dim
            and rope.cos_sin_cache.dtype == torch.float32
            and rope.cos_sin_cache.shape[0] >= predictor_len
        )
        if not (
            rope_matches and all(is_plain_bf16_linear(linear) for linear in linears)
        ):
            return None
        else:
            pass
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    heads = attention.num_heads + 2 * attention.num_kv_heads
    split_hidden = min(
        split_count(hidden_size // BLOCK_N, attention.num_heads, sm_count),
        split_count(hidden_size // BLOCK_N, intermediate_size // BLOCK_K, sm_count),
    )
    return PredictorLayerShape(
        hidden_size=hidden_size,
        head_dim=attention.head_dim,
        num_q_heads=attention.num_heads,
        num_kv_heads=attention.num_kv_heads,
        intermediate_size=intermediate_size,
        split_qkv=split_count(heads, hidden_size // BLOCK_K, sm_count),
        split_hidden=split_hidden,
    )


def block_rows(rows: int) -> int:
    return max(MIN_BLOCK_M, triton.next_power_of_2(rows))


def step_down_stages(
    fitted_stages: dict[tuple[str, int], int],
    launch_key: tuple[str, int],
    error: triton.runtime.OutOfResources,
) -> None:
    """After Triton refused to load a launch because its tiles exceed the GPU's shared
    memory per block, pipeline that launch and row block REDUCED_NUM_STAGES from now on;
    re-raise where it already does."""
    if fitted_stages.get(launch_key, NUM_STAGES) == REDUCED_NUM_STAGES:
        raise error
    else:
        fitted_stages[launch_key] = REDUCED_NUM_STAGES


def allocate_split_scratch(
    shape: PredictorLayerShape, max_rows: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The split launches' scratch for up to max_rows rows: the fp32 partials as one
    flat run that each launch strides by its own output width, the fp32 partial sums
    of squares, and the int32 tile counters. The dtypes are explicit because the model
    loader constructs the talker under a bf16 default dtype."""
    block_m = block_rows(max_rows)
    qkv_width = (shape.num_q_heads + 2 * shape.num_kv_heads) * shape.head_dim
    partials = torch.zeros(
        block_m
        * max(shape.split_qkv * qkv_width, shape.split_hidden * shape.hidden_size),
        device=device,
        dtype=torch.float32,
    )
    sum_sq_partials = torch.zeros(
        shape.split_qkv * block_m, device=device, dtype=torch.float32
    )
    counters = torch.zeros(
        max(shape.num_q_heads + 2 * shape.num_kv_heads, shape.hidden_size // BLOCK_N),
        device=device,
        dtype=torch.int32,
    )
    return partials, sum_sq_partials, counters


def attention_inputs(
    *,
    x: torch.Tensor,
    tokens_per_row: int,
    norm: torch.nn.Module,
    attention: torch.nn.Module,
    q_out: torch.Tensor,
    positions: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    partials: torch.Tensor,
    sum_sq_partials: torch.Tensor,
    counters: torch.Tensor,
    shape: PredictorLayerShape,
    fitted_stages: dict[tuple[str, int], int],
) -> None:
    """Norm x's rows, project them, norm and rotate q and k; q into q_out and k and v
    into the caches at each row's position. x is (rows, hidden) with unit column stride;
    the caches are (rows // tokens_per_row, slots, kv heads, head dim)."""
    rows = x.shape[0]
    block_m = block_rows(rows)
    heads = shape.num_q_heads + 2 * shape.num_kv_heads
    use_gdc = is_arch_support_pdl()
    launch_key = ("attention_inputs", block_m)
    while True:
        try:
            norm_qkv_rope_store_kernel[(heads, shape.split_qkv)](
                x,
                tokens_per_row * x.stride(0),
                x.stride(0),
                rows,
                norm.weight,
                norm.variance_epsilon,
                attention.qkv_proj.weight,
                q_out,
                attention.q_norm.weight,
                attention.k_norm.weight,
                attention.q_norm.variance_epsilon,
                attention.rotary_emb.cos_sin_cache,
                positions,
                k_cache,
                v_cache,
                k_cache.stride(0),
                k_cache.stride(1),
                k_cache.stride(2),
                partials,
                sum_sq_partials,
                counters,
                T=tokens_per_row,
                K=shape.hidden_size,
                HEAD_DIM=shape.head_dim,
                NUM_Q_HEADS=shape.num_q_heads,
                NUM_KV_HEADS=shape.num_kv_heads,
                SPLIT=shape.split_qkv,
                BLOCK_M=block_m,
                BLOCK_K=BLOCK_K,
                USE_GDC=use_gdc,
                num_warps=(
                    QKV_SMALL_BLOCK_WARPS if block_m == MIN_BLOCK_M else NUM_WARPS
                ),
                num_stages=fitted_stages.get(launch_key, NUM_STAGES),
                launch_pdl=use_gdc,
            )
        except triton.runtime.OutOfResources as error:
            step_down_stages(fitted_stages, launch_key, error)
        else:
            break


def decode_attention(
    *,
    q: torch.Tensor,
    tokens_per_row: int,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    end: int,
    attention_output: torch.Tensor,
) -> None:
    """attention_output = softmax(q k^T / sqrt(head dim)) v over each row's slots up to
    its position, causal within a row group. q and attention_output are (rows, q heads *
    head dim), q with unit column stride and attention_output contiguous; the caches are
    (rows // tokens_per_row, slots, kv heads, head dim)."""
    num_kv_heads, head_dim = k_cache.shape[2:]
    use_gdc = is_arch_support_pdl()
    decode_attention_kernel[(q.shape[0] // tokens_per_row, num_kv_heads)](
        q,
        k_cache,
        v_cache,
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        attention_output,
        end,
        head_dim**-0.5,
        T=tokens_per_row,
        HEAD_DIM=head_dim,
        NUM_Q_HEADS=q.shape[1] // head_dim,
        NUM_KV_HEADS=num_kv_heads,
        Q_ROW_STRIDE=q.stride(0),
        BLOCK_Q=ATTENTION_ROWS,
        BLOCK_S=triton.next_power_of_2(k_cache.shape[1]),
        USE_GDC=use_gdc,
        num_warps=NUM_WARPS,
        launch_pdl=use_gdc,
    )


def o_proj_add(
    *,
    attention_output: torch.Tensor,
    tokens_per_row: int,
    weight: torch.Tensor,
    residual_in: torch.Tensor,
    residual_out: torch.Tensor,
    partials: torch.Tensor,
    counters: torch.Tensor,
    shape: PredictorLayerShape,
    fitted_stages: dict[tuple[str, int], int],
) -> None:
    """residual_out = bf16(bf16(attention_output @ weight.T) + residual_in), reading the
    attention output in its (row group, head, token, head dim) layout and residual_in
    with its own row stride."""
    rows = residual_out.shape[0]
    block_m = block_rows(rows)
    use_gdc = is_arch_support_pdl()
    launch_key = ("o_proj_add", block_m)
    while True:
        try:
            gemv_add_kernel[(shape.hidden_size // BLOCK_N, shape.split_hidden)](
                attention_output,
                attention_output.stride(0),
                attention_output.stride(2),
                attention_output.stride(1),
                rows,
                weight,
                residual_in,
                residual_in.stride(0),
                residual_out,
                partials,
                counters,
                T=tokens_per_row,
                D=shape.head_dim,
                K=shape.num_q_heads * shape.head_dim,
                N=shape.hidden_size,
                SPLIT=shape.split_hidden,
                BLOCK_M=block_m,
                BLOCK_N=BLOCK_N,
                BLOCK_K=BLOCK_K,
                USE_GDC=use_gdc,
                num_warps=NUM_WARPS,
                num_stages=fitted_stages.get(launch_key, NUM_STAGES),
                launch_pdl=use_gdc,
            )
        except triton.runtime.OutOfResources as error:
            step_down_stages(fitted_stages, launch_key, error)
        else:
            break


def mlp_up(
    *,
    residual: torch.Tensor,
    norm: torch.nn.Module,
    weight: torch.Tensor,
    activated: torch.Tensor,
    shape: PredictorLayerShape,
    fitted_stages: dict[tuple[str, int], int],
) -> None:
    """activated = bf16(silu(bf16(normed @ gate.T)) * bf16(normed @ up.T)) with the
    normed residual, gate and up being the halves of the merged weight."""
    rows = residual.shape[0]
    block_m = block_rows(rows)
    use_gdc = is_arch_support_pdl()
    launch_key = ("mlp_up", block_m)
    while True:
        try:
            norm_gate_up_silu_kernel[(shape.intermediate_size // BLOCK_N,)](
                residual,
                residual.stride(0),
                residual.stride(0),
                rows,
                norm.weight,
                norm.variance_epsilon,
                weight,
                activated,
                T=1,
                K=shape.hidden_size,
                INTERMEDIATE=shape.intermediate_size,
                BLOCK_M=block_m,
                BLOCK_N=BLOCK_N,
                BLOCK_K=MLP_BLOCK_K,
                USE_GDC=use_gdc,
                num_warps=NUM_WARPS,
                num_stages=fitted_stages.get(launch_key, NUM_STAGES),
                launch_pdl=use_gdc,
            )
        except triton.runtime.OutOfResources as error:
            step_down_stages(fitted_stages, launch_key, error)
        else:
            break


def down_add(
    *,
    activated: torch.Tensor,
    weight: torch.Tensor,
    residual: torch.Tensor,
    partials: torch.Tensor,
    counters: torch.Tensor,
    shape: PredictorLayerShape,
    fitted_stages: dict[tuple[str, int], int],
) -> None:
    """residual = bf16(bf16(activated @ weight.T) + residual), in place."""
    rows = residual.shape[0]
    block_m = block_rows(rows)
    use_gdc = is_arch_support_pdl()
    launch_key = ("down_add", block_m)
    while True:
        try:
            gemv_add_kernel[(shape.hidden_size // BLOCK_N, shape.split_hidden)](
                activated,
                activated.stride(0),
                activated.stride(0),
                BLOCK_K,
                rows,
                weight,
                residual,
                residual.stride(0),
                residual,
                partials,
                counters,
                T=1,
                D=BLOCK_K,
                K=shape.intermediate_size,
                N=shape.hidden_size,
                SPLIT=shape.split_hidden,
                BLOCK_M=block_m,
                BLOCK_N=BLOCK_N,
                BLOCK_K=BLOCK_K,
                USE_GDC=use_gdc,
                num_warps=NUM_WARPS,
                num_stages=fitted_stages.get(launch_key, NUM_STAGES),
                launch_pdl=use_gdc,
            )
        except triton.runtime.OutOfResources as error:
            step_down_stages(fitted_stages, launch_key, error)
        else:
            break


def rotl32_pytorch(value: torch.Tensor, shift: int) -> torch.Tensor:
    value = value & UINT32_MASK
    return ((value << shift) | (value >> (32 - shift))) & UINT32_MASK


def murmur3_mix_pytorch(
    hash_value: torch.Tensor, key_word: torch.Tensor
) -> torch.Tensor:
    key_word = (key_word * 0xCC9E2D51) & UINT32_MASK
    key_word = rotl32_pytorch(key_word, 15)
    key_word = (key_word * 0x1B873593) & UINT32_MASK
    hash_value = hash_value ^ key_word
    hash_value = rotl32_pytorch(hash_value, 13)
    return (hash_value * 5 + 0xE6546B64) & UINT32_MASK


def fmix32_pytorch(hash_value: torch.Tensor) -> torch.Tensor:
    hash_value = hash_value ^ (hash_value >> 16)
    hash_value = (hash_value * 0x85EBCA6B) & UINT32_MASK
    hash_value = hash_value ^ (hash_value >> 13)
    hash_value = (hash_value * 0xC2B2AE35) & UINT32_MASK
    return (hash_value ^ (hash_value >> 16)) & UINT32_MASK


def sample_codebook_tokens(
    logits: torch.Tensor,
    *,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    seeds: torch.Tensor,
    positions: torch.Tensor,
    max_top_k: int,
) -> torch.Tensor:
    """Select codebook tokens by argmax (where top_ks <= 1) or seeded top-k/top-p sampling."""
    scores = logits.float()
    argmax_codes = torch.argmax(scores, dim=-1).to(dtype=torch.long)
    vocab_size = int(scores.shape[-1])
    k = min(int(max_top_k), vocab_size)
    if k <= 1:
        return argmax_codes
    else:
        pass

    sorted_scores, sorted_indices = torch.topk(
        scores, k=k, dim=-1, largest=True, sorted=True
    )
    ranks = torch.arange(k, device=scores.device, dtype=torch.long).unsqueeze(0)
    keep_top_k = ranks < top_ks.unsqueeze(1)
    masked_scores = sorted_scores.masked_fill(~keep_top_k, float("-inf"))
    probs = torch.softmax(masked_scores, dim=-1)

    active_top_p = (top_ps > 0.0) & (top_ps < 1.0)
    cdf = torch.cumsum(probs, dim=-1)
    remove = ((cdf - probs) >= top_ps.unsqueeze(1)) & active_top_p.unsqueeze(1)
    remove[:, 0] = False
    keep_top_k = keep_top_k & ~remove
    logprobs = torch.where(keep_top_k, torch.log(probs), float("-inf"))

    seed_col = seeds.to(dtype=torch.int64).view(-1, 1)
    position_col = positions.to(dtype=torch.int64).view(-1, 1)
    columns = torch.arange(k, device=scores.device, dtype=torch.int64).view(1, -1)
    hash_value = torch.zeros(
        (scores.shape[0], k), device=scores.device, dtype=torch.int64
    )
    hash_value = murmur3_mix_pytorch(hash_value, seed_col & UINT32_MASK)
    hash_value = murmur3_mix_pytorch(hash_value, (seed_col >> 32) & UINT32_MASK)
    hash_value = murmur3_mix_pytorch(hash_value, position_col & UINT32_MASK)
    hash_value = murmur3_mix_pytorch(hash_value, columns)
    hash_value = fmix32_pytorch(hash_value ^ 16)

    uniform = hash_value.to(dtype=torch.float64) / 4294967295.0
    log_uniform = torch.log(uniform)
    log_uniform = torch.clamp(
        log_uniform,
        min=-1.7976931348623157e308,
        max=-2.3283064365386963e-10,
    )
    gumbel = -torch.log(-log_uniform)
    sampled_rank = torch.argmax(logprobs.to(dtype=torch.float64) + gumbel, dim=-1)
    sampled_codes = sorted_indices.gather(1, sampled_rank.unsqueeze(1)).squeeze(1)
    return torch.where(top_ks <= 1, argmax_codes, sampled_codes.to(dtype=torch.long))


def supports_codebook_sample_step(
    logits: torch.Tensor, embedding_weight: torch.Tensor
) -> bool:
    """True when logits and bf16 embedding table fit the fused codebook sampler."""
    return (
        HAS_TRITON
        and hasattr(tl, "topk")
        and current_platform.is_cuda()
        and logits.is_cuda
        and logits.ndim == 2
        and logits.dtype == torch.bfloat16
        and logits.shape[1] == CODEBOOK_SAMPLE_VOCAB_SIZE
        and embedding_weight.is_cuda
        and embedding_weight.dtype == torch.bfloat16
        and embedding_weight.shape == (CODEBOOK_SAMPLE_VOCAB_SIZE, HIDDEN_SIZE)
    )


def codebook_sample_step(
    logits: torch.Tensor,
    embedding_weight: torch.Tensor,
    codes: torch.Tensor,
    summed: torch.Tensor,
    *,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    seeds: torch.Tensor,
    positions: torch.Tensor,
) -> torch.Tensor:
    """Select a code per row (argmax when top_ks <= 1, else seeded top-k/top-p),
    write it to codes, accumulate into summed, and return the next pass input."""
    rows, vocab_size = logits.shape
    hidden_size = embedding_weight.shape[1]
    codebook_input = torch.empty(
        (rows, 1, hidden_size), device=summed.device, dtype=summed.dtype
    )
    codebook_sample_step_kernel[(rows,)](
        logits,
        logits.stride(0),
        embedding_weight,
        codes,
        codes.stride(0),
        codebook_input,
        summed,
        summed.stride(0),
        top_ks,
        top_ps,
        seeds,
        positions,
        VOCAB=vocab_size,
        HIDDEN=hidden_size,
        BLOCK_K=CODEBOOK_SAMPLE_BLOCK_K,
        # note (ratish): it releases the next pass's first layer but launches as usual
        # after the lm_head GEMM, which never releases its dependents.
        USE_GDC=is_arch_support_pdl(),
        num_warps=NUM_WARPS,
    )
    return codebook_input


class FusedPredictorLayers:
    """The predictor's decoder layers as five fused launches per layer, with q, the
    attention output, the residual stream and the MLP activation in buffers of max_rows
    rows, and the launches and row blocks that pipeline fewer than NUM_STAGES."""

    def __init__(
        self,
        shape: PredictorLayerShape,
        max_rows: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.shape = shape
        self.max_rows = max_rows
        self.q = torch.zeros(
            max_rows, shape.num_q_heads * shape.head_dim, device=device, dtype=dtype
        )
        self.attention_output = torch.zeros_like(self.q)
        self.residual = torch.zeros(
            max_rows, shape.hidden_size, device=device, dtype=dtype
        )
        self.activated = torch.zeros(
            max_rows, shape.intermediate_size, device=device, dtype=dtype
        )
        self.partials, self.sum_sq_partials, self.counters = allocate_split_scratch(
            shape, max_rows, device
        )
        self.fitted_stages: dict[tuple[str, int], int] = {}

    def covers(self, rows: int) -> bool:
        return rows <= self.max_rows

    def forward(
        self,
        *,
        layers: torch.nn.ModuleList,
        final_norm: torch.nn.Module,
        token_embeds: torch.Tensor,
        batch_size: int,
        cache_len: int,
        positions: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
    ) -> torch.Tensor:
        """token_embeds (batch, tokens, hidden) at slots cache_len onward; the caches are
        (layer, row, slot, kv head, head dim), the slot being the position. Returns the
        final norm of the residual stream as (batch, tokens, hidden)."""
        shape = self.shape
        num_tokens, hidden_size = token_embeds.shape[1:]
        rows = batch_size * num_tokens
        end = cache_len + num_tokens
        hidden = token_embeds.reshape(rows, hidden_size)
        residual = self.residual[:rows]
        q_out = self.q[:rows]
        attention_output = self.attention_output[:rows]
        activated = self.activated[:rows]
        for layer_idx, layer in enumerate(layers):
            attention = layer.self_attn
            layer_k_cache = k_cache[layer_idx, :batch_size]
            layer_v_cache = v_cache[layer_idx, :batch_size]
            attention_inputs(
                x=hidden,
                tokens_per_row=num_tokens,
                norm=layer.input_layernorm,
                attention=attention,
                q_out=q_out,
                positions=positions,
                k_cache=layer_k_cache,
                v_cache=layer_v_cache,
                partials=self.partials,
                sum_sq_partials=self.sum_sq_partials,
                counters=self.counters,
                shape=shape,
                fitted_stages=self.fitted_stages,
            )
            decode_attention(
                q=q_out,
                tokens_per_row=num_tokens,
                k_cache=layer_k_cache,
                v_cache=layer_v_cache,
                end=end,
                attention_output=attention_output,
            )
            o_proj_add(
                attention_output=attention_output.view(
                    batch_size, num_tokens, shape.num_q_heads, shape.head_dim
                ).transpose(1, 2),
                tokens_per_row=num_tokens,
                weight=attention.o_proj.weight,
                residual_in=hidden,
                residual_out=residual,
                partials=self.partials,
                counters=self.counters,
                shape=shape,
                fitted_stages=self.fitted_stages,
            )
            hidden = residual
            mlp_up(
                residual=residual,
                norm=layer.post_attention_layernorm,
                weight=layer.mlp.gate_up_proj.weight,
                activated=activated,
                shape=shape,
                fitted_stages=self.fitted_stages,
            )
            down_add(
                activated=activated,
                weight=layer.mlp.down_proj.weight,
                residual=residual,
                partials=self.partials,
                counters=self.counters,
                shape=shape,
                fitted_stages=self.fitted_stages,
            )
        normed = final_norm(residual)
        return normed.reshape(batch_size, num_tokens, hidden_size)


def resolve_fused_predictor_layers(
    code_predictor: torch.nn.Module,
    predictor_len: int,
    max_batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> FusedPredictorLayers | None:
    """The fused layers for this predictor, or None where it keeps the plain path. The
    opening pair runs as one pass of two rows per request; the layers cover passes of
    up to MAX_FUSED_ROWS rows."""
    shape = resolve_predictor_layer_shape(code_predictor, predictor_len, device)
    # note (ratish): deterministic inference promises the same bits at every batch size,
    # and a pass above MAX_FUSED_ROWS runs plain.
    if shape is None or get_exec().deterministic.enable_deterministic_inference:
        return None
    else:
        max_rows = min(2 * max_batch_size, MAX_FUSED_ROWS)
        return FusedPredictorLayers(shape, max_rows, device, dtype)
