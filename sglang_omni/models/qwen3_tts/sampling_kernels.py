# SPDX-License-Identifier: Apache-2.0
"""Optional sampling kernels for Qwen3-TTS."""

from __future__ import annotations

import torch
from sglang.kernels.jit.utils import is_arch_support_pdl

from sglang_omni.models.qwen3_tts.predictor_kernels import (
    codec_gather_projected_size,
    gather_codec_embedding_row_and_add,
)
from sglang_omni.platforms import current_platform

if current_platform.is_npu():
    from sglang_omni.models.qwen3_tts.ascend_triton_kernels import murmur_hash32_npu
    from sglang_omni.models.qwen3_tts.ascend_triton_kernels import (
        sample_top_k_npu as sample_top_k,
    )
    from sglang_omni.models.qwen3_tts.ascend_triton_kernels import (
        seeded_gumbel_argmax_npu,
    )
else:

    def sample_top_k(
        sorted_scores: torch.Tensor,
        sorted_indices: torch.Tensor,
        top_ks: torch.Tensor,
        seeds: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor | None:
        return None


if not current_platform.is_npu():
    try:
        import triton
        import triton.language as tl

        _TRITON_GATHER_SUPPORTED = hasattr(tl, "gather")
    except ImportError:  # pragma: no cover - depends on runtime image
        triton = None
        tl = None
        _TRITON_GATHER_SUPPORTED = False
else:
    triton = None
    tl = None
    _TRITON_GATHER_SUPPORTED = False

FUSED_SAMPLER_VOCAB_SIZE = 2048
FUSED_RAW_LOGIT_TOP_KS = frozenset((4, 8, 16, 32, 50, 64, 128, 256, 512, 1024))
TOP_K_CHUNKS = 8
TOP_K_CHUNK_WARPS = 2
TOP_K_MERGE_KEYS_PER_WARP = 64


def has_triton_runtime() -> bool:
    return triton is not None and not current_platform.is_npu()


if has_triton_runtime() and current_platform.is_cuda():
    from triton.language.extra.cuda import gdc_launch_dependents
else:
    gdc_launch_dependents = None


if has_triton_runtime():

    @triton.jit
    def rotl32(x, r: tl.constexpr) -> tl.uint32:
        x = x.to(tl.uint64)
        return ((x << r) | (x >> (32 - r))) & 0xFFFFFFFF

    @triton.jit
    def fmix32(h: tl.uint32) -> tl.uint32:
        h ^= h >> 16
        h = (h * 0x85EBCA6B) & 0xFFFFFFFF
        h ^= h >> 13
        h = (h * 0xC2B2AE35) & 0xFFFFFFFF
        h ^= h >> 16
        return h

    @triton.jit
    def murmur3_mix(h: tl.uint32, k: tl.uint32) -> tl.uint32:
        k = (k * 0xCC9E2D51) & 0xFFFFFFFF
        k = rotl32(k, 15)
        k = (k * 0x1B873593) & 0xFFFFFFFF
        h ^= k
        h = rotl32(h, 13)
        h = (h * 5 + 0xE6546B64) & 0xFFFFFFFF
        return h

    @triton.jit
    def gumbel_from_hash(h: tl.uint32):
        """Match SGLang multinomial_with_seed float64 endpoint handling.

        SGLang does x.log_().clamp_(min=finfo.min, max=-(2**-32)).neg_().log_().neg_().
        Clamp after log so hash 0 becomes finfo.min, not a tiny positive u.
        """
        u = h.to(tl.float64) / 4294967295.0
        log_u = tl.log(u)
        log_u = tl.maximum(log_u, -1.7976931348623157e308)
        log_u = tl.minimum(log_u, -2.3283064365386963e-10)
        return -tl.log(-log_u)

    @triton.jit
    def seeded_gumbel_sample_sorted_kernel(
        logprobs,
        sorted_idx,
        seeds,
        positions,
        out,
        num_cols: tl.constexpr,
        logprobs_stride_b: tl.constexpr,
        logprobs_stride_k: tl.constexpr,
        idx_stride_b: tl.constexpr,
        idx_stride_k: tl.constexpr,
        block_size: tl.constexpr,
    ):
        row = tl.program_id(0)
        offsets = tl.arange(0, block_size)
        mask = offsets < num_cols

        seed = tl.load(seeds + row).to(tl.uint64)
        pos = tl.load(positions + row).to(tl.uint32)
        col = offsets.to(tl.uint32)

        h: tl.uint32 = 0
        h = murmur3_mix(h, (seed & 0xFFFFFFFF).to(tl.uint32))
        h = murmur3_mix(h, ((seed >> 32) & 0xFFFFFFFF).to(tl.uint32))
        h = murmur3_mix(h, pos)
        h = murmur3_mix(h, col)
        h ^= 16
        h = fmix32(h)

        gumbel = gumbel_from_hash(h)
        weights = tl.load(
            logprobs + row * logprobs_stride_b + offsets * logprobs_stride_k,
            mask=mask,
            other=-float("inf"),
        ).to(tl.float64)
        scores = tl.where(mask, weights + gumbel, -float("inf"))
        max_score = tl.max(scores, axis=0)
        candidates = tl.where(scores == max_score, offsets, num_cols)
        rank = tl.min(candidates, axis=0)
        token = tl.load(sorted_idx + row * idx_stride_b + rank * idx_stride_k)
        tl.store(out + row, token)

    @triton.jit
    def bitonic_compare_selected_32_desc(
        scores,
        token_ids,
        valid,
        offsets,
        stride: tl.constexpr,
        network_size: tl.constexpr,
        final_round: tl.constexpr,
    ):
        """One compare-exchange round of PyTorch's small descending sort.

        Under the repository's torch pin,
        torch.topk(..., sorted=True) first gathers the selected entries and
        then uses this unstable 32-entry bitonic network for k <= 32. The
        equality behavior is observable by the seeded sampler, so a regular
        lexicographic sort would not be a compatible replacement. The CUDA
        parity tests compare this network with torch.topk so a PyTorch
        upgrade fails before this implementation can silently diverge.
        """
        partner_offsets = offsets ^ stride
        partner_scores = tl.gather(scores, partner_offsets, axis=0)
        partner_token_ids = tl.gather(token_ids, partner_offsets, axis=0)
        partner_valid = tl.gather(valid, partner_offsets, axis=0)

        is_right = (offsets & stride) != 0
        left_scores = tl.where(is_right, partner_scores, scores)
        right_scores = tl.where(is_right, scores, partner_scores)
        left_valid = tl.where(is_right, partner_valid, valid)
        right_valid = tl.where(is_right, valid, partner_valid)

        if final_round:
            direction = offsets != offsets
        else:
            left_offsets = offsets - tl.where(is_right, stride, 0)
            thread_ids = (left_offsets // (2 * stride)) * stride + (
                left_offsets % stride
            )
            direction = (thread_ids & (network_size // 2)) != 0

        should_swap = ((left_scores > right_scores) & left_valid) | (right_valid == 0)
        take_partner = should_swap == direction
        return (
            tl.where(take_partner, partner_scores, scores),
            tl.where(take_partner, partner_token_ids, token_ids),
            tl.where(take_partner, partner_valid, valid),
        )

    @triton.jit
    def bitonic_sort_selected_32_desc(scores, token_ids, max_top_k: tl.constexpr):
        """Match the CUDA SmallBitonicSort network used by torch.topk."""
        offsets = tl.arange(0, 32)
        valid = offsets < max_top_k

        scores, token_ids, valid = bitonic_compare_selected_32_desc(
            scores,
            token_ids,
            valid,
            offsets,
            stride=1,
            network_size=2,
            final_round=False,
        )
        scores, token_ids, valid = bitonic_compare_selected_32_desc(
            scores,
            token_ids,
            valid,
            offsets,
            stride=2,
            network_size=4,
            final_round=False,
        )
        scores, token_ids, valid = bitonic_compare_selected_32_desc(
            scores,
            token_ids,
            valid,
            offsets,
            stride=1,
            network_size=4,
            final_round=False,
        )
        scores, token_ids, valid = bitonic_compare_selected_32_desc(
            scores,
            token_ids,
            valid,
            offsets,
            stride=4,
            network_size=8,
            final_round=False,
        )
        scores, token_ids, valid = bitonic_compare_selected_32_desc(
            scores,
            token_ids,
            valid,
            offsets,
            stride=2,
            network_size=8,
            final_round=False,
        )
        scores, token_ids, valid = bitonic_compare_selected_32_desc(
            scores,
            token_ids,
            valid,
            offsets,
            stride=1,
            network_size=8,
            final_round=False,
        )
        scores, token_ids, valid = bitonic_compare_selected_32_desc(
            scores,
            token_ids,
            valid,
            offsets,
            stride=8,
            network_size=16,
            final_round=False,
        )
        scores, token_ids, valid = bitonic_compare_selected_32_desc(
            scores,
            token_ids,
            valid,
            offsets,
            stride=4,
            network_size=16,
            final_round=False,
        )
        scores, token_ids, valid = bitonic_compare_selected_32_desc(
            scores,
            token_ids,
            valid,
            offsets,
            stride=2,
            network_size=16,
            final_round=False,
        )
        scores, token_ids, valid = bitonic_compare_selected_32_desc(
            scores,
            token_ids,
            valid,
            offsets,
            stride=1,
            network_size=16,
            final_round=False,
        )
        scores, token_ids, valid = bitonic_compare_selected_32_desc(
            scores,
            token_ids,
            valid,
            offsets,
            stride=16,
            network_size=32,
            final_round=True,
        )
        scores, token_ids, valid = bitonic_compare_selected_32_desc(
            scores,
            token_ids,
            valid,
            offsets,
            stride=8,
            network_size=32,
            final_round=True,
        )
        scores, token_ids, valid = bitonic_compare_selected_32_desc(
            scores,
            token_ids,
            valid,
            offsets,
            stride=4,
            network_size=32,
            final_round=True,
        )
        scores, token_ids, valid = bitonic_compare_selected_32_desc(
            scores,
            token_ids,
            valid,
            offsets,
            stride=2,
            network_size=32,
            final_round=True,
        )
        scores, token_ids, valid = bitonic_compare_selected_32_desc(
            scores,
            token_ids,
            valid,
            offsets,
            stride=1,
            network_size=32,
            final_round=True,
        )
        return scores, token_ids

    @triton.jit
    def pack_scores(scores, vocab_offsets):
        # Note (Jun Liu): PyTorch's top-k gather chooses lower input indices at
        # its threshold.
        # The packed order is score descending, then index ascending. We unpack
        # the selected FP32 score exactly rather than reloading it from logits.
        score_bits = tl.where(
            scores != scores,
            0x7FC00000,
            scores.to(tl.uint32, bitcast=True),
        )
        one_vocab = tl.full(vocab_offsets.shape, 1, tl.uint32)
        high_bit_vocab = one_vocab << 31
        all_ones_vocab = high_bit_vocab | (high_bit_vocab - one_vocab)
        ordered_score_bits = score_bits ^ tl.where(
            (score_bits >> 31) != 0,
            all_ones_vocab,
            high_bit_vocab,
        )
        packed = (ordered_score_bits.to(tl.uint64) << 32) | (
            all_ones_vocab - vocab_offsets.to(tl.uint32)
        ).to(tl.uint64)
        return ordered_score_bits, packed

    @triton.jit
    def pack_scaled_scores(
        logits, temperatures, row, logits_stride_b: tl.constexpr, vocab_offsets
    ):
        scores = tl.load(logits + row * logits_stride_b + vocab_offsets).to(tl.float32)
        temperature = tl.maximum(tl.load(temperatures + row).to(tl.float32), 1e-5)
        scores = scores / temperature
        ordered_score_bits, packed = pack_scores(scores, vocab_offsets)
        return scores, ordered_score_bits, packed

    @triton.jit
    def unpack_top_keys(top_packed, block_k: tl.constexpr):
        ranks = tl.arange(0, block_k)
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
        return sorted_scores, sorted_token_ids

    @triton.jit
    def bitonic_index_bit(log2_num_keys: tl.constexpr, index_bit: tl.constexpr):
        """Bit index_bit of each key index, in the keys' 2 x ... x 2 view."""
        return tl.reshape(
            tl.arange(0, 2),
            [1] * (log2_num_keys - index_bit - 1) + [2] + [1] * index_bit,
        )

    @triton.jit
    def bitonic_merge_runs(
        keys, log2_num_keys: tl.constexpr, log2_run_keys: tl.constexpr, is_descending
    ):
        """Sort each bitonic run of keys, descending where is_descending is 1."""
        for step in tl.static_range(log2_run_keys):
            partner_keys = tl.flip(keys, log2_num_keys - log2_run_keys + step)
            is_right = bitonic_index_bit(log2_num_keys, log2_run_keys - 1 - step)
            keys = tl.where(
                (keys > partner_keys) != (is_descending ^ is_right).to(tl.int1),
                partner_keys,
                keys,
            )
        return keys

    @triton.jit
    def sample_sorted_top_k(
        sorted_scores,
        sorted_token_ids,
        row,
        top_ks,
        top_ps,
        seeds,
        positions,
        vocabulary_mass,
        block_k: tl.constexpr,
        has_top_p: tl.constexpr,
    ):
        """Draw one of the top-k tokens; vocabulary_mass, the sum of exp(score - top score) over the vocabulary, makes top-p a share of the whole distribution, and 0 a share of the top-k."""
        ranks = tl.arange(0, block_k)
        top_k = tl.load(top_ks + row)
        first_token_id = tl.max(
            tl.where(ranks == 0, sorted_token_ids.to(tl.int64), 0),
            axis=0,
        )
        keep_top_k = ranks < top_k
        masked_scores = tl.where(keep_top_k, sorted_scores, -float("inf"))
        max_score = tl.max(masked_scores, axis=0)
        probs = tl.exp(masked_scores - max_score)
        top_k_mass = tl.sum(probs, axis=0)
        probs = probs / top_k_mass

        if has_top_p:
            top_p = tl.load(top_ps + row).to(tl.float32)
            active_top_p = (top_p > 0.0) & (top_p < 1.0)
            top_p = tl.where(
                vocabulary_mass > 0.0, top_p * vocabulary_mass / top_k_mass, top_p
            )
            cdf = tl.cumsum(probs, axis=0)
            remove = (cdf - probs >= top_p) & active_top_p
            remove = remove & (ranks != 0)
            keep_top_k = keep_top_k & ~remove
        else:
            pass

        logprobs = tl.where(keep_top_k, tl.log(probs), -float("inf"))

        seed = tl.load(seeds + row).to(tl.uint64)
        pos = tl.load(positions + row).to(tl.uint32)
        col = ranks.to(tl.uint32)

        h: tl.uint32 = 0
        h = murmur3_mix(h, (seed & 0xFFFFFFFF).to(tl.uint32))
        h = murmur3_mix(h, ((seed >> 32) & 0xFFFFFFFF).to(tl.uint32))
        h = murmur3_mix(h, pos)
        h = murmur3_mix(h, col)
        h ^= 16
        h = fmix32(h)

        gumbel = gumbel_from_hash(h)
        sampled_scores = logprobs.to(tl.float64) + gumbel
        max_sampled_score = tl.max(sampled_scores, axis=0)
        candidates = tl.where(sampled_scores == max_sampled_score, ranks, block_k)
        sampled_rank = tl.min(candidates, axis=0)
        sampled_token_id = tl.max(
            tl.where(
                ranks == sampled_rank,
                sorted_token_ids.to(tl.int64),
                0,
            ),
            axis=0,
        )
        return tl.where(top_k <= 1, first_token_id, sampled_token_id)

    @triton.jit
    def seeded_top_k_top_p_sample_kernel(
        logits,
        temperatures,
        top_ks,
        top_ps,
        seeds,
        positions,
        out,
        out_stride,
        embedding_weight,
        gathered,
        accumulated,
        projected_weight,
        projected,
        embedding_stride,
        gathered_stride,
        accumulated_stride,
        projected_stride,
        logits_stride_b: tl.constexpr,
        max_top_k: tl.constexpr,
        block_k: tl.constexpr,
        has_top_p: tl.constexpr,
        hidden_size: tl.constexpr,
        hidden_block: tl.constexpr,
        projected_size: tl.constexpr,
        use_gdc: tl.constexpr,
    ):
        row = tl.program_id(0)
        vocab_offsets = tl.arange(0, 2048)
        scores, ordered_score_bits, packed = pack_scaled_scores(
            logits, temperatures, row, logits_stride_b, vocab_offsets
        )
        top_packed = tl.topk(packed, k=block_k)
        sorted_scores, sorted_token_ids = unpack_top_keys(top_packed, block_k)

        if max_top_k <= 32:
            ranks = tl.arange(0, block_k)
            all_ones_vocab = tl.full(vocab_offsets.shape, 0xFFFFFFFF, tl.uint32)
            all_ones_rank = tl.full(ranks.shape, 0xFFFFFFFF, tl.uint32)
            # Note (Jun Liu): gatherTopK first writes every score strictly above
            # the threshold
            # in source-index order. It then appends threshold-equal scores in
            # source-index order. Its following 32-entry bitonic sort is
            # unstable, so reproducing only the final top-k membership is not
            # sufficient for seeded sampling.
            threshold_ordered_score_bits = tl.max(
                tl.where(ranks == max_top_k - 1, (top_packed >> 32).to(tl.uint32), 0),
                axis=0,
            )
            # Note (Jun Liu): CUDA's threshold gather compares the float rank
            # representation.
            # In particular, it selects positive zero ahead of negative zero.
            # A numerical score comparison would collapse that distinction and
            # could change the seeded codec ID.
            greater_than_threshold = ordered_score_bits > threshold_ordered_score_bits
            equal_to_threshold = ordered_score_bits == threshold_ordered_score_bits
            gather_order_keys = (
                tl.where(
                    greater_than_threshold,
                    0,
                    tl.where(equal_to_threshold, 1, all_ones_vocab),
                ).to(tl.uint64)
                << 32
            ) | vocab_offsets.to(tl.uint64)
            # Note (Jun Liu): tl.topk only supports descending selection.
            # Complementing
            # the unsigned key turns its descending order into the ascending
            # gather order used by PyTorch's top-k implementation.
            all_ones_key = (all_ones_vocab.to(tl.uint64) << 32) | all_ones_vocab.to(
                tl.uint64
            )
            gathered_complement = tl.topk(
                all_ones_key - gather_order_keys,
                k=32,
            )
            gather_source_ids = (
                all_ones_rank
                - (gathered_complement & all_ones_rank.to(tl.uint64)).to(tl.uint32)
            ).to(tl.int32)
            sorted_scores = tl.gather(
                scores,
                gather_source_ids,
                axis=0,
            )
            sorted_token_ids = gather_source_ids.to(tl.uint32)
            sorted_scores, sorted_token_ids = bitonic_sort_selected_32_desc(
                sorted_scores, sorted_token_ids, max_top_k
            )
        else:
            pass

        token = sample_sorted_top_k(
            sorted_scores,
            sorted_token_ids,
            row,
            top_ks,
            top_ps,
            seeds,
            positions,
            0.0,
            block_k,
            has_top_p,
        )
        tl.store(out + row * out_stride, token)
        if hidden_size > 0:
            gather_codec_embedding_row_and_add(
                token,
                row,
                tl.arange(0, hidden_block),
                embedding_weight,
                gathered,
                accumulated,
                projected_weight,
                projected,
                embedding_stride,
                gathered_stride,
                accumulated_stride,
                projected_stride,
                hidden_size,
                projected_size,
            )
        else:
            pass
        if use_gdc:
            gdc_launch_dependents()
        else:
            pass

    @triton.jit
    def seeded_top_k_chunk_kernel(
        logits,
        temperatures,
        chunk_keys,
        logits_stride_b: tl.constexpr,
        chunk_width: tl.constexpr,
        block_k: tl.constexpr,
    ):
        row = tl.program_id(0)
        chunk = tl.program_id(1)
        vocab_offsets = chunk * chunk_width + tl.arange(0, chunk_width)
        _, _, packed = pack_scaled_scores(
            logits, temperatures, row, logits_stride_b, vocab_offsets
        )
        chunk_offsets = (row * tl.num_programs(1) + chunk) * block_k
        run_offsets = tl.arange(0, block_k)
        # note (ratish): even chunks store their run ascending and odd ones
        # descending, the order the merge's bitonic rounds take.
        tl.store(
            chunk_keys
            + chunk_offsets
            + tl.where(chunk % 2 == 0, block_k - 1 - run_offsets, run_offsets),
            tl.topk(packed, k=block_k),
        )

    @triton.jit
    def seeded_top_k_merge_sample_kernel(
        chunk_keys,
        top_ks,
        top_ps,
        seeds,
        positions,
        out,
        out_stride,
        embedding_weight,
        gathered,
        accumulated,
        projected_weight,
        projected,
        embedding_stride,
        gathered_stride,
        accumulated_stride,
        projected_stride,
        num_candidates: tl.constexpr,
        block_k: tl.constexpr,
        log2_num_candidates: tl.constexpr,
        log2_block_k: tl.constexpr,
        has_top_p: tl.constexpr,
        hidden_size: tl.constexpr,
        hidden_block: tl.constexpr,
        projected_size: tl.constexpr,
        use_gdc: tl.constexpr,
    ):
        # note (ratish): the keys are unique, so the top block_k of the chunks'
        # top block_k sets is the row's top block_k in the same order.
        row = tl.program_id(0)
        # note (ratish): the keys are stored as int64; the merge must order them unsigned.
        candidates = tl.load(
            chunk_keys + row * num_candidates + tl.arange(0, num_candidates)
        ).to(tl.uint64)
        candidates = tl.reshape(candidates, [2] * log2_num_candidates)
        # note (ratish): the rounds tl.topk runs after sorting its runs: keep the
        # larger key of each pair of runs, then re-sort the kept run.
        for log2_covered_keys in tl.static_range(
            log2_block_k + 1, log2_num_candidates + 1
        ):
            candidates = tl.max(
                candidates, axis=log2_num_candidates - log2_covered_keys
            )
            if log2_covered_keys < log2_num_candidates:
                candidates = bitonic_merge_runs(
                    candidates,
                    log2_num_candidates - log2_covered_keys + log2_block_k,
                    log2_block_k,
                    bitonic_index_bit(
                        log2_num_candidates - log2_covered_keys + log2_block_k,
                        log2_block_k,
                    ),
                )
            else:
                candidates = bitonic_merge_runs(
                    candidates, log2_block_k, log2_block_k, 1
                )
        sorted_scores, sorted_token_ids = unpack_top_keys(
            tl.reshape(candidates, [block_k]), block_k
        )
        token = sample_sorted_top_k(
            sorted_scores,
            sorted_token_ids,
            row,
            top_ks,
            top_ps,
            seeds,
            positions,
            0.0,
            block_k,
            has_top_p,
        )
        tl.store(out + row * out_stride, token)
        # note (ratish): with a codec table, the code's embedding row is gathered
        # and added to the row's sum here, as the standalone gather kernel does.
        if hidden_size > 0:
            gather_codec_embedding_row_and_add(
                token,
                row,
                tl.arange(0, hidden_block),
                embedding_weight,
                gathered,
                accumulated,
                projected_weight,
                projected,
                embedding_stride,
                gathered_stride,
                accumulated_stride,
                projected_stride,
                hidden_size,
                projected_size,
            )
        else:
            pass
        if use_gdc:
            gdc_launch_dependents()
        else:
            pass

    @triton.jit
    def semantic_frame_sample_kernel(
        logits,
        pool_rows,
        generated_codes,
        silence_codes,
        temperatures,
        top_ps,
        repetition_penalties,
        positions,
        minimum_eos_positions,
        silence_end_positions,
        top_ks,
        seeds,
        subtalker_temperatures,
        subtalker_top_ps,
        subtalker_top_ks,
        subtalker_seeds,
        subtalker_do_samples,
        code_rows,
        position_rows,
        subtalker_temperature_rows,
        subtalker_top_p_rows,
        subtalker_top_k_rows,
        subtalker_seed_rows,
        subtalker_do_sample_rows,
        vocabulary_size,
        eos_id,
        block_k: tl.constexpr,
    ):
        """Draw one batch row's semantic code from its request pool row's state, advance that state, and gather the row's subtalker sampling values."""
        row = tl.program_id(0)
        pool_row = tl.load(pool_rows + row)
        position = tl.load(positions + pool_row)
        vocab_offsets = tl.arange(0, 2048)
        logits_row = logits + row * vocabulary_size
        generated_row = generated_codes + pool_row * vocabulary_size
        scores = tl.load(logits_row + vocab_offsets).to(tl.float32)
        penalty = tl.load(repetition_penalties + pool_row)
        scores = tl.where(
            tl.load(generated_row + vocab_offsets) != 0,
            tl.where(scores < 0, scores * penalty, scores / penalty),
            scores,
        )
        # note (XXXXRT666): the opening frames of a cold clone draw no silence code, and the first frames no EOS.
        if position < tl.load(silence_end_positions + pool_row):
            scores = tl.where(
                tl.load(silence_codes + vocab_offsets) != 0, -float("inf"), scores
            )
        else:
            pass
        temperature = tl.maximum(tl.load(temperatures + pool_row), 1e-5)
        scores = scores / temperature
        _, packed = pack_scores(scores, vocab_offsets)
        eos_score = tl.where(
            position < tl.load(minimum_eos_positions + pool_row),
            -float("inf"),
            tl.load(logits_row + eos_id).to(tl.float32) / temperature,
        )
        _, eos_packed = pack_scores(
            tl.full((1,), eos_score, tl.float32), tl.full((1,), eos_id, tl.int32)
        )
        max_score = tl.maximum(tl.max(scores, axis=0), eos_score)
        vocabulary_mass = tl.sum(tl.exp(scores - max_score), axis=0) + tl.exp(
            eos_score - max_score
        )
        # note (XXXXRT666): EOS takes the last selected key's place only when it outranks it, so a top-k of the whole codebook keeps its last code.
        top_packed = tl.topk(packed, k=block_k)
        top_packed = tl.where(
            tl.arange(0, block_k) == block_k - 1,
            tl.maximum(top_packed, tl.max(eos_packed, axis=0)),
            top_packed,
        )
        sorted_scores, sorted_token_ids = unpack_top_keys(
            tl.sort(top_packed, descending=True), block_k
        )
        code = sample_sorted_top_k(
            sorted_scores,
            sorted_token_ids,
            pool_row,
            top_ks,
            top_ps,
            seeds,
            positions,
            vocabulary_mass,
            block_k,
            True,
        )
        tl.store(code_rows + row, code)
        tl.store(generated_row + code, 1)
        tl.store(position_rows + row, position)
        tl.store(positions + pool_row, position + 1)
        tl.store(
            subtalker_temperature_rows + row,
            tl.load(subtalker_temperatures + pool_row),
        )
        tl.store(subtalker_top_p_rows + row, tl.load(subtalker_top_ps + pool_row))
        tl.store(subtalker_top_k_rows + row, tl.load(subtalker_top_ks + pool_row))
        tl.store(subtalker_seed_rows + row, tl.load(subtalker_seeds + pool_row))
        tl.store(
            subtalker_do_sample_rows + row,
            tl.load(subtalker_do_samples + pool_row) != 0,
        )

    @triton.jit
    def frame_feedback_kernel(
        frame_embeddings,
        pad_text_row,
        pool_rows,
        position_rows,
        first_positions,
        text_row_counts,
        text_row_addresses,
        feedback_embeddings,
        hidden_size,
        block_size: tl.constexpr,
    ):
        """Store a batch row's frame embedding plus its next text row in its request pool row."""
        row = tl.program_id(0)
        offsets = tl.program_id(1) * block_size + tl.arange(0, block_size)
        mask = offsets < hidden_size
        pool_row = tl.load(pool_rows + row)
        frame_index = tl.load(position_rows + row) - tl.load(first_positions + pool_row)
        text = tl.load(pad_text_row + offsets, mask=mask).to(tl.float32)
        if frame_index < tl.load(text_row_counts + pool_row):
            text_rows = tl.load(text_row_addresses + pool_row).to(
                tl.pointer_type(tl.bfloat16)
            )
            text = tl.load(
                text_rows + frame_index * hidden_size + offsets, mask=mask
            ).to(tl.float32)
        else:
            pass
        frame = tl.load(frame_embeddings + row * hidden_size + offsets, mask=mask).to(
            tl.float32
        )
        tl.store(
            feedback_embeddings + pool_row * hidden_size + offsets,
            (frame + text).to(tl.bfloat16),
            mask=mask,
        )

else:
    seeded_gumbel_sample_sorted_kernel = None
    bitonic_compare_selected_32_desc = None
    bitonic_sort_selected_32_desc = None
    seeded_top_k_top_p_sample_kernel = None
    seeded_top_k_chunk_kernel = None
    seeded_top_k_merge_sample_kernel = None
    semantic_frame_sample_kernel = None
    frame_feedback_kernel = None


def next_power_of_2(value: int) -> int:
    return 1 << (int(value) - 1).bit_length()


_UINT32_MASK = 0xFFFFFFFF


def rotl32_pytorch(value: torch.Tensor, shift: int) -> torch.Tensor:
    value = value & _UINT32_MASK
    return ((value << shift) | (value >> (32 - shift))) & _UINT32_MASK


def murmur3_mix_pytorch(hash_value: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
    key = (key * 0xCC9E2D51) & _UINT32_MASK
    key = rotl32_pytorch(key, 15)
    key = (key * 0x1B873593) & _UINT32_MASK
    hash_value = hash_value ^ key
    hash_value = rotl32_pytorch(hash_value, 13)
    return (hash_value * 5 + 0xE6546B64) & _UINT32_MASK


def fmix32_pytorch(hash_value: torch.Tensor) -> torch.Tensor:
    hash_value = hash_value ^ (hash_value >> 16)
    hash_value = (hash_value * 0x85EBCA6B) & _UINT32_MASK
    hash_value = hash_value ^ (hash_value >> 13)
    hash_value = (hash_value * 0xC2B2AE35) & _UINT32_MASK
    return (hash_value ^ (hash_value >> 16)) & _UINT32_MASK


def murmur_hash32_pytorch_impl(
    seeds: torch.Tensor,
    positions: torch.Tensor,
    num_cols: int,
) -> torch.Tensor:
    """Vectorized integer implementation; inputs may reside on CPU or device."""

    seeds = seeds.to(dtype=torch.int64).view(-1, 1)
    positions = positions.to(dtype=torch.int64).view(-1, 1)
    columns = torch.arange(num_cols, device=seeds.device, dtype=torch.int64).view(1, -1)

    hash_value = torch.zeros(
        (seeds.shape[0], num_cols), device=seeds.device, dtype=torch.int64
    )
    hash_value = murmur3_mix_pytorch(hash_value, seeds & _UINT32_MASK)
    hash_value = murmur3_mix_pytorch(hash_value, (seeds >> 32) & _UINT32_MASK)
    hash_value = murmur3_mix_pytorch(hash_value, positions & _UINT32_MASK)
    hash_value = murmur3_mix_pytorch(hash_value, columns)
    return fmix32_pytorch(hash_value ^ 16)


def murmur_hash32_pytorch(
    seeds: torch.Tensor,
    positions: torch.Tensor,
    num_cols: int,
) -> torch.Tensor:
    """Vectorized MurmurHash32 with graph-safe Ascend integer arithmetic."""
    if seeds.device.type == "npu":
        return murmur_hash32_npu(seeds, positions, num_cols)
    else:
        return murmur_hash32_pytorch_impl(seeds, positions, num_cols)


def seeded_gumbel_argmax_float32(
    logprobs: torch.Tensor,
    seeds: torch.Tensor,
    positions: torch.Tensor,
) -> torch.Tensor:
    """Seeded categorical sampling without float64 or CUDA-only kernels."""
    if logprobs.ndim != 2:
        raise ValueError("logprobs must be a 2D tensor")
    else:
        pass
    batch_size, num_cols = logprobs.shape
    if seeds.shape != (batch_size,) or positions.shape != (batch_size,):
        raise ValueError("seeds and positions must contain one value per row")
    else:
        pass
    if num_cols == 0:
        raise ValueError("logprobs must contain at least one column")
    else:
        pass
    if logprobs.device.type == "npu":
        return seeded_gumbel_argmax_npu(logprobs, seeds, positions)
    else:
        hashes = murmur_hash32_pytorch(seeds, positions, num_cols)
        uniform = hashes.to(dtype=torch.float32) / float(_UINT32_MASK)
        # UINT32_MAX rounds to 1.0 in float32; clamp both log boundaries.
        uniform.clamp_(min=torch.finfo(torch.float32).tiny, max=1.0 - 2.0**-24)
        gumbel = -torch.log(-torch.log(uniform))
        return torch.argmax(logprobs.to(dtype=torch.float32) + gumbel, dim=1)


def sample_from_logprobs_with_seed_npu(
    logprobs: torch.Tensor,
    seeds: torch.Tensor,
    positions: torch.Tensor,
) -> torch.Tensor | None:
    """Use the float32 seeded sampler on NPU and leave other backends unchanged."""
    if logprobs.device.type != "npu":
        return None
    else:
        pass
    if seeds.device != logprobs.device or positions.device != logprobs.device:
        raise ValueError("logprobs, seeds, and positions must be on the same device")
    else:
        pass
    if logprobs.shape[0] == 0:
        return torch.empty((0,), device=logprobs.device, dtype=torch.long)
    else:
        pass
    return seeded_gumbel_argmax_float32(logprobs, seeds, positions)


def all_tensors_on_npu(*tensors: torch.Tensor) -> bool:
    return all(tensor.device.type == "npu" for tensor in tensors)


def sample_from_sorted_logprobs_with_seed_small_k(
    logprobs: torch.Tensor,
    sorted_idx: torch.Tensor,
    seeds: torch.Tensor,
    positions: torch.Tensor,
) -> torch.Tensor | None:
    if all_tensors_on_npu(logprobs, sorted_idx, seeds, positions):
        if logprobs.ndim != 2 or sorted_idx.shape != logprobs.shape:
            return None
        else:
            pass
        if seeds.ndim != 1 or positions.ndim != 1:
            return None
        else:
            pass
        batch_size, num_cols = logprobs.shape
        if batch_size == 0:
            return torch.empty((0,), device=logprobs.device, dtype=torch.long)
        else:
            pass
        if seeds.shape[0] != batch_size or positions.shape[0] != batch_size:
            return None
        else:
            pass
        if num_cols <= 0:
            return None
        else:
            pass

        sampled_rank = seeded_gumbel_argmax_float32(logprobs, seeds, positions)
        return sorted_idx.gather(1, sampled_rank.unsqueeze(1)).view(-1)
    else:
        pass

    if (
        seeded_gumbel_sample_sorted_kernel is None
        or not logprobs.is_cuda
        or not sorted_idx.is_cuda
        or not seeds.is_cuda
        or not positions.is_cuda
    ):
        return None
    else:
        pass
    if logprobs.ndim != 2 or sorted_idx.shape != logprobs.shape:
        return None
    else:
        pass
    if seeds.ndim != 1 or positions.ndim != 1:
        return None
    else:
        pass
    batch_size, num_cols = logprobs.shape
    if batch_size == 0:
        return torch.empty((0,), device=logprobs.device, dtype=torch.long)
    else:
        pass
    if seeds.shape[0] != batch_size or positions.shape[0] != batch_size:
        return None
    else:
        pass
    if num_cols <= 0 or num_cols > 1024:
        return None
    else:
        pass

    block_size = next_power_of_2(num_cols)
    out = torch.empty((batch_size,), device=logprobs.device, dtype=torch.long)
    seeded_gumbel_sample_sorted_kernel[(batch_size,)](
        logprobs,
        sorted_idx,
        seeds,
        positions,
        out,
        int(num_cols),
        logprobs.stride(0),
        logprobs.stride(1),
        sorted_idx.stride(0),
        sorted_idx.stride(1),
        block_size,
    )
    return out


def fused_raw_logit_block_k(max_top_k: int) -> int | None:
    """Return the power-of-two Triton selection width for a graph signature."""
    if max_top_k not in FUSED_RAW_LOGIT_TOP_KS:
        return None
    else:
        pass
    if max_top_k <= 32:
        # Note (Jun Liu): PyTorch uses a fixed 32-entry bitonic network for all
        # these widths.
        return 32
    else:
        pass
    return next_power_of_2(max_top_k)


def fused_sampler_block_k(
    logits: torch.Tensor,
    row_tensors: tuple[torch.Tensor, ...],
    max_top_k: int,
) -> int | None:
    """The fused sampler's selection width, or None when the logits or the per-row
    temperatures, top_ks, top_ps, seeds and positions do not fit its contract."""
    block_k = fused_raw_logit_block_k(int(max_top_k))
    if (
        seeded_top_k_top_p_sample_kernel is None
        or not _TRITON_GATHER_SUPPORTED
        or block_k is None
        or not logits.is_cuda
        or logits.ndim != 2
        or logits.shape[1] != FUSED_SAMPLER_VOCAB_SIZE
        or logits.dtype is not torch.bfloat16
        or not logits.is_contiguous()
    ):
        return None
    else:
        pass

    batch_size = int(logits.shape[0])
    if any(
        tensor.device != logits.device
        or tensor.ndim != 1
        or tensor.shape[0] != batch_size
        or not tensor.is_contiguous()
        for tensor in row_tensors
    ):
        return None
    else:
        pass
    temperatures, top_ks, top_ps, seeds, positions = row_tensors
    if (
        temperatures.dtype is not torch.float32
        or top_ks.dtype is not torch.long
        or top_ps.dtype is not torch.float32
        or seeds.dtype is not torch.long
        or positions.dtype is not torch.long
    ):
        return None
    else:
        pass
    return block_k


def uses_split_top_k(logits: torch.Tensor, max_top_k: int, block_k: int) -> bool:
    # note (ratish): the split launch is measured on sm_90 only; other devices keep
    # the single kernel. Each chunk holds at least two runs, so it runs a halving round.
    return (
        max_top_k > 32
        and TOP_K_CHUNKS * block_k < FUSED_SAMPLER_VOCAB_SIZE
        and torch.version.hip is None
        and torch.cuda.get_device_capability(logits.device) == (9, 0)
    )


def pack_codec_gather_args(
    out: torch.Tensor,
    *,
    embedding_weight: torch.Tensor | None,
    gathered: torch.Tensor | None,
    accumulated: torch.Tensor | None,
    projected_weight: torch.Tensor | None,
    projected: torch.Tensor | None,
) -> tuple[
    tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        int,
        int,
        int,
        int,
    ],
    int,
    int,
]:
    if embedding_weight is None:
        return (out, out, out, out, out, 0, 0, 0, 0), 0, 0
    else:
        assert gathered is not None and accumulated is not None
        if projected_weight is None:
            resolved_projected_weight = embedding_weight
            resolved_projected = gathered
            projected_size = 0
        else:
            assert projected is not None
            resolved_projected_weight = projected_weight
            resolved_projected = projected
            projected_size = projected_weight.shape[1]
        return (
            (
                embedding_weight,
                gathered,
                accumulated,
                resolved_projected_weight,
                resolved_projected,
                embedding_weight.stride(0),
                gathered.stride(0),
                accumulated.stride(0),
                resolved_projected.stride(0),
            ),
            embedding_weight.shape[1],
            projected_size,
        )


def launch_single_top_k_sample(
    logits: torch.Tensor,
    row_tensors: tuple[torch.Tensor, ...],
    out: torch.Tensor,
    *,
    max_top_k: int,
    block_k: int,
    has_top_p: bool,
    embedding_weight: torch.Tensor | None = None,
    gathered: torch.Tensor | None = None,
    accumulated: torch.Tensor | None = None,
    projected_weight: torch.Tensor | None = None,
    projected: torch.Tensor | None = None,
) -> None:
    """Sample each row's code in a single Triton launch, optionally gathering its codec row."""
    temperatures, top_ks, top_ps, seeds, positions = row_tensors
    batch_size = int(logits.shape[0])
    codec_gather_args, hidden_size, projected_size = pack_codec_gather_args(
        out,
        embedding_weight=embedding_weight,
        gathered=gathered,
        accumulated=accumulated,
        projected_weight=projected_weight,
        projected=projected,
    )
    seeded_top_k_top_p_sample_kernel[(batch_size,)](
        logits,
        temperatures,
        top_ks,
        top_ps,
        seeds,
        positions,
        out,
        out.stride(0),
        *codec_gather_args,
        logits.stride(0),
        int(max_top_k),
        int(block_k),
        bool(has_top_p),
        hidden_size,
        next_power_of_2(hidden_size) if hidden_size > 0 else 1,
        projected_size,
        hidden_size > 0 and is_arch_support_pdl(),
        num_warps=8,
    )


def launch_split_top_k_sample(
    logits: torch.Tensor,
    row_tensors: tuple[torch.Tensor, ...],
    out: torch.Tensor,
    *,
    block_k: int,
    has_top_p: bool,
    embedding_weight: torch.Tensor | None = None,
    gathered: torch.Tensor | None = None,
    accumulated: torch.Tensor | None = None,
    projected_weight: torch.Tensor | None = None,
    projected: torch.Tensor | None = None,
) -> None:
    """Sample each row's code into the int64 view out through the chunk and merge
    kernels; with embedding_weight, the merge kernel also gathers the code's rows
    into gathered, accumulated and projected. The caller has checked every contract."""
    temperatures, top_ks, top_ps, seeds, positions = row_tensors
    batch_size = int(logits.shape[0])
    num_candidates = TOP_K_CHUNKS * block_k
    chunk_keys = torch.empty(
        (batch_size, num_candidates),
        device=logits.device,
        dtype=torch.int64,
    )
    seeded_top_k_chunk_kernel[(batch_size, TOP_K_CHUNKS)](
        logits,
        temperatures,
        chunk_keys,
        logits.stride(0),
        FUSED_SAMPLER_VOCAB_SIZE // TOP_K_CHUNKS,
        int(block_k),
        num_warps=TOP_K_CHUNK_WARPS,
    )
    codec_gather_args, hidden_size, projected_size = pack_codec_gather_args(
        out,
        embedding_weight=embedding_weight,
        gathered=gathered,
        accumulated=accumulated,
        projected_weight=projected_weight,
        projected=projected,
    )
    seeded_top_k_merge_sample_kernel[(batch_size,)](
        chunk_keys,
        top_ks,
        top_ps,
        seeds,
        positions,
        out,
        out.stride(0),
        *codec_gather_args,
        num_candidates,
        block_k,
        num_candidates.bit_length() - 1,
        block_k.bit_length() - 1,
        bool(has_top_p),
        hidden_size,
        next_power_of_2(hidden_size) if hidden_size > 0 else 1,
        projected_size,
        # note (ratish): the gathered rows are the next predictor pass's input, so
        # the merge releases that pass's first layer.
        hidden_size > 0 and is_arch_support_pdl(),
        num_warps=block_k // TOP_K_MERGE_KEYS_PER_WARP,
    )


def sample_codes_and_gather_codec_embedding(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    seeds: torch.Tensor,
    positions: torch.Tensor,
    *,
    max_top_k: int,
    has_top_p: bool,
    codes: torch.Tensor,
    embedding_weight: torch.Tensor,
    gathered: torch.Tensor,
    accumulated: torch.Tensor,
    projected_weight: torch.Tensor | None = None,
    projected: torch.Tensor | None = None,
) -> bool:
    """Sample codes as sample_from_logits_with_seed_top_k_top_p does into the int64
    view codes and gather their rows as gather_codec_embedding_and_add does, in the
    fused sampler launch. Return False without writes when either does not fit.
    """
    row_tensors = (temperatures, top_ks, top_ps, seeds, positions)
    block_k = fused_sampler_block_k(logits, row_tensors, max_top_k)
    if block_k is None or max_top_k <= 32:
        return False
    else:
        pass
    batch_size = int(logits.shape[0])
    if not (
        codes.ndim == 1
        and codes.shape[0] == batch_size
        and codes.dtype is torch.long
        and codes.device == logits.device
    ):
        return False
    else:
        pass
    projected_size = codec_gather_projected_size(
        batch_size,
        logits.device,
        embedding_weight,
        gathered,
        accumulated,
        projected_weight,
        projected,
    )
    if projected_size is None:
        return False
    else:
        pass
    if uses_split_top_k(logits, max_top_k, block_k):
        launch_split_top_k_sample(
            logits,
            row_tensors,
            codes,
            block_k=block_k,
            has_top_p=has_top_p,
            embedding_weight=embedding_weight,
            gathered=gathered,
            accumulated=accumulated,
            projected_weight=projected_weight,
            projected=projected,
        )
    else:
        launch_single_top_k_sample(
            logits,
            row_tensors,
            codes,
            max_top_k=max_top_k,
            block_k=block_k,
            has_top_p=has_top_p,
            embedding_weight=embedding_weight,
            gathered=gathered,
            accumulated=accumulated,
            projected_weight=projected_weight,
            projected=projected,
        )
    return True


def sample_from_logits_with_seed_top_k_top_p(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    seeds: torch.Tensor,
    positions: torch.Tensor,
    *,
    max_top_k: int,
    has_top_p: bool,
) -> torch.Tensor | None:
    """Fuse Qwen3-TTS's bounded seeded sampling path when its contract fits.

    The caller owns the graph signature. This function deliberately returns
    None for any unproven shape or layout so the production reference
    remains the fallback. It does not inspect device values because that would
    introduce a host synchronization during CUDA graph replay.
    """
    row_tensors = (temperatures, top_ks, top_ps, seeds, positions)
    block_k = fused_sampler_block_k(logits, row_tensors, max_top_k)
    if block_k is None:
        return None
    else:
        pass

    batch_size = int(logits.shape[0])
    if batch_size == 0:
        return torch.empty((0,), device=logits.device, dtype=torch.long)
    else:
        pass

    out = torch.empty((batch_size,), device=logits.device, dtype=torch.long)
    if uses_split_top_k(logits, max_top_k, block_k):
        launch_split_top_k_sample(
            logits, row_tensors, out, block_k=block_k, has_top_p=has_top_p
        )
    else:
        launch_single_top_k_sample(
            logits,
            row_tensors,
            out,
            max_top_k=max_top_k,
            block_k=block_k,
            has_top_p=has_top_p,
        )
    return out
