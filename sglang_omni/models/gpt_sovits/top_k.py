# SPDX-License-Identifier: Apache-2.0
"""GPT-SoVITS draws for the 1,025-token semantic vocabulary: repetition penalty, top-p, temperature and top-k in one kernel per row."""

from __future__ import annotations

import torch

from sglang_omni.platforms import current_platform

TOP_K_LIMIT = 16
SEMANTIC_VOCAB_SIZE = 1025

if current_platform.is_cuda():
    import triton
    import triton.language as tl
    from sglang.kernels.ops.sampling.murmur_hash import fmix32, murmur3_mix
    from triton.language.extra import libdevice

    @triton.jit
    def draw_top_k_kernel(
        logits: tl.tensor,
        slots: tl.tensor,
        seen: tl.tensor,
        parameters: tl.tensor,
        top_ks: tl.tensor,
        seeds: tl.tensor,
        seeded: tl.tensor,
        counts: tl.tensor,
        races: tl.tensor,
        rng_counter: tl.tensor,
        output: tl.tensor,
        VOCAB: tl.constexpr,
        EOS: tl.constexpr,
        POOL_ROWS: tl.constexpr,
        BLOCK: tl.constexpr,
        LIMIT: tl.constexpr,
        USE_RACES: tl.constexpr,
        USE_GDC: tl.constexpr,
    ) -> None:
        row = tl.program_id(0)
        slot = tl.load(slots + row)
        ids = tl.arange(0, BLOCK)
        valid = ids < VOCAB
        history = tl.load(seen + slot * VOCAB + ids, mask=valid, other=0)
        penalty = tl.load(parameters + slot)
        top_k = tl.load(top_ks + slot)
        top_p = tl.load(parameters + POOL_ROWS + slot)
        temperature = tl.load(parameters + 2 * POOL_ROWS + slot)
        step = tl.load(counts + slot)
        if USE_GDC:
            tl.extra.cuda.gdc_wait()
        else:
            pass
        scores = tl.load(logits + row * VOCAB + ids, mask=valid, other=-float("inf"))
        penalized = tl.where(scores < 0.0, scores * penalty, tl.div_rn(scores, penalty))
        scores = tl.where(history, penalized, scores)
        greedy = tl.argmax(scores, axis=0)
        # note (XXXXRT666): comparing against the pivot before temperature keeps all ties, including ties outside the first 16 ids.
        if top_p < 1.0 or top_k > LIMIT:
            # note (XXXXRT666): the whole row is sorted. The nucleus is the sorted prefix whose running probability stays within top_p, plus the first id, and its last value is a second pivot; ties at that value are all kept.
            ordered = tl.sort(scores, descending=True)
            positions = tl.arange(0, BLOCK)
            pivot = tl.max(
                tl.where(
                    positions == tl.minimum(top_k, VOCAB) - 1, ordered, -float("inf")
                ),
                axis=0,
            )
            running = tl.cumsum(tl.softmax(ordered), axis=0)
            nucleus = (running <= top_p) | (positions == 0) | (top_p >= 1.0)
            pivot = tl.maximum(
                pivot, tl.min(tl.where(nucleus, ordered, float("inf")), axis=0)
            )
        else:
            best = tl.topk(scores, LIMIT)
            pivot = tl.max(
                tl.where(tl.arange(0, LIMIT) == top_k - 1, best, -float("inf")),
                axis=0,
            )
        filtered = tl.where(
            scores >= pivot, tl.div_rn(scores, temperature), -float("inf")
        )
        probabilities = tl.softmax(filtered)
        is_seeded = tl.load(seeded + slot)
        if USE_RACES:
            if is_seeded:
                # note (XXXXRT666): match SGLang's seed, position and original vocabulary id hash, including its FP64 Gumbel endpoint clamps.
                seed = tl.load(seeds + slot).to(tl.uint64)
                value: tl.uint32 = 0
                value = murmur3_mix(value, (seed & 0xFFFFFFFF).to(tl.uint32))
                value = murmur3_mix(value, (seed >> 32).to(tl.uint32))
                value = murmur3_mix(value, step.to(tl.uint32))
                value = murmur3_mix(value, ids.to(tl.uint32))
                uniform = fmix32(value ^ 16).to(tl.float64) / 4294967295.0
                log_uniform = tl.minimum(
                    tl.maximum(libdevice.log(uniform), -1.7976931348623157e308),
                    -2.3283064365386963e-10,
                )
                draw = tl.argmax(
                    tl.log(probabilities).to(tl.float64) - libdevice.log(-log_uniform),
                    axis=0,
                )
            else:
                race = tl.load(races + row * VOCAB + ids, mask=valid, other=1.0)
                draw = tl.argmax(probabilities / race, axis=0)
        else:
            if is_seeded:
                seed = tl.load(seeds + slot).to(tl.uint64)
            else:
                # note (XXXXRT666): unseeded rows draw an independent Gumbel(0, 1) sample in-kernel without launching a separate RNG kernel.
                seed = (
                    tl.load(rng_counter).to(tl.uint64) + row.to(tl.uint64) * 2654435761
                )
            value_inline: tl.uint32 = 0
            value_inline = murmur3_mix(value_inline, (seed & 0xFFFFFFFF).to(tl.uint32))
            value_inline = murmur3_mix(value_inline, (seed >> 32).to(tl.uint32))
            value_inline = murmur3_mix(value_inline, step.to(tl.uint32))
            value_inline = murmur3_mix(value_inline, ids.to(tl.uint32))
            uniform_inline = fmix32(value_inline ^ 16).to(tl.float64) / 4294967295.0
            log_uniform_inline = tl.minimum(
                tl.maximum(libdevice.log(uniform_inline), -1.7976931348623157e308),
                -2.3283064365386963e-10,
            )
            draw = tl.argmax(
                tl.log(probabilities).to(tl.float64)
                - libdevice.log(-log_uniform_inline),
                axis=0,
            )
        token = tl.where(greedy == EOS, EOS, draw)
        # note (XXXXRT666): all graph padding rows point at the same scratch slot.
        if slot != POOL_ROWS - 1:
            tl.store(seen + slot * VOCAB + token, 1)
            tl.store(counts + slot, step + 1)
        else:
            pass
        if not USE_RACES and row == 0:
            tl.store(rng_counter, tl.load(rng_counter) + 1)
        else:
            pass
        tl.store(output + row, token)

else:
    pass


def draw_top_k(
    logits: torch.Tensor,
    slots: torch.Tensor,
    seen: torch.Tensor,
    parameters: torch.Tensor,
    top_ks: torch.Tensor,
    seeds: torch.Tensor,
    seeded: torch.Tensor,
    counts: torch.Tensor,
    races: torch.Tensor | None,
    output: torch.Tensor,
    eos_token_id: int,
    *,
    rng_counter: torch.Tensor | None = None,
    launch_pdl: bool = False,
    use_gdc: bool = False,
) -> None:
    """Advance each live sampler slot and write the next ids into a captured batch buffer."""
    use_races = races is not None
    race_buffer = races if races is not None else logits
    counter_buffer = rng_counter if rng_counter is not None else counts
    if launch_pdl:
        draw_top_k_kernel[(slots.numel(),)](
            logits,
            slots,
            seen,
            parameters,
            top_ks,
            seeds,
            seeded,
            counts,
            race_buffer,
            counter_buffer,
            output,
            SEMANTIC_VOCAB_SIZE,
            eos_token_id,
            counts.numel(),
            triton.next_power_of_2(SEMANTIC_VOCAB_SIZE),
            TOP_K_LIMIT,
            use_races,
            use_gdc,
            num_warps=8,
            launch_pdl=True,
        )
    else:
        draw_top_k_kernel[(slots.numel(),)](
            logits,
            slots,
            seen,
            parameters,
            top_ks,
            seeds,
            seeded,
            counts,
            race_buffer,
            counter_buffer,
            output,
            SEMANTIC_VOCAB_SIZE,
            eos_token_id,
            counts.numel(),
            triton.next_power_of_2(SEMANTIC_VOCAB_SIZE),
            TOP_K_LIMIT,
            use_races,
            False,
            num_warps=8,
        )
