# SPDX-License-Identifier: Apache-2.0
"""The draw of one semantic id per row, and the bookkeeping between the steps of a burst.

A radix select finds the smallest kept score, so the double-precision noise is only computed for ids that can win.
"""

import cutlass
from cutlass import cute
from cutlass.experimental import primitives as p

from sglang_omni.models.gpt_sovits.cutedsl.primitives import (
    await_previous,
    pointer,
    shared_array,
    warp_sum,
)

THREADS = 256
WARPS = 8
DIGITS = 256
VOCABULARY = 1025
SHIFTS = (24, 16, 8, 0)
MASS_UNIT = 1073741824.0
ROW_SEED_STEP = 2654435761
LOWEST = float("-inf")


@cute.jit
def order_bits(score: cutlass.Float32) -> cutlass.Uint32:
    """Bits that compare as unsigned integers in the order of the scores."""
    bits = score.bitcast(cutlass.Uint32)
    sign = cutlass.Uint32(cutlass.Int32(bits) >> 31)
    return bits ^ (sign | cutlass.Uint32(0x80000000))


@cute.jit
def score_of(bits: cutlass.Uint32) -> cutlass.Float32:
    mask = ((bits >> 31) - cutlass.Uint32(1)) | cutlass.Uint32(0x80000000)
    return (bits ^ mask).bitcast(cutlass.Float32)


@cute.jit
def mix_hash(state: cutlass.Uint32, word: cutlass.Uint32) -> cutlass.Uint32:
    word = word * cutlass.Uint32(0xCC9E2D51)
    word = (word << 15) | (word >> 17)
    word = word * cutlass.Uint32(0x1B873593)
    state = state ^ word
    state = (state << 13) | (state >> 19)
    return state * cutlass.Uint32(5) + cutlass.Uint32(0xE6546B64)


@cute.jit
def gumbel_noise(state: cutlass.Uint32, token: cutlass.Int32) -> cutlass.Float64:
    """SGLang's seeded murmur draw, with its clamps at both ends of the uniform range."""
    state = mix_hash(state, cutlass.Uint32(token)) ^ cutlass.Uint32(16)
    state = (state ^ (state >> 16)) * cutlass.Uint32(0x85EBCA6B)
    state = (state ^ (state >> 13)) * cutlass.Uint32(0xC2B2AE35)
    state = state ^ (state >> 16)
    logarithm = cute.math.log(cutlass.Float64(state) / cutlass.Float64(4294967295.0))
    logarithm = cute.math.max(logarithm, cutlass.Float64(-1.7976931348623157e308))
    logarithm = cute.math.min(logarithm, cutlass.Float64(-2.3283064365386963e-10))
    return -cute.math.log(-logarithm)


@cute.jit
def warp_best(
    score: cutlass.Numeric, token: cutlass.Int32
) -> tuple[cutlass.Numeric, cutlass.Int32]:
    """The largest score of a warp with its token, the smallest token on a tie."""
    for step in cutlass.range_constexpr(5):
        other = cute.arch.shuffle_sync_bfly(score, 1 << step)
        other_token = cute.arch.shuffle_sync_bfly(token, 1 << step)
        takes = (other > score) | ((other == score) & (other_token < token))
        score = cutlass.select_(takes, other, score)
        token = cutlass.select_(takes, other_token, token)
    return score, token


@cute.kernel
def sample_kernel(
    logits: cute.Tensor,
    pool_rows: cute.Tensor,
    seen: cute.Tensor,
    knobs: cute.Tensor,
    top_ks: cute.Tensor,
    seeds: cute.Tensor,
    seeded: cute.Tensor,
    counts: cute.Tensor,
    rng_counter: cute.Tensor,
    output: cute.Tensor,
    eos: cutlass.Int32,
) -> None:
    """Repetition penalty, top-k, top-p, temperature and a Gumbel draw of one row; EOS when it has the largest penalized score."""
    row, _, _ = cute.arch.block_idx()
    thread, _, _ = cute.arch.thread_idx()
    lane = thread & 31
    items = cute.ceil_div(VOCABULARY, THREADS)
    pool_row = cutlass.Int32(pool_rows[row])
    penalty, top_p, temperature = (
        knobs[0, pool_row],
        knobs[1, pool_row],
        knobs[2, pool_row],
    )
    top_k = cutlass.Int32(cute.math.min(top_ks[pool_row], cutlass.Int64(VOCABULARY)))
    step = counts[pool_row]
    has_seed = seeded[pool_row] != 0
    said = []
    history = pointer(seen, cutlass.Uint8) + cutlass.Int64(pool_row) * VOCABULARY
    for item in cutlass.range_constexpr(items):
        token = thread + item * THREADS
        flag = cutlass.Boolean(False)
        if token < VOCABULARY:
            flag = (history + token).load() != 0
        else:
            pass
        said.append(flag)
    digit_counts = shared_array(cutlass.Int32, DIGITS)
    digit_mass = shared_array(cutlass.Uint32, DIGITS)
    digit_top = shared_array(cutlass.Uint32, DIGITS)
    partial = shared_array(cutlass.Float32, THREADS)
    best_tokens = shared_array(cutlass.Int32, THREADS)
    races = shared_array(cutlass.Float64, THREADS)
    chosen = shared_array(cutlass.Int32, 4)
    largest = shared_array(cutlass.Float32, 4)
    (digit_counts + thread).store(cutlass.Int32(0))
    (digit_mass + thread).store(cutlass.Uint32(0))
    (digit_top + thread).store(cutlass.Uint32(0))
    await_previous()
    seed = cutlass.Uint64(seeds[pool_row])
    if ~has_seed:
        seed = cutlass.Uint64(rng_counter[0]) + cutlass.Uint64(row) * cutlass.Uint64(
            ROW_SEED_STEP
        )
    else:
        pass
    scores = cutlass.Array(cutlass.Float32, items)
    best, best_token = cutlass.Float32(LOWEST), cutlass.Int32(VOCABULARY)
    for item in cutlass.range_constexpr(items):
        token = thread + item * THREADS
        scores[item] = cutlass.Float32(LOWEST)
        if token < VOCABULARY:
            score = logits[row, token]
            if said[item]:
                score = cutlass.select_(score < 0, score * penalty, score / penalty)
            else:
                pass
            scores[item] = score
            if score > best:
                best, best_token = score, token
            else:
                pass
        else:
            pass
    (partial + thread).store(best)
    (best_tokens + thread).store(best_token)
    p.barrier_cta_sync()
    if thread < 32:
        for warp in cutlass.range_constexpr(1, WARPS):
            score = (partial + warp * 32 + lane).load()
            token = (best_tokens + warp * 32 + lane).load()
            takes = (score > best) | ((score == best) & (token < best_token))
            best = cutlass.select_(takes, score, best)
            best_token = cutlass.select_(takes, token, best_token)
        best, best_token = warp_best(best, best_token)
        if lane == 0:
            largest.store(best)
            chosen.store(best_token)
        else:
            pass
    else:
        pass
    p.barrier_cta_sync()
    peak = largest.load()
    greedy = chosen.load()

    # note (XXXXRT666): radix select of the k-th largest score, eight bits a pass.
    wanted, prefix = top_k, cutlass.Uint32(0)
    for shift in SHIFTS:
        for item in cutlass.range_constexpr(items):
            if thread + item * THREADS < VOCABULARY:
                bits = order_bits(scores[item])
                if cutlass.const_expr(shift == 24):
                    matches = cutlass.Boolean(True)
                else:
                    matches = (bits >> (shift + 8)) == (prefix >> (shift + 8))
                if matches:
                    digit = cutlass.Int32(255) - cutlass.Int32((bits >> shift) & 255)
                    cute.arch.atomic_add(digit_counts + digit, cutlass.Int32(1))
                else:
                    pass
            else:
                pass
        p.barrier_cta_sync()
        own = (digit_counts + thread).load()
        running = own
        for exponent in cutlass.range_constexpr(5):
            earlier = cute.arch.shuffle_sync_up(running, 1 << exponent)
            if lane >= (1 << exponent):
                running = running + earlier
            else:
                pass
        if lane == 31:
            (digit_mass + (thread >> 5)).store(cutlass.Uint32(running))
        else:
            pass
        p.barrier_cta_sync()
        for warp in cutlass.range_constexpr(WARPS - 1):
            if warp < (thread >> 5):
                running = running + cutlass.Int32((digit_mass + warp).load())
            else:
                pass
        if (running >= wanted) & (running - own < wanted):
            (chosen + 1).store(cutlass.Int32(255) - thread)
            (chosen + 2).store(running - own)
        else:
            pass
        (digit_counts + thread).store(cutlass.Int32(0))
        p.barrier_cta_sync()
        prefix = prefix | (cutlass.Uint32((chosen + 1).load()) << shift)
        wanted = wanted - (chosen + 2).load()
        p.barrier_cta_sync()
    pivot = score_of(prefix)

    if top_p < 1.0:
        # note (XXXXRT666): a score stays when the mass above it plus its own probability is within top_p; the largest always stays.
        total = cutlass.Float32(0)
        for item in cutlass.range_constexpr(items):
            if thread + item * THREADS < VOCABULARY:
                total = total + cute.math.exp(scores[item] - peak)
            else:
                pass
        (partial + thread).store(total)
        p.barrier_cta_sync()
        total = cutlass.Float32(0)
        for warp in cutlass.range_constexpr(WARPS):
            total = total + (partial + warp * 32 + lane).load()
        unit = cutlass.Float32(MASS_UNIT) / warp_sum(total)
        budget = cutlass.Uint32(top_p * MASS_UNIT)
        above = cutlass.Uint32(0)
        prefix = cutlass.Uint32(0)
        if thread < WARPS:
            (digit_mass + thread).store(cutlass.Uint32(0))
        else:
            pass
        p.barrier_cta_sync()
        for shift in SHIFTS:
            for item in cutlass.range_constexpr(items):
                if thread + item * THREADS < VOCABULARY:
                    bits = order_bits(scores[item])
                    if cutlass.const_expr(shift == 24):
                        matches = cutlass.Boolean(True)
                    else:
                        matches = (bits >> (shift + 8)) == (prefix >> (shift + 8))
                    if matches:
                        digit = cutlass.Int32(255) - cutlass.Int32(
                            (bits >> shift) & 255
                        )
                        mass = cutlass.Uint32(cute.math.exp(scores[item] - peak) * unit)
                        cute.arch.atomic_add(digit_mass + digit, mass)
                        cute.arch.atomic_max(digit_top + digit, bits)
                    else:
                        pass
                else:
                    pass
            p.barrier_cta_sync()
            if thread == 0:
                mass_above, base = above, above
                digit_chosen, found = cutlass.Int32(0), cutlass.Boolean(False)
                for digit in range(DIGITS):
                    top = (digit_top + digit).load()
                    if top != 0:
                        mass = cutlass.Uint32(
                            cute.math.exp(score_of(top) - peak) * unit
                        )
                        if (~found) | (mass_above + mass <= budget):
                            digit_chosen = cutlass.Int32(255) - digit
                            base = mass_above
                            found = cutlass.Boolean(True)
                        else:
                            pass
                        mass_above = mass_above + (digit_mass + digit).load()
                    else:
                        pass
                (chosen + 1).store(digit_chosen)
                (chosen + 2).store(cutlass.Int32(base))
            else:
                pass
            p.barrier_cta_sync()
            prefix = prefix | (cutlass.Uint32((chosen + 1).load()) << shift)
            above = cutlass.Uint32((chosen + 2).load())
            (digit_mass + thread).store(cutlass.Uint32(0))
            (digit_top + thread).store(cutlass.Uint32(0))
            p.barrier_cta_sync()
        pivot = cute.math.max(pivot, score_of(prefix))
    else:
        pass

    # note (XXXXRT666): the normalizer of the softmax does not change the winner, so the noise is added to the scores themselves.
    state = mix_hash(cutlass.Uint32(0), cutlass.Uint32(seed))
    state = mix_hash(state, cutlass.Uint32(seed >> 32))
    state = mix_hash(state, cutlass.Uint32(step))
    race, draw = cutlass.Float64(LOWEST), cutlass.Int32(VOCABULARY)
    for item in cutlass.range_constexpr(items):
        token = thread + item * THREADS
        if (token < VOCABULARY) & (scores[item] >= pivot):
            value = cutlass.Float64((scores[item] - peak) / temperature) + gumbel_noise(
                state, token
            )
            if value > race:
                race, draw = value, token
            else:
                pass
        else:
            pass
    (races + thread).store(race)
    (best_tokens + thread).store(draw)
    p.barrier_cta_sync()
    if thread < 32:
        for warp in cutlass.range_constexpr(1, WARPS):
            value = (races + warp * 32 + lane).load()
            token = (best_tokens + warp * 32 + lane).load()
            takes = (value > race) | ((value == race) & (token < draw))
            race = cutlass.select_(takes, value, race)
            draw = cutlass.select_(takes, token, draw)
        race, draw = warp_best(race, draw)
        if lane == 0:
            token = cutlass.select_(greedy == eos, eos, draw)
            # note (XXXXRT666): the padding rows of a batch all share the last pool row, which keeps no state.
            if pool_row != counts.shape[0] - 1:
                (history + token).store(cutlass.Uint8(1))
                counts[pool_row] = step + 1
            else:
                pass
            if row == 0:
                rng_counter[0] = rng_counter[0] + 1
            else:
                pass
            output[row] = cutlass.Int64(token)
        else:
            pass
    else:
        pass
