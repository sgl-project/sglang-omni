# SPDX-License-Identifier: Apache-2.0
"""Triton kernels of the Zonos3 sampler tail: the code draw per (request, codebook) row and the frame embedding sum. CPU tensors take the same draw in torch."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

# Candidates a row keeps before top-k and top-p cut it: the power of two at or above the largest top-k it serves, at least this many.
MIN_CANDIDATE_COUNT = 128
SAMPLE_WARPS = 8
EMBEDDING_BLOCK = 256
# A repetition-window entry that holds no code: the window has not filled yet, or the row ended audio there.
NO_CODE = -1
# The smallest normal float32; libdevice tanh flushes a subnormal input to zero, where torch's tanh returns it.
SMALLEST_NORMAL_FLOAT32 = tl.constexpr(2.0**-126)
# Philox-4x32 with ten rounds, the generator behind tl.rand.
PHILOX_ROUNDS = 10
PHILOX_ROUND_A = 0xD2511F53
PHILOX_ROUND_B = 0xCD9E8D57
PHILOX_KEY_A = 0x9E3779B9
PHILOX_KEY_B = 0xBB67AE85
UINT32_MASK = 0xFFFFFFFF
# The largest scale that keeps a 31-bit integer times it below one.
UNIFORM_SCALE = 4.6566127342e-10


@triton.jit
def orderable_bits(values):
    """Int32 keys that order like the float32 values."""
    bits = values.to(tl.int32, bitcast=True)
    return tl.where(bits >= 0, bits, bits ^ 0x7FFFFFFF)


@triton.jit
def float_from_orderable_bits(keys):
    bits = tl.where(keys >= 0, keys, keys ^ 0x7FFFFFFF)
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def soft_capped(logits, softcap, inverse_softcap):
    """softcap * tanh(logits / softcap) in float32, rounded like torch's multiply by the reciprocal, tanh and multiply."""
    scaled = logits * inverse_softcap
    tanh = tl.where(
        tl.abs(scaled) < SMALLEST_NORMAL_FLOAT32, scaled, libdevice.tanh(scaled)
    )
    return softcap * tanh


@triton.jit
def rank_chat_head(scores, ids, BLOCK_HEAD: tl.constexpr, CANDIDATES: tl.constexpr):
    """Select by short keys when they retain every winner, then sort by full keys."""
    # note (zhaochenyang20): the low bits hold the inverted id, so ties favor earlier codes.
    id_mask: tl.constexpr = BLOCK_HEAD - 1
    coarse = (scores & -BLOCK_HEAD) | (id_mask - ids)
    shortlist = tl.topk(coarse, CANDIDATES)
    selected_ids = id_mask - (shortlist & id_mask)
    selected = tl.gather(scores, selected_ids, axis=0)
    cutoff = tl.min(shortlist, axis=0)
    best_omitted = tl.max(tl.where(coarse < cutoff, scores, -2147483648), axis=0)
    # Equal boundary scores are safe because the lower id wins in both orders.
    lowest_selected = tl.min(selected, axis=0)
    if best_omitted > lowest_selected:
        keys = (scores.to(tl.int64) << 32) | (2 * BLOCK_HEAD - 1 - ids).to(tl.int64)
        ranked = tl.topk(keys, CANDIDATES)
    else:
        keys_kept = (selected.to(tl.int64) << 32) | (
            2 * BLOCK_HEAD - 1 - selected_ids
        ).to(tl.int64)
        # note (zhaochenyang20): Equal scores already have smaller ids first in the shortlist. A 24-bit score difference leaves eight bits for that order.
        spread = tl.max(selected, axis=0).to(tl.int64) - lowest_selected.to(tl.int64)
        if (CANDIDATES == 256) & (spread < (1 << 24)):
            position = tl.arange(0, CANDIDATES)
            centered = selected - lowest_selected - (1 << 23)
            compact = centered * 256 + (255 - position)
            ordered = tl.sort(compact, descending=True)
            ranked = tl.gather(keys_kept, 255 - (ordered & 255), axis=0)
        else:
            ranked = tl.sort(keys_kept, descending=True)
    return ranked, lowest_selected


@triton.jit
def choose_ranked_code(left_score, left_key, right_score, right_key):
    """Keep the larger draw score and break ties by the earlier candidate rank."""
    take_left = (left_score > right_score) | (
        (left_score == right_score) & (left_key < right_key)
    )
    return tl.where(take_left, left_score, right_score), tl.where(
        take_left, left_key, right_key
    )


@triton.jit
def sample_code_rows_kernel(
    logits_pointer,
    slots_pointer,
    knobs_pointer,
    top_k_pointer,
    seeds_pointer,
    steps_pointer,
    windows_pointer,
    window_counts_pointer,
    codes_pointer,
    logits_request_stride,
    logits_codebook_stride,
    vocabulary_size,
    codebook_count,
    slot_count,
    pad_id,
    codebook_size,
    softcap,
    inverse_softcap,
    NO_CODE_ID: tl.constexpr,
    APPLY_SOFTCAP: tl.constexpr,
    WINDOW_ROWS: tl.constexpr,
    PENALIZED_CODEBOOKS: tl.constexpr,
    BLOCK_VOCABULARY: tl.constexpr,
    BLOCK_HEAD: tl.constexpr,
    SPECIAL_IDS: tl.constexpr,
    CANDIDATES: tl.constexpr,
    USE_SHORT_KEYS: tl.constexpr,
):
    """One (request, codebook) row, with the request's knobs read from its slot: the logits soft-capped, the pad code masked, the repetition penalty on the codes the slot's window holds, temperature (0 takes the best code), top-k, top-p, and the draw argmax(probability / noise) over the candidates in rank order, with Exp(1) noise from the slot's seeded Philox stream at (step, codebook, rank); then the drawn code replaces the window's oldest row.

    The window is a ring of the last WINDOW_ROWS codes plus a count per code, so the penalty reads one row of counts. The leading BLOCK_HEAD ids rank in one block and the SPECIAL_IDS ids after them merge into its top keys one by one; the candidates keep the rank order, and so the draws, of ranking every id at once.
    """
    row = tl.program_id(0)
    request = row // codebook_count
    codebook = row % codebook_count
    slot = tl.load(slots_pointer + request)
    temperature = tl.load(knobs_pointer + slot)
    top_p = tl.load(knobs_pointer + slot_count + slot)
    repetition_penalty = tl.load(knobs_pointer + 2 * slot_count + slot)
    top_k = tl.load(top_k_pointer + slot)
    seed = tl.load(seeds_pointer + slot)
    step = tl.load(steps_pointer + slot)
    row_logits_pointer = (
        logits_pointer
        + request.to(tl.int64) * logits_request_stride
        + codebook.to(tl.int64) * logits_codebook_stride
    )
    head_index = tl.arange(0, BLOCK_HEAD)
    head_logits = tl.load(
        row_logits_pointer + head_index, mask=head_index < vocabulary_size, other=0.0
    ).to(tl.float32)
    if APPLY_SOFTCAP:
        head_logits = soft_capped(head_logits, softcap, inverse_softcap)
    else:
        pass
    head_logits = tl.where(
        (head_index < vocabulary_size) & (head_index != pad_id),
        head_logits,
        float("-inf"),
    )
    window_index = slot * PENALIZED_CODEBOOKS + codebook
    window_counts_row_pointer = window_counts_pointer + window_index * codebook_size
    is_penalized_codebook = codebook < PENALIZED_CODEBOOKS
    if is_penalized_codebook & (repetition_penalty != 1.0):
        window_counts = tl.load(
            window_counts_row_pointer + head_index,
            mask=head_index < codebook_size,
            other=0,
        )
        head_logits = tl.where(
            window_counts > 0,
            tl.where(
                head_logits > 0,
                head_logits / repetition_penalty,
                head_logits * repetition_penalty,
            ),
            head_logits,
        )
    else:
        pass
    head_scaled = tl.where(temperature > 0, head_logits / temperature, head_logits)
    scores_by_code = orderable_bits(head_scaled)
    if USE_SHORT_KEYS:
        candidate_keys, lowest_selected = rank_chat_head(
            scores_by_code, head_index, BLOCK_HEAD, CANDIDATES
        )
    else:
        head_keys = (scores_by_code.to(tl.int64) << 32) | (
            BLOCK_VOCABULARY - 1 - head_index
        ).to(tl.int64)
        candidate_keys = tl.topk(head_keys, CANDIDATES)
    candidate_index = tl.arange(0, CANDIDATES)
    # Each id past the head (end-of-audio and pad, never penalized) enters the ranked keys at its rank.
    for special_offset in tl.static_range(SPECIAL_IDS):
        special_id = BLOCK_HEAD + special_offset
        special_logit = tl.load(row_logits_pointer + special_id).to(tl.float32)
        if APPLY_SOFTCAP:
            special_logit = soft_capped(special_logit, softcap, inverse_softcap)
        else:
            pass
        special_logit = tl.where(special_id == pad_id, float("-inf"), special_logit)
        special_scaled = tl.where(
            temperature > 0, special_logit / temperature, special_logit
        )
        special_score = orderable_bits(special_scaled)
        if USE_SHORT_KEYS:
            # note (zhaochenyang20): Even before exact reranking, CANDIDATES ordinary codes beat this bound or tie it with smaller ids.
            insert_special = special_score > lowest_selected
        else:
            insert_special = True
        if insert_special:
            special_key = (special_score.to(tl.int64) << 32) | (
                BLOCK_VOCABULARY - 1 - special_id
            )
            higher_keys = tl.gather(
                candidate_keys, tl.maximum(candidate_index - 1, 0), axis=0
            )
            displaced_keys = tl.where(
                candidate_index == 0, special_key, tl.minimum(special_key, higher_keys)
            )
            candidate_keys = tl.maximum(candidate_keys, displaced_keys)
        else:
            pass
    candidate_codes = BLOCK_VOCABULARY - 1 - (candidate_keys & 0xFFFFFFFF)
    candidate_values = float_from_orderable_bits((candidate_keys >> 32).to(tl.int32))
    candidate_values = tl.where(
        candidate_index < top_k, candidate_values, float("-inf")
    )
    probabilities = tl.exp(candidate_values - tl.max(candidate_values, axis=0))
    probabilities = probabilities / tl.sum(probabilities, axis=0)
    mass_before = tl.cumsum(probabilities, axis=0) - probabilities
    probabilities = tl.where(mass_before > top_p, 0.0, probabilities)
    # The rank stride is the vocabulary block, so a slot's stream does not depend on the batch's candidate count.
    noise = -tl.log(
        1.0
        - tl.rand(
            seed,
            (step * codebook_count + codebook) * BLOCK_VOCABULARY
            + candidate_index.to(tl.int64),
        )
    )
    scores = tl.where(probabilities > 0, probabilities / noise, -1.0)
    if USE_SHORT_KEYS:
        # note (zhaochenyang20): Carry the code through the draw reduction. The 256 ranks and 8192-wide stride fit in 21 bits, with rank deciding ties before code.
        ranked_codes = candidate_index * BLOCK_VOCABULARY + candidate_codes.to(tl.int32)
        draw_scores = tl.where(temperature > 0, scores, 0.0)
        _, winner = tl.reduce((draw_scores, ranked_codes), 0, choose_ranked_code)
        code = (winner & (BLOCK_VOCABULARY - 1)).to(tl.int64)
    else:
        choice = tl.where(temperature > 0, tl.argmax(scores, axis=0), 0)
        code = tl.sum(tl.where(candidate_index == choice, candidate_codes, 0), axis=0)
    tl.store(codes_pointer + row, code)
    if is_penalized_codebook:
        ring_pointer = windows_pointer + window_index * WINDOW_ROWS + step % WINDOW_ROWS
        evicted_code = tl.load(ring_pointer)
        entered_code = tl.where(code < codebook_size, code, NO_CODE_ID)
        if USE_SHORT_KEYS:
            # note (zhaochenyang20): Both lanes can update the same bin when the code repeats. Atomic additions preserve the net count in either order.
            lane = tl.arange(0, 2)
            changed_code = tl.where(lane == 0, evicted_code, entered_code)
            tl.atomic_add(
                window_counts_row_pointer + tl.maximum(changed_code, 0),
                2 * lane - 1,
                mask=changed_code != NO_CODE_ID,
            )
        else:
            tl.atomic_add(
                window_counts_row_pointer + tl.maximum(evicted_code, 0),
                -1,
                mask=evicted_code != NO_CODE_ID,
            )
            tl.atomic_add(
                window_counts_row_pointer + tl.maximum(entered_code, 0),
                1,
                mask=entered_code != NO_CODE_ID,
            )
        tl.store(ring_pointer, entered_code)
    else:
        pass


@triton.jit
def frame_embedding_kernel(
    codes_pointer,
    table_addresses_pointer,
    text_row_pointer,
    slots_pointer,
    steps_pointer,
    output_pointer,
    hidden_size,
    codebook_count: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Sum a sampled row's codebook embeddings and the text pad embedding in float32, in the codebooks' order, and store the bfloat16 sum in the request slot's row of the output table; the slot's generated row count advances."""
    request = tl.program_id(0)
    offsets = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < hidden_size
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    for codebook in tl.static_range(codebook_count):
        table = tl.load(table_addresses_pointer + codebook).to(
            tl.pointer_type(tl.bfloat16)
        )
        code = tl.load(codes_pointer + request * codebook_count + codebook)
        embedding = tl.load(table + code * hidden_size + offsets, mask=mask).to(
            tl.float32
        )
        if codebook == 0:
            total = embedding
        else:
            total = total + embedding
    total = total + tl.load(text_row_pointer + offsets, mask=mask).to(tl.float32)
    slot = tl.load(slots_pointer + request)
    tl.store(
        output_pointer + slot * hidden_size + offsets,
        total.to(tl.bfloat16),
        mask=mask,
    )
    if tl.program_id(1) == 0:
        tl.store(steps_pointer + slot, tl.load(steps_pointer + slot) + 1)
    else:
        pass


@triton.jit
def prompt_embedding_kernel(
    rows_pointer,
    table_addresses_pointer,
    output_pointer,
    row_stride,
    hidden_size,
    text_column_index: tl.constexpr,
    context_codebook_count: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Sum the text column and context codebook embeddings of one prompt row in float32, matching embed_rows' exact addition order, and store in output's dtype."""
    token = tl.program_id(0).to(tl.int64)
    offsets = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < hidden_size
    row_pointer = rows_pointer + token * row_stride
    text_table = tl.load(table_addresses_pointer + context_codebook_count).to(
        tl.pointer_type(tl.bfloat16)
    )
    text_code = tl.load(row_pointer + text_column_index)
    total = tl.load(text_table + text_code * hidden_size + offsets, mask=mask).to(
        tl.float32
    )
    for column_index in tl.static_range(context_codebook_count):
        table = tl.load(table_addresses_pointer + column_index).to(
            tl.pointer_type(tl.bfloat16)
        )
        code = tl.load(row_pointer + column_index)
        total = total + tl.load(table + code * hidden_size + offsets, mask=mask).to(
            tl.float32
        )
    tl.store(
        output_pointer + token * hidden_size + offsets,
        total.to(output_pointer.dtype.element_ty),
        mask=mask,
    )


@triton.jit
def condition_embedding_kernel(
    row_indices_pointer,
    table_indices_pointer,
    bucket_indices_pointer,
    table_addresses_pointer,
    output_pointer,
    hidden_size,
    BLOCK: tl.constexpr,
):
    """Overwrite each condition row in output with its condition table's bucket embedding."""
    condition_item = tl.program_id(0).to(tl.int64)
    offsets = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < hidden_size
    target_row = tl.load(row_indices_pointer + condition_item)
    table_index = tl.load(table_indices_pointer + condition_item)
    bucket_index = tl.load(bucket_indices_pointer + condition_item)
    table = tl.load(table_addresses_pointer + table_index).to(
        tl.pointer_type(tl.bfloat16)
    )
    embedding = tl.load(table + bucket_index * hidden_size + offsets, mask=mask)
    tl.store(
        output_pointer + target_row * hidden_size + offsets,
        embedding.to(output_pointer.dtype.element_ty),
        mask=mask,
    )


def philox_uniform(seeds: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    """Float32 uniforms in [0, 1) of tl.rand's stream for int64 seeds and nonnegative int64 offsets, which broadcast."""
    counters = [offsets & UINT32_MASK, offsets >> 32, None, None]
    counters[2] = counters[3] = torch.zeros_like(counters[0])
    key_low, key_high = seeds & UINT32_MASK, (seeds >> 32) & UINT32_MASK

    def multiply(factor: int, value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """High and low 32 bits of a 32-bit product, from 16-bit limbs that fit int64."""
        low = (factor & 0xFFFF) * value
        high = (factor >> 16) * value + (low >> 16)
        return high >> 16, ((high & 0xFFFF) << 16) | (low & 0xFFFF)

    for _ in range(PHILOX_ROUNDS):
        high_b, low_b = multiply(PHILOX_ROUND_B, counters[2])
        high_a, low_a = multiply(PHILOX_ROUND_A, counters[0])
        counters = [
            high_b ^ counters[1] ^ key_low,
            low_b,
            high_a ^ counters[3] ^ key_high,
            low_a,
        ]
        key_low = (key_low + PHILOX_KEY_A) & UINT32_MASK
        key_high = (key_high + PHILOX_KEY_B) & UINT32_MASK
    # Bit 31 set is a negative int32 x, which the stream maps to -x - 1.
    bits = counters[0]
    return torch.where(bits >> 31 > 0, UINT32_MASK - bits, bits).float() * UNIFORM_SCALE


def sample_code_rows_on_host(
    logits: torch.Tensor,
    slots: torch.Tensor,
    knobs: torch.Tensor,
    top_k: torch.Tensor,
    seeds: torch.Tensor,
    steps: torch.Tensor,
    windows: torch.Tensor,
    window_counts: torch.Tensor,
    *,
    candidate_count: int,
    pad_id: int,
    codebook_size: int,
    softcap: float | None,
) -> torch.Tensor:
    """sample_code_rows_kernel's draw and window update over whole CPU tensors."""
    request_count, codebook_count, vocabulary_size = logits.shape
    penalized_codebooks, window_rows = windows.shape[1:]
    temperature, top_p, repetition_penalty = knobs[:, slots, None, None]
    scores = logits.float()
    if softcap is None:
        scores = scores.clone()
    else:
        scores = softcap * torch.tanh(scores * (1.0 / softcap))
    scores[:, :, pad_id] = float("-inf")
    penalized = scores[:, :penalized_codebooks, :codebook_size]
    penalized.copy_(
        torch.where(
            window_counts[slots] > 0,
            torch.where(
                penalized > 0,
                penalized / repetition_penalty,
                penalized * repetition_penalty,
            ),
            penalized,
        )
    )
    scores = torch.where(temperature > 0, scores / temperature, scores)
    # A stable sort keeps the lower code first on ties, as the kernel's keys do.
    candidate_values, candidate_codes = torch.sort(
        scores, dim=2, descending=True, stable=True
    )
    candidate_values = candidate_values[:, :, :candidate_count]
    candidate_index = torch.arange(candidate_values.shape[2])
    candidate_values = candidate_values.masked_fill(
        candidate_index >= top_k[slots, None, None], float("-inf")
    )
    probabilities = torch.softmax(candidate_values, dim=2)
    mass_before = torch.cumsum(probabilities, dim=2) - probabilities
    probabilities = probabilities.masked_fill(mass_before > top_p, 0.0)
    slot_steps = steps[slots]
    noise = -torch.log(
        1.0
        - philox_uniform(
            seeds[slots, None, None],
            (
                slot_steps[:, None, None] * codebook_count
                + torch.arange(codebook_count)[:, None]
            )
            * triton.next_power_of_2(vocabulary_size)
            + candidate_index,
        )
    )
    choices = torch.where(probabilities > 0, probabilities / noise, -1.0).argmax(
        dim=2, keepdim=True
    )
    codes = candidate_codes.gather(2, torch.where(temperature > 0, choices, 0)).squeeze(
        2
    )
    ring_rows = (slot_steps % window_rows)[:, None, None].expand(
        request_count, penalized_codebooks, 1
    )
    slot_windows = windows[slots]
    evicted = slot_windows.gather(2, ring_rows)
    entered = codes[:, :penalized_codebooks, None]
    entered = torch.where(entered < codebook_size, entered, NO_CODE)
    slot_counts = window_counts[slots]
    for changed, change in ((evicted, -1), (entered, 1)):
        slot_counts.scatter_add_(
            2,
            changed.clamp(min=0),
            (changed != NO_CODE).to(slot_counts.dtype) * change,
        )
    window_counts[slots] = slot_counts
    windows[slots] = slot_windows.scatter(2, ring_rows, entered)
    return codes


def sample_code_rows(
    logits: torch.Tensor,
    slots: torch.Tensor,
    knobs: torch.Tensor,
    top_k: torch.Tensor,
    seeds: torch.Tensor,
    steps: torch.Tensor,
    windows: torch.Tensor,
    window_counts: torch.Tensor,
    *,
    max_top_k: int,
    pad_id: int,
    codebook_size: int,
    softcap: float | None,
    use_short_keys: bool = False,
) -> torch.Tensor:
    """Codes [requests, codebooks] drawn from logits [requests, codebooks, vocabulary], soft-capped first unless softcap is None (logits capped already, such as guided ones).

    Per-slot state, indexed by slots [requests]: knobs [3, slots] holds temperature, top-p and repetition penalty, top_k [slots] the top-k, seeds [slots] the Philox seed, steps [slots] the generated row count, windows [slots, penalized codebooks, window rows] the latest codes of the leading codebooks as a ring (NO_CODE where none), and window_counts [slots, penalized codebooks, codebook size] int32 how often the ring holds each code; the draw advances both.
    """
    assert logits.stride(2) == 1, logits.stride()
    request_count, codebook_count, vocabulary_size = logits.shape
    candidate_count = max(MIN_CANDIDATE_COUNT, triton.next_power_of_2(max_top_k))
    if logits.is_cpu:
        return sample_code_rows_on_host(
            logits,
            slots,
            knobs,
            top_k,
            seeds,
            steps,
            windows,
            window_counts,
            candidate_count=candidate_count,
            pad_id=pad_id,
            codebook_size=codebook_size,
            softcap=softcap,
        )
    else:
        pass
    vocabulary_block = triton.next_power_of_2(vocabulary_size)
    # A power-of-two codebook ranks alone and the special ids past it merge in, which halves the ranked block.
    is_split = (
        codebook_size == triton.next_power_of_2(codebook_size)
        and candidate_count <= codebook_size
    )
    head_block = codebook_size if is_split else vocabulary_block
    codes = torch.empty(
        (request_count, codebook_count), dtype=torch.int64, device=logits.device
    )
    sample_code_rows_kernel[(request_count * codebook_count,)](
        logits,
        slots,
        knobs,
        top_k,
        seeds,
        steps,
        windows,
        window_counts,
        codes,
        logits.stride(0),
        logits.stride(1),
        vocabulary_size,
        codebook_count,
        knobs.shape[1],
        pad_id,
        codebook_size,
        # note (zhaochenyang20): the reciprocal mirrors torch's division by a scalar; every bfloat16 logit caps bit-identically to the float, divide, tanh and multiply ops this replaces.
        softcap or 1.0,
        1.0 / (softcap or 1.0),
        NO_CODE_ID=NO_CODE,
        APPLY_SOFTCAP=softcap is not None,
        WINDOW_ROWS=windows.shape[2],
        PENALIZED_CODEBOOKS=windows.shape[1],
        BLOCK_VOCABULARY=vocabulary_block,
        BLOCK_HEAD=head_block,
        SPECIAL_IDS=vocabulary_size - head_block if is_split else 0,
        CANDIDATES=candidate_count,
        USE_SHORT_KEYS=(
            use_short_keys
            and logits.dtype == torch.bfloat16
            and softcap is not None
            and codebook_count == 10
            and codebook_size == 4096
            and vocabulary_size == codebook_size + 2
            and candidate_count in (128, 256)
        ),
        num_warps=SAMPLE_WARPS,
    )
    return codes


def store_frame_embeddings(
    codes: torch.Tensor,
    table_addresses: torch.Tensor,
    text_row: torch.Tensor,
    slots: torch.Tensor,
    steps: torch.Tensor,
    output: torch.Tensor,
) -> None:
    """Write each request's frame embedding (its codes' embeddings plus text_row, summed in float32) to its slot's row of output, and advance its slot's steps."""
    request_count, codebook_count = codes.shape
    hidden_size = output.shape[1]
    frame_embedding_kernel[(request_count, triton.cdiv(hidden_size, EMBEDDING_BLOCK))](
        codes,
        table_addresses,
        text_row,
        slots,
        steps,
        output,
        hidden_size,
        codebook_count=codebook_count,
        BLOCK=EMBEDDING_BLOCK,
    )


def embed_prompt_rows(
    rows: torch.Tensor,
    table_addresses: torch.Tensor,
    output: torch.Tensor,
    *,
    text_column_index: int,
    context_codebook_count: int,
) -> None:
    """Compute fused prompt row embeddings [tokens, hidden] in one kernel, bit-identical to embed_rows().to(output.dtype)."""
    token_count = rows.shape[0]
    hidden_size = output.shape[1]
    prompt_embedding_kernel[(token_count, triton.cdiv(hidden_size, EMBEDDING_BLOCK))](
        rows,
        table_addresses,
        output,
        rows.stride(0),
        hidden_size,
        text_column_index=text_column_index,
        context_codebook_count=context_codebook_count,
        BLOCK=EMBEDDING_BLOCK,
    )


def overwrite_condition_embeddings(
    row_indices: torch.Tensor,
    table_indices: torch.Tensor,
    bucket_indices: torch.Tensor,
    table_addresses: torch.Tensor,
    output: torch.Tensor,
) -> None:
    """Overwrite output rows at row_indices with the corresponding condition table bucket embeddings in one kernel."""
    condition_count = row_indices.shape[0]
    hidden_size = output.shape[1]
    condition_embedding_kernel[
        (condition_count, triton.cdiv(hidden_size, EMBEDDING_BLOCK))
    ](
        row_indices,
        table_indices,
        bucket_indices,
        table_addresses,
        output,
        hidden_size,
        BLOCK=EMBEDDING_BLOCK,
    )
