# SPDX-License-Identifier: Apache-2.0
"""Triton kernels of the Zonos3 backbone: the attention residual's mixes of sublayer outputs, over every earlier output or over completed blocks plus the running one, and the MoE expert selection."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# The values of one token, and the query logits of one value, fit one power-of-two block.
QUERY_BLOCK = 32
# note (zhaochenyang20): with these, the residual of a 14-token forward took 297 us against 700 us for the torch ops it replaces (both with the 22 sublayer matmuls, CUDA graph, one H100).
HIDDEN_CHUNK = 256
RESIDUAL_WARPS = 4
# note (zhaochenyang20): A single warp per 512 columns cut the 16-token chat residual mix on H200 from 8.2 to 4.6 microseconds.
CHAT_RESIDUAL_HIDDEN_CHUNK = 512
CHAT_RESIDUAL_WARPS = 1
# note (zhaochenyang20): with 16 tokens per program, a 14-token router call took 13 us against 30 us with the torch top-k and softmax (CUDA graph, one H100).
ROUTER_TOKEN_BLOCK = 16
# note (zhaochenyang20): On H200, one token per program with two warps improved chat throughput in both modes at concurrency 16.
CHAT_ROUTER_TOKEN_BLOCK = 1
CHAT_ROUTER_WARPS = 2
# The completed blocks of one token fit one power-of-two block.
BLOCK_SLOTS = 16


# note (zhaochenyang20): every stored sublayer output is mixed for its own query next, so one launch does both; the 23 pairs of a 13-token step took 156 us against 193 us as separate store and mix kernels, with bit-identical outputs at 1 to 1024 tokens (CUDA graph, one H100).
@triton.jit
def store_and_mix_kernel(
    value_pointer,
    values_pointer,
    queries_pointer,
    value_logits_pointer,
    norm_weight_pointer,
    output_pointer,
    value_index,
    value_row_stride,
    store_epsilon,
    mix_epsilon,
    HIDDEN_SIZE: tl.constexpr,
    QUERY_COUNT: tl.constexpr,
    BLOCK_QUERIES: tl.constexpr,
    BLOCK_HIDDEN: tl.constexpr,
):
    """One token: values[token, value_index] = value in float32 and value_logits[token, value_index] = (value @ queries.T) / rms(value); then the softmax of query value_index's logits over the values stored so far weighs their sum, which leaves RMS-normed and scaled by norm_weight in the output's dtype."""
    token = tl.program_id(0).to(tl.int64)
    query_index = tl.arange(0, BLOCK_QUERIES)
    query_mask = query_index < QUERY_COUNT
    stored_row_pointer = (
        values_pointer + (token * QUERY_COUNT + value_index) * HIDDEN_SIZE
    )
    square_sums = tl.zeros((BLOCK_HIDDEN,), dtype=tl.float32)
    dot_products = tl.zeros((BLOCK_QUERIES,), dtype=tl.float32)
    for chunk_start in tl.static_range(0, HIDDEN_SIZE, BLOCK_HIDDEN):
        hidden_index = chunk_start + tl.arange(0, BLOCK_HIDDEN)
        value = tl.load(value_pointer + token * value_row_stride + hidden_index).to(
            tl.float32
        )
        tl.store(stored_row_pointer + hidden_index, value)
        square_sums += value * value
        queries = tl.load(
            queries_pointer
            + query_index[:, None] * HIDDEN_SIZE
            + hidden_index[None, :],
            mask=query_mask[:, None],
            other=0.0,
        )
        dot_products += tl.sum(queries * value[None, :], axis=1)
    inverse_rms = 1.0 / tl.sqrt_rn(
        tl.sum(square_sums, axis=0) / HIDDEN_SIZE + store_epsilon
    )
    tl.store(
        value_logits_pointer
        + (token * QUERY_COUNT + value_index) * QUERY_COUNT
        + query_index,
        dot_products * inverse_rms,
        mask=query_mask,
    )
    # The mix reads back through global memory the row and logits other threads of this program just stored.
    tl.debug_barrier()
    available = value_index + 1
    query_logits_pointer = (
        value_logits_pointer + token * QUERY_COUNT * QUERY_COUNT + value_index
    )
    logits = tl.load(
        query_logits_pointer + query_index * QUERY_COUNT,
        mask=query_index < available,
        other=float("-inf"),
    )
    largest_logit = tl.max(logits, axis=0)
    weight_sum = tl.sum(tl.exp(logits - largest_logit), axis=0)
    mixed_index = tl.arange(0, HIDDEN_SIZE)
    token_values_pointer = values_pointer + token * QUERY_COUNT * HIDDEN_SIZE
    mixed = tl.zeros((HIDDEN_SIZE,), dtype=tl.float32)
    # note (zhaochenyang20): a runtime-length loop waited out each row's load in turn; unrolled over every query with the unstored rows masked to zero weight, the loads overlap and the sum keeps its order: the 23 calls of a 12-token step took 126 us against 154 us (CUDA graph, one H100), bit-identical at 1 to 2048 tokens.
    for stored_index in tl.static_range(QUERY_COUNT):
        is_stored = stored_index < available
        stored_logit = tl.load(
            query_logits_pointer + stored_index * QUERY_COUNT,
            mask=is_stored,
            other=float("-inf"),
        )
        weight = tl.exp(stored_logit - largest_logit) / weight_sum
        mixed += weight * tl.load(
            token_values_pointer + stored_index * HIDDEN_SIZE + mixed_index,
            mask=is_stored,
            other=0.0,
        )
    mixed_inverse_rms = 1.0 / tl.sqrt_rn(
        tl.sum(mixed * mixed, axis=0) / HIDDEN_SIZE + mix_epsilon
    )
    normed = mixed * mixed_inverse_rms * tl.load(norm_weight_pointer + mixed_index)
    tl.store(
        output_pointer + token * HIDDEN_SIZE + mixed_index,
        normed.to(output_pointer.dtype.element_ty),
    )


@triton.jit
def mix_blocks_kernel(
    blocks_pointer,
    queries_pointer,
    mixed_pointer,
    log_weight_sums_pointer,
    block_count,
    epsilon,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_CAPACITY: tl.constexpr,
    QUERY_COUNT: tl.constexpr,
    BLOCK_BLOCKS: tl.constexpr,
    BLOCK_HIDDEN: tl.constexpr,
    REUSE_CHUNKS: tl.constexpr = 0,
):
    """One (token, query): the softmax over the token's first block_count blocks of (block @ query) / rms(block) weighs their float32 sum into mixed[token, query]; the log of the summed weights goes to log_weight_sums[token, query]."""
    token = tl.program_id(0).to(tl.int64)
    query = tl.program_id(1).to(tl.int64)
    block_index = tl.arange(0, BLOCK_BLOCKS)
    block_mask = block_index < block_count
    token_blocks_pointer = blocks_pointer + token * BLOCK_CAPACITY * HIDDEN_SIZE
    # note (zhaochenyang20): Keep only a prefix in the original storage precision so the weighted sum can reuse those loads without keeping the whole row live.
    saved_chunks = ()
    square_sums = tl.zeros((BLOCK_BLOCKS,), dtype=tl.float32)
    dot_products = tl.zeros((BLOCK_BLOCKS,), dtype=tl.float32)
    for chunk_start in tl.static_range(0, HIDDEN_SIZE, BLOCK_HIDDEN):
        hidden_index = chunk_start + tl.arange(0, BLOCK_HIDDEN)
        stored_values = tl.load(
            token_blocks_pointer
            + block_index[:, None] * HIDDEN_SIZE
            + hidden_index[None, :],
            mask=block_mask[:, None],
            other=0.0,
        )
        if chunk_start < REUSE_CHUNKS * BLOCK_HIDDEN:
            saved_chunks += (stored_values,)
        else:
            pass
        block_values = stored_values.to(tl.float32)
        query_values = tl.load(queries_pointer + query * HIDDEN_SIZE + hidden_index).to(
            tl.float32
        )
        square_sums += tl.sum(block_values * block_values, axis=1)
        dot_products += tl.sum(block_values * query_values[None, :], axis=1)
    logits = tl.where(
        block_mask,
        dot_products / tl.sqrt_rn(square_sums / HIDDEN_SIZE + epsilon),
        float("-inf"),
    )
    largest_logit = tl.max(logits, axis=0)
    weights = tl.exp(logits - largest_logit)
    weight_sum = tl.sum(weights, axis=0)
    weights = weights / weight_sum
    tl.store(
        log_weight_sums_pointer + token * QUERY_COUNT + query,
        largest_logit + tl.log(weight_sum),
    )
    mixed_row_pointer = mixed_pointer + (token * QUERY_COUNT + query) * HIDDEN_SIZE
    for chunk_start in tl.static_range(0, HIDDEN_SIZE, BLOCK_HIDDEN):
        hidden_index = chunk_start + tl.arange(0, BLOCK_HIDDEN)
        if chunk_start < REUSE_CHUNKS * BLOCK_HIDDEN:
            block_values = saved_chunks[chunk_start // BLOCK_HIDDEN].to(tl.float32)
        else:
            block_values = tl.load(
                token_blocks_pointer
                + block_index[:, None] * HIDDEN_SIZE
                + hidden_index[None, :],
                mask=block_mask[:, None],
                other=0.0,
            ).to(tl.float32)
        tl.store(
            mixed_row_pointer + hidden_index,
            tl.sum(weights[:, None] * block_values, axis=0),
        )


@triton.jit
def mix_running_block_kernel(
    running_block_pointer,
    query_pointer,
    mixed_pointer,
    log_weight_sums_pointer,
    norm_weight_pointer,
    output_pointer,
    query_index,
    running_block_row_stride,
    source_epsilon,
    norm_epsilon,
    HIDDEN_SIZE: tl.constexpr,
    QUERY_COUNT: tl.constexpr,
    BLOCK_HIDDEN: tl.constexpr,
    HAS_RUNNING_BLOCK: tl.constexpr,
):
    """One token: the completed blocks' mix for query_index joins the running block, weighted by the softmax of the blocks' summed weight against (running @ query) / rms(running); the result leaves RMS-normed and scaled by norm_weight in the output's dtype. Without a running block the blocks' mix is normed alone."""
    token = tl.program_id(0).to(tl.int64)
    mixed_row_pointer = (
        mixed_pointer + (token * QUERY_COUNT + query_index) * HIDDEN_SIZE
    )
    running_row_pointer = running_block_pointer + token * running_block_row_stride
    running_weight = 0.0
    if HAS_RUNNING_BLOCK:
        square_sum = 0.0
        dot_product = 0.0
        for chunk_start in tl.static_range(0, HIDDEN_SIZE, BLOCK_HIDDEN):
            hidden_index = chunk_start + tl.arange(0, BLOCK_HIDDEN)
            running = tl.load(running_row_pointer + hidden_index).to(tl.float32)
            query_values = tl.load(query_pointer + hidden_index).to(tl.float32)
            square_sum += tl.sum(running * running, axis=0)
            dot_product += tl.sum(running * query_values, axis=0)
        running_logit = dot_product / tl.sqrt_rn(
            square_sum / HIDDEN_SIZE + source_epsilon
        )
        blocks_log_weight_sum = tl.load(
            log_weight_sums_pointer + token * QUERY_COUNT + query_index
        )
        running_weight = 1.0 / (1.0 + tl.exp(blocks_log_weight_sum - running_logit))
    else:
        pass
    mixed_square_sum = 0.0
    for chunk_start in tl.static_range(0, HIDDEN_SIZE, BLOCK_HIDDEN):
        hidden_index = chunk_start + tl.arange(0, BLOCK_HIDDEN)
        mixed = tl.load(mixed_row_pointer + hidden_index)
        if HAS_RUNNING_BLOCK:
            running = tl.load(running_row_pointer + hidden_index).to(tl.float32)
            mixed = (1.0 - running_weight) * mixed + running_weight * running
        else:
            pass
        mixed_square_sum += tl.sum(mixed * mixed, axis=0)
    inverse_rms = 1.0 / tl.sqrt_rn(mixed_square_sum / HIDDEN_SIZE + norm_epsilon)
    for chunk_start in tl.static_range(0, HIDDEN_SIZE, BLOCK_HIDDEN):
        hidden_index = chunk_start + tl.arange(0, BLOCK_HIDDEN)
        mixed = tl.load(mixed_row_pointer + hidden_index)
        if HAS_RUNNING_BLOCK:
            running = tl.load(running_row_pointer + hidden_index).to(tl.float32)
            mixed = (1.0 - running_weight) * mixed + running_weight * running
        else:
            pass
        normed = mixed * inverse_rms * tl.load(norm_weight_pointer + hidden_index)
        tl.store(
            output_pointer + token * HIDDEN_SIZE + hidden_index,
            normed.to(output_pointer.dtype.element_ty),
        )


@triton.jit
def chat_mix_running_block_kernel(
    running_block_pointer: tl.tensor,
    query_pointer: tl.tensor,
    mixed_pointer: tl.tensor,
    log_weight_sums_pointer: tl.tensor,
    norm_weight_pointer: tl.tensor,
    output_pointer: tl.tensor,
    query_index: tl.tensor,
    running_block_row_stride: tl.tensor,
    source_epsilon: tl.tensor,
    norm_epsilon: tl.tensor,
    HIDDEN_SIZE: tl.constexpr,
    QUERY_COUNT: tl.constexpr,
    BLOCK_HIDDEN: tl.constexpr,
    HAS_RUNNING_BLOCK: tl.constexpr,
    addend_pointer: tl.tensor | None = None,
    updated_running_pointer: tl.tensor | None = None,
) -> None:
    """Mix and normalize one chat residual row using full-vector float32 reductions."""
    token = tl.program_id(0).to(tl.int64)
    hidden_index = tl.arange(0, BLOCK_HIDDEN)
    hidden_mask = hidden_index < HIDDEN_SIZE
    mixed = tl.load(
        mixed_pointer
        + (token * QUERY_COUNT + query_index) * HIDDEN_SIZE
        + hidden_index,
        mask=hidden_mask,
        other=0.0,
    )
    if HAS_RUNNING_BLOCK:
        running = tl.load(
            running_block_pointer + token * running_block_row_stride + hidden_index,
            mask=hidden_mask,
            other=0.0,
        ).to(tl.float32)
        if addend_pointer is not None:
            row_indices = token * HIDDEN_SIZE + hidden_index
            addend = tl.load(
                addend_pointer + row_indices, mask=hidden_mask, other=0.0
            ).to(tl.float32)
            # note (zhaochenyang20): The mix and the next residual addition both consume the same rounded BF16 sum.
            updated = (running + addend).to(tl.bfloat16)
            tl.store(updated_running_pointer + row_indices, updated, mask=hidden_mask)
            running = updated.to(tl.float32)
        else:
            pass
        query_values = tl.load(
            query_pointer + hidden_index, mask=hidden_mask, other=0.0
        ).to(tl.float32)
        running_logit = tl.sum(running * query_values, axis=0) / tl.sqrt_rn(
            tl.sum(running * running, axis=0) / HIDDEN_SIZE + source_epsilon
        )
        blocks_log_weight_sum = tl.load(
            log_weight_sums_pointer + token * QUERY_COUNT + query_index
        )
        running_weight = 1.0 / (1.0 + tl.exp(blocks_log_weight_sum - running_logit))
        mixed = (1.0 - running_weight) * mixed + running_weight * running
    else:
        pass
    inverse_rms = 1.0 / tl.sqrt_rn(
        tl.sum(mixed * mixed, axis=0) / HIDDEN_SIZE + norm_epsilon
    )
    normed = (
        mixed
        * inverse_rms
        * tl.load(norm_weight_pointer + hidden_index, mask=hidden_mask, other=0.0)
    )
    tl.store(
        output_pointer + token * HIDDEN_SIZE + hidden_index,
        normed.to(output_pointer.dtype.element_ty),
        mask=hidden_mask,
    )


@triton.jit
def chat_router_norm_kernel(
    input_pointer: tl.tensor,
    weight_pointer: tl.tensor,
    output_pointer: tl.tensor,
    epsilon: tl.tensor,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_HIDDEN: tl.constexpr,
) -> None:
    """Read the BF16 input directly and normalize in FP32 for the router projection."""
    hidden_index = tl.arange(0, BLOCK_HIDDEN)
    hidden_mask = hidden_index < HIDDEN_SIZE
    row_index = tl.program_id(0) * HIDDEN_SIZE + hidden_index
    values = tl.load(input_pointer + row_index, mask=hidden_mask, other=0.0).to(
        tl.float32
    )
    weights = tl.load(weight_pointer + hidden_index, mask=hidden_mask, other=0.0)
    inverse_rms = tl.rsqrt(tl.sum(values * values, axis=0) / HIDDEN_SIZE + epsilon)
    tl.store(
        output_pointer + row_index, values * inverse_rms * weights, mask=hidden_mask
    )


def normalize_chat_router(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
) -> torch.Tensor:
    token_count, hidden_size = hidden_states.shape
    output = torch.empty_like(hidden_states, dtype=torch.float32)
    chat_router_norm_kernel[(token_count,)](
        hidden_states,
        weight,
        output,
        epsilon,
        HIDDEN_SIZE=hidden_size,
        BLOCK_HIDDEN=triton.next_power_of_2(hidden_size),
        num_warps=RESIDUAL_WARPS,
    )
    return output


@triton.jit
def select_experts_kernel(
    router_logits_pointer,
    balancing_biases_pointer,
    expert_weights_pointer,
    expert_ids_pointer,
    token_count,
    EXPERT_COUNT: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
    NORMALIZE_SELECTED_ONLY: tl.constexpr = False,
    SORT_CHAT_EXPERTS: tl.constexpr = False,
):
    """BLOCK_TOKENS tokens: the TOP_K experts of the largest bias-corrected logits, in descending order, weighted by their softmax probabilities renormalized over the chosen experts."""
    token_index = tl.program_id(0) * BLOCK_TOKENS + tl.arange(0, BLOCK_TOKENS)
    token_mask = token_index < token_count
    expert_index = tl.arange(0, EXPERT_COUNT)
    logits = tl.load(
        router_logits_pointer
        + token_index.to(tl.int64)[:, None] * EXPERT_COUNT
        + expert_index[None, :],
        mask=token_mask[:, None],
        other=0.0,
    )
    row_maximum = tl.max(logits, axis=1)
    probabilities = tl.exp(logits - row_maximum[:, None])
    # note (zhaochenyang20): The common softmax denominator cancels in the final normalization over chosen experts.
    if not NORMALIZE_SELECTED_ONLY:
        probabilities = probabilities / tl.sum(probabilities, axis=1)[:, None]
    else:
        pass
    biased_logits = logits - tl.load(balancing_biases_pointer + expert_index)[None, :]
    # note (zhaochenyang20): Graph padding can contain NaNs. Rank every row so MoE alignment never reads unwritten expert IDs.
    biased_logits = tl.where(tl.abs(biased_logits) < float("inf"), biased_logits, 0.0)
    if SORT_CHAT_EXPERTS:
        bits = biased_logits.to(tl.int32, bitcast=True)
        magnitude = bits & 0x7FFFFFFF
        if tl.max(magnitude, axis=None) < 0x7F800000:
            # note (zhaochenyang20): Signed magnitudes give both zeros the same key, so the lower expert id wins every tie.
            ordered = tl.where(bits < 0, -magnitude, magnitude)
            keys = ordered.to(tl.int64) * EXPERT_COUNT + (
                EXPERT_COUNT - 1 - expert_index[None, :]
            )
            selected_keys = tl.topk(keys, TOP_K)
            selected_ids = (
                EXPERT_COUNT - 1 - (selected_keys & (EXPERT_COUNT - 1)).to(tl.int32)
            )
            # note (zhaochenyang20): Sum over the original expert slots to preserve the softmax reduction order.
            selected = keys >= tl.min(selected_keys, axis=1)[:, None]
            mass = tl.sum(tl.where(selected, probabilities, 0.0), axis=1)
            if NORMALIZE_SELECTED_ONLY:
                # note (zhaochenyang20): Reload eight original logits to avoid a cross-warp gather over all 256 probabilities.
                selected_logits = tl.load(
                    router_logits_pointer
                    + token_index.to(tl.int64)[:, None] * EXPERT_COUNT
                    + selected_ids,
                    mask=token_mask[:, None],
                    other=0.0,
                )
                selected_probabilities = tl.exp(selected_logits - row_maximum[:, None])
            else:
                selected_probabilities = tl.gather(probabilities, selected_ids, axis=1)
            offsets = (
                token_index.to(tl.int64)[:, None] * TOP_K + tl.arange(0, TOP_K)[None, :]
            )
            tl.store(
                expert_weights_pointer + offsets,
                selected_probabilities / mass[:, None],
                mask=token_mask[:, None],
            )
            tl.store(
                expert_ids_pointer + offsets, selected_ids, mask=token_mask[:, None]
            )
            return
        else:
            pass
    else:
        pass
    expert_ranks = tl.full((BLOCK_TOKENS, EXPERT_COUNT), -1, dtype=tl.int32)
    for rank in tl.static_range(TOP_K):
        best_logits = tl.max(biased_logits, axis=1)
        best_experts = tl.min(
            tl.where(
                biased_logits == best_logits[:, None],
                expert_index[None, :],
                EXPERT_COUNT,
            ),
            axis=1,
        )
        is_best = expert_index[None, :] == best_experts[:, None]
        expert_ranks = tl.where(is_best, rank, expert_ranks)
        biased_logits = tl.where(is_best, float("-inf"), biased_logits)
    is_chosen = expert_ranks >= 0
    chosen_mass = tl.sum(tl.where(is_chosen, probabilities, 0.0), axis=1)
    chosen_offsets = token_index.to(tl.int64)[:, None] * TOP_K + expert_ranks
    chosen_mask = is_chosen & token_mask[:, None]
    tl.store(
        expert_weights_pointer + chosen_offsets,
        probabilities / chosen_mass[:, None],
        mask=chosen_mask,
    )
    tl.store(
        expert_ids_pointer + chosen_offsets,
        expert_index[None, :] + tl.zeros_like(expert_ranks),
        mask=chosen_mask,
    )


def select_experts(
    router_logits: torch.Tensor,
    balancing_biases: torch.Tensor,
    *,
    top_k: int,
    is_chat_format: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Float32 expert weights and int32 expert ids [tokens, top_k] of float32 router_logits [tokens, experts]."""
    token_count, expert_count = router_logits.shape
    assert router_logits.is_contiguous()
    assert expert_count == triton.next_power_of_2(expert_count)
    expert_weights = torch.empty(
        (token_count, top_k), dtype=torch.float32, device=router_logits.device
    )
    expert_ids = torch.empty(
        (token_count, top_k), dtype=torch.int32, device=router_logits.device
    )
    block_tokens = CHAT_ROUTER_TOKEN_BLOCK if is_chat_format else ROUTER_TOKEN_BLOCK
    normalize_selected_only = is_chat_format and expert_count == 256 and top_k == 8
    select_experts_kernel[(triton.cdiv(token_count, block_tokens),)](
        router_logits,
        balancing_biases,
        expert_weights,
        expert_ids,
        token_count,
        EXPERT_COUNT=expert_count,
        TOP_K=top_k,
        BLOCK_TOKENS=block_tokens,
        NORMALIZE_SELECTED_ONLY=normalize_selected_only,
        SORT_CHAT_EXPERTS=(
            normalize_selected_only
            and 0 < token_count <= 64
            and router_logits.dtype == balancing_biases.dtype == torch.float32
            and router_logits.is_cuda
            and torch.version.cuda is not None
            and balancing_biases.device == router_logits.device
            and balancing_biases.is_contiguous()
        ),
        num_warps=CHAT_ROUTER_WARPS if is_chat_format else RESIDUAL_WARPS,
    )
    return expert_weights, expert_ids


def store_and_mix_values(
    value: torch.Tensor,
    values: torch.Tensor,
    queries: torch.Tensor,
    value_logits: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    value_index: int,
    store_epsilon: float,
    mix_epsilon: float,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    """Stores value [tokens, hidden] in float32 at values[:, value_index] and its logits against queries [queries, hidden] at value_logits[:, value_index], then returns the RMS-normed softmax mix [tokens, hidden] of values[:, : value_index + 1] for query value_index; values [tokens, queries, hidden] and value_logits [tokens, queries, queries] are float32."""
    token_count, query_count, hidden_size = values.shape
    assert value.stride(1) == 1 and values.is_contiguous() and queries.is_contiguous()
    assert query_count <= QUERY_BLOCK and hidden_size % HIDDEN_CHUNK == 0
    assert hidden_size == triton.next_power_of_2(hidden_size)
    output = torch.empty(
        (token_count, hidden_size), dtype=output_dtype, device=values.device
    )
    store_and_mix_kernel[(token_count,)](
        value,
        values,
        queries,
        value_logits,
        norm_weight,
        output,
        value_index,
        value.stride(0),
        store_epsilon,
        mix_epsilon,
        HIDDEN_SIZE=hidden_size,
        QUERY_COUNT=query_count,
        BLOCK_QUERIES=QUERY_BLOCK,
        BLOCK_HIDDEN=HIDDEN_CHUNK,
        num_warps=RESIDUAL_WARPS,
    )
    return output


def mix_blocks(
    blocks: torch.Tensor,
    block_count: int,
    queries: torch.Tensor,
    *,
    epsilon: float,
    reuse_chunks: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Float32 mixes [tokens, queries, hidden] of blocks[:, :block_count] for float32 queries [queries, hidden], and the float32 log of each mix's summed softmax weights [tokens, queries]; blocks is [tokens, block capacity, hidden]."""
    token_count, block_capacity, hidden_size = blocks.shape
    query_count = queries.shape[0]
    assert blocks.is_contiguous() and queries.is_contiguous()
    assert block_count <= block_capacity <= BLOCK_SLOTS
    assert 0 <= reuse_chunks <= hidden_size // HIDDEN_CHUNK
    assert hidden_size % HIDDEN_CHUNK == 0
    mixed = torch.empty(
        (token_count, query_count, hidden_size),
        dtype=torch.float32,
        device=blocks.device,
    )
    log_weight_sums = torch.empty(
        (token_count, query_count), dtype=torch.float32, device=blocks.device
    )
    mix_blocks_kernel[(token_count, query_count)](
        blocks,
        queries,
        mixed,
        log_weight_sums,
        block_count,
        epsilon,
        HIDDEN_SIZE=hidden_size,
        BLOCK_CAPACITY=block_capacity,
        QUERY_COUNT=query_count,
        BLOCK_BLOCKS=BLOCK_SLOTS,
        REUSE_CHUNKS=reuse_chunks,
        BLOCK_HIDDEN=HIDDEN_CHUNK,
        num_warps=RESIDUAL_WARPS,
    )
    return mixed, log_weight_sums


def add_and_mix_chat_block(
    running_block: torch.Tensor,
    addend: torch.Tensor,
    query: torch.Tensor,
    mixed: torch.Tensor,
    log_weight_sums: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    query_index: int,
    source_epsilon: float,
    norm_epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the normalized feed-forward input and updated BF16 residual, both [tokens, hidden]."""
    token_count, query_count, hidden_size = mixed.shape
    assert query.is_contiguous() and norm_weight.is_contiguous()
    updated = torch.empty_like(running_block)
    output = torch.empty_like(running_block)
    chat_mix_running_block_kernel[(token_count,)](
        running_block,
        query,
        mixed,
        log_weight_sums,
        norm_weight,
        output,
        query_index,
        running_block.stride(0),
        source_epsilon,
        norm_epsilon,
        HIDDEN_SIZE=hidden_size,
        QUERY_COUNT=query_count,
        BLOCK_HIDDEN=triton.next_power_of_2(hidden_size),
        HAS_RUNNING_BLOCK=True,
        addend_pointer=addend,
        updated_running_pointer=updated,
        num_warps=RESIDUAL_WARPS,
    )
    return output, updated


def mix_running_block(
    running_block: torch.Tensor | None,
    query: torch.Tensor,
    mixed: torch.Tensor,
    log_weight_sums: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    query_index: int,
    source_epsilon: float,
    norm_epsilon: float,
    output_dtype: torch.dtype,
    is_chat_format: bool,
) -> torch.Tensor:
    """RMS-normed residual input [tokens, hidden] for the query at query_index of mix_blocks' outputs: the completed blocks' mix joined with running_block [tokens, hidden], or alone when running_block is None."""
    token_count, query_count, hidden_size = mixed.shape
    assert query.is_contiguous() and norm_weight.is_contiguous()
    output = torch.empty(
        (token_count, hidden_size), dtype=output_dtype, device=mixed.device
    )
    if running_block is None:
        # The kernel never reads the running block when it has none.
        running_block_pointer, running_block_row_stride = mixed, 0
    else:
        assert running_block.stride(1) == 1
        running_block_pointer = running_block
        running_block_row_stride = running_block.stride(0)
    # note (zhaochenyang20): Small chat rows fit in one masked vector, avoiding repeated partial reductions.
    if is_chat_format and hidden_size == 2560:
        residual_kernel = chat_mix_running_block_kernel
        hidden_chunk = triton.next_power_of_2(hidden_size)
        residual_warps = RESIDUAL_WARPS
    else:
        residual_kernel = mix_running_block_kernel
        if is_chat_format and hidden_size % CHAT_RESIDUAL_HIDDEN_CHUNK == 0:
            hidden_chunk = CHAT_RESIDUAL_HIDDEN_CHUNK
            residual_warps = CHAT_RESIDUAL_WARPS
        else:
            hidden_chunk = HIDDEN_CHUNK
            residual_warps = RESIDUAL_WARPS
        assert hidden_size % hidden_chunk == 0
    residual_kernel[(token_count,)](
        running_block_pointer,
        query,
        mixed,
        log_weight_sums,
        norm_weight,
        output,
        query_index,
        running_block_row_stride,
        source_epsilon,
        norm_epsilon,
        HIDDEN_SIZE=hidden_size,
        QUERY_COUNT=query_count,
        BLOCK_HIDDEN=hidden_chunk,
        HAS_RUNNING_BLOCK=running_block is not None,
        num_warps=residual_warps,
    )
    return output
