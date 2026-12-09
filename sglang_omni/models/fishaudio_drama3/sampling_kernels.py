# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import dataclasses

import torch

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    from sglang_omni.platforms import current_platform

    HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    libdevice = None
    current_platform = None
    HAS_TRITON = False

__all__ = [
    "CodebookSampler",
    "INVALID_SAMPLED_CODE",
    "sample_codebook_head",
    "sample_semantic_candidates",
    "triton_sampling_unsupported_reason",
    "untested_gpu_reason",
]

INVALID_SAMPLED_CODE = -1
SELECTED_CANDIDATES = 32
TAIL_BLOCK_WIDTH = 32
MAX_BLOCK_WIDTH = 4096
SCORE_KEY_BITS = 32
# note (Wenyao Gao): 16 warps split a row's 4096 keys over more threads, so each thread
# runs a shorter top-k network. Back to back the 8-warp kernel is 2 us faster, but inside
# the decode graph, after a layer's weight stream and the head GEMM, 16 warps is the faster
# one. The warp count sets the order in which a row's weights are summed, so it can change
# only a draw whose cumulative probability rounds across top_p.
SAMPLER_WARPS = 16
PHILOX_SEED_MODULUS = 1 << 63
FIRST_DRAW_STREAM = 0
RAS_DRAW_STREAM = 1
FIRST_CODEBOOK_HEAD_STREAM = 2
VALIDATED_COMPUTE_CAPABILITIES: frozenset[tuple[int, int]] = frozenset(
    {(9, 0), (12, 0)}
)


@dataclasses.dataclass(frozen=True, kw_only=True)
class CodebookSampler:
    step: torch.Tensor
    seed: int


if HAS_TRITON:
    from sglang_omni.models.fishaudio_drama3.sampling_selection import (
        candidate_selection,
        draw_candidate,
        exponential_noise,
        key_indices,
        key_scores,
        ordered_keys,
        race_above_threshold,
        race_selected,
        search_threshold,
        selected_candidates,
    )

    __all__ += [
        "ordered_keys",
        "key_scores",
        "key_indices",
        "exponential_noise",
        "candidate_selection",
        "selected_candidates",
        "search_threshold",
        "race_selected",
        "race_above_threshold",
        "draw_candidate",
    ]

    @triton.jit
    def codebook_head_kernel(
        logits_pointer: tl.tensor,
        logits_row_stride: tl.tensor,
        temperature_pointer: tl.tensor,
        top_k_pointer: tl.tensor,
        top_p_pointer: tl.tensor,
        step_pointer: tl.tensor,
        sampled_codes_pointer: tl.tensor,
        sampled_codes_row_stride: tl.tensor,
        seed: tl.tensor,
        stream_id: tl.tensor,
        CODEBOOK_SIZE: tl.constexpr,
        BLOCK_WIDTH: tl.constexpr,
        INDEX_BITS: tl.constexpr,
        KEY_BITS: tl.constexpr,
        SELECTED: tl.constexpr,
        TAIL_WIDTH: tl.constexpr,
        MINIMUM_TEMPERATURE: tl.constexpr,
        KEEP_TOP_P_CROSSING_TOKEN: tl.constexpr,
        TOP_K_LIMIT: tl.constexpr,
        INVALID_CODE: tl.constexpr,
    ) -> None:
        row = tl.program_id(0)
        columns = tl.arange(0, BLOCK_WIDTH)
        is_column = columns < CODEBOOK_SIZE
        logits = tl.load(
            logits_pointer + row * logits_row_stride + columns,
            mask=is_column,
            other=0.0,
        ).to(tl.float32)
        temperature = tl.maximum(
            tl.load(temperature_pointer + row), MINIMUM_TEMPERATURE
        )
        (
            main_keys,
            main_weights,
            tail_keys,
            tail_weights,
            row_maximum,
            weight_sum,
            top_keys,
        ) = candidate_selection(
            logits,
            is_column,
            tl.zeros([TAIL_WIDTH], tl.float32),
            tl.arange(0, TAIL_WIDTH) < 0,
            temperature,
            INDEX_BITS,
            SELECTED,
            False,
        )
        top_k = tl.load(top_k_pointer + row)
        if TOP_K_LIMIT > 0:
            top_k = tl.minimum(top_k, TOP_K_LIMIT)
        else:
            pass
        if tl.abs(row_maximum) < float("inf"):
            sampled_code = draw_candidate(
                main_keys,
                main_weights,
                tail_keys,
                tail_weights,
                row_maximum,
                weight_sum,
                top_keys,
                top_k,
                tl.load(top_p_pointer + row),
                seed,
                tl.load(step_pointer),
                row,
                stream_id,
                INDEX_BITS,
                KEY_BITS,
                KEEP_TOP_P_CROSSING_TOKEN,
            )
        else:
            sampled_code = tl.full([], INVALID_CODE, tl.int32)
        tl.store(
            sampled_codes_pointer + row * sampled_codes_row_stride,
            sampled_code.to(tl.int64),
        )

    @triton.jit
    def semantic_kernel(
        semantic_logits_pointer: tl.tensor,
        semantic_logits_row_stride: tl.tensor,
        candidate_token_ids_pointer: tl.tensor,
        previous_main_tokens_pointer: tl.tensor,
        previous_main_tokens_row_stride: tl.tensor,
        temperature_pointer: tl.tensor,
        top_k_pointer: tl.tensor,
        top_p_pointer: tl.tensor,
        step_pointer: tl.tensor,
        main_tokens_pointer: tl.tensor,
        main_tokens_row_stride: tl.tensor,
        codebook_zero_pointer: tl.tensor,
        codebook_zero_row_stride: tl.tensor,
        label_is_semantic_pointer: tl.tensor,
        seed: tl.tensor,
        semantic_begin_id: tl.tensor,
        semantic_end_id: tl.tensor,
        HAS_LABEL_OUTPUT: tl.constexpr,
        CANDIDATE_COUNT: tl.constexpr,
        MAIN_WIDTH: tl.constexpr,
        TAIL_WIDTH: tl.constexpr,
        INDEX_BITS: tl.constexpr,
        KEY_BITS: tl.constexpr,
        SELECTED: tl.constexpr,
        CODEBOOK_SIZE: tl.constexpr,
        WINDOW_FRAMES: tl.constexpr,
        MINIMUM_TEMPERATURE: tl.constexpr,
        RAS_TEMPERATURE: tl.constexpr,
        RAS_TOP_K: tl.constexpr,
        RAS_TOP_P: tl.constexpr,
        FIRST_STREAM: tl.constexpr,
        RAS_STREAM: tl.constexpr,
        INVALID_CODE: tl.constexpr,
    ) -> None:
        row = tl.program_id(0)
        main_candidates = tl.arange(0, MAIN_WIDTH)
        tail_candidates = MAIN_WIDTH + tl.arange(0, TAIL_WIDTH)
        main_is_candidate = main_candidates < CANDIDATE_COUNT
        tail_is_candidate = tail_candidates < CANDIDATE_COUNT
        row_logits_pointer = semantic_logits_pointer + row * semantic_logits_row_stride
        main_logits = tl.load(
            row_logits_pointer + main_candidates, mask=main_is_candidate, other=0.0
        ).to(tl.float32)
        tail_logits = tl.load(
            row_logits_pointer + tail_candidates,
            mask=tail_is_candidate,
            other=0.0,
        ).to(tl.float32)
        temperature = tl.maximum(
            tl.load(temperature_pointer + row), MINIMUM_TEMPERATURE
        )
        step = tl.load(step_pointer)
        (
            first_main_keys,
            first_main_weights,
            first_tail_keys,
            first_tail_weights,
            first_row_maximum,
            first_weight_sum,
            first_top_keys,
        ) = candidate_selection(
            main_logits,
            main_is_candidate,
            tail_logits,
            tail_is_candidate,
            temperature,
            INDEX_BITS,
            SELECTED,
            True,
        )
        if temperature == RAS_TEMPERATURE:
            ras_main_keys = first_main_keys
            ras_main_weights = first_main_weights
            ras_tail_keys = first_tail_keys
            ras_tail_weights = first_tail_weights
            ras_row_maximum = first_row_maximum
            ras_weight_sum = first_weight_sum
            ras_top_keys = first_top_keys
        else:
            (
                ras_main_keys,
                ras_main_weights,
                ras_tail_keys,
                ras_tail_weights,
                ras_row_maximum,
                ras_weight_sum,
                ras_top_keys,
            ) = candidate_selection(
                main_logits,
                main_is_candidate,
                tail_logits,
                tail_is_candidate,
                tl.full([], RAS_TEMPERATURE, tl.float32),
                INDEX_BITS,
                SELECTED,
                True,
            )
        if (tl.abs(first_row_maximum) < float("inf")) & (
            tl.abs(ras_row_maximum) < float("inf")
        ):
            first_candidate = draw_candidate(
                first_main_keys,
                first_main_weights,
                first_tail_keys,
                first_tail_weights,
                first_row_maximum,
                first_weight_sum,
                first_top_keys,
                tl.load(top_k_pointer + row),
                tl.load(top_p_pointer + row),
                seed,
                step,
                row,
                FIRST_STREAM,
                INDEX_BITS,
                KEY_BITS,
                True,
            )
            ras_candidate = draw_candidate(
                ras_main_keys,
                ras_main_weights,
                ras_tail_keys,
                ras_tail_weights,
                ras_row_maximum,
                ras_weight_sum,
                ras_top_keys,
                tl.full([], RAS_TOP_K, tl.int64),
                tl.full([], RAS_TOP_P, tl.float32),
                seed,
                step,
                row,
                RAS_STREAM,
                INDEX_BITS,
                KEY_BITS,
                True,
            )
            first_token = tl.load(candidate_token_ids_pointer + first_candidate)
            ras_token = tl.load(candidate_token_ids_pointer + ras_candidate)
            window = tl.load(
                previous_main_tokens_pointer
                + row * previous_main_tokens_row_stride
                + tl.arange(0, WINDOW_FRAMES)
            )
            is_repeat = tl.max((window == first_token).to(tl.int32), axis=0) > 0
            is_semantic = (first_token >= semantic_begin_id) & (
                first_token < semantic_begin_id + CODEBOOK_SIZE
            )
            main_token = tl.where(is_repeat & is_semantic, ras_token, first_token)
            codebook_zero = tl.minimum(
                tl.maximum(main_token - semantic_begin_id, 0), CODEBOOK_SIZE - 1
            )
        else:
            # note (Yucheng Hu): lookahead can embed this token before the host sees the invalid code.
            main_token = tl.load(candidate_token_ids_pointer)
            codebook_zero = tl.full([], INVALID_CODE, tl.int64)
        tl.store(main_tokens_pointer + row * main_tokens_row_stride, main_token)
        tl.store(
            codebook_zero_pointer + row * codebook_zero_row_stride,
            codebook_zero,
        )
        if HAS_LABEL_OUTPUT:
            tl.store(
                label_is_semantic_pointer + row,
                (main_token >= semantic_begin_id) & (main_token <= semantic_end_id),
            )
        else:
            pass

else:
    pass


def main_block_width(candidate_count: int) -> int:
    return 1 << (candidate_count.bit_length() - 1)


def untested_gpu_reason(device: torch.device) -> str | None:
    major, minor = torch.cuda.get_device_capability(device)
    if (major, minor) in VALIDATED_COMPUTE_CAPABILITIES:
        return None
    else:
        return f"untested GPU sm_{major}{minor}"


def triton_sampling_unsupported_reason(
    device: torch.device, codebook_size: int, candidate_count: int
) -> str | None:
    if not HAS_TRITON:
        return "Triton is not installed"
    elif device.type != "cuda" or not current_platform.is_cuda():
        return f"device {device} is not a CUDA device of the CUDA platform"
    elif (gpu_reason := untested_gpu_reason(device)) is not None:
        return gpu_reason
    elif not SELECTED_CANDIDATES <= codebook_size <= MAX_BLOCK_WIDTH:
        return (
            f"codebook size {codebook_size} is outside "
            f"[{SELECTED_CANDIDATES}, {MAX_BLOCK_WIDTH}]"
        )
    elif (
        candidate_count < SELECTED_CANDIDATES
        or (main_width := main_block_width(candidate_count)) > MAX_BLOCK_WIDTH
        or candidate_count - main_width > TAIL_BLOCK_WIDTH
    ):
        return (
            f"{candidate_count} main-token candidates do not fit a block of "
            f"{SELECTED_CANDIDATES} to {MAX_BLOCK_WIDTH} plus {TAIL_BLOCK_WIDTH}"
        )
    elif SELECTED_CANDIDATES in (codebook_size, candidate_count):
        return (
            f"PyTorch orders tied logits in rows of {SELECTED_CANDIDATES} columns "
            f"unlike the kernels; codebook size {codebook_size}, "
            f"{candidate_count} main-token candidates"
        )
    else:
        return None


def sample_codebook_head(
    logits: torch.Tensor,
    temperature: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    sampler: CodebookSampler,
    stream_id: int,
    minimum_temperature: float,
    *,
    keep_top_p_crossing_token: bool = False,
    top_k_limit: int | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """One code per row. top_k_limit caps each row's top_k inside the kernel; out
    may be a strided int64 column, such as one codebook of a frame buffer."""
    row_count, codebook_size = logits.shape
    assert logits.stride(1) == 1
    assert top_k_limit is None or top_k_limit > 0
    index_bits = (codebook_size - 1).bit_length()
    if out is None:
        sampled_codes = torch.empty(row_count, dtype=torch.int64, device=logits.device)
    else:
        assert out.dtype == torch.int64 and tuple(out.shape) == (row_count,)
        sampled_codes = out
    codebook_head_kernel[(row_count,)](
        logits,
        logits.stride(0),
        temperature.float().contiguous(),
        top_k.long().contiguous(),
        top_p.float().contiguous(),
        sampler.step,
        sampled_codes,
        sampled_codes.stride(0),
        sampler.seed,
        stream_id,
        CODEBOOK_SIZE=codebook_size,
        BLOCK_WIDTH=triton.next_power_of_2(codebook_size),
        INDEX_BITS=index_bits,
        KEY_BITS=SCORE_KEY_BITS + index_bits,
        SELECTED=SELECTED_CANDIDATES,
        TAIL_WIDTH=TAIL_BLOCK_WIDTH,
        MINIMUM_TEMPERATURE=minimum_temperature,
        KEEP_TOP_P_CROSSING_TOKEN=keep_top_p_crossing_token,
        TOP_K_LIMIT=0 if top_k_limit is None else top_k_limit,
        INVALID_CODE=INVALID_SAMPLED_CODE,
        num_warps=SAMPLER_WARPS,
    )
    return sampled_codes


def sample_semantic_candidates(
    semantic_logits: torch.Tensor,
    candidate_token_ids: torch.Tensor,
    previous_main_tokens: torch.Tensor,
    temperature: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    semantic_begin_id: int,
    codebook_size: int,
    sampler: CodebookSampler,
    *,
    minimum_temperature: float,
    ras_temperature: float,
    ras_top_k: int,
    ras_top_p: float,
    main_tokens_out: torch.Tensor | None = None,
    codebook_zero_out: torch.Tensor | None = None,
    label_is_semantic_out: torch.Tensor | None = None,
    semantic_end_id: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Main tokens and codebook-0 codes, optionally written into strided int64
    columns; label_is_semantic_out, a bool row vector, then takes whether each main
    token lies in [semantic_begin_id, semantic_end_id]."""
    row_count = semantic_logits.shape[0]
    candidate_count = candidate_token_ids.shape[0]
    assert semantic_logits.stride(1) == 1 and previous_main_tokens.stride(1) == 1
    assert label_is_semantic_out is None or (
        semantic_end_id is not None
        and label_is_semantic_out.dtype == torch.bool
        and tuple(label_is_semantic_out.shape) == (row_count,)
        and label_is_semantic_out.is_contiguous()
    )
    index_bits = (candidate_count - 1).bit_length()
    main_tokens = (
        torch.empty(row_count, dtype=torch.int64, device=semantic_logits.device)
        if main_tokens_out is None
        else main_tokens_out
    )
    codebook_zero = (
        torch.empty_like(main_tokens)
        if codebook_zero_out is None
        else codebook_zero_out
    )
    for column in (main_tokens, codebook_zero):
        assert column.dtype == torch.int64 and tuple(column.shape) == (row_count,)
    semantic_kernel[(row_count,)](
        semantic_logits,
        semantic_logits.stride(0),
        candidate_token_ids.long().contiguous(),
        previous_main_tokens,
        previous_main_tokens.stride(0),
        temperature.float().contiguous(),
        top_k.long().contiguous(),
        top_p.float().contiguous(),
        sampler.step,
        main_tokens,
        main_tokens.stride(0),
        codebook_zero,
        codebook_zero.stride(0),
        main_tokens if label_is_semantic_out is None else label_is_semantic_out,
        sampler.seed,
        semantic_begin_id,
        semantic_begin_id if semantic_end_id is None else semantic_end_id,
        HAS_LABEL_OUTPUT=label_is_semantic_out is not None,
        CANDIDATE_COUNT=candidate_count,
        MAIN_WIDTH=main_block_width(candidate_count),
        TAIL_WIDTH=TAIL_BLOCK_WIDTH,
        INDEX_BITS=index_bits,
        KEY_BITS=SCORE_KEY_BITS + index_bits,
        SELECTED=SELECTED_CANDIDATES,
        CODEBOOK_SIZE=codebook_size,
        WINDOW_FRAMES=previous_main_tokens.shape[1],
        MINIMUM_TEMPERATURE=minimum_temperature,
        RAS_TEMPERATURE=ras_temperature,
        RAS_TOP_K=ras_top_k,
        RAS_TOP_P=ras_top_p,
        FIRST_STREAM=FIRST_DRAW_STREAM,
        RAS_STREAM=RAS_DRAW_STREAM,
        INVALID_CODE=INVALID_SAMPLED_CODE,
        num_warps=SAMPLER_WARPS,
    )
    return main_tokens, codebook_zero
