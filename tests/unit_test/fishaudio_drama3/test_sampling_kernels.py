# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from sglang_omni.models.fishaudio_drama3 import sampling_kernels
from sglang_omni.models.fishaudio_drama3.sampling import (
    EMPTY_RAS_SLOT,
    MINIMUM_TEMPERATURE,
    RAS_TEMPERATURE,
    RAS_TOP_K,
    RAS_TOP_P,
    RAS_WINDOW_FRAMES,
    sample_semantic_with_ras,
    sample_top_k_top_p,
)
from sglang_omni.models.fishaudio_drama3.sampling_kernels import (
    FIRST_CODEBOOK_HEAD_STREAM,
    FIRST_DRAW_STREAM,
    HAS_TRITON,
    RAS_DRAW_STREAM,
    SCORE_KEY_BITS,
    SELECTED_CANDIDATES,
    TAIL_BLOCK_WIDTH,
    VALIDATED_COMPUTE_CAPABILITIES,
    CodebookSampler,
    triton_sampling_unsupported_reason,
)

if HAS_TRITON:
    import triton
    import triton.language as tl

    from sglang_omni.models.fishaudio_drama3.sampling_kernels import (
        candidate_selection,
        exponential_noise,
        ordered_keys,
        race_above_threshold,
        race_selected,
        search_threshold,
        selected_candidates,
    )

    @triton.jit
    def ordered_keys_kernel(
        scores_pointer,
        is_candidate_pointer,
        keys_pointer,
        WIDTH: tl.constexpr,
        INDEX_BITS: tl.constexpr,
    ):
        columns = tl.arange(0, WIDTH)
        scores = tl.load(scores_pointer + columns)
        is_candidate = tl.load(is_candidate_pointer + columns).to(tl.int1)
        keys = ordered_keys(scores, columns, is_candidate, INDEX_BITS)
        tl.store(keys_pointer + columns, keys)

    @triton.jit
    def noise_kernel(
        seed,
        step_pointer,
        stream_id,
        noise_pointer,
        WIDTH: tl.constexpr,
        BLOCK_WIDTH: tl.constexpr,
    ):
        row = tl.program_id(0)
        columns = tl.arange(0, BLOCK_WIDTH)
        tl.store(
            noise_pointer + row * WIDTH + columns,
            exponential_noise(seed, tl.load(step_pointer), row, stream_id, columns),
            mask=columns < WIDTH,
        )

    @triton.jit
    def kept_probabilities_kernel(
        logits_pointer,
        temperature_pointer,
        top_k_pointer,
        top_p_pointer,
        step_pointer,
        seed,
        stream_id,
        force_search,
        kept_probabilities_pointer,
        sampled_codes_pointer,
        CODEBOOK_SIZE: tl.constexpr,
        BLOCK_WIDTH: tl.constexpr,
        INDEX_BITS: tl.constexpr,
        KEY_BITS: tl.constexpr,
        SEARCH_ROUNDS: tl.constexpr,
        SELECTED: tl.constexpr,
        TAIL_WIDTH: tl.constexpr,
        MINIMUM_TEMPERATURE: tl.constexpr,
    ):
        row = tl.program_id(0)
        columns = tl.arange(0, BLOCK_WIDTH)
        is_column = columns < CODEBOOK_SIZE
        logits = tl.load(
            logits_pointer + row * CODEBOOK_SIZE + columns, mask=is_column, other=0.0
        ).to(tl.float32)
        raw_temperature = tl.load(temperature_pointer + row)
        is_greedy = raw_temperature < MINIMUM_TEMPERATURE
        temperature = tl.where(is_greedy, tl.full([], 1.0, tl.float32), raw_temperature)
        top_k = tl.where(
            is_greedy, tl.full([], 1, tl.int64), tl.load(top_k_pointer + row)
        )
        top_p = tl.load(top_p_pointer + row)
        step = tl.load(step_pointer)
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
        selected_indices, selected_weights, is_kept, holds_kept_set = (
            selected_candidates(
                top_keys, row_maximum, weight_sum, top_k, top_p, INDEX_BITS
            )
        )
        uses_selected = holds_kept_set & (force_search == 0)
        if uses_selected:
            is_kept_column = (
                tl.sum(
                    (
                        (columns[:, None] == selected_indices[None, :])
                        & is_kept[None, :]
                    ).to(tl.int32),
                    axis=1,
                )
                > 0
            )
            sampled_code = race_selected(
                selected_indices, selected_weights, is_kept, seed, step, row, stream_id
            )
        else:
            threshold_key = search_threshold(
                main_keys,
                tl.math.div_rn(
                    main_weights, tl.broadcast_to(weight_sum, main_weights.shape)
                ),
                tail_keys,
                tl.math.div_rn(
                    tail_weights, tl.broadcast_to(weight_sum, tail_weights.shape)
                ),
                top_k,
                top_p,
                KEY_BITS,
                SEARCH_ROUNDS,
            )
            top_key = tl.max(top_keys, axis=0)
            is_kept_column = (main_keys > 0) & (
                (main_keys >= threshold_key) | (main_keys == top_key)
            )
            sampled_code = race_above_threshold(
                main_keys,
                main_weights,
                tail_keys,
                tail_weights,
                threshold_key,
                top_key,
                seed,
                step,
                row,
                stream_id,
                INDEX_BITS,
            )
        kept_weights = tl.where(is_kept_column, main_weights, 0.0)
        tl.store(
            kept_probabilities_pointer + row * CODEBOOK_SIZE + columns,
            kept_weights / tl.sum(kept_weights, axis=0),
            mask=is_column,
        )
        tl.store(sampled_codes_pointer + row, sampled_code.to(tl.int64))

else:
    pass

NEAR_CUT_PROBABILITY = 1e-5
NEAR_TIE_RELATIVE_RACE = 1e-6
MAXIMUM_FLAGGED_MISMATCH_FRACTION = 0.01
NEGLIGIBLE_TOTAL_VARIATION = 1e-4
SEED = 20261007
SYNTHETIC_VOCAB_SIZE = 6000
SYNTHETIC_SEMANTIC_BEGIN_ID = 1500
SYNTHETIC_EOS_TOKEN_ID = 7
UNLIMITED_TOP_K = 2**31 - 1


def require_triton_device() -> None:
    if not torch.cuda.is_available() or not HAS_TRITON:
        pytest.skip("needs a CUDA device with Triton")
    else:
        pass


def require_validated_gpu() -> None:
    require_triton_device()
    compute_capability = torch.cuda.get_device_capability()
    if compute_capability not in VALIDATED_COMPUTE_CAPABILITIES:
        pytest.skip(
            f"the Triton kernels are validated only on compute capabilities "
            f"{sorted(VALIDATED_COMPUTE_CAPABILITIES)}, this GPU is {compute_capability}"
        )
    else:
        pass


def sampler(step: int) -> CodebookSampler:
    return CodebookSampler(
        step=torch.tensor(step, dtype=torch.int64, device="cuda"), seed=SEED
    )


def kernel_noise(
    codebook_sampler: CodebookSampler, stream_id: int, rows: int, width: int
) -> torch.Tensor:
    noise = torch.empty(rows, width, dtype=torch.float32, device="cuda")
    noise_kernel[(rows,)](
        codebook_sampler.seed,
        codebook_sampler.step,
        stream_id,
        noise,
        WIDTH=width,
        BLOCK_WIDTH=triton.next_power_of_2(width),
    )
    return noise


@dataclass(frozen=True, kw_only=True)
class ReferenceDraws:
    tokens: torch.Tensor
    kept_probabilities: torch.Tensor
    is_near_cut: torch.Tensor
    is_near_tie: torch.Tensor


def reference_draws(
    logits: torch.Tensor,
    temperature: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    noise: torch.Tensor,
    *,
    keep_top_p_crossing_token: bool = False,
) -> ReferenceDraws:
    temperature_rows = temperature.float()
    is_greedy = temperature_rows < MINIMUM_TEMPERATURE
    effective_temperature = torch.where(is_greedy, 1.0, temperature_rows)
    effective_top_k = torch.where(is_greedy, 1, top_k)
    scores = logits.float() / effective_temperature.unsqueeze(-1)
    sanitized_scores = torch.where(torch.isnan(scores), float("-inf"), scores)
    sorted_scores, sorted_columns = torch.sort(
        sanitized_scores, dim=-1, descending=True, stable=True
    )
    row_maximum = sorted_scores[:, :1]
    is_pos_inf_row = torch.isposinf(row_maximum)
    is_neg_inf_row = torch.isneginf(row_maximum)
    is_nonfinite_row = is_pos_inf_row | is_neg_inf_row
    finite_delta = torch.where(is_nonfinite_row, 0.0, sorted_scores - row_maximum)
    sorted_weights = torch.where(
        is_pos_inf_row,
        torch.isposinf(sorted_scores).to(sorted_scores.dtype),
        torch.where(is_neg_inf_row, 1.0, torch.exp(finite_delta)),
    )
    cumulative_probabilities = torch.cumsum(
        sorted_weights / sorted_weights.sum(dim=-1, keepdim=True), dim=-1
    )
    ranks = torch.arange(scores.shape[-1], device=scores.device).unsqueeze(0)
    is_within_top_k = ranks < effective_top_k.unsqueeze(-1)
    is_dropped = cumulative_probabilities > top_p.float().unsqueeze(-1)
    if keep_top_p_crossing_token:
        is_dropped[:, 1:] = is_dropped[:, :-1].clone()
    else:
        pass
    is_dropped |= ~is_within_top_k
    is_dropped[:, 0] = False
    kept_weights = sorted_weights.masked_fill(is_dropped, 0.0)
    probabilities = kept_weights / kept_weights.sum(dim=-1, keepdim=True)
    race = torch.where(
        is_dropped, -1.0, probabilities / noise.gather(-1, sorted_columns)
    )
    top_two_races = race.topk(2, dim=-1).values
    return ReferenceDraws(
        tokens=sorted_columns.gather(-1, race.argmax(dim=-1, keepdim=True)).squeeze(-1),
        kept_probabilities=torch.zeros_like(probabilities).scatter(
            -1, sorted_columns, probabilities
        ),
        is_near_cut=(
            (
                (cumulative_probabilities - top_p.float().unsqueeze(-1)).abs()
                < NEAR_CUT_PROBABILITY
            )
            & is_within_top_k
        ).any(dim=-1),
        is_near_tie=(top_two_races[:, 0] - top_two_races[:, 1])
        <= NEAR_TIE_RELATIVE_RACE * top_two_races[:, 0],
    )


def mixed_parameters(
    rows: int, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    settings = [
        (1.0, 30, 0.9),
        (0.7, 8, 1.0),
        (1.3, 32, 0.95),
        (1.0, 1, 1.0),
        (0.0, 30, 0.9),
        (1.0, 200, 0.99),
        (1.0, UNLIMITED_TOP_K, 1.0),
        (0.9, 4096, 0.97),
    ]
    order = torch.randint(0, len(settings), (rows,), generator=generator).tolist()
    return (
        torch.tensor([settings[index][0] for index in order], device="cuda"),
        torch.tensor(
            [settings[index][1] for index in order], dtype=torch.int64, device="cuda"
        ),
        torch.tensor([settings[index][2] for index in order], device="cuda"),
    )


def head_logits(rows: int, width: int, generator: torch.Generator) -> torch.Tensor:
    sharpness = torch.rand(rows, 1, generator=generator) * 4.0
    return (
        (torch.randn(rows, width, generator=generator) * sharpness)
        .to(torch.bfloat16)
        .cuda()
    )


def mismatch_problems(
    is_mismatched: torch.Tensor, is_flagged: torch.Tensor
) -> list[str]:
    unexplained_rows = torch.nonzero(is_mismatched & ~is_flagged).flatten().tolist()
    flagged_mismatch_count = int((is_mismatched & is_flagged).sum())
    allowed_count = max(1, MAXIMUM_FLAGGED_MISMATCH_FRACTION * is_mismatched.numel())
    return [
        f"row {row} differs away from the cut and ties" for row in unexplained_rows
    ] + (
        []
        if flagged_mismatch_count <= allowed_count
        else [
            f"{flagged_mismatch_count} of {int(is_flagged.sum())} rows near the cut "
            f"or a tie differ"
        ]
    )


def draw_problems(sampled: torch.Tensor, reference: ReferenceDraws) -> list[str]:
    return mismatch_problems(
        sampled != reference.tokens, reference.is_near_cut | reference.is_near_tie
    )


@pytest.mark.accelerator
@pytest.mark.parametrize("width", [32, 64, 1024, 4096])
@pytest.mark.parametrize("rows", [1, 37, 200])
def test_head_kernel_draws_what_the_reference_draws_with_the_same_noise(
    width: int, rows: int
) -> None:
    require_validated_gpu()
    generator = torch.Generator().manual_seed(width * 1000 + rows)
    logits = head_logits(rows, width, generator)
    temperature, top_k, top_p = mixed_parameters(rows, generator)
    stream_id = FIRST_CODEBOOK_HEAD_STREAM + 3
    codebook_sampler = sampler(11)

    sampled = sample_top_k_top_p(
        logits, temperature, top_k, top_p, codebook_sampler, stream_id
    )

    reference = reference_draws(
        logits,
        temperature,
        top_k,
        top_p,
        kernel_noise(codebook_sampler, stream_id, rows, width),
    )
    problems = draw_problems(sampled, reference)
    assert not problems, problems


def semantic_inputs(
    rows: int, codebook_size: int, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    candidates = torch.cat(
        (
            torch.tensor([SYNTHETIC_EOS_TOKEN_ID]),
            torch.arange(
                SYNTHETIC_SEMANTIC_BEGIN_ID, SYNTHETIC_SEMANTIC_BEGIN_ID + codebook_size
            ),
        )
    ).cuda()
    sharpness = torch.rand(rows, 1, generator=generator) * 4.0
    logits = (
        torch.randn(rows, SYNTHETIC_VOCAB_SIZE, generator=generator) * sharpness
    ).to(torch.bfloat16)
    logits[:, :SYNTHETIC_EOS_TOKEN_ID] = 30.0
    return logits.float().cuda(), candidates


@pytest.mark.accelerator
@pytest.mark.parametrize("codebook_size", [64, 4096])
@pytest.mark.parametrize("rows", [1, 37, 200])
def test_semantic_kernel_draws_what_the_reference_draws_with_the_same_noise(
    codebook_size: int, rows: int
) -> None:
    require_validated_gpu()
    generator = torch.Generator().manual_seed(codebook_size * 1000 + rows)
    semantic_logits, candidates = semantic_inputs(rows, codebook_size, generator)
    temperature, top_k, top_p = mixed_parameters(rows, generator)
    candidate_logits = semantic_logits[:, candidates]
    codebook_sampler = sampler(5)
    candidate_count = candidates.shape[0]
    first_reference = reference_draws(
        candidate_logits,
        temperature,
        top_k,
        top_p,
        kernel_noise(codebook_sampler, FIRST_DRAW_STREAM, rows, candidate_count),
        keep_top_p_crossing_token=True,
    )
    ras_reference = reference_draws(
        candidate_logits,
        torch.full((rows,), RAS_TEMPERATURE, device="cuda"),
        torch.full((rows,), RAS_TOP_K, dtype=torch.int64, device="cuda"),
        torch.full((rows,), RAS_TOP_P, device="cuda"),
        kernel_noise(codebook_sampler, RAS_DRAW_STREAM, rows, candidate_count),
        keep_top_p_crossing_token=True,
    )
    first_tokens = candidates[first_reference.tokens]
    ras_tokens = candidates[ras_reference.tokens]
    windows = torch.randint(
        0, SYNTHETIC_VOCAB_SIZE, (rows, RAS_WINDOW_FRAMES), generator=generator
    ).cuda()
    is_repeat = torch.arange(rows, device="cuda") % 3 == 0
    windows[is_repeat, 5] = first_tokens[is_repeat]

    main_tokens, codebook_zero = sample_semantic_with_ras(
        semantic_logits,
        candidates,
        windows,
        temperature,
        top_k,
        top_p,
        SYNTHETIC_SEMANTIC_BEGIN_ID,
        codebook_size,
        codebook_sampler,
    )

    is_semantic = (first_tokens >= SYNTHETIC_SEMANTIC_BEGIN_ID) & (
        first_tokens < SYNTHETIC_SEMANTIC_BEGIN_ID + codebook_size
    )
    expected_tokens = torch.where(
        (windows == first_tokens.unsqueeze(-1)).any(dim=-1) & is_semantic,
        ras_tokens,
        first_tokens,
    )
    problems = mismatch_problems(
        main_tokens != expected_tokens,
        first_reference.is_near_cut
        | first_reference.is_near_tie
        | ras_reference.is_near_cut
        | ras_reference.is_near_tie,
    )
    assert not problems, problems
    assert torch.equal(
        codebook_zero,
        (main_tokens - SYNTHETIC_SEMANTIC_BEGIN_ID).clamp(0, codebook_size - 1),
    )


@pytest.mark.accelerator
@pytest.mark.parametrize("band_edge", ["inside", "start", "end"])
def test_semantic_kernel_keeps_repeated_eos_and_replaces_repeated_semantic(
    band_edge: str,
) -> None:
    require_validated_gpu()
    rows, codebook_size = 64, 64
    semantic_end_id = SYNTHETIC_SEMANTIC_BEGIN_ID + codebook_size - 1
    eos_token_id, repeated_semantic_token = {
        "inside": (SYNTHETIC_EOS_TOKEN_ID, SYNTHETIC_SEMANTIC_BEGIN_ID + 5),
        "start": (SYNTHETIC_SEMANTIC_BEGIN_ID - 1, SYNTHETIC_SEMANTIC_BEGIN_ID),
        "end": (semantic_end_id + 1, semantic_end_id),
    }[band_edge]
    semantic_token_ids = torch.arange(
        SYNTHETIC_SEMANTIC_BEGIN_ID, semantic_end_id + 1, device="cuda"
    )
    candidates = torch.tensor(
        sorted([eos_token_id, *semantic_token_ids.tolist()]), device="cuda"
    )
    is_eos_row = torch.arange(rows, device="cuda") % 2 == 0
    top_token_ids = torch.where(is_eos_row, eos_token_id, repeated_semantic_token)
    semantic_logits = torch.zeros(rows, SYNTHETIC_VOCAB_SIZE, device="cuda")
    semantic_logits[:, semantic_token_ids] = torch.linspace(
        0.0, 0.3, codebook_size, device="cuda"
    )
    semantic_logits[torch.arange(rows, device="cuda"), top_token_ids] = 1.0
    windows = torch.full(
        (rows, RAS_WINDOW_FRAMES), EMPTY_RAS_SLOT, dtype=torch.int64, device="cuda"
    )
    windows[:, 3] = eos_token_id
    windows[:, 9] = repeated_semantic_token
    codebook_sampler = sampler(9)
    ras_reference = reference_draws(
        semantic_logits[:, candidates],
        torch.full((rows,), RAS_TEMPERATURE, device="cuda"),
        torch.full((rows,), RAS_TOP_K, dtype=torch.int64, device="cuda"),
        torch.full((rows,), RAS_TOP_P, device="cuda"),
        kernel_noise(codebook_sampler, RAS_DRAW_STREAM, rows, candidates.shape[0]),
        keep_top_p_crossing_token=True,
    )
    ras_tokens = candidates[ras_reference.tokens]

    main_tokens, codebook_zero = sample_semantic_with_ras(
        semantic_logits,
        candidates,
        windows,
        torch.ones(rows, device="cuda"),
        torch.ones(rows, dtype=torch.int64, device="cuda"),
        torch.ones(rows, device="cuda"),
        SYNTHETIC_SEMANTIC_BEGIN_ID,
        codebook_size,
        codebook_sampler,
    )

    assert not bool((ras_reference.is_near_cut | ras_reference.is_near_tie).any())
    assert torch.equal(main_tokens, torch.where(is_eos_row, top_token_ids, ras_tokens))
    assert bool((ras_tokens[is_eos_row] != eos_token_id).any())
    assert bool((ras_tokens[~is_eos_row] != repeated_semantic_token).any())
    assert torch.equal(
        codebook_zero,
        (main_tokens - SYNTHETIC_SEMANTIC_BEGIN_ID).clamp(0, codebook_size - 1),
    )


def kept_probabilities(
    logits: torch.Tensor,
    temperature: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    codebook_sampler: CodebookSampler,
    stream_id: int,
    force_search: bool,
    search_rounds_short_by: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, width = logits.shape
    index_bits = (width - 1).bit_length()
    probabilities = torch.empty(rows, width, dtype=torch.float32, device="cuda")
    sampled_codes = torch.empty(rows, dtype=torch.int64, device="cuda")
    kept_probabilities_kernel[(rows,)](
        logits.contiguous(),
        temperature.float(),
        top_k.long(),
        top_p.float(),
        codebook_sampler.step,
        codebook_sampler.seed,
        stream_id,
        int(force_search),
        probabilities,
        sampled_codes,
        CODEBOOK_SIZE=width,
        BLOCK_WIDTH=triton.next_power_of_2(width),
        INDEX_BITS=index_bits,
        KEY_BITS=SCORE_KEY_BITS + index_bits,
        SEARCH_ROUNDS=SCORE_KEY_BITS + index_bits - search_rounds_short_by,
        SELECTED=SELECTED_CANDIDATES,
        TAIL_WIDTH=TAIL_BLOCK_WIDTH,
        MINIMUM_TEMPERATURE=MINIMUM_TEMPERATURE,
        num_warps=8,
    )
    return probabilities, sampled_codes


@pytest.mark.accelerator
@pytest.mark.parametrize("force_search", [False, True])
def test_kept_probabilities_follow_the_rule_on_both_branches(
    force_search: bool,
) -> None:
    require_validated_gpu()
    rows, width = 300, 1024
    generator = torch.Generator().manual_seed(3)
    logits = head_logits(rows, width, generator)
    temperature, top_k, top_p = mixed_parameters(rows, generator)
    codebook_sampler = sampler(2)
    stream_id = FIRST_CODEBOOK_HEAD_STREAM

    probabilities, sampled_codes = kept_probabilities(
        logits, temperature, top_k, top_p, codebook_sampler, stream_id, force_search, 0
    )

    reference = reference_draws(
        logits,
        temperature,
        top_k,
        top_p,
        kernel_noise(codebook_sampler, stream_id, rows, width),
    )
    is_away_from_cut = ~reference.is_near_cut
    has_same_kept_set = ((probabilities > 0) == (reference.kept_probabilities > 0)).all(
        dim=-1
    )
    assert bool(has_same_kept_set[is_away_from_cut].all())
    torch.testing.assert_close(
        probabilities[is_away_from_cut],
        reference.kept_probabilities[is_away_from_cut].float(),
        rtol=1e-5,
        atol=1e-7,
    )
    total_variation = 0.5 * (
        (probabilities - reference.kept_probabilities.float()).abs().sum(dim=-1)
    )
    problems = mismatch_problems(
        total_variation > NEGLIGIBLE_TOTAL_VARIATION, reference.is_near_cut
    )
    assert not problems, problems
    production_codes = sample_top_k_top_p(
        logits, temperature, top_k, top_p, codebook_sampler, stream_id
    )
    problems = mismatch_problems(
        sampled_codes != production_codes, reference.is_near_cut | reference.is_near_tie
    )
    assert not problems, problems


@pytest.mark.accelerator
def test_tied_and_signed_zero_scores_split_by_column() -> None:
    require_validated_gpu()
    logits = torch.full((2, 64), -3.0, dtype=torch.float32)
    logits[0, :40] = 0.0
    logits[0, 1::2] = -0.0
    logits[0, 40:] = -0.5
    logits[1, :40] = 2.0
    logits = logits.to(torch.bfloat16).cuda()
    parameters = (
        torch.ones(2, device="cuda"),
        torch.full((2,), 33, dtype=torch.int64, device="cuda"),
        torch.ones(2, device="cuda"),
    )
    codebook_sampler = sampler(0)

    probabilities, _ = kept_probabilities(
        logits, *parameters, codebook_sampler, FIRST_CODEBOOK_HEAD_STREAM, True, 0
    )
    reference = reference_draws(
        logits,
        *parameters,
        kernel_noise(codebook_sampler, FIRST_CODEBOOK_HEAD_STREAM, 2, 64),
    )

    for row in range(2):
        assert torch.nonzero(probabilities[row] > 0).flatten().tolist() == list(
            range(33)
        )
        assert torch.equal(
            probabilities[row] > 0, reference.kept_probabilities[row] > 0
        )


@pytest.mark.accelerator
@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_rows_stay_in_range_and_leave_other_rows_alone(
    bad_value: float,
) -> None:
    require_validated_gpu()
    rows, width = 16, 4096
    generator = torch.Generator().manual_seed(9)
    logits = head_logits(rows, width, generator)
    temperature, top_k, top_p = mixed_parameters(rows, generator)
    codebook_sampler = sampler(4)
    clean = sample_top_k_top_p(logits, temperature, top_k, top_p, codebook_sampler, 2)
    bad_logits = logits.clone()
    bad_logits[3, ::7] = bad_value
    bad_logits[11] = bad_value

    sampled = sample_top_k_top_p(
        bad_logits, temperature, top_k, top_p, codebook_sampler, 2
    )

    assert bool(((sampled >= 0) & (sampled < width)).all())
    other_rows = torch.ones(rows, dtype=torch.bool, device="cuda")
    other_rows[[3, 11]] = False
    assert torch.equal(sampled[other_rows], clean[other_rows])


@pytest.mark.accelerator
def test_graph_replays_read_the_step_and_parameters_at_replay() -> None:
    require_validated_gpu()
    rows, width, codebook_size = 64, 4096, 4096
    generator = torch.Generator().manual_seed(17)
    logits = head_logits(rows, width, generator)
    semantic_logits, candidates = semantic_inputs(rows, codebook_size, generator)
    windows = torch.full(
        (rows, RAS_WINDOW_FRAMES), -1, dtype=torch.int64, device="cuda"
    )
    temperature, top_k, top_p = (
        tensor.clone() for tensor in mixed_parameters(rows, generator)
    )
    codebook_sampler = sampler(0)

    def step() -> tuple[torch.Tensor, torch.Tensor]:
        codebook_sampler.step.add_(1)
        main_tokens, _ = sample_semantic_with_ras(
            semantic_logits,
            candidates,
            windows,
            temperature,
            top_k,
            top_p,
            SYNTHETIC_SEMANTIC_BEGIN_ID,
            codebook_size,
            codebook_sampler,
        )
        return main_tokens, sample_top_k_top_p(
            logits,
            temperature,
            top_k,
            top_p,
            codebook_sampler,
            FIRST_CODEBOOK_HEAD_STREAM,
        )

    side_stream = torch.cuda.Stream()
    side_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side_stream):
        step()
    torch.cuda.current_stream().wait_stream(side_stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replayed_main_tokens, replayed_codes = step()
    for replay_index in range(4):
        replay_step = 10 * replay_index
        codebook_sampler.step.fill_(replay_step)
        new_temperature, new_top_k, new_top_p = mixed_parameters(rows, generator)
        temperature.copy_(new_temperature)
        top_k.copy_(new_top_k)
        top_p.copy_(new_top_p)

        graph.replay()

        replay_main_tokens = replayed_main_tokens.clone()
        replay_codes = replayed_codes.clone()
        assert int(codebook_sampler.step) == replay_step + 1
        codebook_sampler.step.fill_(replay_step)
        eager_main_tokens, eager_codes = step()
        assert torch.equal(replay_main_tokens, eager_main_tokens)
        assert torch.equal(replay_codes, eager_codes)
        codebook_sampler.step.fill_(replay_step + 1)
        reference = reference_draws(
            logits,
            temperature,
            top_k,
            top_p,
            kernel_noise(codebook_sampler, FIRST_CODEBOOK_HEAD_STREAM, rows, width),
        )
        problems = draw_problems(replay_codes, reference)
        assert not problems, problems


@pytest.mark.accelerator
def test_streams_and_steps_draw_independent_noise() -> None:
    require_validated_gpu()
    rows, width = 4096, 64
    pair_count = rows // 2
    logits = torch.zeros(rows, width, dtype=torch.bfloat16, device="cuda")
    parameters = (
        torch.ones(rows, device="cuda"),
        torch.full((rows,), width, dtype=torch.int64, device="cuda"),
        torch.ones(rows, device="cuda"),
    )
    collision_probability = 1.0 / width

    def collisions(first: torch.Tensor, second: torch.Tensor) -> int:
        return int((first == second).sum())

    head_codes = [
        sample_top_k_top_p(
            logits, *parameters, sampler(step), FIRST_CODEBOOK_HEAD_STREAM + head
        )
        for step, head in ((1, 0), (1, 1), (2, 0), (3, 0))
    ]
    same_stream_and_step = sample_top_k_top_p(
        logits, *parameters, sampler(1), FIRST_CODEBOOK_HEAD_STREAM
    )

    assert torch.equal(same_stream_and_step, head_codes[0])
    expected = rows * collision_probability
    tolerance = 5 * (rows * collision_probability * (1 - collision_probability)) ** 0.5
    for first, second in ((0, 1), (0, 2), (2, 3)):
        assert abs(collisions(head_codes[first], head_codes[second]) - expected) <= (
            tolerance
        ), (first, second)
    row_pairs = collisions(head_codes[0][:pair_count], head_codes[0][pair_count:])
    assert (
        abs(row_pairs - pair_count * collision_probability)
        <= 5 * (pair_count * collision_probability * (1 - collision_probability)) ** 0.5
    )
    for codes in head_codes:
        frequencies = torch.bincount(codes, minlength=width).double() / rows
        assert (
            float((frequencies - collision_probability).abs().max())
            < 6 * (collision_probability / rows) ** 0.5
        )


def test_unsupported_devices_and_widths_keep_the_pytorch_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert triton_sampling_unsupported_reason(torch.device("cpu"), 4096, 4097)
    if HAS_TRITON and torch.cuda.is_available():
        cuda = torch.device("cuda")
        with monkeypatch.context() as validated_gpu:
            validated_gpu.setattr(
                torch.cuda,
                "get_device_capability",
                lambda device=None: sorted(VALIDATED_COMPUTE_CAPABILITIES)[0],
            )
            assert triton_sampling_unsupported_reason(cuda, 4096, 4097) is None
            assert triton_sampling_unsupported_reason(cuda, 64, 65) is None
            assert triton_sampling_unsupported_reason(cuda, 16, 17)
            assert triton_sampling_unsupported_reason(cuda, 8192, 8193)
            assert triton_sampling_unsupported_reason(cuda, 4096, 4096 + 40)
    else:
        pass


@pytest.mark.accelerator
def test_this_gpu_takes_the_triton_kernels_only_if_validated() -> None:
    require_triton_device()
    major, minor = torch.cuda.get_device_capability()

    reason = triton_sampling_unsupported_reason(torch.device("cuda"), 4096, 4097)

    if (major, minor) in VALIDATED_COMPUTE_CAPABILITIES:
        assert reason is None
    else:
        assert reason == f"untested GPU sm_{major}{minor}"


def patch_cuda_platform(
    monkeypatch: pytest.MonkeyPatch, compute_capability: tuple[int, int]
) -> None:
    monkeypatch.setattr(sampling_kernels, "HAS_TRITON", True)
    monkeypatch.setattr(
        sampling_kernels, "current_platform", SimpleNamespace(is_cuda=lambda: True)
    )
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda device=None: compute_capability
    )


@pytest.mark.parametrize(
    ("codebook_size", "candidate_count"), [(32, 4097), (4096, 32), (32, 32)]
)
def test_rows_of_32_columns_take_the_triton_kernels(
    monkeypatch: pytest.MonkeyPatch, codebook_size: int, candidate_count: int
) -> None:
    patch_cuda_platform(monkeypatch, (9, 0))
    cuda = torch.device("cuda")

    assert triton_sampling_unsupported_reason(cuda, codebook_size, candidate_count) is (
        None
    )
    assert triton_sampling_unsupported_reason(cuda, 33, 33) is None


@pytest.mark.parametrize("candidate_count", [0, -1, -64])
def test_non_positive_candidate_count_returns_an_unsupported_reason(
    monkeypatch: pytest.MonkeyPatch, candidate_count: int
) -> None:
    """Non-positive candidate counts return an unsupported reason rather than crashing
    in main_block_width or passing the width check."""
    assert triton_sampling_unsupported_reason(
        torch.device("cpu"), 4096, candidate_count
    )
    patch_cuda_platform(monkeypatch, (9, 0))

    reason = triton_sampling_unsupported_reason(
        torch.device("cuda"), 4096, candidate_count
    )

    assert reason is not None and "do not fit" in reason


@pytest.mark.parametrize("compute_capability", [(9, 0), (12, 0)])
def test_validated_compute_capabilities_take_the_triton_kernels(
    monkeypatch: pytest.MonkeyPatch,
    compute_capability: tuple[int, int],
) -> None:
    patch_cuda_platform(monkeypatch, compute_capability)

    assert triton_sampling_unsupported_reason(torch.device("cuda"), 4096, 4097) is None


@pytest.mark.parametrize(
    ("compute_capability", "expected_reason"),
    [((8, 6), "untested GPU sm_86")],
)
def test_other_compute_capabilities_keep_the_pytorch_path(
    monkeypatch: pytest.MonkeyPatch,
    compute_capability: tuple[int, int],
    expected_reason: str,
) -> None:
    patch_cuda_platform(monkeypatch, compute_capability)

    reason = triton_sampling_unsupported_reason(torch.device("cuda"), 4096, 4097)

    assert reason == expected_reason


def tied_columns(width: int) -> list[list[int]]:
    return [[0, 1], [width - 2, width - 1], [5, 17], list(range(width))]


@pytest.mark.accelerator
@pytest.mark.parametrize("width", [32, 33, 64, 4096])
def test_head_kernel_breaks_top_k_one_ties_like_the_pytorch_sampler(
    width: int,
) -> None:
    require_validated_gpu()
    rows = tied_columns(width)
    logits = torch.zeros(len(rows), width, device="cuda")
    for row, columns in enumerate(rows):
        logits[row, columns] = 1.0
    parameters = (
        torch.ones(len(rows), device="cuda"),
        torch.ones(len(rows), dtype=torch.int64, device="cuda"),
        torch.ones(len(rows), device="cuda"),
    )

    sampled = sample_top_k_top_p(
        logits, *parameters, sampler(0), FIRST_CODEBOOK_HEAD_STREAM
    )

    assert torch.equal(
        sampled,
        sample_top_k_top_p(logits, *parameters, None, FIRST_CODEBOOK_HEAD_STREAM),
    )


@pytest.mark.accelerator
@pytest.mark.parametrize("candidate_count", [32, 33, 4097])
def test_semantic_kernel_breaks_top_k_one_ties_like_the_pytorch_sampler(
    candidate_count: int,
) -> None:
    require_validated_gpu()
    codebook_size = candidate_count - 1
    candidates = torch.cat(
        (
            torch.tensor([SYNTHETIC_EOS_TOKEN_ID]),
            torch.arange(
                SYNTHETIC_SEMANTIC_BEGIN_ID, SYNTHETIC_SEMANTIC_BEGIN_ID + codebook_size
            ),
        )
    ).cuda()
    rows = tied_columns(candidate_count)
    semantic_logits = torch.zeros(len(rows), SYNTHETIC_VOCAB_SIZE, device="cuda")
    for row, columns in enumerate(rows):
        semantic_logits[row, candidates[columns]] = 1.0
    windows = torch.full((len(rows), RAS_WINDOW_FRAMES), EMPTY_RAS_SLOT, device="cuda")
    parameters = (
        torch.ones(len(rows), device="cuda"),
        torch.ones(len(rows), dtype=torch.int64, device="cuda"),
        torch.ones(len(rows), device="cuda"),
    )

    sampled = sample_semantic_with_ras(
        semantic_logits,
        candidates,
        windows,
        *parameters,
        SYNTHETIC_SEMANTIC_BEGIN_ID,
        codebook_size,
        sampler(0),
    )
    expected = sample_semantic_with_ras(
        semantic_logits,
        candidates,
        windows,
        *parameters,
        SYNTHETIC_SEMANTIC_BEGIN_ID,
        codebook_size,
        None,
    )

    assert torch.equal(sampled[0], expected[0])
    assert torch.equal(sampled[1], expected[1])


@pytest.mark.accelerator
@pytest.mark.parametrize("temperature", [0.0, 0.5 * MINIMUM_TEMPERATURE])
@pytest.mark.parametrize("width", [32, 64, 4096])
def test_head_kernel_treats_below_minimum_temperature_as_greedy(
    temperature: float, width: int
) -> None:
    """Direct Triton codebook head calls below MINIMUM_TEMPERATURE take greedy argmax
    even on tied, close, or overflow-prone logits with wide top_k."""
    require_validated_gpu()
    rows_per_pattern = 32
    tied = torch.zeros(rows_per_pattern, width, dtype=torch.float32, device="cuda")
    tied[:, [5, 17, width - 1]] = 2.0
    close = torch.full(
        (rows_per_pattern, width), -1.0, dtype=torch.float32, device="cuda"
    )
    close[:, 5] = 1.0
    close[:, 17] = 1.0 - 1e-6
    overflow_prone = torch.zeros(
        rows_per_pattern, width, dtype=torch.float32, device="cuda"
    )
    overflow_prone[:, 5] = 1e35
    overflow_prone[:, 2] = 1e34
    logits = torch.cat((tied, close, overflow_prone), dim=0)
    row_count = logits.shape[0]
    parameters = (
        torch.full((row_count,), temperature, dtype=torch.float32, device="cuda"),
        torch.full((row_count,), width, dtype=torch.int64, device="cuda"),
        torch.ones(row_count, dtype=torch.float32, device="cuda"),
    )

    sampled = sample_top_k_top_p(
        logits, *parameters, sampler(7), FIRST_CODEBOOK_HEAD_STREAM
    )
    pytorch_sampled = sample_top_k_top_p(
        logits, *parameters, None, FIRST_CODEBOOK_HEAD_STREAM
    )

    assert set(sampled.tolist()) == {5}
    assert torch.equal(sampled, pytorch_sampled)


@pytest.mark.accelerator
@pytest.mark.parametrize("temperature", [0.0, 0.5 * MINIMUM_TEMPERATURE])
def test_semantic_kernel_treats_below_minimum_temperature_as_greedy(
    temperature: float,
) -> None:
    """Direct Triton semantic kernel calls below MINIMUM_TEMPERATURE force greedy
    first draws on tied and close logits."""
    require_validated_gpu()
    codebook_size = 4096
    candidates = torch.cat(
        (
            torch.tensor([SYNTHETIC_EOS_TOKEN_ID]),
            torch.arange(
                SYNTHETIC_SEMANTIC_BEGIN_ID, SYNTHETIC_SEMANTIC_BEGIN_ID + codebook_size
            ),
        )
    ).cuda()
    rows_per_pattern = 32
    tied = torch.full(
        (rows_per_pattern, SYNTHETIC_VOCAB_SIZE),
        -5.0,
        dtype=torch.float32,
        device="cuda",
    )
    tied[:, candidates[[5, 17, 4096]]] = 2.0
    close = torch.full(
        (rows_per_pattern, SYNTHETIC_VOCAB_SIZE),
        -5.0,
        dtype=torch.float32,
        device="cuda",
    )
    close[:, candidates[5]] = 1.0
    close[:, candidates[17]] = 1.0 - 1e-6
    semantic_logits = torch.cat((tied, close), dim=0)
    row_count = semantic_logits.shape[0]
    windows = torch.full(
        (row_count, RAS_WINDOW_FRAMES), EMPTY_RAS_SLOT, dtype=torch.int64, device="cuda"
    )
    parameters = (
        torch.full((row_count,), temperature, dtype=torch.float32, device="cuda"),
        torch.full((row_count,), candidates.shape[0], dtype=torch.int64, device="cuda"),
        torch.ones(row_count, dtype=torch.float32, device="cuda"),
    )

    main_tokens, codebook_zero = sample_semantic_with_ras(
        semantic_logits,
        candidates,
        windows,
        *parameters,
        SYNTHETIC_SEMANTIC_BEGIN_ID,
        codebook_size,
        sampler(13),
    )
    expected_tokens, expected_codebook_zero = sample_semantic_with_ras(
        semantic_logits,
        candidates,
        windows,
        *parameters,
        SYNTHETIC_SEMANTIC_BEGIN_ID,
        codebook_size,
        None,
    )

    assert set(main_tokens.tolist()) == {int(candidates[5])}
    assert torch.equal(main_tokens, expected_tokens)
    assert torch.equal(codebook_zero, expected_codebook_zero)


@pytest.mark.accelerator
def test_ordered_keys_ranks_pos_inf_above_finite_and_nan_with_neg_inf() -> None:
    """Both positive and negative NaN bit patterns map to -inf in ordered_keys and
    never outrank +inf or finite scores."""
    require_validated_gpu()
    pos_qnan = torch.tensor([0x7FC00000], dtype=torch.uint32).view(torch.float32).item()
    neg_qnan = torch.tensor([0xFFC00000], dtype=torch.uint32).view(torch.float32).item()
    scores = torch.tensor(
        [
            float("inf"),
            5.0,
            0.0,
            -0.0,
            -5.0,
            float("-inf"),
            pos_qnan,
            neg_qnan,
            float("inf"),
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ],
        dtype=torch.float32,
        device="cuda",
    )
    is_candidate = torch.tensor(
        [True] * 8 + [False] * 8, dtype=torch.bool, device="cuda"
    )
    keys = torch.empty(16, dtype=torch.int64, device="cuda")

    ordered_keys_kernel[(1,)](scores, is_candidate, keys, WIDTH=16, INDEX_BITS=4)

    key_list = keys.tolist()
    assert key_list[0] > key_list[1] > key_list[2] > key_list[3] > key_list[4]
    assert key_list[4] > key_list[5] > key_list[6] > key_list[7] > 0
    assert key_list[8:] == [0] * 8


@pytest.mark.accelerator
@pytest.mark.parametrize("force_search", [False, True])
@pytest.mark.parametrize("width", [64, 4096])
def test_nonfinite_rows_match_reference_and_pytorch_on_both_branches(
    force_search: bool, width: int
) -> None:
    """+inf, NaN, and all -inf rows produce finite weights and valid race scores on
    both the selected and threshold-search branches, matching reference_draws and the
    PyTorch fallback."""
    require_validated_gpu()
    pos_qnan = torch.tensor([0x7FC00000], dtype=torch.uint32).view(torch.float32).item()
    neg_qnan = torch.tensor([0xFFC00000], dtype=torch.uint32).view(torch.float32).item()
    generator = torch.Generator().manual_seed(width + int(force_search))
    base = torch.randn(12, width, generator=generator, dtype=torch.float32) * 0.5
    logits = base.cuda()
    temperature = torch.ones(12, dtype=torch.float32, device="cuda")
    top_k = torch.full((12,), width, dtype=torch.int64, device="cuda")
    top_p = torch.ones(12, dtype=torch.float32, device="cuda")

    # Row 0: +qNaN at col 0, single +inf at col 7; must select col 7 even with wide top_k.
    logits[0, 0] = pos_qnan
    logits[0, 7] = float("inf")
    # Row 1: -qNaN at col 0, two +inf with top_k=1; must select lowest-index +inf (13).
    logits[1, 0] = neg_qnan
    logits[1, [13, 40]] = float("inf")
    top_k[1] = 1
    # Row 2: multiple +inf + NaN; only +inf columns carry probability mass.
    logits[2, 0] = pos_qnan
    logits[2, [3, 9, 21, 41]] = float("inf")
    # Row 3: 40 +inf columns (> SELECTED=32) with top_k=35 exercising threshold search.
    logits[3, 0] = pos_qnan
    logits[3, 5:45] = float("inf")
    top_k[3] = 35
    # Row 4: NaN at cols 0..2 with finite argmax at col 11 and top_k=1.
    logits[4, :3] = pos_qnan
    logits[4, 11] = 20.0
    top_k[4] = 1
    # Row 5: NaN at cols 0..1 with finite nucleus draw away from the cut.
    logits[5] = -20.0
    logits[5, 0] = pos_qnan
    logits[5, 1] = neg_qnan
    logits[5, 2:6] = torch.tensor([2.0, 1.5, 1.0, 0.5], device="cuda")
    top_k[5] = 10
    top_p[5] = 0.9
    # Row 6 & 7: all -inf and all NaN with top_k=1; must select col 0.
    logits[6] = float("-inf")
    top_k[6] = 1
    logits[7] = pos_qnan
    top_k[7] = 1
    # Row 8 & 9: all -inf (top_k=5) and all NaN (top_k=40, > SELECTED=32).
    logits[8] = float("-inf")
    top_k[8] = 5
    logits[9] = neg_qnan
    top_k[9] = 40
    # Row 10: single +inf at col 7 with top_k=1, top_p=0.5 (never dropped).
    logits[10, 7] = float("inf")
    top_k[10] = 1
    top_p[10] = 0.5
    # Row 11: finite logits overflowing to +inf when divided by MINIMUM_TEMPERATURE.
    logits[11] = 0.0
    logits[11, [4, 20]] = 1e35
    temperature[11] = MINIMUM_TEMPERATURE
    top_k[11] = 1

    codebook_sampler = sampler(19)
    stream_id = FIRST_CODEBOOK_HEAD_STREAM
    probabilities, branch_codes = kept_probabilities(
        logits, temperature, top_k, top_p, codebook_sampler, stream_id, force_search, 0
    )
    production_codes = sample_top_k_top_p(
        logits, temperature, top_k, top_p, codebook_sampler, stream_id
    )
    pytorch_codes = sample_top_k_top_p(
        logits, temperature, top_k, top_p, None, stream_id
    )
    reference = reference_draws(
        logits,
        temperature,
        top_k,
        top_p,
        kernel_noise(codebook_sampler, stream_id, 12, width),
    )

    assert bool(torch.isfinite(probabilities).all())
    assert bool(((probabilities > 0) == (reference.kept_probabilities > 0)).all())
    torch.testing.assert_close(
        probabilities, reference.kept_probabilities.float(), rtol=1e-5, atol=1e-6
    )
    assert torch.equal(branch_codes, reference.tokens)
    assert torch.equal(production_codes, reference.tokens)
    deterministic_rows = [0, 1, 4, 6, 7, 10, 11]
    assert torch.equal(
        production_codes[deterministic_rows], pytorch_codes[deterministic_rows]
    )
    assert production_codes[deterministic_rows].tolist() == [7, 13, 11, 0, 0, 7, 4]


@pytest.mark.accelerator
def test_semantic_kernel_nonfinite_main_and_tail_rows_match_reference() -> None:
    """Nonfinite logits in both the main block and the tail block (index 4096) of the
    semantic kernel match reference_draws and the PyTorch fallback."""
    require_validated_gpu()
    codebook_size = 4096
    candidates = torch.cat(
        (
            torch.tensor([SYNTHETIC_EOS_TOKEN_ID]),
            torch.arange(
                SYNTHETIC_SEMANTIC_BEGIN_ID, SYNTHETIC_SEMANTIC_BEGIN_ID + codebook_size
            ),
        )
    ).cuda()
    candidate_count = candidates.shape[0]
    row_count = 6
    semantic_logits = torch.zeros(
        row_count, SYNTHETIC_VOCAB_SIZE, dtype=torch.float32, device="cuda"
    )
    temperature = torch.ones(row_count, dtype=torch.float32, device="cuda")
    top_k = torch.full((row_count,), candidate_count, dtype=torch.int64, device="cuda")
    top_p = torch.ones(row_count, dtype=torch.float32, device="cuda")

    # Row 0: NaN at candidate 0, +inf in the tail block (candidate 4096).
    semantic_logits[0, candidates[0]] = float("nan")
    semantic_logits[0, candidates[4096]] = float("inf")
    # Row 1: +inf in both main (candidate 5) and tail (candidate 4096), NaN at 0.
    semantic_logits[1, candidates[0]] = float("nan")
    semantic_logits[1, candidates[[5, 4096]]] = float("inf")
    # Row 2: +inf in main (5) and tail (4096) with top_k=1 -> candidate 5.
    semantic_logits[2, candidates[[5, 4096]]] = float("inf")
    top_k[2] = 1
    # Row 3: all -inf with top_k=1 -> candidate 0 (EOS).
    semantic_logits[3, candidates] = float("-inf")
    top_k[3] = 1
    # Row 4: all NaN with top_k=1 -> candidate 0 (EOS).
    semantic_logits[4, candidates] = float("nan")
    top_k[4] = 1
    # Row 5: NaN at candidate 0, finite peak in tail (candidate 4096) with top_k=1.
    semantic_logits[5, candidates[0]] = float("nan")
    semantic_logits[5, candidates[4096]] = 15.0
    top_k[5] = 1

    windows = torch.full(
        (row_count, RAS_WINDOW_FRAMES), EMPTY_RAS_SLOT, dtype=torch.int64, device="cuda"
    )
    codebook_sampler = sampler(23)
    main_tokens, codebook_zero = sample_semantic_with_ras(
        semantic_logits,
        candidates,
        windows,
        temperature,
        top_k,
        top_p,
        SYNTHETIC_SEMANTIC_BEGIN_ID,
        codebook_size,
        codebook_sampler,
    )
    pytorch_tokens, pytorch_codebook_zero = sample_semantic_with_ras(
        semantic_logits,
        candidates,
        windows,
        temperature,
        top_k,
        top_p,
        SYNTHETIC_SEMANTIC_BEGIN_ID,
        codebook_size,
        None,
    )
    first_reference = reference_draws(
        semantic_logits[:, candidates],
        temperature,
        top_k,
        top_p,
        kernel_noise(codebook_sampler, FIRST_DRAW_STREAM, row_count, candidate_count),
        keep_top_p_crossing_token=True,
    )

    assert torch.equal(main_tokens, candidates[first_reference.tokens])
    deterministic_rows = [0, 2, 3, 4, 5]
    assert torch.equal(
        main_tokens[deterministic_rows], pytorch_tokens[deterministic_rows]
    )
    assert torch.equal(
        codebook_zero[deterministic_rows], pytorch_codebook_zero[deterministic_rows]
    )
    assert main_tokens[deterministic_rows].tolist() == [
        int(candidates[4096]),
        int(candidates[5]),
        int(candidates[0]),
        int(candidates[0]),
        int(candidates[4096]),
    ]
