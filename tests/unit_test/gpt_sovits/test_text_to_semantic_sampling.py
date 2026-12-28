# SPDX-License-Identifier: Apache-2.0
"""The text-to-semantic draw distribution: repetition penalty, top-p, temperature and top-k, in that order."""

from __future__ import annotations

import pytest
import torch
from sglang.srt.layers.sampler import multinomial_with_seed

from sglang_omni.models.gpt_sovits.model_runner import (
    MIN_TOP_K_WIDTH,
    REPETITION_PENALTY_ROW,
    SAMPLER_WARMUP_REQUEST_COUNTS,
    SAMPLER_WARMUP_TOP_K,
    SAMPLING_KNOB_ROWS,
    TEMPERATURE_ROW,
    TOP_P_ROW,
    pool_row_semantic_probabilities,
    pool_row_sorted_semantic_probabilities,
    semantic_probabilities,
    sorted_semantic_probabilities,
)
from sglang_omni.models.gpt_sovits.top_k import draw_top_k

REQUIRES_CUDA = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the compiled sampler runs on CUDA"
)
# note (XXXXRT666): more pool rows than any batch below, so batches read scattered rows
POOL_ROW_COUNT = 33

# note (XXXXRT666): the last id of the four-id vocabularies below plays end-of-sequence
EOS_TOKEN_ID = 3
# note (XXXXRT666): repetition penalty, top-p and temperature, the draw-time sampling defaults
DEFAULT_KNOBS = (1.35, 1.0, 1.0)
SEMANTIC_VOCABULARY_SIZE = 1025
# note (XXXXRT666): logits of this scale and seed have a float32 running sum of sorted probabilities that passes 1 before the last id
WIDE_LOGIT_SCALE = 3.0
WIDE_LOGIT_SEED = 18


@pytest.mark.accelerator
@REQUIRES_CUDA
@pytest.mark.skipif(torch.version.hip is not None, reason="NVIDIA sampler graphs")
def test_top_k_moves_between_pool_slots_without_writing_the_shared_padding() -> None:
    """Include a tie wider than top-k, a forced EOS, mixed draws and two graph padding rows."""
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(WIDE_LOGIT_SEED)
    slots = torch.tensor([5, 1, 4, 0, 6, 6], device=device)
    eos = SEMANTIC_VOCABULARY_SIZE - 1
    logits = torch.randn(
        6, SEMANTIC_VOCABULARY_SIZE, generator=generator, device=device
    )
    logits[0, :30] = 6
    logits[1, eos] = 5
    logits[1, 0] = 4.99
    seen = torch.zeros((7, SEMANTIC_VOCABULARY_SIZE), dtype=torch.bool, device=device)
    seen[5, 1:6] = True
    knobs = torch.ones(3, 7, device=device)
    knobs[0] = 1.35
    knobs[2, 4] = 0.25
    top_ks = torch.tensor([1, 2, 4, 8, 16, 15, 1], device=device)
    seeds = torch.tensor([13, 42, 0, 0, 0, 2**63 - 1, 0], device=device)
    seeded = torch.tensor([True, False, True, True, False, True, False], device=device)
    steps = torch.arange(7, device=device)
    races = torch.empty_like(logits).exponential_(1, generator=generator)
    races[1, 0] = 1e-8
    expected_steps = steps.clone()
    expected_seen = seen.clone()
    output = torch.empty_like(slots)
    for active in (slots, slots.flip(0)):
        probabilities, greedy = pool_row_sorted_semantic_probabilities(
            logits, active, expected_seen, knobs, top_ks
        )
        sampled = multinomial_with_seed(
            probabilities.log(), seeds[active], expected_steps[active]
        ).view(-1)
        choices = torch.where(
            seeded[active], sampled, (probabilities / races).argmax(1)
        )
        expected = torch.where(greedy == eos, eos, choices)
        live = active != 6
        expected_seen[active[live], expected[live]] = True
        expected_steps[active[live]] += 1
        draw_top_k(
            logits,
            active,
            seen,
            knobs,
            top_ks,
            seeds,
            seeded,
            steps,
            races,
            output,
            eos,
        )
        assert torch.equal(output, expected)
        assert torch.equal(seen, expected_seen)
        assert torch.equal(steps, expected_steps)
    # Verify inline RNG mode matches seeded draws bit-for-bit and advances rng_counter.
    rng_counter = torch.tensor([12345], dtype=torch.int64, device=device)
    inline_seen = seen.clone()
    inline_steps = steps.clone()
    inline_out = torch.empty_like(slots)
    draw_top_k(
        logits,
        slots,
        inline_seen,
        knobs,
        top_ks,
        seeds,
        seeded,
        inline_steps,
        None,
        inline_out,
        eos,
        rng_counter=rng_counter,
    )
    assert rng_counter.item() == 12346
    ref_probs, ref_greedy = pool_row_sorted_semantic_probabilities(
        logits, slots, seen, knobs, top_ks
    )
    ref_seeded = multinomial_with_seed(
        ref_probs.log(), seeds[slots], steps[slots]
    ).view(-1)
    seeded_mask = seeded[slots]
    expected_seeded = torch.where(ref_greedy == eos, eos, ref_seeded)
    assert torch.equal(inline_out[seeded_mask], expected_seeded[seeded_mask])


@pytest.mark.accelerator
@REQUIRES_CUDA
@pytest.mark.skipif(torch.version.hip is not None, reason="NVIDIA sampler graphs")
def test_the_top_k_kernel_draws_any_top_p_and_top_k_like_the_sorted_sampler() -> None:
    """Rows with a top_p below 1 or a top_k past 16 sort the whole row and draw what the sorted sampler draws."""
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(WIDE_LOGIT_SEED)
    eos = SEMANTIC_VOCABULARY_SIZE - 1
    slots = torch.tensor([3, 0, 5, 1, 4, 2], device=device)
    pool_rows = slots.numel() + 1
    logits = WIDE_LOGIT_SCALE * torch.randn(
        slots.numel(), SEMANTIC_VOCABULARY_SIZE, generator=generator, device=device
    )
    seen = torch.zeros(
        (pool_rows, SEMANTIC_VOCABULARY_SIZE), dtype=torch.bool, device=device
    )
    seen[0, :40] = True
    knobs = torch.ones(SAMPLING_KNOB_ROWS, pool_rows, device=device)
    knobs[REPETITION_PENALTY_ROW] = 1.35
    knobs[TOP_P_ROW, :6] = torch.tensor([0.6, 0.9, 1.0, 0.8, 0.95, 1.0])
    knobs[TEMPERATURE_ROW, 2] = 0.7
    top_ks = torch.tensor([15, 1025, 40, 3, 200, 17, 1], device=device)
    seeds = torch.arange(pool_rows, device=device) * 7919
    seeded = torch.tensor([True, False, True, True, False, True, False], device=device)
    steps = torch.zeros(pool_rows, dtype=torch.int64, device=device)
    output = torch.empty_like(slots)
    for _ in range(32):
        races = torch.empty_like(logits).exponential_(1, generator=generator)
        probabilities, greedy = pool_row_sorted_semantic_probabilities(
            logits, slots, seen, knobs, top_ks
        )
        sampled = multinomial_with_seed(
            probabilities.log(), seeds[slots], steps[slots]
        ).view(-1)
        choices = torch.where(seeded[slots], sampled, (probabilities / races).argmax(1))
        expected = torch.where(greedy == eos, eos, choices)
        draw_top_k(
            logits,
            slots,
            seen.clone(),
            knobs,
            top_ks,
            seeds,
            seeded,
            steps,
            races,
            output,
            eos,
        )
        assert torch.equal(output, expected)


def draw(
    logits_rows: list[list[float]] | torch.Tensor,
    seen_ids_rows: list[list[int]],
    knob_rows: list[tuple[float, float, float]],
    top_ks: list[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Distributions and stop argmaxes for requests given (repetition_penalty, top_p, temperature) each."""
    logits = torch.as_tensor(logits_rows, dtype=torch.float32)
    seen_semantic_ids = torch.zeros(logits.shape, dtype=torch.bool)
    knobs = torch.empty(SAMPLING_KNOB_ROWS, logits.shape[0])
    for row, (seen_ids, (repetition_penalty, top_p, temperature)) in enumerate(
        zip(seen_ids_rows, knob_rows)
    ):
        seen_semantic_ids[row, seen_ids] = True
        knobs[REPETITION_PENALTY_ROW, row] = repetition_penalty
        knobs[TOP_P_ROW, row] = top_p
        knobs[TEMPERATURE_ROW, row] = temperature
    return semantic_probabilities(
        logits,
        seen_semantic_ids,
        knobs,
        torch.tensor(top_ks),
        max_top_k=max(top_ks),
        applies_top_p=any(top_p < 1.0 for _, top_p, _ in knob_rows),
    )


def test_the_penalty_divides_positive_and_multiplies_negative_seen_logits() -> None:
    probabilities, _ = draw([[2.7, -1.0, 0.5, 0.0]], [[0, 1]], [DEFAULT_KNOBS], [4])
    expected = torch.tensor([[2.7 / 1.35, -1.0 * 1.35, 0.5, 0.0]]).softmax(dim=-1)
    torch.testing.assert_close(probabilities, expected)


@pytest.mark.parametrize(
    "logits,seen_ids,knobs,top_k,expected_support",
    [
        # note (XXXXRT666): unpenalized, top-p 0.6 would keep id 0; penalized, id 1 leads and stays alone
        ([2.0, 1.0, 0.0, -1.0], [0], (3.0, 0.6, 1.0), 4, [1]),
        # note (XXXXRT666): at temperature 4 first, ids 0 and 1 would both stay under top-p 0.63
        ([2.0, 1.0, 0.0, -1.0], [], (1.35, 0.63, 4.0), 4, [0]),
        # note (XXXXRT666): the id whose running probability passes top-p is dropped too
        ([2.0, 1.0, 0.0, -1.0], [], (1.35, 0.7, 1.0), 4, [0]),
        # note (XXXXRT666): ids tied with the k-th largest logit stay
        ([3.0, 2.0, 2.0, 1.0], [], DEFAULT_KNOBS, 2, [0, 1, 2]),
    ],
)
def test_each_filter_keeps_its_support(
    logits: list[float],
    seen_ids: list[int],
    knobs: tuple[float, float, float],
    top_k: int,
    expected_support: list[int],
) -> None:
    probabilities, _ = draw([logits], [seen_ids], [knobs], [top_k])
    assert probabilities[0].nonzero().view(-1).tolist() == expected_support


def test_a_top_p_of_one_keeps_every_id_next_to_a_nucleus_request() -> None:
    """A batch that runs top-p for one request leaves a top-p 1 request unfiltered."""
    generator = torch.Generator().manual_seed(WIDE_LOGIT_SEED)
    logits = WIDE_LOGIT_SCALE * torch.randn(
        1, SEMANTIC_VOCABULARY_SIZE, generator=generator
    )
    probabilities, _ = draw(
        logits.expand(2, -1),
        [[], []],
        [DEFAULT_KNOBS, (1.35, 0.5, 1.0)],
        [SEMANTIC_VOCABULARY_SIZE, SEMANTIC_VOCABULARY_SIZE],
    )
    assert bool((probabilities[0] > 0).all())
    assert int((probabilities[1] > 0).sum()) < SEMANTIC_VOCABULARY_SIZE


def test_the_stop_argmax_reads_the_penalized_logits() -> None:
    """A seen id that leads the raw logits loses to EOS once penalized; EOS can lead from the first draw."""
    probabilities, penalized_argmax = draw(
        [[2.5, 0.0, 0.0, 2.0], [0.0, 0.0, 0.0, 1.0]],
        [[0], []],
        [DEFAULT_KNOBS, DEFAULT_KNOBS],
        [15, 15],
    )
    assert penalized_argmax.tolist() == [EOS_TOKEN_ID, EOS_TOKEN_ID]
    assert bool((probabilities[:, EOS_TOKEN_ID] > 0).all())


def pool_row_state(
    device: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Seen ids, knobs and top-k of every pool row, as the runner keeps them."""
    generator = torch.Generator().manual_seed(WIDE_LOGIT_SEED)
    seen_semantic_ids = (
        torch.rand(POOL_ROW_COUNT, SEMANTIC_VOCABULARY_SIZE, generator=generator) < 0.05
    )
    knobs = torch.empty(SAMPLING_KNOB_ROWS, POOL_ROW_COUNT)
    knobs[REPETITION_PENALTY_ROW] = 1.35
    knobs[TOP_P_ROW] = torch.where(torch.arange(POOL_ROW_COUNT) % 2 == 0, 0.8, 1.0)
    knobs[TEMPERATURE_ROW] = 0.9
    top_ks = torch.randint(1, 40, (POOL_ROW_COUNT,), generator=generator)
    return seen_semantic_ids.to(device), knobs.to(device), top_ks.to(device)


def test_pool_rows_read_their_own_sampling_state() -> None:
    seen_semantic_ids, knobs, top_ks = pool_row_state("cpu")
    pool_rows = torch.tensor([7, 0, 31])
    logits = WIDE_LOGIT_SCALE * torch.randn(3, SEMANTIC_VOCABULARY_SIZE)
    expected = semantic_probabilities(
        logits,
        seen_semantic_ids[pool_rows],
        knobs[:, pool_rows],
        top_ks[pool_rows],
        max_top_k=int(top_ks[pool_rows].max()),
        applies_top_p=True,
    )
    actual = pool_row_semantic_probabilities(
        logits,
        pool_rows,
        seen_semantic_ids,
        knobs,
        top_ks,
        max_top_k=int(top_ks[pool_rows].max()),
        applies_top_p=True,
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("temperature", [1.0, 0.9])
def test_the_sorted_distribution_matches_the_per_batch_one(temperature: float) -> None:
    """The captured sampler's distribution, with top-p always on and the top-k pivot from the sort, keeps the per-batch distribution's values."""
    seen_semantic_ids, knobs, top_ks = pool_row_state("cpu")
    knobs[TEMPERATURE_ROW] = temperature
    pool_rows = torch.tensor([7, 0, 31, 4, 12, 19])
    logits = WIDE_LOGIT_SCALE * torch.randn(
        pool_rows.shape[0],
        SEMANTIC_VOCABULARY_SIZE,
        generator=torch.Generator().manual_seed(WIDE_LOGIT_SEED),
    )
    expected = pool_row_semantic_probabilities(
        logits,
        pool_rows,
        seen_semantic_ids,
        knobs,
        top_ks,
        max_top_k=int(top_ks[pool_rows].max()),
        applies_top_p=True,
    )
    actual = pool_row_sorted_semantic_probabilities(
        logits, pool_rows, seen_semantic_ids, knobs, top_ks
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "logits,knobs,top_k,expected_support",
    [
        ([2.0, 1.0, 0.0, -1.0], (1.35, 0.6, 1.0), 1, [0]),
        # note (XXXXRT666): top-p keeps fewer ids than top_k, so top_k cuts nothing more
        ([2.0, 1.0, 0.0, -1.0], (1.35, 0.7, 1.0), 3, [0]),
        ([3.0, 2.0, 2.0, 1.0], DEFAULT_KNOBS, 2, [0, 1, 2]),
        ([3.0, 2.0, 2.0, 1.0], DEFAULT_KNOBS, 9, [0, 1, 2, 3]),
    ],
)
def test_the_sorted_distribution_keeps_each_filters_support(
    logits: list[float],
    knobs: tuple[float, float, float],
    top_k: int,
    expected_support: list[int],
) -> None:
    probabilities, _ = sorted_semantic_probabilities(
        torch.tensor([logits]),
        torch.zeros(1, len(logits), dtype=torch.bool),
        torch.tensor(knobs)[:, None],
        torch.tensor([top_k]),
    )
    assert probabilities[0].nonzero().view(-1).tolist() == expected_support


def test_a_wider_top_k_pass_keeps_a_top_one_request_greedy() -> None:
    """The runner widens the top-k pass to MIN_TOP_K_WIDTH; a top_k 1 row still keeps only its largest logits."""
    logits = [[1.0, 3.0, 2.0, 3.0]]
    narrow, _ = draw(logits, [[]], [DEFAULT_KNOBS], [1])
    widened = semantic_probabilities(
        torch.tensor(logits),
        torch.zeros(1, 4, dtype=torch.bool),
        torch.tensor([[1.35], [1.0], [1.0]]),
        torch.tensor([1]),
        max_top_k=MIN_TOP_K_WIDTH,
        applies_top_p=False,
    )[0]
    torch.testing.assert_close(widened, narrow, rtol=0, atol=0)
    assert widened[0].nonzero().view(-1).tolist() == [1, 3]


@pytest.mark.accelerator
@REQUIRES_CUDA
def test_the_compiled_distribution_matches_eager_without_recompiling() -> None:
    """After the startup warmup, new batch sizes and top-k widths reuse the compiled graphs and keep the eager support."""
    torch.compiler.reset()
    seen_semantic_ids, knobs, top_ks = pool_row_state("cuda")
    compiled = torch.compile(pool_row_semantic_probabilities, dynamic=True)
    for request_count in SAMPLER_WARMUP_REQUEST_COUNTS:
        for applies_top_p in (False, True):
            compiled(
                torch.zeros(request_count, SEMANTIC_VOCABULARY_SIZE, device="cuda"),
                torch.zeros(request_count, dtype=torch.int64, device="cuda"),
                seen_semantic_ids,
                knobs,
                top_ks,
                max_top_k=SAMPLER_WARMUP_TOP_K,
                applies_top_p=applies_top_p,
            )
    with torch.compiler.set_stance("fail_on_recompile"):
        for request_count in (1, 3, 32):
            for applies_top_p in (False, True):
                pool_rows = torch.randperm(POOL_ROW_COUNT, device="cuda")[
                    :request_count
                ]
                logits = WIDE_LOGIT_SCALE * torch.randn(
                    request_count, SEMANTIC_VOCABULARY_SIZE, device="cuda"
                )
                max_top_k = max(MIN_TOP_K_WIDTH, int(top_ks[pool_rows].max()))
                expected = pool_row_semantic_probabilities(
                    logits,
                    pool_rows,
                    seen_semantic_ids,
                    knobs,
                    top_ks,
                    max_top_k=max_top_k,
                    applies_top_p=applies_top_p,
                )
                actual = compiled(
                    logits,
                    pool_rows,
                    seen_semantic_ids,
                    knobs,
                    top_ks,
                    max_top_k=max_top_k,
                    applies_top_p=applies_top_p,
                )
                assert torch.equal(actual[1], expected[1])
                assert torch.equal(actual[0] > 0, expected[0] > 0)
                torch.testing.assert_close(actual[0], expected[0])
