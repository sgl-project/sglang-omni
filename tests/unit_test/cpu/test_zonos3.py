# SPDX-License-Identifier: Apache-2.0
"""CPU platform adaptation tests for Zonos3."""

from __future__ import annotations

import pytest
import torch

from sglang_omni.models.zonos3.backbone_kernels import select_experts
from sglang_omni.models.zonos3.sampling_kernels import (
    NO_CODE,
    philox_uniform,
    sample_code_rows,
)

CODEBOOK_COUNT = 3
CODEBOOK_SIZE = 16
VOCABULARY_SIZE = CODEBOOK_SIZE + 2
PAD_ID = VOCABULARY_SIZE - 1
WINDOW_ROWS = 4
SLOT_COUNT = 3


def sampler_state(
    *, temperature: float, top_k: int, repetition_penalty: float = 1.0
) -> dict[str, torch.Tensor]:
    return {
        "knobs": torch.tensor([[temperature], [1.0], [repetition_penalty]]).repeat(
            1, SLOT_COUNT
        ),
        "top_k": torch.full((SLOT_COUNT,), top_k, dtype=torch.int32),
        "seeds": torch.tensor([11, 22, 33]),
        "steps": torch.zeros(SLOT_COUNT, dtype=torch.int64),
        "windows": torch.full(
            (SLOT_COUNT, CODEBOOK_COUNT, WINDOW_ROWS), NO_CODE, dtype=torch.int64
        ),
        "window_counts": torch.zeros(
            (SLOT_COUNT, CODEBOOK_COUNT, CODEBOOK_SIZE), dtype=torch.int32
        ),
    }


def draw(
    logits: torch.Tensor, slots: torch.Tensor, state: dict[str, torch.Tensor]
) -> torch.Tensor:
    return sample_code_rows(
        logits,
        slots,
        state["knobs"],
        state["top_k"],
        state["seeds"],
        state["steps"],
        state["windows"],
        state["window_counts"],
        max_top_k=int(state["top_k"].max()),
        pad_id=PAD_ID,
        codebook_size=CODEBOOK_SIZE,
        softcap=15.0,
    )


def test_philox_stream_starts_at_the_reference_value() -> None:
    uniforms = philox_uniform(torch.zeros(1, dtype=torch.int64), torch.arange(2))

    assert uniforms[0].item() == pytest.approx(0x6627E8D5 * 4.6566127342e-10)
    assert 0.0 <= uniforms[1].item() < 1.0
    assert uniforms[1] != uniforms[0]


@pytest.mark.parametrize(("temperature", "top_k"), [(0.0, 8), (1.0, 1)])
def test_cpu_draw_takes_the_best_code_that_is_not_the_pad(
    temperature: float, top_k: int
) -> None:
    logits = torch.randn(
        2, CODEBOOK_COUNT, VOCABULARY_SIZE, generator=torch.Generator().manual_seed(0)
    ).bfloat16()
    logits[:, :, PAD_ID] = 100.0
    state = sampler_state(temperature=temperature, top_k=top_k)

    codes = draw(logits, torch.tensor([2, 0]), state)

    assert torch.equal(codes, logits[:, :, :PAD_ID].float().argmax(dim=2))


def test_cpu_draw_repeats_for_a_seed_and_records_the_window() -> None:
    logits = torch.randn(
        2, CODEBOOK_COUNT, VOCABULARY_SIZE, generator=torch.Generator().manual_seed(1)
    ).bfloat16()
    slots = torch.tensor([1, 2])
    first_state = sampler_state(temperature=1.0, top_k=VOCABULARY_SIZE)
    second_state = sampler_state(temperature=1.0, top_k=VOCABULARY_SIZE)

    first = [draw(logits, slots, first_state)]
    second = [draw(logits, slots, second_state)]
    for state, codes in ((first_state, first), (second_state, second)):
        state["steps"][slots] += 1
        codes.append(draw(logits, slots, state))

    assert torch.equal(torch.stack(first), torch.stack(second))
    assert not torch.equal(first[0], first[1])
    held = torch.stack(first, dim=2)
    held = torch.where(held < CODEBOOK_SIZE, held, NO_CODE)
    assert torch.equal(first_state["windows"][slots, :, :2], held)
    assert first_state["windows"][0].eq(NO_CODE).all()
    assert first_state["window_counts"][slots].sum().item() == held.ne(NO_CODE).sum()
    assert first_state["window_counts"][0].sum().item() == 0


def test_cpu_draw_penalizes_the_codes_its_window_holds() -> None:
    logits = torch.zeros(1, CODEBOOK_COUNT, VOCABULARY_SIZE)
    logits[:, :, 5] = 4.0
    logits[:, :, 9] = 3.0
    state = sampler_state(temperature=0.0, top_k=8, repetition_penalty=2.0)
    slots = torch.tensor([0])

    first = draw(logits, slots, state)
    state["steps"][slots] += 1
    second = draw(logits, slots, state)

    assert first.eq(5).all()
    assert second.eq(9).all()


def test_cpu_expert_selection_breaks_ties_by_id_and_renormalizes() -> None:
    router_logits = torch.tensor([[1.0, 3.0, 3.0, 0.0], [0.0, 0.0, 2.0, 5.0]])
    balancing_biases = torch.tensor([0.0, 0.0, 0.0, 4.0])

    weights, ids = select_experts(
        router_logits, balancing_biases, top_k=2, is_chat_format=False
    )

    assert ids.dtype == torch.int32
    assert ids.tolist() == [[1, 2], [2, 3]]
    probabilities = torch.softmax(router_logits, dim=1)
    expected = probabilities.gather(1, ids.long())
    assert torch.allclose(weights, expected / expected.sum(dim=1, keepdim=True))
