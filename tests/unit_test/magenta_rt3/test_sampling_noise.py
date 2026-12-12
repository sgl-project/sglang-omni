# SPDX-License-Identifier: Apache-2.0
"""Sampling noise is a function of a stream's seed, frame and vocabulary entry only."""

import torch

from sglang_omni.models.magenta_rt3.components.depthformer import (
    frame_noise_keys,
    mix_32,
    sample_codes,
)

VOCABULARY = 1024
VOCABULARY_HASHES = mix_32(torch.arange(VOCABULARY))


def draw(
    logits: torch.Tensor, seeds: list[int], frames: list[int], temperature: float = 1.0
) -> torch.Tensor:
    rows = logits.shape[0]
    return sample_codes(
        logits,
        torch.full((rows,), temperature),
        torch.full((rows,), VOCABULARY, dtype=torch.long),
        frame_noise_keys(torch.tensor(seeds), torch.tensor(frames)),
        VOCABULARY_HASHES,
    )


def flat_logits(rows: int) -> torch.Tensor:
    return torch.zeros(rows, VOCABULARY)


def test_a_row_draws_the_same_code_at_any_position_and_beside_any_rows():
    alone = draw(flat_logits(1), [42], [7])
    generator = torch.Generator().manual_seed(3)
    neighbours = torch.randn(3, VOCABULARY, generator=generator)
    batched = draw(
        torch.cat([neighbours[:2], flat_logits(1), neighbours[2:]]),
        [5, 9, 42, 11],
        [0, 100, 7, 3],
    )
    assert batched[2] == alone[0]


def test_draws_do_not_read_the_global_generator():
    torch.manual_seed(0)
    first = draw(flat_logits(4), [1, 2, 3, 4], [0, 0, 0, 0])
    torch.manual_seed(123)
    torch.rand(1000)
    second = draw(flat_logits(4), [1, 2, 3, 4], [0, 0, 0, 0])
    assert torch.equal(first, second)


def test_seed_and_frame_each_change_the_draws():
    frames = list(range(64))
    base = draw(flat_logits(64), [42] * 64, frames)
    other_seed = draw(flat_logits(64), [43] * 64, frames)
    assert (base != other_seed).float().mean() > 0.9
    assert len(set(base.tolist())) > 32


def test_zero_temperature_takes_the_argmax():
    logits = torch.randn(5, VOCABULARY, generator=torch.Generator().manual_seed(1))
    codes = draw(logits, [1, 2, 3, 4, 5], [0, 1, 2, 3, 4], temperature=0.0)
    assert torch.equal(codes, logits.argmax(dim=-1))


def test_draws_follow_the_softmax():
    logits = torch.tensor([[0.0, 1.0, 2.0] + [-1e9] * (VOCABULARY - 3)])
    draws = 20_000
    codes = draw(logits.expand(draws, -1), [42] * draws, list(range(draws)))
    frequencies = torch.bincount(codes, minlength=3)[:3].float() / draws
    assert torch.allclose(frequencies, logits[0, :3].softmax(dim=0), atol=0.02)


def test_wide_seeds_and_frame_indices_stay_in_32_bits():
    keys = frame_noise_keys(
        torch.tensor([2**62, 0, 2**40]), torch.tensor([0, 2**50, 2**33])
    )
    assert ((keys >= 0) & (keys < 2**32)).all()
    assert len(set(keys.tolist())) == 3
