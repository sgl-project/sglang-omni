# SPDX-License-Identifier: Apache-2.0
"""Seeded sampling contracts across full and compact vocabularies."""

import pytest
import torch
from sglang.srt.layers import sampler

from sglang_omni.sampling import categorical, murmur_hash
from sglang_omni.sampling.murmur_hash import hash_shift_constants, murmur_hash32_pytorch


def test_compact_hash_fullgraph_with_disabled_zeros(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prewarmed hash graphs must reuse constants and avoid transfer_to_npu factory wrappers."""
    seeds = torch.tensor([-1, 0, 2**40, 42])
    positions = torch.tensor([7, 1707985137, 0, 17])
    columns = torch.tensor([12, 13])
    inputs = [positions, positions + 1]
    expected = [murmur_hash32_pytorch(seeds, step, columns) for step in inputs]
    monkeypatch.setattr(murmur_hash, "HASH_SHIFT_CONSTANTS", {})
    hash_shift_constants(seeds.device)

    @torch.compiler.disable
    def disabled_factory(*args, **kwargs):
        raise AssertionError("Tensor factory called during hash graph tracing")

    monkeypatch.setattr(torch, "zeros", disabled_factory)
    monkeypatch.setattr(torch, "tensor", disabled_factory)
    compiled = torch.compile(
        murmur_hash32_pytorch, backend="eager", fullgraph=True, dynamic=False
    )
    for step, reference in zip(inputs, expected):
        assert torch.equal(compiled(seeds, step, columns), reference)


def test_murmur_hash_matches_sglang_golden_values() -> None:
    seeds = torch.tensor([0, 1, 42, 0x123456789ABCDEF0])
    positions = torch.tensor([0, 7, 123, 456])
    columns = torch.tensor([0, 1, 2, 17])
    expected = torch.tensor(
        [
            [2167721464, 10027521, 2423355346, 2203067026],
            [3755322398, 4196701286, 1002451629, 183234019],
            [772287619, 548237471, 2740678348, 3656549299],
            [3746406971, 2891010872, 104055988, 3372550890],
        ]
    )
    assert torch.equal(murmur_hash32_pytorch(seeds, positions, columns), expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_compact_draw_preserves_original_token_ids(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype
) -> None:
    """Reordering and compacting a masked vocabulary must preserve the winning token."""

    def native_hash(
        seeds: torch.Tensor, positions: torch.Tensor, columns: torch.Tensor
    ) -> torch.Tensor:
        assert (
            seeds.is_contiguous()
            and positions.is_contiguous()
            and columns.is_contiguous()
        )
        return murmur_hash32_pytorch(seeds, positions, columns)

    monkeypatch.setattr(sampler, "murmur_hash32", native_hash)
    monkeypatch.setattr(categorical, "murmur_hash32", native_hash)
    seeds = torch.tensor([0, -1, 2**40, -(2**63)]).repeat_interleave(2)[::2]
    positions = torch.tensor([1707985137, 0, 17, 1625054877]).repeat_interleave(2)[::2]
    token_ids = torch.tensor([17, 0, 3]).repeat_interleave(2)[::2]
    scores = torch.full((4, 18), -torch.inf, dtype=dtype)
    scores[:, token_ids] = 0
    scores[0, 0] = -19
    with torch.compiler.set_stance("force_eager"):
        full = categorical.multinomial_with_seed(scores, seeds, positions)
        compact = categorical.multinomial_with_seed(
            scores[:, token_ids], seeds, positions, token_ids=token_ids
        )
        single = categorical.multinomial_with_seed(scores[:1], seeds[:1], positions[:1])
    assert full.shape == (4,)
    assert full.dtype == torch.long
    assert single.tolist() == [0]
    assert torch.equal(full[:1], single)
    assert torch.equal(token_ids[compact], full)


def test_cpu_draw_delegates_contiguous_rows_to_sglang(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scores = torch.randn(2, 3)
    seeds = torch.tensor([1, 0, 3, 0])[::2]
    positions = torch.tensor([0, 7, 0, 9])[1::2]

    def draw(logits, row_seeds, row_positions):
        assert logits is scores
        assert row_seeds.is_contiguous() and torch.equal(row_seeds, seeds)
        assert row_positions.is_contiguous() and torch.equal(row_positions, positions)
        return torch.tensor([[2], [0]])

    monkeypatch.setattr(categorical, "sglang_multinomial_with_seed", draw)
    assert categorical.multinomial_with_seed(scores, seeds, positions).tolist() == [
        2,
        0,
    ]
