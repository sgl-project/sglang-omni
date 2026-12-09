# SPDX-License-Identifier: Apache-2.0
"""Test the opt-in numerical controls used by Haru decode."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend

from sglang_omni.models.haru.config import HaruPipelineConfig
from sglang_omni.models.haru.fa3 import enable_single_split_fa3_decode


def test_fa3_single_split_decode_is_opt_in() -> None:
    baseline = HaruPipelineConfig(model_path="Haru-4B")
    single_split = HaruPipelineConfig(
        model_path="Haru-4B", fa3_single_split_decode=True
    )
    assert baseline.stage_factory_kwargs("haru")["fa3_single_split_decode"] is False
    assert single_split.stage_factory_kwargs("haru")["fa3_single_split_decode"] is True


def test_fa3_decode_metadata_uses_one_split_and_preserves_prefill() -> None:
    backend = Mock(spec=FlashAttentionBackend)
    backend.num_splits = 0
    backend.decode_num_splits = 0
    recorded_splits: list[int] = []
    metadata = torch.tensor([1], dtype=torch.int32)

    def prepare(
        batch_size: int,
        max_seq_len_k: int,
        cache_seqlens: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
    ) -> torch.Tensor:
        recorded_splits.append(backend.num_splits)
        return metadata

    backend._compute_scheduler_metadata.side_effect = (
        prepare  # noqa: leading-underscore - SGLang decode hook
    )
    runner = SimpleNamespace(
        decode_attention_backend_str="fa3",
        attn_backend=backend,
        decode_attn_backend_group=[],
    )
    enable_single_split_fa3_decode(runner)

    assert backend.decode_num_splits == 1
    compute_metadata = (
        backend._compute_scheduler_metadata
    )  # noqa: leading-underscore - SGLang decode hook
    assert compute_metadata(1, 16, metadata, metadata) is metadata
    assert recorded_splits == [1]
    assert backend.num_splits == 0


def test_fa3_single_split_rejects_other_backends() -> None:
    runner = SimpleNamespace(decode_attention_backend_str="flashinfer")
    with pytest.raises(ValueError, match="requires the FA3"):
        enable_single_split_fa3_decode(runner)
