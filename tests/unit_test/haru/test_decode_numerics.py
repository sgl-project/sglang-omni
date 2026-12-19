# SPDX-License-Identifier: Apache-2.0
"""Test the opt-in numerical controls used by Haru decode."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from sglang.kernels.ops.attention.fla.layernorm_gated import RMSNorm

from sglang_omni.models.haru.config import HaruPipelineConfig
from sglang_omni.models.haru.gdn_norm import (
    enable_single_row_gated_norm,
    single_row_gated_rms_norm,
    single_row_gdn_decode,
)


def test_fa3_single_split_decode_is_opt_in() -> None:
    baseline = HaruPipelineConfig(model_path="Haru-4B")
    single_split = HaruPipelineConfig(
        model_path="Haru-4B", fa3_single_split_decode=True
    )
    assert baseline.stage_factory_kwargs("haru")["fa3_single_split_decode"] is False
    assert single_split.stage_factory_kwargs("haru")["fa3_single_split_decode"] is True


def test_fa3_decode_metadata_uses_one_split_and_preserves_prefill() -> None:
    fa3 = pytest.importorskip("sglang_omni.models.haru.fa3", exc_type=ImportError)
    backend = Mock(spec=fa3.FlashAttentionBackend)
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
    )
    fa3.enable_single_split_fa3_decode(runner)

    assert backend.decode_num_splits == 1
    compute_metadata = (
        backend._compute_scheduler_metadata
    )  # noqa: leading-underscore - SGLang decode hook
    assert compute_metadata(1, 16, metadata, metadata) is metadata
    assert recorded_splits == [1]
    assert backend.num_splits == 0


def test_fa3_decode_unwraps_tbo_hybrid_linear_and_hybrid_backends() -> None:
    fa3 = pytest.importorskip("sglang_omni.models.haru.fa3", exc_type=ImportError)

    def make_fa3_backend() -> Mock:
        backend = Mock(spec=fa3.FlashAttentionBackend)
        backend.num_splits = 0
        backend.decode_num_splits = 0
        return backend

    primary_fa3 = make_fa3_backend()
    child_fa3 = make_fa3_backend()
    prefill_only = Mock()

    hybrid = Mock(spec=fa3.HybridAttnBackend)
    hybrid.prefill_backend = prefill_only
    hybrid.decode_backend = primary_fa3

    primary_wrapper = Mock(spec=fa3.HybridLinearAttnBackend)
    primary_wrapper.full_attn_backend = hybrid

    child_wrapper = Mock(spec=fa3.HybridLinearAttnBackend)
    child_wrapper.full_attn_backend = child_fa3

    tbo = Mock(spec=fa3.TboAttnBackend)
    tbo.primary = primary_wrapper
    tbo.children = [child_wrapper]

    runner = SimpleNamespace(
        decode_attention_backend_str="fa3",
        attn_backend=tbo,
    )
    fa3.enable_single_split_fa3_decode(runner)

    assert primary_fa3.decode_num_splits == 1
    assert child_fa3.decode_num_splits == 1
    assert not hasattr(prefill_only, "decode_num_splits") or (
        prefill_only.decode_num_splits != 1
    )


def test_fa3_single_split_rejects_other_backends() -> None:
    fa3 = pytest.importorskip("sglang_omni.models.haru.fa3", exc_type=ImportError)
    runner = SimpleNamespace(decode_attention_backend_str="flashinfer")
    with pytest.raises(ValueError, match="requires the FA3"):
        fa3.enable_single_split_fa3_decode(runner)


def test_gdn_fixed_row_norm_is_opt_in() -> None:
    config = HaruPipelineConfig(model_path="Haru-4B")
    assert config.stage_factory_kwargs("haru")["gdn_single_row_decode_norm"] is False


def test_single_row_norm_only_runs_in_haru_decode() -> None:
    norm = RMSNorm(128)
    hidden_states = torch.ones(2, 128)
    gate = torch.ones_like(hidden_states)
    standard_output = torch.zeros_like(hidden_states)
    standard_forward = Mock(return_value=standard_output)
    norm.forward = standard_forward
    enable_single_row_gated_norm(norm)

    with patch(
        "sglang_omni.models.haru.gdn_norm.single_row_gated_rms_norm",
        return_value=hidden_states,
    ) as fixed_norm:
        assert norm(hidden_states, gate) is standard_output
        with single_row_gdn_decode():
            assert norm(hidden_states, gate) is hidden_states
        assert norm(hidden_states, gate) is standard_output

    assert standard_forward.call_count == 2
    fixed_norm.assert_called_once_with(
        hidden_states, gate, norm.weight, norm.eps, norm.activation
    )


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_single_row_gdn_norm_matches_across_decode_batch_sizes() -> None:
    generator = torch.Generator(device="cuda").manual_seed(91)
    hidden_states = torch.randn(
        (32, 128), dtype=torch.bfloat16, device="cuda", generator=generator
    )
    gate = torch.randn(
        (32, 128), dtype=torch.bfloat16, device="cuda", generator=generator
    )
    weight = torch.ones(128, dtype=torch.bfloat16, device="cuda")
    expected = single_row_gated_rms_norm(hidden_states, gate, weight, 1e-6, "swish")
    for batch_size in (2, 4, 8, 9):
        actual = single_row_gated_rms_norm(
            hidden_states.repeat(batch_size, 1),
            gate.repeat(batch_size, 1),
            weight,
            1e-6,
            "swish",
        )
        assert torch.equal(actual, expected.repeat(batch_size, 1))
