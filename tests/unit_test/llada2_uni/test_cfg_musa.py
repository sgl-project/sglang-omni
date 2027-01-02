# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import sys
from importlib import import_module
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest
import torch
from sglang.srt.layers.radix_attention import AttentionType, RadixAttention
from sglang.srt.model_executor.forward_batch_info import ForwardMode

from sglang_omni.model_runner.sglang_model_runner import (
    CFGCudaGraphRunner,
    DecodeCudaGraphRunner,
)
from sglang_omni.scheduling.dllm_scheduler import DllmScheduler


@pytest.fixture
def paged_cfg_backend():
    class PagedBackend:
        device = "cpu"
        init_cuda_graph_state = Mock()
        init_forward_metadata = Mock()
        init_forward_metadata_out_graph = Mock()
        forward_extend = Mock()

    parent = "sglang.srt.hardware_backend.musa.attention.flashattention_backend"
    module = "sglang_omni.models.llada2_uni.cfg_attention_backend_musa"
    with patch.dict(sys.modules, {parent: NS(MusaFlashAttentionBackend=PagedBackend)}):
        sys.modules.pop(module, None)
        return import_module(module).LLaDA2CFGMusaAttnBackend(), PagedBackend


def test_cfg_paged_attention_restores_only_padding_diagonals(paged_cfg_backend) -> None:
    """A padding query can see valid keys and itself, even in an all-pad block."""
    backend, parent = paged_cfg_backend
    batch = NS(
        forward_mode=ForwardMode.DLLM_EXTEND,
        positions=torch.arange(4).repeat(3),
        extend_prefix_lens_cpu=[0, 0, 0],
        extend_seq_lens_cpu=[4, 4, 4],
    )
    scheduler = object.__new__(DllmScheduler)
    requests = [NS(_dllm_left_pad_len=length) for length in (0, 2, 4)]
    scheduler.apply_cfg_padding_metadata(batch, NS(reqs=requests))
    backend.init_forward_metadata(batch)
    left_padding = parent.init_forward_metadata.call_args.kwargs["cache_leftpad"]
    assert left_padding.tolist() == [0, 2, 3]
    layer = RadixAttention(2, 8, 8**-0.5, 1, 0, attn_type=AttentionType.ENCODER_ONLY)
    generator = torch.Generator().manual_seed(42)
    q = torch.randn(3, 4, 2, 8, generator=generator)
    k, v = torch.randn(2, 3, 4, 8, generator=generator)
    scores = torch.einsum("bqhd,bkd->bqhk", q, k) * layer.scaling
    columns = torch.arange(4)
    native = scores.masked_fill(columns < left_padding[:, None, None, None], -torch.inf)
    output = torch.einsum("bqhk,bkd->bqhd", native.softmax(-1), v)
    parent.forward_extend.return_value = (
        output.reshape(12, 16),
        native.logsumexp(-1).reshape(12, 2),
    )
    result = backend.forward_extend(
        q.reshape(12, 16), k.reshape(12, 1, 8), v.reshape(12, 1, 8), layer, batch
    )
    assert parent.forward_extend.call_args.kwargs["return_lse"]
    padding = torch.tensor([0, 2, 4])
    mask = (columns >= padding[:, None, None, None]) | torch.eye(4, dtype=torch.bool)[
        :, None, :
    ]
    expected = torch.einsum(
        "bqhk,bkd->bqhd", scores.masked_fill(~mask, -torch.inf).softmax(-1), v
    )
    torch.testing.assert_close(result.view_as(q), expected)


def test_cfg_graph_refreshes_padding_from_live_batch(paged_cfg_backend) -> None:
    """A shorter replay must clear stale padding in the captured batch."""
    backend, parent = paged_cfg_backend
    backend.init_cuda_graph_state(3, 12)
    view = NS(batch_size=3, forward_mode=ForwardMode.DLLM_EXTEND)
    assert backend.requires_eager_metadata_for(view.forward_mode)
    backend.init_forward_metadata_out_graph(view, in_capture=True)
    capture = parent.init_forward_metadata_out_graph.call_args.kwargs["cache_leftpad"]
    assert capture.dtype == torch.int32
    assert capture.tolist() == [0, 0, 0]
    runner = object.__new__(CFGCudaGraphRunner)
    runner.model_runner = NS(attn_backend=backend)
    with patch.object(
        DecodeCudaGraphRunner,
        "load_batch",
        side_effect=lambda *_: backend.init_forward_metadata_out_graph(view),
    ):
        for padding, expected in [
            ([0, 2, 4], [0, 2, 4]),
            ([0, 1], [0, 1, 0]),
            ([0], [0, 0, 0]),
        ]:
            runner.load_batch(NS(dllm_left_pad_lens_cpu=padding))
            assert backend.cfg_replay_batch is None
            replay = parent.init_forward_metadata_out_graph.call_args.kwargs[
                "cache_leftpad"
            ]
            assert replay.tolist() == expected
