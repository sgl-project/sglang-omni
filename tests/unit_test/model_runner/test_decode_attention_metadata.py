# SPDX-License-Identifier: Apache-2.0
"""Decode graph planning with host encoder lengths."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from sglang.srt.layers.attention import flashinfer_backend
from sglang.srt.layers.attention.flashinfer_backend import (
    FlashInferAttnBackend,
    FlashInferIndicesUpdaterDecode,
    WrapperDispatch,
)
from sglang.srt.mem_cache.kv.alloc.iteration_ids import IterationIds
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    DecodeCudaGraphRunner,
)

from sglang_omni.model_runner.decode_attention_metadata import (
    VERIFIED_CROSS_PLAN_COUNT,
    install_decode_host_lengths,
)
from sglang_omni.models.whisper_asr.sglang_model import WhisperForConditionalGeneration


@pytest.fixture
def runner(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    monkeypatch.setattr(
        flashinfer_backend,
        "get_parallel",
        lambda: SimpleNamespace(attn_tp_size=1, attn_dcp_size=1),
    )
    backend = Mock(
        spec=FlashInferAttnBackend,
        dispatch_reason=WrapperDispatch.CROSS_ATTENTION,
        flashinfer_kv_cache_dtype=torch.float16,
        kv_indptr=[torch.zeros(4, dtype=torch.int32) for _ in range(2)],
        kv_last_page_len=torch.ones(3, dtype=torch.int32),
        _swa_kv_pool=None,  # noqa: leading-underscore - FlashInfer backend field
        _swa_space=None,  # noqa: leading-underscore - FlashInfer backend field
    )
    graph = Mock(
        spec=DecodeCudaGraphRunner,
        is_encoder_decoder=True,
        attn_backend=backend,
        buffers=SimpleNamespace(
            encoder_lens=torch.tensor([3, 4, 5], dtype=torch.int32)
        ),
    )
    model_runner = SimpleNamespace(
        model=SimpleNamespace(),
        model_config=SimpleNamespace(
            get_max_num_attention_heads=lambda: 1,
            get_num_kv_heads=lambda attn_tp_size, attn_dcp_size: 1,
            head_dim=8,
        ),
        dtype=torch.float16,
        sliding_window_size=None,
        attn_backend=backend,
        eager_runner=SimpleNamespace(load_batch=Mock()),
        decode_cuda_graph_runner=graph,
        init_decode_cuda_graph=Mock(),
    )
    backend.indices_updater_decode = FlashInferIndicesUpdaterDecode(
        model_runner, backend
    )
    return model_runner


def replay(
    runner: SimpleNamespace,
    encoder_lengths: list[int] | None,
    rows: list[int],
    *,
    same_iteration: bool = True,
) -> None:
    batch = SimpleNamespace(
        batch_size=len(rows),
        forward_mode=ForwardMode.DECODE,
        iteration_ids=Mock(spec=IterationIds),
        rids=["leader"],
        encoder_lens_cpu=encoder_lengths,
        spec_info=None,
    )
    WhisperForConditionalGeneration.prepare_for_forward(runner.model, batch)
    graph = runner.decode_cuda_graph_runner
    runner.attn_backend.indices_updater_decode.update(
        torch.tensor([2, 2, 1]),
        torch.tensor([2, 2, 1]),
        5,
        [Mock(is_cuda_graph_enabled=True) for _ in range(2)],
        graph.buffers.encoder_lens,
        None,
        plan=batch.iteration_ids if same_iteration else Mock(spec=IterationIds),
        req_pool_indices=torch.tensor(rows + [0] * (3 - len(rows))),
    )


def test_host_lengths_preserve_custom_cross_attention_planning(
    runner: SimpleNamespace,
) -> None:
    """A specialized planner can skip the cross-attention wrapper during capture."""

    class SharedUpdater(FlashInferIndicesUpdaterDecode):
        pass

    backend = runner.attn_backend
    updater = SharedUpdater(runner, backend)
    backend.indices_updater_decode = updater
    graph_gate = runner.decode_cuda_graph_runner.can_run_graph
    capture = runner.init_decode_cuda_graph
    load_batch = runner.eager_runner.load_batch

    install_decode_host_lengths(runner, reuse_cross_attention_plan=False)

    assert backend.indices_updater_decode is updater
    assert runner.decode_cuda_graph_runner.can_run_graph is graph_gate
    assert runner.init_decode_cuda_graph is capture
    assert runner.eager_runner.load_batch is load_batch
    assert not hasattr(runner.model, "decode_attention_metadata")


def test_beam_replans_changed_rows_and_tracks_padding(runner: SimpleNamespace) -> None:
    """A beam can change its KV rows without changing its leader or its encoder lengths."""
    install_decode_host_lengths(runner, reuse_cross_attention_plan=False)
    plan = runner.attn_backend.indices_updater_decode.call_begin_forward = Mock()
    replay(runner, [3, 4, 5], [1, 2, 3])
    lengths = runner.decode_cuda_graph_runner.buffers.encoder_lens
    lengths[:2] = torch.tensor([7, 7])
    replay(runner, [7, 7], [6, 8])
    replay(runner, [7, 7], [6, 9])
    assert plan.call_count == 6
    assert plan.call_args.kwargs["req_pool_indices"].tolist() == [6, 9, 0]
    assert plan.call_args.kwargs["seq_lens_cpu"].tolist() == [7, 7, 5]
    assert plan.call_args.args[2] == 19

    runner.eager_runner.load_batch(Mock())
    lengths[2] = 11
    replay(runner, [7, 7], [6, 9])
    assert plan.call_args.kwargs["seq_lens_cpu"].tolist() == [7, 7, 11]
    assert plan.call_args.args[2] == 25


def test_recapture_uses_new_graph_for_eligibility_and_replay(
    runner: SimpleNamespace,
) -> None:
    """Reloading weights replaced the runner and left host lengths bound to the old graph."""

    def capture() -> None:
        graph = Mock(
            spec=DecodeCudaGraphRunner,
            is_encoder_decoder=True,
            attn_backend=runner.attn_backend,
            buffers=SimpleNamespace(
                encoder_lens=torch.tensor([3, 6, 7], dtype=torch.int32)
            ),
        )
        graph.can_run_graph.side_effect = lambda batch: not graph.is_encoder_decoder
        runner.decode_cuda_graph_runner = graph

    runner.init_decode_cuda_graph.side_effect = capture
    install_decode_host_lengths(runner, reuse_cross_attention_plan=False)
    plan = runner.attn_backend.indices_updater_decode.call_begin_forward = Mock()
    replay(runner, [3], [1])
    batch = SimpleNamespace(batch_size=1, encoder_lens_cpu=[3])
    for _ in range(2):
        runner.init_decode_cuda_graph()
        graph = runner.decode_cuda_graph_runner
        assert graph.can_run_graph(batch)
        assert graph.is_encoder_decoder
        assert not graph.can_run_graph(
            SimpleNamespace(batch_size=1, encoder_lens_cpu=[0])
        )
        for _ in range(VERIFIED_CROSS_PLAN_COUNT):
            replay(runner, [3], [1])
        with patch.object(
            graph.buffers.encoder_lens, "tolist", side_effect=AssertionError
        ):
            replay(runner, [3], [1])
        assert plan.call_args.kwargs["seq_lens_cpu"].tolist() == [3, 6, 7]
        runner.eager_runner.load_batch(Mock())
        graph.buffers.encoder_lens[2] = 11
        replay(runner, [3], [1])
        assert plan.call_args.kwargs["seq_lens_cpu"].tolist() == [3, 6, 11]


def test_warm_replay_does_not_read_back_encoder_lengths(
    runner: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_decode_host_lengths(runner, reuse_cross_attention_plan=False)
    plan = runner.attn_backend.indices_updater_decode.call_begin_forward = Mock()
    for _ in range(VERIFIED_CROSS_PLAN_COUNT):
        replay(runner, [3], [1])
    lengths = runner.decode_cuda_graph_runner.buffers.encoder_lens
    for operation in ("cpu", "tolist", "sum"):
        monkeypatch.setattr(
            lengths, operation, Mock(side_effect=AssertionError(operation))
        )
    lengths[0] = 8
    replay(runner, [8], [2])
    assert plan.call_args.kwargs["seq_lens_cpu"].tolist() == [8, 4, 5]
    assert plan.call_args.args[2] == 17


def test_stable_requests_can_still_reuse_cross_attention(
    runner: SimpleNamespace,
) -> None:
    """Only self-attention needs a new plan on a second decode with stable rows."""
    install_decode_host_lengths(runner, reuse_cross_attention_plan=True)
    plan = runner.attn_backend.indices_updater_decode.call_begin_forward = Mock()
    replay(runner, [3], [1])
    replay(runner, [3], [1])
    assert plan.call_count == 3
    assert plan.call_args.kwargs["seq_lens_cpu"].tolist() == [2, 2, 1]


def test_recapture_invalidates_plan_even_when_reusing_buffers(
    runner: SimpleNamespace,
) -> None:
    """The replacement graph needs its own plan even if requests and lengths match."""
    previous = runner.decode_cuda_graph_runner

    def capture() -> None:
        runner.decode_cuda_graph_runner = Mock(
            spec=DecodeCudaGraphRunner,
            is_encoder_decoder=True,
            attn_backend=runner.attn_backend,
            buffers=previous.buffers,
        )

    runner.init_decode_cuda_graph.side_effect = capture
    install_decode_host_lengths(runner, reuse_cross_attention_plan=True)
    plan = runner.attn_backend.indices_updater_decode.call_begin_forward = Mock()
    replay(runner, [3], [1])
    runner.init_decode_cuda_graph()
    replay(runner, [3], [1])
    assert plan.call_count == 4
    assert plan.call_args.kwargs["seq_lens_cpu"].tolist() == [3, 4, 5]


@pytest.mark.parametrize(
    ("encoder_lengths", "same_iteration"), [(None, True), ([9], True), ([9, 9], False)]
)
def test_missing_partial_or_stale_lengths_use_device_values(
    runner: SimpleNamespace, encoder_lengths: list[int] | None, same_iteration: bool
) -> None:
    install_decode_host_lengths(runner, reuse_cross_attention_plan=False)
    plan = runner.attn_backend.indices_updater_decode.call_begin_forward = Mock()
    replay(runner, encoder_lengths, [2, 3], same_iteration=same_iteration)
    assert plan.call_args.kwargs["seq_lens_cpu"].tolist() == [3, 4, 5]
    assert plan.call_args.args[2] == 12


def test_graph_check_uses_only_complete_positive_lengths(
    runner: SimpleNamespace,
) -> None:
    graph = runner.decode_cuda_graph_runner
    graph.can_run_graph.side_effect = lambda batch: not graph.is_encoder_decoder
    install_decode_host_lengths(runner, reuse_cross_attention_plan=False)
    batch = SimpleNamespace(batch_size=2, encoder_lens_cpu=[3, 4])
    assert graph.can_run_graph(batch)
    assert graph.is_encoder_decoder
    batch.encoder_lens_cpu = [3, 0]
    assert not graph.can_run_graph(batch)
    batch.encoder_lens_cpu = [3]
    assert not graph.can_run_graph(batch)
