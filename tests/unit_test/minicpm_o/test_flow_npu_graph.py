# SPDX-License-Identifier: Apache-2.0
"""Shared chunk graph coverage on Ascend."""

from unittest.mock import Mock

import pytest
import torch

from sglang_omni.platforms.device_graph import torch_npu
from tests.unit_test.minicpm_o.test_flow_ragged import (
    FLOW_CACHE_TAIL_FRAMES,
    N_TIMESTEPS,
    PROMPT_TOKENS,
    UP_RATE,
    WINDOW_TOKENS,
    clone,
    random_token_ids,
    tiny_flow,
    warmed_caches,
)


@pytest.mark.accelerator
def test_npu_chunk_graph_storage_replay_and_eager_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if torch_npu is None or not torch.npu.is_available():
        pytest.skip("Requires an Ascend NPU")
    else:
        pass
    device = torch.device("npu", torch.npu.current_device())
    monkeypatch.setenv("PER_STREAM_QUEUE", "1")
    monkeypatch.setenv("TASK_QUEUE_ENABLE", "1")
    monkeypatch.setenv("ASCEND_LAUNCH_BLOCKING", "0")
    previous_format = torch_npu._C._npu_getOption(  # noqa: leading-underscore  # torch-npu has no public getter.
        "ALLOW_INTERNAL_FORMAT"
    ).decode()
    torch.npu.config.allow_internal_format = False
    try:
        eager, captured = tiny_flow(), tiny_flow()
        with torch.inference_mode():
            speakers, caches = warmed_caches(eager, [1, 2])
            eager.to(device)
            captured.to(device)
            speakers = [speaker.to(device) for speaker in speakers]
            caches = [
                {name: tensor.to(device) for name, tensor in cache.items()}
                for cache in caches
            ]
            captured.decoder.capture_chunk_graphs(
                stream_counts=(1,),
                frame_counts=(UP_RATE * 10, UP_RATE * (WINDOW_TOKENS - 1)),
                history_capacity=PROMPT_TOKENS * UP_RATE + FLOW_CACHE_TAIL_FRAMES,
                convolution_cache=caches[0]["estimator_convolution_cache"],
                attention_cache=caches[0]["estimator_attention_cache"],
            )
            graphs = captured.decoder.chunk_graphs
            assert len(graphs) == 2
            assert graphs[0].attention_window.untyped_storage().data_ptr() == (
                graphs[1].attention_window.untyped_storage().data_ptr()
            )
            replay = Mock(wraps=captured.decoder.replay_chunk)
            monkeypatch.setattr(captured.decoder, "replay_chunk", replay)
            eager_cache, graph_cache = clone(caches[0]), clone(caches[0])
            saved_mel, saved_cache = None, None
            for length, seed in ((10, 7), (WINDOW_TOKENS, 8)):
                tokens = random_token_ids(length, seed).to(device)
                ((expected_mel, eager_cache),) = eager.inference_chunks(
                    [tokens], speakers[0], [eager_cache], [False], N_TIMESTEPS
                )
                ((actual_mel, graph_cache),) = captured.inference_chunks(
                    [tokens], speakers[0], [graph_cache], [False], N_TIMESTEPS
                )
                torch.testing.assert_close(
                    actual_mel, expected_mel, atol=1e-4, rtol=1e-4
                )
                for name, tensor in graph_cache.items():
                    torch.testing.assert_close(
                        tensor, eager_cache[name], atol=1e-4, rtol=1e-4
                    )
                if saved_mel is None:
                    saved_mel = (actual_mel, actual_mel.clone())
                    saved_cache = (
                        graph_cache["estimator_attention_cache"],
                        graph_cache["estimator_attention_cache"].clone(),
                    )
                else:
                    pass
            assert replay.call_count == 2
            assert saved_mel is not None and saved_cache is not None
            torch.testing.assert_close(*saved_mel, rtol=0, atol=0)
            torch.testing.assert_close(*saved_cache, rtol=0, atol=0)

            assert captured.decoder.chunk_graph(2, 20, 16) is None
            assert (
                captured.decoder.chunk_graph(1, 20, graphs[0].history_capacity + 1)
                is None
            )
            # Two streams must run eagerly, not split into graph-sized batches.
            tokens = [random_token_ids(10, seed).to(device) for seed in (1, 2)]
            captured.inference_chunks(
                tokens,
                torch.cat(speakers),
                [clone(cache) for cache in caches],
                [False, False],
                N_TIMESTEPS,
            )
            assert replay.call_count == 2
    finally:
        torch.npu.synchronize()
        torch.npu.set_option({"ALLOW_INTERNAL_FORMAT": previous_format})
