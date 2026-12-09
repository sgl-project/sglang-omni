# SPDX-License-Identifier: Apache-2.0
"""Realization's KV window, chunked history and attention workspace keep retained keys and values intact."""

import pytest
import torch

from sglang_omni.models.duo.native_execution import (
    AttentionKVWorkspace,
    ChunkedLayerKV,
    KVCache,
)
from sglang_omni.models.duo.realization_sequence import SequenceGroup
from sglang_omni.models.duo.realization_session import RealizationSession

MEDIA_ROWS = 2218
PREFIX_ROWS = 590


def joined(
    layer: ChunkedLayerKV, current: tuple[torch.Tensor, torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor]:
    return tuple(
        torch.cat([*(chunk[index] for chunk in layer.chunks), current[index]], dim=1)
        for index in range(2)
    )


@pytest.mark.parametrize(
    ("window_chunks", "expected_starts"),
    [(14, [0, 0, 0, 2, 2, 3]), (2, [0, 0, 1, 2, 3, 4])],
)
def test_token_window_evicts_whole_blocks_without_rewriting_retained_kv(
    window_chunks: int, expected_starts: list[int]
) -> None:
    session = RealizationSession(
        torch.nn.Identity(),
        torch.ones(4),
        seed=0,
        sample_id="realtime",
        window_tokens=7400,
        reference_window_chunks=window_chunks,
        device=torch.device("cpu"),
    )
    session.prefix_rows = PREFIX_ROWS
    prefix = torch.randn(1, PREFIX_ROWS, 1, 2)
    cache = KVCache(
        (ChunkedLayerKV(((prefix, prefix.clone()),)),),
        (SequenceGroup("reference", -1, 0, PREFIX_ROWS),),
    )
    for block, (expected_start, plan_rows) in enumerate(
        zip(expected_starts, (1, 1, 1, 1000, 1, 1))
    ):
        start = session.window_start(block, plan_rows, MEDIA_ROWS)
        assert start == expected_start
        previous_chunks = cache.layers[0].chunks
        cache = cache.evict(start)
        session.window_first_block = start
        assert cache.layers[0].chunks[0][0].data_ptr() == prefix.data_ptr()
        for retained in cache.layers[0].chunks:
            assert any(
                retained[0] is old[0] and retained[1] is old[1]
                for old in previous_chunks
            )
        current = torch.randn(1, MEDIA_ROWS, 1, 2)
        cache = KVCache(
            (cache.layers[0].append((current, current.clone())),),
            (
                *cache.groups,
                SequenceGroup("clean", block, cache.length, cache.length + MEDIA_ROWS),
            ),
        )
        assert cache.length + plan_rows <= session.window_tokens
        assert [group.block for group in cache.groups[1:]] == list(
            range(start, block + 1)
        )
    session.window_tokens = 2808
    with pytest.raises(ValueError, match="cannot fit"):
        session.window_start(5, 1, MEDIA_ROWS)


@pytest.mark.parametrize("capacity_tokens", [0, 32])
def test_attention_workspace_preserves_history_across_denoise_and_eviction(
    capacity_tokens: int,
) -> None:
    generator = torch.Generator().manual_seed(320)
    prefix = tuple(torch.randn(1, 5, 2, 4, generator=generator) for _ in range(2))
    history = ChunkedLayerKV().append(prefix)
    workspace = AttentionKVWorkspace(capacity_tokens=capacity_tokens)
    saved_buffers: tuple[int, ...] | None = None
    saved_prefix = tuple(tensor.clone() for tensor in prefix)
    for step in range(4):
        current = tuple(
            torch.randn(1, 3, 2, 3, 4, generator=generator)[:, :, :, 1, :]
            for _ in range(2)
        )
        actual = workspace.concatenate(history, current)
        if capacity_tokens:
            pointers = tuple(value.data_ptr() for value in workspace.buffers)
            if saved_buffers is None:
                saved_buffers = pointers
            else:
                assert pointers == saved_buffers
        else:
            pass
        for expected, value in zip(joined(history, current), actual):
            torch.testing.assert_close(value, expected, rtol=0, atol=0)
        if step == 1:
            history = history.append(tuple(tensor.clone() for tensor in current))
        elif step == 2:
            history = history.select_ranges([(0, 2), (5, 8)])
        else:
            pass
    for actual, expected in zip(prefix, saved_prefix):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    other_session = ChunkedLayerKV().append(tuple(-tensor for tensor in prefix))
    for expected, actual in zip(
        joined(other_session, current),
        workspace.concatenate(other_session, current),
    ):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
