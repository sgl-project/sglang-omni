# SPDX-License-Identifier: Apache-2.0
"""Realization's KV window, chunked history and attention workspace keep retained keys and values intact."""

import pytest
import torch

from sglang_omni.models.duo.native_execution import AttentionKVWorkspace, ChunkedLayerKV
from sglang_omni.models.duo.protocol.kv_cache import KVCache, LayerKV
from sglang_omni.models.duo.realization_session import (
    DECODE_MODE,
    RealizationArguments,
    RealizationMediaSession,
)

MEDIA_ROWS = 2218
SHARED_ROWS = 590


def joined(layer: LayerKV) -> tuple[torch.Tensor, torch.Tensor]:
    return tuple(
        torch.cat([chunk[index] for chunk in layer.chunks], dim=1) for index in range(2)
    )


@pytest.mark.parametrize(
    ("window_chunks", "expected_starts"),
    [(0, [0, 0, 0, 2, 2, 3]), (2, [0, 0, 1, 2, 3, 4])],
)
def test_token_window_evicts_whole_blocks_without_rewriting_retained_kv(
    window_chunks: int, expected_starts: list[int]
) -> None:
    session = RealizationMediaSession(
        torch.nn.Identity(),
        {"codec": {"mode": DECODE_MODE}},
        RealizationArguments(
            stage="dmd", steps=4, flow_shift=5.0, height=768, width=576
        ),
        torch.device("cpu"),
        window_tokens=7400,
        reference_window_chunks=window_chunks,
    )
    session.index = {
        "shared_rows": SHARED_ROWS,
        "blocks": [
            {
                "video_rows": 2160,
                "stereo_audio_rows": 58,
                "packed_rows": 2 * MEDIA_ROWS + plan_rows,
            }
            for plan_rows in (1, 1, 1, 1000, 1, 1)
        ],
    }
    prefix = torch.randn(1, SHARED_ROWS, 1, 2)
    cache = KVCache(
        (ChunkedLayerKV(((prefix, prefix.clone()),)),),
        ({"kind": "reference", "start": 0, "end": SHARED_ROWS, "block": -1},),
    )
    for block, expected_start in enumerate(expected_starts):
        start = session.window_start(block)
        assert start == expected_start
        previous_chunks = cache.layers[0].chunks
        cache = cache.evict(start)
        session.start = start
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
                {
                    "kind": "clean",
                    "start": cache.length,
                    "end": cache.length + MEDIA_ROWS,
                    "block": block,
                },
            ),
        )
        plan_rows = session.index["blocks"][block]["packed_rows"] - 2 * MEDIA_ROWS
        assert cache.length + plan_rows <= session.window_tokens
        assert [group["block"] for group in cache.groups[1:]] == list(
            range(start, block + 1)
        )
    session.window_tokens = 2808
    with pytest.raises(ValueError, match="cannot fit"):
        session.window_start(5)


@pytest.mark.parametrize("capacity_tokens", [0, 32])
def test_attention_workspace_preserves_history_across_denoise_and_eviction(
    capacity_tokens: int,
) -> None:
    generator = torch.Generator().manual_seed(320)
    prefix = tuple(torch.randn(1, 5, 2, 4, generator=generator) for _ in range(2))
    history = LayerKV().append(prefix)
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
        for expected, value in zip(history.concatenate(current), actual):
            torch.testing.assert_close(value, expected, rtol=0, atol=0)
        if step == 1:
            history = history.append(tuple(tensor.clone() for tensor in current))
        elif step == 2:
            history = history.select_ranges([(0, 2), (5, 8)])
        else:
            pass
    for actual, expected in zip(prefix, saved_prefix):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    other_session = LayerKV().append(tuple(-tensor for tensor in prefix))
    for expected, actual in zip(
        other_session.concatenate(current),
        workspace.concatenate(other_session, current),
    ):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "ranges", [[], [(0, 2), (2, 5), (8, 12)], [(1, 3), (6, 11)], [(5, 8)], [(0, 12)]]
)
def test_chunked_kv_selection_matches_the_copying_selection(
    ranges: list[tuple[int, int]],
) -> None:
    generator = torch.Generator().manual_seed(923)
    chunks = tuple(
        tuple(torch.randn(1, length, 2, 4, generator=generator) for _ in range(2))
        for length in (5, 3, 4)
    )
    expected = LayerKV(chunks).select_ranges(ranges)
    actual = ChunkedLayerKV(chunks).select_ranges(ranges)
    tail = tuple(torch.randn(1, 2, 2, 4, generator=generator) for _ in range(2))
    actual = actual.append(tail)
    expected = expected.append(tail)
    for left, right in zip(joined(expected), joined(actual)):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    assert isinstance(actual, ChunkedLayerKV)
    for retained in actual.chunks[:-1]:
        if retained[0].numel() and not any(
            retained[0] is source[0] for source in chunks
        ):
            assert all(
                retained[0].untyped_storage().data_ptr()
                != source[0].untyped_storage().data_ptr()
                for source in chunks
            )
        else:
            pass
