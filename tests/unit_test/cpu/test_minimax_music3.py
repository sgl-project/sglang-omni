# SPDX-License-Identifier: Apache-2.0
"""CPU platform adaptation tests for MiniMax Music 3."""

from __future__ import annotations

import torch

from sglang_omni.models.minimax_music3.chunking import ChunkWindow
from sglang_omni.models.minimax_music3.model_runner import (
    MiniMaxMusic3ARState,
    MiniMaxMusic3ModelRunner,
)


def test_window_is_emitted_from_cpu_hidden_states() -> None:
    runner = MiniMaxMusic3ModelRunner.__new__(MiniMaxMusic3ModelRunner)
    runner.dump_dir = None
    ar_state = MiniMaxMusic3ARState(sampling_seed=1, seed=7, decode_limit=3)
    frames = torch.arange(3 * 4, dtype=torch.float32).reshape(3, 1, 4)
    for frame_hidden in frames:
        ar_state.frames.append(frame_hidden)

    runner.emit_window(
        "song", ar_state, ChunkWindow(0, 0, 3, True, True), is_final=True
    )

    (chunk, metadata) = ar_state.pending_chunks[0]
    torch.testing.assert_close(chunk, frames.transpose(0, 1))
    assert (metadata["start_frame"], metadata["end_frame"]) == (0, 3)
    assert metadata["is_final"] is True
