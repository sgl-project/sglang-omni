# SPDX-License-Identifier: Apache-2.0
"""AmphionLive 9B frame retention and partial RoPE."""

from copy import copy
from unittest.mock import Mock

import pytest
import torch

from sglang_omni.models.amphionlive.config import AmphionLiveWindow
from sglang_omni.models.amphionlive.session_adapters import AmphionLiveThinkerAdapter
from sglang_omni.models.amphionlive.session_requests import FrameCheckpoint
from sglang_omni.models.amphionlive.spec import DecodePresetSpec
from sglang_omni.models.amphionlive.thinker_state import AmphionLiveSessionState
from sglang_omni.proto.session import SessionIdentity, TimedChunk


@pytest.fixture
def adapter() -> AmphionLiveThinkerAdapter:
    return AmphionLiveThinkerAdapter(
        Mock(),
        Mock(),
        spec=Mock(fusion_window_frames=2),
        layout=Mock(),
        tokenizer=Mock(bos_token_id=1),
        context_length=1024,
        prefill_coalesce_wait_ms=0,
        window=AmphionLiveWindow(window_high_tokens=8, window_low_tokens=6),
        cos_sin_cache=torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
    )


def test_cut_rotates_only_the_rotary_prefix(adapter: AmphionLiveThinkerAdapter) -> None:
    keys = torch.tensor([[[1.0, 2.0, 3.0, 4.0]]]).expand(3, -1, -1)
    shifted = adapter.shift_key_positions(keys, torch.tensor([1, 0, -1]))
    assert shifted[:, 0].tolist() == [
        [2.0, -1.0, 3.0, 4.0],
        [1.0, 2.0, 3.0, 4.0],
        [-2.0, 1.0, 3.0, 4.0],
    ]


def test_abort_after_cut_keeps_prefix_and_latest_frame(
    adapter: AmphionLiveThinkerAdapter,
) -> None:
    session = SessionIdentity("call")
    state = AmphionLiveSessionState(
        decode_preset=DecodePresetSpec(),
        system_ids=[0, 1],
        previous_token_id=0,
        idle_pause=False,
        replay_barge_in=False,
        position_count=8,
        frame_starts=[(2, 1), (5, 3)],
        fusion_rows=list(torch.arange(8).split([2, 2, 1, 3])),
    )
    adapter.states[session] = state
    adapter.scheduler = Mock()
    adapter.scheduler.tree_cache.session_records.return_value = {
        session.id: Mock(holds_kv=True)
    }
    checkpoint = FrameCheckpoint(saved=copy(state))
    adapter.checkpoints[session] = checkpoint
    checkpoint.begin(state, TimedChunk("audio", 160, 80, 2, b""))
    request = Mock(req=Mock(origin_input_ids=[8]))
    cut = adapter.plan_history_cut(session, request, 8, 1024)
    assert cut is not None
    adapter.on_history_cut(session, cut)
    state.fusion_rows.append(torch.tensor([8]))
    state.position_count += 1
    checkpoint.restore(state)
    assert torch.cat(state.fusion_rows).tolist() == [0, 1, 5, 6, 7]
    assert state.position_count == 5
