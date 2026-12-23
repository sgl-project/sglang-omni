# SPDX-License-Identifier: Apache-2.0
"""AmphionLive 9B frame retention and partial RoPE."""

from unittest.mock import Mock

import pytest
import torch
from sglang.srt.managers.schedule_batch import Req, ReqKvInfo
from sglang.srt.sampling.sampling_params import SamplingParams

from sglang_omni.models.amphionlive.config import AmphionLiveWindow
from sglang_omni.models.amphionlive.prefill_fusion import (
    AmphionLiveUnitRequestData,
    slice_fusion_suffix,
)
from sglang_omni.models.amphionlive.session_adapters import AmphionLiveThinkerAdapter
from sglang_omni.models.amphionlive.spec import DecodePresetSpec
from sglang_omni.proto.request import OmniRequest
from sglang_omni.proto.session import SessionIdentity, TimedChunk


@pytest.fixture
def adapter() -> AmphionLiveThinkerAdapter:
    return AmphionLiveThinkerAdapter(
        Mock(),
        Mock(),
        spec=Mock(
            fusion_window_frames=2, decode_preset=DecodePresetSpec(), pad_token_id=0
        ),
        layout=Mock(),
        tokenizer=Mock(bos_token_id=1),
        context_length=1024,
        prefill_coalesce_wait_ms=0,
        window=AmphionLiveWindow(
            sliding_window_mode="basic", window_high_tokens=8, window_low_tokens=6
        ),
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
    adapter.layout.system_token_ids.return_value = [0, 1]
    scheduler = Mock()
    retained = ReqKvInfo(req_pool_idx=0)
    scheduler.tree_cache.session_records.return_value = {session.id: retained}
    adapter.bind_scheduler(scheduler)
    adapter.open(session, OmniRequest(None))
    state = adapter.states[session]
    state.frame_starts.extend([(2, 1), (5, 3)])
    state.fusion_rows = list(torch.arange(8).split([2, 2, 1, 3]))
    state.position_count = 8

    checkpoint = adapter.checkpoints[session]
    checkpoint.begin(state, TimedChunk("audio", 160, 80, 2, b""))
    request = AmphionLiveUnitRequestData(req=Req("next", "", [8], SamplingParams()))
    cut = adapter.plan_history_cut(session, request, 8, 1024)
    assert cut is not None
    adapter.on_history_cut(session, cut)
    assert scheduler.recheck_inbox_before_prefill is True
    state.fusion_rows.append(torch.tensor([8]))
    state.position_count += 1
    checkpoint.restore(state)

    assert torch.cat(slice_fusion_suffix(state, 0, 5)).tolist() == [0, 1, 5, 6, 7]
    assert adapter.plan_history_cut(session, request, 5, 1024) is None
