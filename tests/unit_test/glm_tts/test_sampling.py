# SPDX-License-Identifier: Apache-2.0
"""Check GLM-TTS per-row constraints without relying on random draws."""

from unittest.mock import Mock

import pytest
import torch

from sglang_omni.models.glm_tts import engine, sampling
from sglang_omni.models.glm_tts.constants import (
    END_OF_AUDIO,
    SPEECH_TOKEN_START,
    VOCAB_SIZE,
)
from sglang_omni.models.glm_tts.preprocessing import GlmTtsState
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.scheduling.types import SchedulerRequest


def test_per_row_stop_mask_and_padding() -> None:
    logits = torch.full((3, VOCAB_SIZE), -torch.inf)
    # note (Haoyang Ping): Neither Llama EOS nor vocabulary padding may stop speech.
    logits[:, 2] = 40
    logits[:, -1] = 80
    logits[:, END_OF_AUDIO] = 20
    logits[0, SPEECH_TOKEN_START] = 10
    logits[2, SPEECH_TOKEN_START + 32767] = 30
    result = sampling.sample_speech(
        logits,
        torch.full((3, sampling.HISTORY_SIZE), -1),
        torch.tensor([False, True, False]),
    )
    assert result.tolist() == [
        SPEECH_TOKEN_START,
        END_OF_AUDIO,
        SPEECH_TOKEN_START + 32767,
    ]


def test_repetition_redraw_uses_complete_eligible_distribution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    probabilities: list[torch.Tensor] = []

    def draw(distribution: torch.Tensor) -> torch.Tensor:
        probabilities.append(distribution)
        return torch.full((2, 1), len(probabilities) - 1)

    monkeypatch.setattr(sampling, "draw", draw)
    logits = torch.full((2, VOCAB_SIZE), -torch.inf)
    logits[:, SPEECH_TOKEN_START : SPEECH_TOKEN_START + 40] = 0
    logits[:, SPEECH_TOKEN_START] = 0.1
    history = torch.full((2, sampling.HISTORY_SIZE), -1)
    history[0, -1] = SPEECH_TOKEN_START
    result = sampling.sample_speech(logits, history, torch.zeros(2, dtype=torch.bool))
    assert result.tolist() == [SPEECH_TOKEN_START + 1, SPEECH_TOKEN_START]
    nucleus, redraw = probabilities
    # note (Haoyang Ping): With forty nearly uniform tokens, a top-k softmax would truncate the nucleus at twenty tokens.
    assert torch.count_nonzero(nucleus[0]) == 25
    assert torch.count_nonzero(redraw[0]) == 40
    assert redraw[0, 0] > 0


def test_reordered_batch_uses_each_requests_own_history_and_stop_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests: list[SchedulerRequest] = []
    for index in range(2):
        state = GlmTtsState(
            input_ids=[SPEECH_TOKEN_START + 23],
            min_speech_tokens=index + 1,
            max_speech_tokens=12,
        )
        payload = StagePayload(str(index), OmniRequest(""), state.to_dict())
        request = engine.build_request(payload)
        request.output_ids.append(SPEECH_TOKEN_START + index)
        requests.append(SchedulerRequest(str(index), data=request))

    def probe(
        logits: torch.Tensor, history: torch.Tensor, can_stop: torch.Tensor
    ) -> torch.Tensor:
        assert logits.shape == (2, VOCAB_SIZE)
        assert (history[:, 1:] == -1).all()
        return torch.where(can_stop, END_OF_AUDIO, history[:, 0])

    monkeypatch.setattr(engine, "sample_speech", probe)
    runner = engine.GlmTtsRunner.__new__(engine.GlmTtsRunner)
    output = Mock(next_token_logits=torch.empty(2, VOCAB_SIZE))
    first = runner.sample_next_token_ids(output, Mock(), None, requests)
    second = runner.sample_next_token_ids(output, Mock(), None, requests[::-1])
    assert first.tolist() == [END_OF_AUDIO, SPEECH_TOKEN_START + 1]
    assert second.tolist() == first.flip(0).tolist()
