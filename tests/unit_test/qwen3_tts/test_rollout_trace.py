# SPDX-License-Identifier: Apache-2.0
"""Contracts of the rollout a finished Qwen3-TTS request returns: the action rows and mask of the trace, and its way through the vocoder."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sglang_omni.models.qwen3_tts.payload_types import Qwen3TTSState
from sglang_omni.models.qwen3_tts.request_builders import (
    Qwen3TTSSGLangRequestData,
    apply_sglang_qwen3_tts_result,
)
from sglang_omni.models.qwen3_tts.streaming_vocoder import (
    Qwen3TTSStreamingVocoderScheduler,
)
from sglang_omni.proto import OmniRequest, StagePayload

EOS = 2150
VOCAB_SIZE = 3072
FRAMES = [[5, 6, 7], [8, 9, 10]]
FRAME_LOGPROBS = [[-0.5, -1.0, -1.5], [-2.0, -2.5, -3.0]]
EOS_LOGPROB = -0.25


def finished_payload(
    *,
    semantic_ids: list[int],
    semantic_logprobs: list[float] | None,
) -> StagePayload:
    """The talker's result for FRAMES, with the ids and logprobs its first codebook drew."""
    payload = StagePayload(
        request_id="rollout", request=OmniRequest(inputs="target"), data={}
    )
    data = Qwen3TTSSGLangRequestData(
        req=SimpleNamespace(vocab_size=VOCAB_SIZE),
        finish_reason="stop",
        output_ids=semantic_ids,
        output_codes=[torch.tensor(frame) for frame in FRAMES],
        ref_code=torch.tensor([[1, 2, 3]]),
        ref_code_len=1,
        return_omni_rollout=True,
        return_logprob=semantic_logprobs is not None,
    )
    if semantic_logprobs is not None:
        data.output_token_logprobs = [
            [logprob, token_id]
            for logprob, token_id in zip(semantic_logprobs, semantic_ids)
        ]
        data.subtalker_logprobs = [torch.tensor(row[1:]) for row in FRAME_LOGPROBS]
    else:
        pass
    return apply_sglang_qwen3_tts_result(payload, data)


def test_the_eos_step_is_an_action_of_the_first_codebook_only() -> None:
    trace = finished_payload(
        semantic_ids=[5, 8, EOS], semantic_logprobs=[-0.5, -2.0, EOS_LOGPROB]
    ).data["omni_rollout"]

    (stream,) = trace["action_streams"]
    assert stream["shape"] == [3, 3]
    assert stream["actions"] == [*FRAMES, [EOS, 0, 0]]
    assert stream["logprobs"] == [*FRAME_LOGPROBS, [EOS_LOGPROB, 0.0, 0.0]]
    assert stream["action_mask"] == [[1, 1, 1], [1, 1, 1], [1, 0, 0]]
    assert trace["total_action_count"] == 7
    assert stream["vocab_size"] == VOCAB_SIZE


def test_a_rollout_cut_at_its_length_has_no_stop_row() -> None:
    trace = finished_payload(semantic_ids=[5, 8], semantic_logprobs=[-0.5, -2.0]).data[
        "omni_rollout"
    ]

    (stream,) = trace["action_streams"]
    assert stream["actions"] == FRAMES
    assert stream["logprobs"] == FRAME_LOGPROBS
    assert stream["action_mask"] == [[1, 1, 1], [1, 1, 1]]


def test_a_rollout_without_logprobs_keeps_its_actions() -> None:
    trace = finished_payload(semantic_ids=[5, 8, EOS], semantic_logprobs=None).data[
        "omni_rollout"
    ]

    (stream,) = trace["action_streams"]
    assert stream["logprobs"] is None
    assert stream["actions"] == [*FRAMES, [EOS, 0, 0]]


def test_a_non_finite_logprob_of_an_action_is_refused() -> None:
    with pytest.raises(ValueError, match="non-finite"):
        finished_payload(semantic_ids=[5, 8], semantic_logprobs=[-0.5, float("-inf")])


def test_the_vocoder_returns_the_trace_beside_streamed_and_whole_audio() -> None:
    scheduler = Qwen3TTSStreamingVocoderScheduler.__new__(
        Qwen3TTSStreamingVocoderScheduler
    )
    scheduler.sample_rate = 24000
    payload = finished_payload(
        semantic_ids=[5, 8, EOS], semantic_logprobs=[-0.5, -2.0, EOS_LOGPROB]
    )
    trace = payload.data["omni_rollout"]

    streamed = scheduler.final_result_data("rollout", payload, SimpleNamespace())
    scheduler.store_audio_result(
        payload,
        Qwen3TTSState.from_dict(payload.data),
        np.zeros(4, dtype=np.float32),
        24000,
    )

    assert streamed["omni_rollout"] == trace
    assert payload.data["omni_rollout"] == trace
