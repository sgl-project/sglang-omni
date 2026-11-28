# SPDX-License-Identifier: Apache-2.0
"""Tests for Voxtral-TTS device-resident decode feedback state."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from sglang_omni.models.voxtral_tts.acoustic_transformer import AudioSpecialTokens
from sglang_omni.models.voxtral_tts.model_runner import VoxtralTTSModelRunner
from sglang_omni.scheduling.types import RequestOutput


def build_runner() -> VoxtralTTSModelRunner:
    runner = VoxtralTTSModelRunner.__new__(VoxtralTTSModelRunner)
    runner.model = SimpleNamespace(
        hidden_size=3,
        decode_input_embed_buffer=torch.zeros(4, 3),
        run_acoustic_transformer=lambda hidden: torch.tensor([[1, 2], [3, 4]]),
        audio_token_embedding=lambda codes: torch.tensor(
            [[[[1.0, 1.0, 1.0]]], [[[2.0, 2.0, 2.0]]]]
        ),
    )
    runner.feedback_embeds = torch.zeros(8, 3)
    return runner


def test_feedback_follows_request_across_reordered_batch() -> None:
    runner = build_runner()
    result = SimpleNamespace(
        logits_output=SimpleNamespace(hidden_states=torch.ones((2, 4))),
        next_token_ids=None,
    )
    collect_batch = SimpleNamespace(req_pool_indices=torch.tensor([3, 7]))
    runner.collect_audio_step(result, collect_batch, None, [])

    decode_batch = SimpleNamespace(req_pool_indices=torch.tensor([7, 3]))
    requests = [SimpleNamespace(data=SimpleNamespace()) for _ in range(2)]
    runner.before_decode(decode_batch, None, requests)

    assert runner.model.decode_input_embed_buffer[:2].tolist() == [
        [2.0, 2.0, 2.0],
        [1.0, 1.0, 1.0],
    ]


def test_before_decode_reads_device_state_without_queue() -> None:
    runner = build_runner()
    runner.feedback_embeds[4] = 5.0
    decode_batch = SimpleNamespace(req_pool_indices=torch.tensor([4]))
    request = SimpleNamespace(data=SimpleNamespace())
    assert not hasattr(request.data, "pending_feedback_queue")

    runner.before_decode(decode_batch, None, [request])

    assert runner.model.decode_input_embed_buffer[0].tolist() == [5.0, 5.0, 5.0]


def build_result(codes: list[list[int]]) -> SimpleNamespace:
    runner_codes = torch.tensor(codes)
    return SimpleNamespace(
        logits_output=SimpleNamespace(hidden_states=torch.ones((len(codes), 4))),
        next_token_ids=None,
        codes=runner_codes,
    )


def build_request(
    request_id: str, *, finished: bool = False, retracted: bool = False
) -> SimpleNamespace:
    req = SimpleNamespace(finished=lambda: finished, is_retracted=retracted)
    data = SimpleNamespace(
        req=req, output_codes=[], stream=False, stream_pending_rows=[]
    )
    return SimpleNamespace(request_id=request_id, data=data)


def collect(runner, result, pool_rows) -> None:
    runner.model.run_acoustic_transformer = lambda hidden: result.codes
    batch = SimpleNamespace(req_pool_indices=torch.tensor(pool_rows))
    runner.collect_audio_step(result, batch, None, [])


def test_two_steps_in_flight_keep_their_own_codes() -> None:
    runner = build_runner()
    step_n = build_result([[10, 2], [30, 4]])
    step_next = build_result([[50, 6], [70, 8]])
    collect(runner, step_n, [0, 1])
    collect(runner, step_next, [0, 1])
    requests = [build_request("a"), build_request("b")]

    runner.post_process_outputs(
        step_n,
        SimpleNamespace(requests=requests),
        {"a": RequestOutput("a", data=10), "b": RequestOutput("b", data=30)},
    )

    assert [c.tolist() for c in requests[0].data.output_codes] == [[10, 2]]
    assert [c.tolist() for c in requests[1].data.output_codes] == [[30, 4]]


@pytest.mark.parametrize(
    "finished_reason", ["end_of_audio", "max_new_tokens", "retracted"]
)
def test_post_process_drops_overrun_rows(finished_reason: str) -> None:
    runner = build_runner()
    result = build_result([[10, 2], [30, 4]])
    collect(runner, result, [0, 1])
    eos_id = AudioSpecialTokens.id(AudioSpecialTokens.end_audio)
    overrun = build_request(
        "overrun",
        finished=finished_reason != "retracted",
        retracted=finished_reason == "retracted",
    )
    overrun.data.stream = True
    neighbour = build_request("neighbour")
    neighbour.data.stream = True
    overrun_token = eos_id if finished_reason == "end_of_audio" else 10

    runner.post_process_outputs(
        result,
        SimpleNamespace(requests=[overrun, neighbour]),
        {
            "overrun": RequestOutput("overrun", data=overrun_token),
            "neighbour": RequestOutput("neighbour", data=30),
        },
    )

    assert overrun.data.output_codes == []
    assert overrun.data.stream_pending_rows == []
    assert [c.tolist() for c in neighbour.data.output_codes] == [[30, 4]]
    assert [r.tolist() for r in neighbour.data.stream_pending_rows] == [[30, 4]]
