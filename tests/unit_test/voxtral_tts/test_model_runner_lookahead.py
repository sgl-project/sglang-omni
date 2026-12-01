# SPDX-License-Identifier: Apache-2.0
"""Tests for Voxtral-TTS decode feedback state and the lookahead launch/resolve."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from sglang_omni.models.voxtral_tts.acoustic_transformer import AudioSpecialTokens
from sglang_omni.models.voxtral_tts.model_runner import VoxtralTTSModelRunner
from sglang_omni.models.voxtral_tts.sglang_model import VoxtralSGLangTTSModel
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
    runner.collect_audio_step(result, collect_batch)

    decode_batch = SimpleNamespace(req_pool_indices=torch.tensor([7, 3]))
    requests = [SimpleNamespace(data=SimpleNamespace()) for _ in range(2)]
    runner.before_decode(decode_batch, None, requests)

    assert runner.model.decode_input_embed_buffer[:2].tolist() == [
        [2.0, 2.0, 2.0],
        [1.0, 1.0, 1.0],
    ]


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
    runner.collect_audio_step(result, batch)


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


@pytest.mark.parametrize("finished_reason", ["finished", "retracted"])
def test_post_process_drops_overrun_rows(finished_reason: str) -> None:
    """A row past its stop is dropped; finished() covers both stops, end of audio and max_new_tokens."""
    runner = build_runner()
    result = build_result([[10, 2], [30, 4]])
    collect(runner, result, [0, 1])
    overrun = build_request(
        "overrun",
        finished=finished_reason != "retracted",
        retracted=finished_reason == "retracted",
    )
    overrun.data.stream = True
    neighbour = build_request("neighbour")
    neighbour.data.stream = True
    runner.post_process_outputs(
        result,
        SimpleNamespace(requests=[overrun, neighbour]),
        {
            "overrun": RequestOutput("overrun", data=10),
            "neighbour": RequestOutput("neighbour", data=30),
        },
    )

    assert overrun.data.output_codes == []
    assert overrun.data.stream_pending_rows == []
    assert [c.tolist() for c in neighbour.data.output_codes] == [[30, 4]]
    assert [r.tolist() for r in neighbour.data.stream_pending_rows] == [[30, 4]]


class QueuedAcousticTransformer:
    """Returns one queued code batch per call and counts the calls."""

    def __init__(self, *step_codes: list[list[int]]) -> None:
        self.step_codes = [torch.tensor(codes) for codes in step_codes]
        self.calls = 0

    def __call__(self, hidden: torch.Tensor) -> torch.Tensor:
        codes = self.step_codes[self.calls]
        self.calls += 1
        return codes


def sum_code_embedding(codes: torch.Tensor) -> torch.Tensor:
    return codes.to(torch.float32).unsqueeze(-1).expand(*codes.shape, 3)


def code_embedding(codes: list[int]) -> list[float]:
    return [float(sum(codes))] * 3


def build_lookahead_runner(
    acoustic_transformer: QueuedAcousticTransformer,
) -> VoxtralTTSModelRunner:
    runner = build_runner()
    runner.model.run_acoustic_transformer = acoustic_transformer
    runner.model.audio_token_embedding = sum_code_embedding
    # note (rongwen): unpinned staging pair, the CPU unit pod cannot pin memory.
    runner.host_staging_buffers = [
        torch.zeros(4, 2, dtype=torch.long) for _ in range(2)
    ]
    runner.staging_slot = 0
    runner.async_enabled = True
    runner.async_query_hit = 0
    runner.async_query_miss = 0
    return runner


def build_step(
    pool_rows: list[int], *, is_extend: bool = False
) -> tuple[SimpleNamespace, SimpleNamespace]:
    result = SimpleNamespace(
        logits_output=SimpleNamespace(hidden_states=torch.ones((len(pool_rows), 4))),
        next_token_ids=None,
    )
    forward_batch = SimpleNamespace(
        req_pool_indices=torch.tensor(pool_rows),
        forward_mode=SimpleNamespace(is_extend=lambda: is_extend),
    )
    return result, forward_batch


def launch_and_resolve(runner, result, forward_batch, requests) -> None:
    launch_buf = runner.post_decode_launch(result, forward_batch, requests)
    runner.post_decode_resolve(launch_buf, result, forward_batch, None, requests)


def process_from_host_ids(runner, result, requests) -> None:
    host_ids = runner.resolve_host_token_ids(result)
    outputs = {
        request.request_id: RequestOutput(request.request_id, data=int(token_id))
        for request, token_id in zip(requests, host_ids.tolist())
    }
    runner.post_process_outputs(result, SimpleNamespace(requests=requests), outputs)


def test_empty_launch_then_post_process_is_a_noop() -> None:
    """An empty launch collects nothing, so its result carries no codes to read."""
    runner = build_lookahead_runner(QueuedAcousticTransformer())
    result, forward_batch = build_step([])

    assert runner.post_decode_launch(result, forward_batch, []) is None
    runner.post_process_outputs(result, SimpleNamespace(requests=[]), {})

    assert runner.model.run_acoustic_transformer.calls == 0


def test_lookahead_launch_next_step_reads_previous_embedding() -> None:
    runner = build_lookahead_runner(QueuedAcousticTransformer([[10, 2]]))
    result, forward_batch = build_step([5])
    runner.post_decode_launch(result, forward_batch, [build_request("a")])

    _, next_forward_batch = build_step([5])
    runner.before_decode(next_forward_batch, None, [build_request("a")])

    assert runner.model.decode_input_embed_buffer[0].tolist() == code_embedding([10, 2])


def test_resolve_restores_stop_id_after_next_launch_overwrites() -> None:
    """A lagged resolve read the next launch's ids and missed the end of audio."""
    eos_id = AudioSpecialTokens.id(AudioSpecialTokens.end_audio)
    runner = build_lookahead_runner(QueuedAcousticTransformer([[eos_id, 2], [30, 4]]))
    result, forward_batch = build_step([0, 1])
    requests = [build_request("stopping"), build_request("neighbour")]
    launch_buf = runner.post_decode_launch(result, forward_batch, requests)

    result.next_token_ids.fill_(7)
    runner.post_decode_resolve(launch_buf, result, forward_batch, None, requests)
    process_from_host_ids(runner, result, requests)

    assert result.next_token_ids.tolist() == [eos_id, 30]
    assert requests[0].data.output_codes == []
    assert [c.tolist() for c in requests[1].data.output_codes] == [[30, 4]]


def test_lookahead_prefill_runs_acoustic_once() -> None:
    acoustic_transformer = QueuedAcousticTransformer([[10, 2]], [[99, 99]])
    runner = build_lookahead_runner(acoustic_transformer)
    result, forward_batch = build_step([3], is_extend=True)
    requests = [build_request("a")]

    runner.post_prefill(result, forward_batch, None, requests)
    launch_buf = runner.post_decode_launch(result, forward_batch, requests)

    assert acoustic_transformer.calls == 1
    assert launch_buf.codes.tolist() == [[10, 2]]
    assert runner.feedback_embeds[3].tolist() == code_embedding([10, 2])


def test_sync_prefill_does_not_leak_into_next_decode_launch() -> None:
    acoustic_transformer = QueuedAcousticTransformer([[10, 2]], [[50, 6]])
    runner = build_lookahead_runner(acoustic_transformer)
    requests = [build_request("a")]
    prefill_result, forward_batch = build_step([3], is_extend=True)
    runner.post_prefill(prefill_result, forward_batch, None, requests)

    decode_result, decode_forward_batch = build_step([3])
    launch_buf = runner.post_decode_launch(
        decode_result, decode_forward_batch, requests
    )

    assert acoustic_transformer.calls == 2
    assert launch_buf.codes.tolist() == [[50, 6]]
    assert runner.feedback_embeds[3].tolist() == code_embedding([50, 6])


def test_lookahead_prefill_then_decode_reads_new_slot() -> None:
    runner = build_lookahead_runner(QueuedAcousticTransformer([[10, 2]]))
    runner.feedback_embeds[2] = 9.0
    result, forward_batch = build_step([2], is_extend=True)
    requests = [build_request("new")]
    runner.post_prefill(result, forward_batch, None, requests)
    runner.post_decode_launch(result, forward_batch, requests)

    _, decode_forward_batch = build_step([2])
    runner.before_decode(decode_forward_batch, None, requests)

    assert runner.model.decode_input_embed_buffer[0].tolist() == code_embedding([10, 2])


def test_launch_stages_host_codes_only_when_streaming(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = build_lookahead_runner(
        QueuedAcousticTransformer(
            [[10, 2], [30, 4]], [[50, 6], [70, 8]], [[90, 1], [11, 3]], [[13, 5]]
        )
    )
    streaming = build_request("streaming")
    streaming.data.stream = True
    silent = build_request("silent")
    requests = [streaming, silent]
    original_to = torch.Tensor.to

    def to_without_host_copy(tensor, *args, **kwargs):
        targets = [*args, kwargs.get("device")]
        assert not any(str(target) == "cpu" for target in targets)
        return original_to(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", to_without_host_copy)
    result, forward_batch = build_step([0, 1])
    launch_buf = runner.post_decode_launch(result, forward_batch, requests)
    assert launch_buf.host_codes is not None
    next_result, next_forward_batch = build_step([0, 1])
    runner.post_decode_launch(next_result, next_forward_batch, requests)
    runner.post_decode_resolve(launch_buf, result, forward_batch, None, requests)
    process_from_host_ids(runner, result, requests)
    after_next_result, after_next_forward_batch = build_step([0, 1])
    runner.post_decode_launch(after_next_result, after_next_forward_batch, requests)

    assert [r.tolist() for r in streaming.data.stream_pending_rows] == [[10, 2]]
    assert silent.data.stream_pending_rows == []
    assert [c.tolist() for c in silent.data.output_codes] == [[30, 4]]

    silent_result, silent_forward_batch = build_step([1])
    silent_launch_buf = runner.post_decode_launch(
        silent_result, silent_forward_batch, [silent]
    )
    assert silent_launch_buf.host_codes is None


def test_launch_matches_sync_collect_on_eager_fallback() -> None:
    def acoustic_transformer(hidden: torch.Tensor) -> torch.Tensor:
        return (hidden[:, :2] * torch.tensor([3.0, 5.0])).to(torch.long)

    hidden_states = torch.tensor([[1.0, 2.0, 0.0, 0.0], [4.0, 1.0, 0.0, 0.0]])
    runs = []
    for use_lookahead in (False, True):
        runner = build_lookahead_runner(QueuedAcousticTransformer())
        model = runner.model
        model.acoustic_graphs = {}
        model.acoustic_transformer = acoustic_transformer
        model.run_acoustic_transformer = (
            lambda hidden, model=model: VoxtralSGLangTTSModel.run_acoustic_transformer(
                model, hidden
            )
        )
        streaming = build_request("streaming")
        streaming.data.stream = True
        requests = [streaming, build_request("silent")]
        result = SimpleNamespace(
            logits_output=SimpleNamespace(hidden_states=hidden_states.clone()),
            next_token_ids=None,
        )
        forward_batch = SimpleNamespace(
            req_pool_indices=torch.tensor([6, 1]),
            forward_mode=SimpleNamespace(is_extend=lambda: False),
        )
        if use_lookahead:
            launch_and_resolve(runner, result, forward_batch, requests)
            process_from_host_ids(runner, result, requests)
        else:
            runner.post_decode(result, forward_batch, None, requests)
            outputs = {
                request.request_id: RequestOutput(request.request_id, data=token_id)
                for request, token_id in zip(requests, result.next_token_ids.tolist())
            }
            runner.post_process_outputs(
                result, SimpleNamespace(requests=requests), outputs
            )
        runs.append(
            (
                [[c.tolist() for c in r.data.output_codes] for r in requests],
                [[c.tolist() for c in r.data.stream_pending_rows] for r in requests],
                runner.feedback_embeds.tolist(),
            )
        )

    assert runs[0] == runs[1]
    assert runs[0][0] == [[[3, 10]], [[12, 5]]]
