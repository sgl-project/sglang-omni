# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
from queue import Empty, Queue
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sglang_omni.models.fun_cosyvoice3 import stages, streaming_vocoder
from sglang_omni.models.fun_cosyvoice3.model_runner import FunCosyVoice3ModelRunner
from sglang_omni.models.fun_cosyvoice3.payload_types import FunCosyVoice3State
from sglang_omni.models.fun_cosyvoice3.prefix_cache import BLOCK_FRAMES, PrefixCacheRow
from sglang_omni.models.fun_cosyvoice3.request_builders import (
    CosyVoice3SGLangRequestData,
)
from sglang_omni.models.fun_cosyvoice3.sglang_model import EOS_ID, VOCAB_SIZE
from sglang_omni.models.fun_cosyvoice3.streaming import (
    PRE_LOOKAHEAD_LEN,
    TOKEN_HOP_LEN,
    first_ar_flush_tokens,
    next_stream_hop_len,
    pad_flow_prompt_to_hop,
    prompt_token_pad,
    stream_hop_len,
    tokens_needed_for_causal_chunk,
)
from sglang_omni.models.fun_cosyvoice3.streaming_vocoder import (
    CosyVoice3StreamState,
    FunCosyVoice3StreamingVocoderScheduler,
)
from sglang_omni.pipeline.stage.stream_queue import StreamItem
from sglang_omni.proto import OmniRequest, StagePayload
from sglang_omni.scheduling.message import IncomingMessage, OutgoingMessage
from sglang_omni.scheduling.types import SpecTokensDetailsDict
from tests.unit_test.fun_cosyvoice3.test_flow_batch import FakeFlow as _PackedFlow
from tests.unit_test.fun_cosyvoice3.test_vocoder import FakeHiFT as _FakeHiFT

AR_INITIAL_FLUSH_TOKENS = TOKEN_HOP_LEN + PRE_LOOKAHEAD_LEN
AR_FOLLOWUP_FLUSH_TOKENS = TOKEN_HOP_LEN
TOKEN_MEL_RATIO = 2


def test_stream_hop_math_matches_cosyvoice3() -> None:
    assert prompt_token_pad(0) == 0
    assert prompt_token_pad(10) == 15
    assert prompt_token_pad(25) == 0
    assert prompt_token_pad(26) == 24
    assert stream_hop_len(0, hop_len=25, prompt_pad=15) == 40
    assert stream_hop_len(40, hop_len=25, prompt_pad=15) == 25
    assert next_stream_hop_len(25) == 50
    assert next_stream_hop_len(50) == 100
    assert next_stream_hop_len(100) == 100
    assert next_stream_hop_len(25, max_hop_len=50) == 50
    assert next_stream_hop_len(50, max_hop_len=50) == 50
    assert next_stream_hop_len(25, disable_growth=True) == 25
    assert tokens_needed_for_causal_chunk(0, hop_len=25, prompt_pad=0) == 28
    assert tokens_needed_for_causal_chunk(0, hop_len=25, prompt_pad=15) == 43
    assert first_ar_flush_tokens(0) == AR_INITIAL_FLUSH_TOKENS
    assert first_ar_flush_tokens(10) == AR_INITIAL_FLUSH_TOKENS
    assert first_ar_flush_tokens(25) == AR_INITIAL_FLUSH_TOKENS
    assert first_ar_flush_tokens(0, hop_len=15) == 18


def test_pad_flow_prompt_repeats_last_frame_to_hop_multiple() -> None:
    token = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]], dtype=torch.int32)
    feat = (
        torch.arange(10 * TOKEN_MEL_RATIO, dtype=torch.float32)
        .reshape(1, 10 * TOKEN_MEL_RATIO, 1)
        .repeat(1, 1, 80)
    )
    padded_token, padded_feat = pad_flow_prompt_to_hop(
        token, feat, token_mel_ratio=TOKEN_MEL_RATIO
    )
    assert tuple(padded_token.shape) == (1, 25)
    assert torch.equal(padded_token[:, :10], token)
    assert torch.equal(padded_token[:, 10:], torch.full((1, 15), 10, dtype=torch.int32))
    assert tuple(padded_feat.shape) == (1, 50, 80)
    assert torch.equal(padded_feat[:, :20], feat)
    assert torch.equal(padded_feat[:, 20:], feat[:, -1:, :].repeat(1, 30, 1))
    aligned_token, aligned_feat = pad_flow_prompt_to_hop(
        padded_token, padded_feat, token_mel_ratio=TOKEN_MEL_RATIO
    )
    assert torch.equal(aligned_token, padded_token)
    assert torch.equal(aligned_feat, padded_feat)


class FakeFlow(_PackedFlow):
    def __init__(self, *, token_mel_ratio: int) -> None:
        super().__init__(channels=80, token_mel_ratio=token_mel_ratio, max_frames=512)
        self.spk_embed_affine_layer = torch.nn.Linear(192, 80, bias=False)
        self.input_embedding = torch.nn.Embedding(VOCAB_SIZE, 80)


class FakeHiFT(_FakeHiFT):
    """One sample per mel frame."""

    upsample_rates = [1]
    istft_params = {"n_fft": 4, "hop_len": 1}


def drain(scheduler: FunCosyVoice3StreamingVocoderScheduler) -> list[OutgoingMessage]:
    messages: list[OutgoingMessage] = []
    while True:
        try:
            messages.append(scheduler.outbox.get_nowait())
        except Empty:
            return messages


def serve(scheduler: FunCosyVoice3StreamingVocoderScheduler) -> int:
    steps = 0
    while True:
        try:
            msg = scheduler.get_batch_message()
        except Empty:
            if not scheduler.has_ready_work():
                return steps
            scheduler.run_ready_step()
            steps += 1
            continue
        scheduler.handle_message(msg, None)


class Clock:
    def __init__(self, now: float = 1000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def waveform(data: dict) -> np.ndarray:
    return np.frombuffer(data["audio_waveform"], dtype=np.float32).reshape(
        data["audio_waveform_shape"]
    )


def make_scheduler(
    *,
    token_mel_ratio: int = TOKEN_MEL_RATIO,
    **scheduler_kwargs,
) -> tuple[FakeFlow, FunCosyVoice3StreamingVocoderScheduler]:
    flow = FakeFlow(token_mel_ratio=token_mel_ratio)
    return flow, FunCosyVoice3StreamingVocoderScheduler(
        stages.CosyVoice3Vocoder(
            stages.FunCosyVoice3Flow(flow, packed_estimator=flow.packed_estimator),
            FakeHiFT(),
        ),
        **scheduler_kwargs,
    )


def estimator_calls(flow: FakeFlow) -> list[dict]:
    return flow.packed_estimator.calls


def stream_ids(messages: list[OutgoingMessage]) -> list[str]:
    return [m.request_id for m in messages if m.type == "stream"]


def hop_frames(flow: FakeFlow) -> set[int]:
    return {
        length
        for call in estimator_calls(flow)
        if call["streaming"]
        for length in call["lengths"]
    }


def window_frames(flow: FakeFlow, tokens: int) -> int:
    return (TOKEN_HOP_LEN + tokens - PRE_LOOKAHEAD_LEN) * flow.token_mel_ratio


def model_runner() -> FunCosyVoice3ModelRunner:
    runner = object.__new__(FunCosyVoice3ModelRunner)
    runner.token_hop_len = TOKEN_HOP_LEN
    runner.ar_followup_flush_tokens = AR_FOLLOWUP_FLUSH_TOKENS
    runner.outbox = Queue()
    runner.vocoder_target = "vocoder"
    return runner


SPEC_TOKENS_DETAILS: SpecTokensDetailsDict = {
    "spec_accept_rate": 0.5,
    "spec_accept_length": 2.0,
    "spec_num_correct_drafts": 1,
    "spec_num_proposed_drafts": 2,
    "spec_verify_ct": 1,
    "spec_correct_drafts_histogram": [0, 1],
}


def stream_payload(
    request_id: str = "req-stream",
    *,
    codes: list[int] | None = None,
    prompt_feat_frames: int = TOKEN_HOP_LEN * TOKEN_MEL_RATIO,
    prompt_token_len: int = TOKEN_HOP_LEN,
    prompt_feat_dtype: torch.dtype = torch.float32,
) -> StagePayload:
    state = FunCosyVoice3State(
        text="hello",
        stream=True,
        audio_codes=None if codes is None else torch.tensor(codes, dtype=torch.long),
        flow_prompt_speech_token=torch.zeros(1, prompt_token_len, dtype=torch.int32),
        flow_prompt_speech_feat=torch.zeros(
            1, prompt_feat_frames, 80, dtype=prompt_feat_dtype
        ),
        flow_embedding=torch.ones(1, 192),
        finish_reason="length",
        spec_tokens_details=SPEC_TOKENS_DETAILS,
    )
    return StagePayload(
        request_id=request_id,
        request=OmniRequest(inputs="hello", params={"stream": True}),
        data=state.to_dict(),
    )


def item(tokens: list[int]) -> StreamItem:
    return StreamItem(
        chunk_id=0,
        data=torch.tensor(tokens, dtype=torch.long),
        from_stage="tts_engine",
        metadata={"modality": "audio_codes", "stream": True},
    )


@pytest.mark.parametrize("token_mel_ratio", [TOKEN_MEL_RATIO, 3])
def test_streaming_vocoder_emits_causal_chunk_then_finalizes_remainder(
    token_mel_ratio: int,
) -> None:
    flow, scheduler = make_scheduler(token_mel_ratio=token_mel_ratio)
    scheduler.handle_streaming_new_request(
        "req-stream",
        stream_payload(prompt_feat_frames=TOKEN_HOP_LEN * token_mel_ratio),
    )
    scheduler.handle_stream_chunk("req-stream", item(list(range(28))))
    assert drain(scheduler) == []
    assert serve(scheduler) == 1
    messages = drain(scheduler)
    assert [message.type for message in messages] == ["stream"]
    hold_frames = scheduler.vocoder.hift_hold_frames
    assert hop_frames(flow) == {window_frames(flow, 28)}
    assert waveform(messages[0].data).shape == (
        TOKEN_HOP_LEN * token_mel_ratio - hold_frames,
    )

    scheduler.handle_stream_done("req-stream")
    assert drain(scheduler) == []
    assert scheduler.stream_states["req-stream"].done is True
    assert serve(scheduler) == 1
    messages = drain(scheduler)
    assert [message.type for message in messages] == ["stream", "result"]
    assert estimator_calls(flow)[-1]["streaming"] is False
    assert waveform(messages[0].data).shape == (
        (28 - TOKEN_HOP_LEN) * token_mel_ratio + hold_frames,
    )
    assert messages[1].data.data["modality"] == "audio"
    assert messages[1].data.data["sample_rate"] == 24000
    assert messages[1].data.data["finish_reason"] == "length"
    assert messages[1].data.data["spec_tokens_details"] == SPEC_TOKENS_DETAILS
    assert "req-stream" not in scheduler.stream_states


def test_streamed_dubbing_returns_generated_transcript_after_audio() -> None:
    _, scheduler = make_scheduler()
    payload = stream_payload()
    payload.request.metadata["audio_transcript"] = "Translated speech"
    scheduler.handle_streaming_new_request("req-stream", payload)
    scheduler.handle_stream_chunk("req-stream", item(list(range(28))))
    serve(scheduler)
    scheduler.handle_stream_done("req-stream")
    serve(scheduler)
    messages = drain(scheduler)
    assert [message.type for message in messages] == ["stream", "stream", "result"]
    final = messages[-1].data.data
    assert final["modality"] == "text"
    assert final["text"] == "Translated speech"
    assert final["finish_reason"] == "length"


@pytest.mark.parametrize("token_mel_ratio", [TOKEN_MEL_RATIO, 3])
def test_streaming_vocoder_pads_prompt_and_decodes_first_hop_at_28(
    token_mel_ratio: int,
) -> None:
    flow, scheduler = make_scheduler(token_mel_ratio=token_mel_ratio)
    prompt_len = 10
    scheduler.handle_streaming_new_request(
        "req-pad",
        stream_payload(
            "req-pad",
            prompt_token_len=prompt_len,
            prompt_feat_frames=prompt_len * token_mel_ratio,
        ),
    )
    scheduler.handle_stream_chunk("req-pad", item(list(range(27))))
    assert serve(scheduler) == 0
    assert drain(scheduler) == []
    assert estimator_calls(flow) == []

    scheduler.handle_stream_chunk("req-pad", item([27]))
    assert serve(scheduler) == 1
    messages = drain(scheduler)
    assert [message.type for message in messages] == ["stream"]
    assert scheduler.stream_states["req-pad"].prompt_token.shape == (1, 25)
    assert scheduler.stream_states["req-pad"].prompt_feat.shape == (
        1,
        TOKEN_HOP_LEN * token_mel_ratio,
        80,
    )
    assert hop_frames(flow) == {window_frames(flow, 28)}
    assert waveform(messages[0].data).shape == (
        TOKEN_HOP_LEN * token_mel_ratio - scheduler.vocoder.hift_hold_frames,
    )


def test_model_runner_flushes_speech_tokens_and_skips_control_ids() -> None:
    runner = model_runner()
    data = CosyVoice3SGLangRequestData(
        stream_metadata={"modality": "audio_codes", "stream": True},
        flow_prompt_speech_token=torch.zeros(1, 0, dtype=torch.int32),
        flow_prompt_speech_feat=torch.zeros(1, 0, 80),
        flow_embedding=torch.ones(1, 192),
    )
    request = SimpleNamespace(request_id="req-ar", data=data)

    for token_id in range(AR_INITIAL_FLUSH_TOKENS - 1):
        runner.collect_tokens(
            SimpleNamespace(next_token_ids=torch.tensor([token_id])),
            None,
            None,
            [request],
        )
    assert runner.outbox.empty()

    runner.collect_tokens(
        SimpleNamespace(next_token_ids=torch.tensor([EOS_ID])),
        None,
        None,
        [request],
    )
    assert runner.outbox.empty()
    assert all(code < VOCAB_SIZE for code in data.output_codes)

    runner.collect_tokens(
        SimpleNamespace(next_token_ids=torch.tensor([7])),
        None,
        None,
        [request],
    )
    message = runner.outbox.get_nowait()
    assert message.type == "stream"
    assert message.target == "vocoder"
    assert message.metadata["stream"] is True
    assert message.metadata["flow_embedding"].shape == (1, 192)
    assert message.data.dtype == torch.long
    assert tuple(message.data.tolist()) == tuple(range(AR_INITIAL_FLUSH_TOKENS - 1)) + (
        7,
    )
    assert data.stream_code_next_flush == (
        AR_INITIAL_FLUSH_TOKENS + AR_FOLLOWUP_FLUSH_TOKENS
    )

    runner.on_request_finished("req-ar", data)
    assert runner.outbox.empty()


def test_speculative_silence_spans_a_chunk_and_keeps_the_last_speech_token() -> None:
    runner = model_runner()
    data = CosyVoice3SGLangRequestData(stream_metadata={"stream": True})
    request = SimpleNamespace(request_id="stream", data=data)
    speech = [7] * (AR_INITIAL_FLUSH_TOKENS - 5)
    assert feed_tokens(runner, request, speech + [1, 2, 28]) == []
    runner.on_speculative_tokens(request, [29, 55, 248, 494, 8, EOS_ID])
    runner.on_request_finished(request.request_id, data)

    first = runner.outbox.get_nowait()
    last = runner.outbox.get_nowait()
    assert first.data.tolist() == speech + [1, 2, 28, 29, 55]
    assert last.data.tolist() == [8]
    assert first.data.dtype == last.data.dtype == torch.long
    assert data.output_codes == speech + [1, 2, 28, 29, 55, 248, 494, 8]
    assert runner.outbox.empty()


def test_model_runner_first_flush_ignores_prompt_pad() -> None:
    runner = model_runner()
    prompt_len = 10
    data = CosyVoice3SGLangRequestData(
        stream_metadata={"modality": "audio_codes", "stream": True},
        flow_prompt_speech_token=torch.zeros(1, prompt_len, dtype=torch.int32),
        flow_prompt_speech_feat=torch.zeros(1, 1, 80),
        flow_embedding=torch.ones(1, 192),
    )
    request = SimpleNamespace(request_id="req-pad", data=data)
    first_flush = first_ar_flush_tokens(prompt_len)
    assert first_flush == AR_INITIAL_FLUSH_TOKENS

    early = feed_tokens(runner, request, list(range(first_flush - 1)))
    assert early == []
    assert data.stream_code_next_flush == first_flush

    ready = feed_tokens(runner, request, [7])
    assert len(ready) == 1
    assert tuple(ready[0].data.tolist()) == tuple(range(first_flush - 1)) + (7,)
    assert data.stream_code_next_flush == first_flush + AR_FOLLOWUP_FLUSH_TOKENS


def feed_tokens(
    runner: FunCosyVoice3ModelRunner,
    request: SimpleNamespace,
    token_ids: list[int],
) -> list[OutgoingMessage]:
    for token_id in token_ids:
        runner.collect_tokens(
            SimpleNamespace(next_token_ids=torch.tensor([token_id])),
            None,
            None,
            [request],
        )
    messages: list[OutgoingMessage] = []
    while True:
        try:
            messages.append(runner.outbox.get_nowait())
        except Empty:
            return messages


def to_stream_chunk(outgoing: OutgoingMessage, chunk_id: int) -> IncomingMessage:
    return IncomingMessage(
        request_id=outgoing.request_id,
        type="stream_chunk",
        data=StreamItem(
            chunk_id=chunk_id,
            data=outgoing.data,
            from_stage="tts_engine",
            metadata=outgoing.metadata,
        ),
    )


def test_ar_to_vocoder_grows_hops_then_finalizes_remainder() -> None:
    request_id = "req-hops"
    runner = model_runner()
    data = CosyVoice3SGLangRequestData(
        stream_metadata={"modality": "audio_codes", "stream": True},
        flow_prompt_speech_token=torch.zeros(1, TOKEN_HOP_LEN, dtype=torch.int32),
        flow_prompt_speech_feat=torch.zeros(1, TOKEN_HOP_LEN * TOKEN_MEL_RATIO, 80),
        flow_embedding=torch.ones(1, 192),
    )
    request = SimpleNamespace(request_id=request_id, data=data)
    flow, scheduler = make_scheduler()

    generated = list(range(AR_INITIAL_FLUSH_TOKENS + 2 * AR_FOLLOWUP_FLUSH_TOKENS))
    ar_messages = feed_tokens(runner, request, generated)
    assert len(ar_messages) == 3
    assert "flow_embedding" in ar_messages[0].metadata
    assert "flow_embedding" not in ar_messages[1].metadata

    pcm_chunks: list[np.ndarray] = []
    for chunk_id, outgoing in enumerate(ar_messages):
        scheduler.handle_message(to_stream_chunk(outgoing, chunk_id), None)
        serve(scheduler)
        for message in drain(scheduler):
            assert message.type == "stream"
            pcm_chunks.append(waveform(message.data))

    assert hop_frames(flow) == {window_frames(flow, 28), window_frames(flow, 78)}
    assert all(call["streaming"] for call in estimator_calls(flow))
    hold_frames = scheduler.vocoder.hift_hold_frames
    assert [chunk.shape[0] for chunk in pcm_chunks] == [
        TOKEN_HOP_LEN * TOKEN_MEL_RATIO - hold_frames,
        2 * TOKEN_HOP_LEN * TOKEN_MEL_RATIO,
    ]

    scheduler.handle_message(
        IncomingMessage(request_id=request_id, type="stream_done"), None
    )
    assert serve(scheduler) == 0
    assert drain(scheduler) == []

    scheduler.handle_message(
        IncomingMessage(
            request_id=request_id,
            type="new_request",
            data=stream_payload(request_id, codes=generated),
        ),
        None,
    )
    assert serve(scheduler) == 1
    final_messages = drain(scheduler)
    assert [message.type for message in final_messages] == ["stream", "result"]
    remainder = waveform(final_messages[0].data)
    assert remainder.shape == (PRE_LOOKAHEAD_LEN * TOKEN_MEL_RATIO + hold_frames,)
    assert estimator_calls(flow)[-1]["streaming"] is False
    total = np.concatenate(pcm_chunks + [remainder])
    assert total.shape == (len(generated) * TOKEN_MEL_RATIO,)


@pytest.mark.parametrize("codes", [None, []])
def test_streaming_vocoder_fallback_errors_on_empty_audio_codes(codes) -> None:
    _, scheduler = make_scheduler()
    scheduler.handle_streaming_new_request("req-empty", stream_payload(codes=codes))
    scheduler.handle_stream_done("req-empty")
    assert serve(scheduler) == 1
    messages = drain(scheduler)
    assert [message.type for message in messages] == ["error"]
    assert "no usable speech tokens" in str(messages[0].data)
    assert scheduler.is_aborted("req-empty")
    assert "req-empty" not in scheduler.stream_states


def test_equal_first_hops_share_one_causal_flow_batch() -> None:
    flow, scheduler = make_scheduler(max_batch_size=8)
    for request_id in ("req-a", "req-b"):
        scheduler.handle_streaming_new_request(request_id, stream_payload(request_id))
    for request_id in ("req-a", "req-b"):
        scheduler.ingest_stream_item(request_id, item(list(range(28))))
    with scheduler.state_lock:
        failed = scheduler.pump_streams()
    assert failed == []
    assert estimator_calls(flow)[0]["streaming"] is True
    assert len(estimator_calls(flow)[0]["lengths"]) == 4
    messages = drain(scheduler)
    assert [message.type for message in messages] == ["stream", "stream"]
    assert {waveform(message.data).shape[0] for message in messages} == {
        TOKEN_HOP_LEN * TOKEN_MEL_RATIO - scheduler.vocoder.hift_hold_frames
    }


def test_late_payloads_share_one_causal_flow_batch() -> None:
    flow, scheduler = make_scheduler(max_batch_size=8)
    for request_id in ("req-a", "req-b"):
        scheduler.ingest_stream_item(request_id, item(list(range(28))))
        scheduler.inbox.put(
            IncomingMessage(
                request_id=request_id,
                type="new_request",
                data=stream_payload(request_id),
            )
        )
    assert serve(scheduler) == 1
    assert estimator_calls(flow)[0]["streaming"] is True
    assert len(estimator_calls(flow)[0]["lengths"]) == 4
    messages = drain(scheduler)
    assert [message.type for message in messages] == ["stream", "stream"]


def test_queued_peer_chunk_is_ingested_before_the_first_hop_step() -> None:
    flow, scheduler = make_scheduler(max_batch_size=8)
    for request_id in ("req-a", "req-b"):
        scheduler.handle_streaming_new_request(request_id, stream_payload(request_id))
    scheduler.ingest_stream_item("req-a", item(list(range(28))))
    scheduler.inbox.put(
        IncomingMessage(
            request_id="req-b",
            type="stream_chunk",
            data=item(list(range(28))),
        )
    )
    assert serve(scheduler) == 1
    assert len(estimator_calls(flow)[0]["lengths"]) == 4


def test_mixed_prompt_follow_ups_share_one_causal_flow_batch() -> None:
    flow, scheduler = make_scheduler()
    payloads = {
        "req-a": stream_payload(
            "req-a",
            prompt_token_len=TOKEN_HOP_LEN,
            prompt_feat_frames=TOKEN_HOP_LEN * TOKEN_MEL_RATIO,
        ),
        "req-b": stream_payload(
            "req-b",
            prompt_token_len=TOKEN_HOP_LEN * 2,
            prompt_feat_frames=TOKEN_HOP_LEN * 2 * TOKEN_MEL_RATIO,
        ),
    }
    for request_id, payload in payloads.items():
        scheduler.handle_streaming_new_request(request_id, payload)
        scheduler.ingest_stream_item(request_id, item(list(range(28))))
    with scheduler.state_lock:
        failed = scheduler.pump_streams()
    assert failed == []
    first_calls = len(flow.packed_estimator.calls)
    assert len(flow.packed_estimator.calls[0]["lengths"]) == 4

    for request_id in payloads:
        scheduler.ingest_stream_item(request_id, item([i % 31 for i in range(28, 78)]))
    with scheduler.state_lock:
        failed = scheduler.pump_streams()
    assert failed == []
    follow_calls = flow.packed_estimator.calls[first_calls:]
    assert follow_calls
    assert follow_calls[0]["streaming"] is True
    assert len(follow_calls[0]["lengths"]) == 4


def test_backlogged_request_runs_one_hop_per_step() -> None:
    # note (guozhihao-224): 178 tokens cover first hop + two follow-ups
    # (28 / 78 / 178 windows). One step must advance only one hop.
    flow, scheduler = make_scheduler()
    scheduler.handle_streaming_new_request("req-a", stream_payload("req-a"))
    scheduler.ingest_stream_item("req-a", item(list(range(178))))
    with scheduler.state_lock:
        assert scheduler.pump_one_step() == []
    assert hop_frames(flow) == {window_frames(flow, 28)}
    state = scheduler.stream_states["req-a"]
    assert state.token_offset == TOKEN_HOP_LEN
    assert state.hop_len == next_stream_hop_len(TOKEN_HOP_LEN)

    with scheduler.state_lock:
        assert scheduler.pump_one_step() == []
    assert hop_frames(flow) == {window_frames(flow, 28), window_frames(flow, 78)}
    assert state.token_offset == TOKEN_HOP_LEN + next_stream_hop_len(TOKEN_HOP_LEN)


class PendingCopy:
    def __init__(self, log: list[str], label: str) -> None:
        self.log = log
        self.label = label

    def query(self) -> bool:
        return True

    def synchronize(self) -> None:
        self.log.append(f"read {self.label}")


def pending_copies(
    scheduler: FunCosyVoice3StreamingVocoderScheduler,
    monkeypatch: pytest.MonkeyPatch,
) -> list[str]:
    log: list[str] = []
    vocoder = scheduler.vocoder
    original_hift_step = vocoder.hift_step

    def hift_step(rows: list[stages.HiftStepRow]) -> stages.HiftStepSamples:
        samples = original_hift_step(rows)
        label = str(sum(entry.startswith("launch") for entry in log) + 1)
        log.append(f"launch {label}")
        return dataclasses.replace(samples, copy_done=PendingCopy(log, label))

    monkeypatch.setattr(vocoder, "hift_step", hift_step)
    return log


def test_next_step_launches_before_the_previous_step_is_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, scheduler = make_scheduler()
    log = pending_copies(scheduler, monkeypatch)
    for request_id in ("req-a", "req-b"):
        scheduler.handle_streaming_new_request(request_id, stream_payload(request_id))
    scheduler.ingest_stream_item("req-a", item(list(range(28))))
    with scheduler.state_lock:
        assert scheduler.pump_one_step() == []
    assert drain(scheduler) == []
    scheduler.ingest_stream_item("req-b", item(list(range(28))))
    with scheduler.state_lock:
        assert scheduler.pump_one_step() == []
    assert stream_ids(drain(scheduler)) == ["req-a"]
    with scheduler.state_lock:
        assert scheduler.pump_one_step() == []
        assert scheduler.pump_one_step() is None
    assert stream_ids(drain(scheduler)) == ["req-b"]
    assert log == ["launch 1", "launch 2", "read 1", "read 2"]


@pytest.mark.parametrize(
    ("enabled", "ready", "middle"),
    [
        (False, True, ["launch 3", "read 2"]),
        (True, False, ["launch 3", "read 2"]),
        (True, True, ["read 2", "launch 3"]),
    ],
)
def test_only_a_ready_continuation_can_overtake_the_next_launch(
    monkeypatch: pytest.MonkeyPatch, enabled: bool, ready: bool, middle: list[str]
) -> None:
    _, scheduler = make_scheduler(
        max_batch_size=1, prioritize_ready_continuations=enabled
    )
    log = pending_copies(scheduler, monkeypatch)
    monkeypatch.setattr(PendingCopy, "query", lambda self: ready)
    for request_id in ("req-a", "req-b"):
        scheduler.handle_streaming_new_request(request_id, stream_payload(request_id))
    scheduler.ingest_stream_item("req-a", item([i % 31 for i in range(78)]))
    with scheduler.state_lock:
        assert scheduler.pump_one_step() == []
        assert scheduler.pump_one_step() == []
    scheduler.ingest_stream_item("req-b", item(list(range(28))))
    with scheduler.state_lock:
        assert scheduler.pump_one_step() == []
        assert scheduler.pump_one_step() == []
        assert scheduler.pump_one_step() is None
    assert log == ["launch 1", "launch 2", "read 1", *middle, "read 3"]
    assert stream_ids(drain(scheduler)) == ["req-a", "req-a", "req-b"]


def test_a_final_launched_behind_its_hop_leaves_after_it_with_its_result_last(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    flow, scheduler = make_scheduler()
    log = pending_copies(scheduler, monkeypatch)
    scheduler.handle_streaming_new_request("req-a", stream_payload("req-a"))
    scheduler.ingest_stream_item("req-a", item(list(range(30))))
    scheduler.handle_stream_done("req-a")
    assert serve(scheduler) == 3
    assert [m.type for m in drain(scheduler)] == ["stream", "stream", "result"]
    assert log == ["launch 1", "launch 2", "read 1", "read 2"]
    assert estimator_calls(flow)[-1]["streaming"] is False
    assert "req-a" not in scheduler.stream_states


def test_a_stream_whose_first_hop_is_in_flight_ranks_started(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, scheduler = make_scheduler(max_batch_size=1)
    clock = Clock(999.0)
    scheduler.clock = clock
    pending_copies(scheduler, monkeypatch)
    for request_id in ("req-a", "req-c"):
        scheduler.handle_streaming_new_request(request_id, stream_payload(request_id))
    scheduler.ingest_stream_item("req-a", item([i % 31 for i in range(78)]))
    clock.now = 999.5
    scheduler.ingest_stream_item("req-c", item(list(range(28))))
    clock.now = 1000.0
    with scheduler.state_lock:
        assert scheduler.pump_streams() == []
    assert stream_ids(drain(scheduler)) == ["req-a", "req-a", "req-c"]


def test_a_stream_aborted_while_its_step_is_in_flight_gets_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, scheduler = make_scheduler()
    pending_copies(scheduler, monkeypatch)
    scheduler.handle_streaming_new_request("req-a", stream_payload("req-a"))
    scheduler.ingest_stream_item("req-a", item(list(range(28))))
    with scheduler.state_lock:
        assert scheduler.pump_one_step() == []
    scheduler.abort_state("req-a")
    with scheduler.state_lock:
        assert scheduler.pump_one_step() == []
        assert scheduler.pump_one_step() is None
    assert drain(scheduler) == []


def test_a_stream_whose_abort_lands_while_the_pump_holds_its_state_gets_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, scheduler = make_scheduler()
    pending_copies(scheduler, monkeypatch)
    scheduler.handle_streaming_new_request("req-a", stream_payload("req-a"))
    scheduler.ingest_stream_item("req-a", item(list(range(28))))
    with scheduler.state_lock:
        assert scheduler.pump_one_step() == []
        scheduler.record_aborted_request_id("req-a")
        assert scheduler.pump_one_step() == []
        assert scheduler.pump_one_step() is None
    assert drain(scheduler) == []


def test_a_failed_launch_still_sends_the_step_in_flight_before_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, scheduler = make_scheduler()
    log = pending_copies(scheduler, monkeypatch)
    for request_id in ("req-a", "req-b"):
        scheduler.handle_streaming_new_request(request_id, stream_payload(request_id))
    scheduler.ingest_stream_item("req-a", item(list(range(28))))
    with scheduler.state_lock:
        assert scheduler.pump_one_step() == []

    def hop_batch(items: list[stages.FlowBatchInput]) -> list[torch.Tensor]:
        raise RuntimeError("flow failed")

    monkeypatch.setattr(scheduler.vocoder, "hop_batch", hop_batch)
    scheduler.ingest_stream_item("req-b", item(list(range(28))))
    with scheduler.state_lock:
        assert scheduler.pump_one_step() == ["req-b"]
        assert scheduler.pump_one_step() is None
    assert sorted((m.request_id, m.type) for m in drain(scheduler)) == [
        ("req-a", "stream"),
        ("req-b", "error"),
    ]
    assert log == ["launch 1", "read 1"]


def test_a_streams_prompt_takes_flows_dtype_at_its_latch_and_keeps_it() -> None:
    _, scheduler = make_scheduler()
    scheduler.handle_streaming_new_request(
        "req-a", stream_payload("req-a", prompt_feat_dtype=torch.float16)
    )
    state = scheduler.stream_states["req-a"]
    prompt_feat = state.prompt_feat
    scheduler.ingest_stream_item("req-a", item(list(range(78))))
    with scheduler.state_lock:
        assert scheduler.pump_one_step() == []
        assert scheduler.pump_one_step() == []
    assert prompt_feat.dtype == torch.float32
    assert state.prompt_feat is prompt_feat
    assert state.token_offset == TOKEN_HOP_LEN + next_stream_hop_len(TOKEN_HOP_LEN)


def test_pump_drains_backlog_across_one_hop_steps() -> None:
    flow, scheduler = make_scheduler()
    scheduler.handle_streaming_new_request("req-a", stream_payload("req-a"))
    scheduler.ingest_stream_item("req-a", item(list(range(178))))
    with scheduler.state_lock:
        failed = scheduler.pump_streams()
    assert failed == []
    assert hop_frames(flow) == {
        window_frames(flow, 28),
        window_frames(flow, 78),
        window_frames(flow, 178),
    }
    messages = [m for m in drain(scheduler) if m.type == "stream"]
    assert len(messages) == 3


def test_hops_of_different_token_windows_share_one_causal_flow_batch() -> None:
    flow, scheduler = make_scheduler()
    for request_id in ("req-a", "req-b"):
        scheduler.handle_streaming_new_request(request_id, stream_payload(request_id))
        scheduler.ingest_stream_item(request_id, item(list(range(28))))
    assert serve(scheduler) == 1
    drain(scheduler)
    scheduler.ingest_stream_item("req-a", item([i % 31 for i in range(28, 78)]))
    scheduler.handle_streaming_new_request("req-c", stream_payload("req-c"))
    scheduler.ingest_stream_item("req-c", item(list(range(28))))

    assert serve(scheduler) == 1
    assert len(estimator_calls(flow)[-1]["lengths"]) == 4
    samples = {
        m.request_id: waveform(m.data).shape[0]
        for m in drain(scheduler)
        if m.type == "stream"
    }
    assert samples == {
        "req-a": 2 * TOKEN_HOP_LEN * TOKEN_MEL_RATIO,
        "req-c": TOKEN_HOP_LEN * TOKEN_MEL_RATIO - scheduler.vocoder.hift_hold_frames,
    }
    assert scheduler.stream_states["req-b"].token_offset == TOKEN_HOP_LEN


def test_step_takes_started_streams_before_new_ones_up_to_the_batch_size() -> None:
    flow, scheduler = make_scheduler(max_batch_size=2)
    scheduler.clock = Clock()
    for request_id in ("req-a", "req-b"):
        scheduler.handle_streaming_new_request(request_id, stream_payload(request_id))
        scheduler.ingest_stream_item(request_id, item(list(range(28))))
    assert serve(scheduler) == 1
    for request_id in ("req-a", "req-b"):
        scheduler.ingest_stream_item(request_id, item([i % 31 for i in range(28, 78)]))
    for request_id in ("req-c", "req-d"):
        scheduler.handle_streaming_new_request(request_id, stream_payload(request_id))
        scheduler.ingest_stream_item(request_id, item(list(range(28))))

    assert serve(scheduler) == 2
    assert stream_ids(drain(scheduler)) == [
        "req-a",
        "req-b",
        "req-a",
        "req-b",
        "req-c",
        "req-d",
    ]
    assert {len(call["lengths"]) for call in estimator_calls(flow)} == {4}


def test_first_hop_runs_when_no_started_stream_is_runnable() -> None:
    flow, scheduler = make_scheduler()
    clock = Clock()
    scheduler.clock = clock
    for request_id in ("req-a", "req-b"):
        scheduler.handle_streaming_new_request(request_id, stream_payload(request_id))
    scheduler.ingest_stream_item("req-a", item(list(range(28))))
    assert serve(scheduler) == 1
    clock.now += 1.0
    scheduler.ingest_stream_item("req-b", item(list(range(28))))
    assert serve(scheduler) == 1
    assert stream_ids(drain(scheduler)) == ["req-a", "req-b"]
    assert hop_frames(flow) == {window_frames(flow, 28)}


def test_finals_rank_by_slack_with_the_other_started_streams() -> None:
    flow, scheduler = make_scheduler()
    clock = Clock()
    scheduler.clock = clock
    for request_id in ("req-a", "req-c"):
        scheduler.handle_streaming_new_request(request_id, stream_payload(request_id))
    scheduler.ingest_stream_item("req-a", item(list(range(28))))
    assert serve(scheduler) == 1
    scheduler.ingest_stream_item("req-c", item(list(range(78))))
    assert serve(scheduler) == 2
    a_samples = scheduler.stream_states["req-a"].speech_offset
    c_samples = scheduler.stream_states["req-c"].speech_offset
    assert 0 < a_samples < c_samples
    drain(scheduler)

    scheduler.ingest_stream_item("req-a", item(list(range(28, 78))))
    scheduler.handle_stream_done("req-c")
    clock.now += (a_samples + c_samples) / 2 / scheduler.sample_rate
    assert serve(scheduler) == 2
    assert stream_ids(drain(scheduler)) == ["req-a", "req-c"]
    assert estimator_calls(flow)[-1]["streaming"] is False
    assert "req-c" not in scheduler.stream_states


def test_stream_done_defers_the_final_to_a_step() -> None:
    flow, scheduler = make_scheduler()
    scheduler.handle_streaming_new_request("req-a", stream_payload("req-a"))
    scheduler.ingest_stream_item("req-a", item(list(range(30))))
    assert serve(scheduler) == 1
    assert [m.type for m in drain(scheduler)] == ["stream"]

    scheduler.handle_stream_done("req-a")
    assert drain(scheduler) == []
    assert scheduler.has_ready_work()
    scheduler.run_ready_step()
    assert estimator_calls(flow)[-1]["streaming"] is False
    assert [m.type for m in drain(scheduler)] == ["stream", "result"]
    assert "req-a" not in scheduler.stream_states
    assert not scheduler.has_ready_work()


def whole_payload(request_id: str) -> StagePayload:
    payload = stream_payload(request_id, codes=list(range(30)))
    payload.request.params["stream"] = False
    return payload


# At 50 Hz the first hop's 49 samples play for 0.98 s; the horizon is the batch time plus 0.4 s.
@pytest.mark.parametrize(
    "is_stream_started, seconds_before_batch, seconds_in_batch, is_stream_answered",
    [
        (False, 0.0, 0.0, True),
        (True, 0.0, 0.0, False),
        (True, 0.7, 0.0, True),
        (True, 0.0, 0.5, True),
    ],
)
def test_non_streaming_decode_yields_to_a_stream_waiting_for_audio(
    monkeypatch: pytest.MonkeyPatch,
    is_stream_started: bool,
    seconds_before_batch: float,
    seconds_in_batch: float,
    is_stream_answered: bool,
) -> None:
    """Queued non-streaming requests kept the vocoder from every stream step, so streams under mixed load got no audio until that traffic stopped; a stream with audio buffered past the horizon may still wait."""
    _, scheduler = make_scheduler(sample_rate=50)
    clock = Clock()
    scheduler.clock = clock
    decode_payloads = scheduler.vocoder.decode_payloads

    async def slow_decode_payloads(payloads: list[StagePayload]) -> list[StagePayload]:
        clock.now += seconds_in_batch
        return await decode_payloads(payloads)

    monkeypatch.setattr(scheduler.vocoder, "decode_payloads", slow_decode_payloads)
    scheduler.handle_streaming_new_request("req-a", stream_payload("req-a"))
    scheduler.ingest_stream_item("req-a", item(list(range(28))))
    if is_stream_started:
        assert serve(scheduler) == 1
        drain(scheduler)
        scheduler.ingest_stream_item("req-a", item(list(range(28, 78))))
    else:
        pass
    clock.now += seconds_before_batch

    scheduler.handle_new_request_batch(
        [IncomingMessage("whole", "new_request", whole_payload("whole"))]
    )

    assert [(m.request_id, m.type) for m in drain(scheduler)] == [
        ("whole", "result")
    ] + ([("req-a", "stream")] if is_stream_answered else [])
    assert scheduler.has_ready_work() != is_stream_answered


def test_a_step_in_flight_is_sent_before_a_non_streaming_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A launched stream step's audio waited behind the next non-streaming batch."""
    _, scheduler = make_scheduler()
    log = pending_copies(scheduler, monkeypatch)
    scheduler.handle_streaming_new_request("req-a", stream_payload("req-a"))
    scheduler.ingest_stream_item("req-a", item(list(range(28))))
    scheduler.run_ready_step()
    assert drain(scheduler) == []

    scheduler.handle_new_request_batch(
        [IncomingMessage("whole", "new_request", whole_payload("whole"))]
    )

    assert [(m.request_id, m.type) for m in drain(scheduler)] == [
        ("req-a", "stream"),
        ("whole", "result"),
    ]
    assert log == ["launch 1", "read 1"]


def test_a_chunk_queued_behind_a_non_streaming_batch_is_served_before_the_next() -> (
    None
):
    """A chunk that made a stream ready while queued behind a batch waited for the next batch too."""
    _, scheduler = make_scheduler()
    scheduler.handle_streaming_new_request("req-s", stream_payload("req-s"))
    scheduler.ingest_stream_item("req-s", item(list(range(27))))
    scheduler.inbox.put(IncomingMessage("a", "new_request", whole_payload("a")))
    scheduler.inbox.put(IncomingMessage("req-s", "stream_chunk", item([27])))
    scheduler.inbox.put(IncomingMessage("b", "new_request", whole_payload("b")))

    serve(scheduler)

    assert [(m.request_id, m.type) for m in drain(scheduler)] == [
        ("a", "result"),
        ("req-s", "stream"),
        ("b", "result"),
    ]


def test_a_yielded_step_serves_a_first_hop_before_a_buffered_final() -> None:
    """A started stream with audio buffered led the yielded step and left a new stream without audio."""
    _, scheduler = make_scheduler(sample_rate=50)
    scheduler.clock = Clock()
    scheduler.handle_streaming_new_request("req-a", stream_payload("req-a"))
    scheduler.ingest_stream_item("req-a", item(list(range(28))))
    assert serve(scheduler) == 1
    drain(scheduler)
    scheduler.handle_stream_done("req-a")
    scheduler.handle_streaming_new_request("req-b", stream_payload("req-b"))
    scheduler.ingest_stream_item("req-b", item(list(range(28))))

    scheduler.handle_new_request_batch(
        [IncomingMessage("whole", "new_request", whole_payload("whole"))]
    )

    assert [(m.request_id, m.type) for m in drain(scheduler)] == [
        ("whole", "result"),
        ("req-b", "stream"),
    ]
    assert "req-a" in scheduler.stream_states


def test_finals_share_one_non_streaming_flow_batch() -> None:
    flow, scheduler = make_scheduler()
    for request_id in ("req-a", "req-b"):
        scheduler.handle_streaming_new_request(request_id, stream_payload(request_id))
        scheduler.ingest_stream_item(request_id, item(list(range(30))))
    assert serve(scheduler) == 1
    drain(scheduler)
    for request_id in ("req-a", "req-b"):
        scheduler.handle_stream_done(request_id)

    assert serve(scheduler) == 1
    messages = drain(scheduler)
    assert [(m.request_id, m.type) for m in messages] == [
        ("req-a", "stream"),
        ("req-a", "result"),
        ("req-b", "stream"),
        ("req-b", "result"),
    ]
    assert estimator_calls(flow)[-1]["streaming"] is False
    assert len(estimator_calls(flow)[-1]["lengths"]) == 4
    assert {waveform(m.data).shape[0] for m in messages if m.type == "stream"} == {
        (30 - TOKEN_HOP_LEN) * TOKEN_MEL_RATIO + scheduler.vocoder.hift_hold_frames
    }
    assert scheduler.stream_states == {}


@pytest.mark.parametrize(("has_prefix_pool", "step_count"), [(True, 1), (False, 2)])
def test_a_last_chunk_and_a_hop_share_a_step_with_the_prefix_pool(
    has_prefix_pool: bool, step_count: int
) -> None:
    _, scheduler = make_scheduler()
    scheduler.handle_streaming_new_request("req-a", stream_payload("req-a"))
    scheduler.ingest_stream_item("req-a", item(list(range(30))))
    assert serve(scheduler) == 1
    drain(scheduler)
    if has_prefix_pool:
        # No row finds room, so the last chunk and the hop each keep their own Flow call.
        scheduler.vocoder.flow.prefix_pool = SimpleNamespace(prompts={})
        scheduler.vocoder.prefix_cache_rows = lambda total_frames: None
        scheduler.shared_prompt_frames = lambda state, is_final: 0
    else:
        assert scheduler.vocoder.flow.prefix_pool is None
    scheduler.handle_streaming_new_request("req-b", stream_payload("req-b"))
    scheduler.ingest_stream_item("req-b", item(list(range(28))))
    scheduler.handle_stream_done("req-a")

    assert serve(scheduler) == step_count
    messages = drain(scheduler)
    assert [(m.request_id, m.type) for m in messages] == [
        ("req-a", "stream"),
        ("req-a", "result"),
        ("req-b", "stream"),
    ]
    assert waveform(messages[0].data).shape[0] == (
        (30 - TOKEN_HOP_LEN) * TOKEN_MEL_RATIO + scheduler.vocoder.hift_hold_frames
    )
    assert set(scheduler.stream_states) == {"req-b"}


def test_a_step_starts_new_streams_before_buffered_ones_up_to_its_frame_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, scheduler = make_scheduler()
    scheduler.clock = Clock()
    for request_id in ("buffered", "behind"):
        scheduler.handle_streaming_new_request(request_id, stream_payload(request_id))
        scheduler.ingest_stream_item(request_id, item(list(range(28))))
    serve(scheduler)
    for request_id in ("buffered", "behind"):
        scheduler.ingest_stream_item(request_id, item(list(range(25)) * 4))
    for request_id in ("new", "newer"):
        scheduler.handle_streaming_new_request(request_id, stream_payload(request_id))
        scheduler.ingest_stream_item(request_id, item(list(range(28))))
    states = dict(scheduler.stream_state_items())
    states["buffered"].speech_offset = 10 * scheduler.sample_rate
    states["behind"].speech_offset = 0
    for request_id in ("buffered", "behind"):
        # The prompt and the hop already served.
        cache_row = PrefixCacheRow(
            committed_frames=2 * TOKEN_HOP_LEN * scheduler.vocoder.flow.token_mel_ratio
        )
        states[request_id].flow_cache = (cache_row, cache_row)

    def step() -> list[str]:
        return [request_id for request_id, _ in scheduler.select_step_participants()]

    order = ["behind", "new", "newer", "buffered"]
    assert step() == order
    scheduler.vocoder.flow.prefix_pool = SimpleNamespace(prompts={})
    ratio = scheduler.vocoder.flow.token_mel_ratio
    prompt_tokens = int(states["new"].prompt_token.shape[1])
    hop_frames = states["behind"].hop_len * ratio
    first_frames = (prompt_tokens + TOKEN_HOP_LEN) * ratio
    for limit, count in (
        (0, 1),
        (hop_frames + first_frames, 2),
        (hop_frames + 2 * first_frames, 3),
        (2 * hop_frames + 2 * first_frames, 4),
    ):
        monkeypatch.setattr(streaming_vocoder, "STEP_FRAME_LIMIT", limit)
        assert step() == order[:count]


def test_the_frame_limit_counts_the_frames_a_flow_step_solves(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, scheduler = make_scheduler()
    flow = scheduler.vocoder.flow
    flow.prefix_pool = SimpleNamespace(prompts={b"known": object()})
    flow.packed_estimator = SimpleNamespace(chunk_size=BLOCK_FRAMES)
    # 150 prompt frames, of which streams share the first 100.
    prompt_token = torch.zeros(1, 75, dtype=torch.int32)
    # 180 frames served, of which the cache keeps the whole blocks; the hop ends at 260.
    cache_row = PrefixCacheRow(committed_frames=150)
    ongoing = CosyVoice3StreamState(
        tokens=[0] * 58,
        token_offset=15,
        hop_len=40,
        prompt_token=prompt_token,
        prompt_key=b"known",
        flow_cache=(cache_row, cache_row),
    )
    without_cache = dataclasses.replace(ongoing, flow_cache=None)
    first_and_last = CosyVoice3StreamState(
        tokens=[0] * 20, prompt_token=prompt_token, prompt_key=b"known", done=True
    )
    first_of_a_prompt, second_of_a_prompt = (
        CosyVoice3StreamState(
            tokens=[0] * 28, prompt_token=prompt_token, prompt_key=b"new"
        )
        for _ in range(2)
    )
    rows = [
        (ongoing, 260 - 150),
        (without_cache, 260 - 100),
        (first_and_last, 190),
        (first_of_a_prompt, 200),
        (second_of_a_prompt, 200 - 100),
    ]
    ranked = [(str(index), state) for index, (state, _) in enumerate(rows)]
    frame_count = 0
    for index, (_, frames) in enumerate(rows):
        frame_count += frames
        for limit, count in ((frame_count, index + 1), (frame_count - 1, index)):
            monkeypatch.setattr(streaming_vocoder, "STEP_FRAME_LIMIT", limit)
            assert len(scheduler.limit_step(ranked)) == max(count, 1)

    # A full batch has no spare row for the new prompt, so its second stream solves it too.
    scheduler.max_batch_size = len(ranked)
    for limit, count in (
        (frame_count, len(ranked) - 1),
        (frame_count + 100, len(ranked)),
    ):
        monkeypatch.setattr(streaming_vocoder, "STEP_FRAME_LIMIT", limit)
        assert len(scheduler.limit_step(ranked)) == count


def test_a_wide_row_shares_one_step_with_short_rows_at_their_own_lengths() -> None:
    flow, scheduler = make_scheduler()
    scheduler.clock = Clock()
    scheduler.handle_streaming_new_request("req-a", stream_payload("req-a"))
    scheduler.ingest_stream_item("req-a", item([i % 31 for i in range(78)]))
    assert serve(scheduler) == 2
    drain(scheduler)
    scheduler.ingest_stream_item("req-a", item([i % 31 for i in range(78, 178)]))
    for request_id in ("req-b", "req-c"):
        scheduler.handle_streaming_new_request(request_id, stream_payload(request_id))
        scheduler.ingest_stream_item(request_id, item(list(range(28))))
    estimator_calls(flow).clear()

    assert serve(scheduler) == 1
    assert stream_ids(drain(scheduler)) == ["req-a", "req-b", "req-c"]
    assert estimator_calls(flow)[0]["lengths"] == (400, 100, 100, 400, 100, 100)


def test_finals_of_different_widths_share_one_step_at_their_own_lengths() -> None:
    flow, scheduler = make_scheduler()
    scheduler.clock = Clock()
    scheduler.handle_streaming_new_request("req-a", stream_payload("req-a"))
    scheduler.ingest_stream_item("req-a", item(list(range(30))))
    scheduler.handle_streaming_new_request("req-b", stream_payload("req-b"))
    scheduler.ingest_stream_item("req-b", item([i % 31 for i in range(200)]))
    assert serve(scheduler) == 3
    hop_messages = drain(scheduler)
    scheduler.handle_stream_done("req-a")
    scheduler.handle_stream_done("req-b")
    estimator_calls(flow).clear()

    assert serve(scheduler) == 1
    final_messages = drain(scheduler)
    assert [(m.request_id, m.type) for m in final_messages] == [
        ("req-a", "stream"),
        ("req-a", "result"),
        ("req-b", "stream"),
        ("req-b", "result"),
    ]
    assert estimator_calls(flow)[0]["lengths"] == (110, 450, 110, 450)
    assert estimator_calls(flow)[0]["streaming"] is False
    for request_id in ("req-a", "req-b"):
        samples = np.concatenate(
            [
                waveform(m.data)
                for m in hop_messages + final_messages
                if m.request_id == request_id and m.type == "stream"
            ]
        )
        np.testing.assert_array_equal(
            samples, np.arange(samples.shape[0], dtype=np.float32)
        )


def test_stream_without_tokens_fails_in_its_own_step() -> None:
    flow, scheduler = make_scheduler()
    scheduler.handle_streaming_new_request("req-a", stream_payload("req-a"))
    scheduler.ingest_stream_item("req-a", item(list(range(30))))
    assert serve(scheduler) == 1
    drain(scheduler)
    scheduler.handle_streaming_new_request(
        "req-empty", stream_payload("req-empty", codes=[])
    )
    scheduler.handle_stream_done("req-empty")
    scheduler.handle_stream_done("req-a")

    assert serve(scheduler) == 2
    assert [(m.request_id, m.type) for m in drain(scheduler)] == [
        ("req-a", "stream"),
        ("req-a", "result"),
        ("req-empty", "error"),
    ]
    assert scheduler.is_aborted("req-empty")
    assert scheduler.stream_states == {}


def test_backlogged_chunks_stay_ordered_before_stream_done(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    flow, scheduler = make_scheduler(max_batch_size=8)
    tokens = list(range(78))
    scheduler.handle_streaming_new_request(
        "req-a", stream_payload("req-a", codes=tokens)
    )
    for codes in (tokens[:28], tokens[28:53]):
        scheduler.inbox.put(
            IncomingMessage(request_id="req-a", type="stream_chunk", data=item(codes))
        )
    vocoder = scheduler.vocoder
    original_hop_batch = vocoder.hop_batch
    hop_batches: list[int] = []

    def hop_batch(items):
        hop_batches.append(len(items))
        if len(hop_batches) == 1:
            scheduler.inbox.put(
                IncomingMessage(
                    request_id="req-a", type="stream_chunk", data=item(tokens[53:])
                )
            )
            scheduler.inbox.put(IncomingMessage(request_id="req-a", type="stream_done"))
        return original_hop_batch(items)

    monkeypatch.setattr(vocoder, "hop_batch", hop_batch)

    serve(scheduler)

    assert estimator_calls(flow)[-1]["streaming"] is False
    assert set(estimator_calls(flow)[-1]["lengths"]) == {
        (TOKEN_HOP_LEN + len(tokens)) * TOKEN_MEL_RATIO
    }
    messages = drain(scheduler)
    assert [m.type for m in messages].count("result") == 1
    assert messages[-1].type == "result"
    audio = np.concatenate([waveform(m.data) for m in messages if m.type == "stream"])
    np.testing.assert_array_equal(audio, np.arange(len(tokens) * TOKEN_MEL_RATIO))
    assert "req-a" not in scheduler.stream_states


def test_disable_hop_growth_keeps_fixed_follow_up_windows() -> None:
    flow, scheduler = make_scheduler(disable_hop_growth=True)
    scheduler.handle_streaming_new_request("req-a", stream_payload("req-a"))
    # First hop 28, then two fixed 25-token hops -> need 28+25+25 = 78 tokens
    # for three windows of 28 / 53 / 78 (lookahead included in prefix).
    scheduler.ingest_stream_item("req-a", item(list(range(78))))
    with scheduler.state_lock:
        assert scheduler.pump_streams() == []
    assert hop_frames(flow) == {
        window_frames(flow, 28),
        window_frames(flow, 53),
        window_frames(flow, 78),
    }
    state = scheduler.stream_states["req-a"]
    assert state.hop_len == TOKEN_HOP_LEN


def test_token_max_hop_len_caps_growth() -> None:
    flow, scheduler = make_scheduler(token_max_hop_len=50)
    scheduler.handle_streaming_new_request("req-a", stream_payload("req-a"))
    # With max 50: hops 25 -> 50 -> 50. Windows 28 / 78 / 128.
    scheduler.ingest_stream_item("req-a", item(list(range(128))))
    with scheduler.state_lock:
        assert scheduler.pump_streams() == []
    assert hop_frames(flow) == {
        window_frames(flow, 28),
        window_frames(flow, 78),
        window_frames(flow, 128),
    }
    state = scheduler.stream_states["req-a"]
    assert state.hop_len == 50
