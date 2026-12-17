# SPDX-License-Identifier: Apache-2.0
"""Codec windows, prompt readiness and request lifetime in speech streaming."""

from __future__ import annotations

import threading
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from sglang_omni.models.minicpm_o.components.code2wav import MiniCPMOCode2Wav
from sglang_omni.models.minicpm_o.components.token2wav.vocoder import (
    SILENCE_TOKEN_ID,
    SpeakerPrompt,
    StreamCaches,
    StreamChunk,
)
from sglang_omni.models.minicpm_o.payload_types import SpeechCommit
from sglang_omni.models.minicpm_o.streaming_vocoder import SpeechVocoderScheduler
from sglang_omni.pipeline.stage.stream_queue import StreamItem
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.scheduling.message import IncomingMessage
from sglang_omni.scheduling.types import SpecTokensDetailsDict

SPEC_DETAILS = SpecTokensDetailsDict(
    spec_accept_length=2.0,
    spec_num_correct_drafts=1,
    spec_verify_ct=1,
    spec_correct_drafts_histogram=[0, 1],
)
SAMPLES_PER_TOKEN = 960
LOOKAHEAD = 3
HELD_TOKENS = 4


def decode_windows(chunks: list[StreamChunk]) -> list[tuple[np.ndarray, StreamCaches]]:
    """Tag each sample with its codec id, holding the overlap until the next call."""
    results = []
    for chunk in chunks:
        tokens = torch.tensor(chunk.token_ids)
        held = chunk.caches[1].get("held", tokens[:0])
        if chunk.is_last_chunk:
            emitted = torch.cat((held, tokens))
            tail = tokens[:0]
        else:
            ready = torch.cat((held, tokens[:-LOOKAHEAD]))
            emitted, tail = ready[:-HELD_TOKENS], ready[-HELD_TOKENS:]
        samples = np.repeat(emitted.numpy().astype(np.float32), SAMPLES_PER_TOKEN)
        results.append((samples, ({}, {"held": tail})))
    return results


def make_scheduler(
    prompt: Future[SpeakerPrompt] | None = None,
) -> SpeechVocoderScheduler:
    if prompt is None:
        prompt = Future()
        prompt.set_result(Mock(spec=SpeakerPrompt))
    model = Mock(spec=MiniCPMOCode2Wav)
    model.sample_rate = 24000
    model.device_context = nullcontext()
    model.decode_stream = torch.cpu.Stream()
    model.prefetch_reference.return_value = prompt
    model.token2wav = Mock(device=torch.device("cpu"))
    model.token2wav.flow.pre_lookahead_len = LOOKAHEAD
    model.token2wav.open_stream.return_value = ({}, {})
    model.token2wav.stream_waveforms.side_effect = decode_windows
    return SpeechVocoderScheduler(model, None, max_batch_size=2, abort_callback=Mock())


def payload(count: int | None = None, request_id: str = "speech") -> StagePayload:
    request = OmniRequest(inputs=None, params={"stream": True})
    if count is None:
        return StagePayload(request_id, request, {})
    else:
        commit = SpeechCommit(
            codec_count=count,
            speech_input_tokens=3,
            finish_reason="length",
            spec_tokens_details=SPEC_DETAILS if count else None,
        )
        return StagePayload(request_id, request, {"engine_outputs": {"talker": commit}})


def codes(count: int, start: int = 0) -> StreamItem:
    return StreamItem(
        start,
        torch.arange(start, start + count),
        "talker",
        {"modality": "audio_codes", "stream": True},
    )


@pytest.mark.parametrize(
    ("order", "count", "packet_tokens"),
    [
        ("seed commit done", 51, [18, 25, 8]),
        ("commit seed done", 1, [1]),
        ("seed done commit", 24, [24]),
        ("commit done seed", 25, [18, 7]),
        ("done seed commit", 26, [18, 8]),
        ("done commit seed", 0, []),
    ],
)
def test_terminal_order_preserves_every_sample_once(
    order: str, count: int, packet_tokens: list[int]
) -> None:
    """Only the third signal can close the stream, even with early codec packets."""
    scheduler = make_scheduler()
    if count:
        scheduler.handle_stream_chunk("speech", codes(count))
    for action in order.split():
        assert scheduler.outbox.empty()
        if action == "done":
            scheduler.handle_stream_done("speech")
        else:
            scheduler.handle_streaming_new_request(
                "speech", payload(count if action == "commit" else None)
            )

    expected = np.repeat(np.arange(count, dtype=np.float32), SAMPLES_PER_TOKEN)
    for size in packet_tokens:
        packet = scheduler.outbox.get_nowait()
        assert packet.type == "stream" and packet.data["sample_rate"] == 24000
        samples = np.frombuffer(packet.data["audio_waveform"], dtype=np.float32)
        assert len(samples) == size * SAMPLES_PER_TOKEN
        np.testing.assert_array_equal(samples, expected[: len(samples)])
        expected = expected[len(samples) :]
    assert not expected.size
    calls = scheduler.model.token2wav.stream_waveforms.call_args_list
    assert len(calls) == len(packet_tokens)
    assert [call.args[0][0].is_last_chunk for call in calls] == [
        index == len(packet_tokens) - 1 for index in range(len(packet_tokens))
    ]
    terminal = scheduler.outbox.get_nowait()
    assert terminal.type == "result" and terminal.data.data == {
        "type": "audio_stream_done",
        "finish_reason": "length",
        "prompt_tokens": 3,
        "speech_input_tokens": 3,
        "completion_tokens": count,
        "speech_output_tokens": count,
        "spec_tokens_details": SPEC_DETAILS if count else None,
    }
    scheduler.handle_stream_chunk("speech", codes(1))
    scheduler.handle_stream_done("speech")
    assert scheduler.outbox.empty() and not scheduler.pending_done
    assert not scheduler.stream_states and not scheduler.stream_payloads
    scheduler.model.release_reference.assert_called_once_with("speech")


def test_ready_prompt_batches_early_audio_and_preserves_each_stream() -> None:
    """Prompt completion wakes the scheduler even if no further codec arrives."""
    prompt = Future()
    scheduler = make_scheduler(prompt)
    for request_id, start in (("a", 0), ("b", 100)):
        scheduler.handle_streaming_new_request(request_id, payload(None, request_id))
        scheduler.enqueue(IncomingMessage(request_id, "stream_chunk", codes(25, start)))
    assert not scheduler.service_deferred_work(None)
    assert scheduler.outbox.empty()

    prompt.set_result(Mock(spec=SpeakerPrompt))
    assert scheduler.inbox.get_nowait().type == "wakeup"
    assert scheduler.service_deferred_work(None)
    assert not scheduler.pending_messages
    decode = scheduler.model.token2wav.stream_waveforms
    decode.assert_called_once()
    first, second = decode.call_args.args[0]
    assert first.token_ids == [SILENCE_TOKEN_ID] * 3 + list(range(25))
    assert first.noise_generator is not None and second.noise_generator is not None
    assert first.noise_generator is not second.noise_generator
    for request_id, start in (("a", 0), ("b", 100)):
        packet = scheduler.outbox.get_nowait()
        assert packet.request_id == request_id and packet.type == "stream"
        samples = np.frombuffer(packet.data["audio_waveform"], dtype=np.float32)
        np.testing.assert_array_equal(
            samples, np.repeat(np.arange(start, start + 18), SAMPLES_PER_TOKEN)
        )
    assert scheduler.outbox.empty()
    scheduler.stop()
    assert not scheduler.stream_states
    releases = scheduler.model.release_reference.call_args_list
    assert sorted(call.args[0] for call in releases) == ["a", "b"]
    scheduler.model.close_reference_pool.assert_called_once()


@pytest.mark.parametrize("outcome", ["ready", "abort", "decode_error"])
def test_pending_prompt_defers_final_decode(outcome: str) -> None:
    prompt = Future()
    scheduler = make_scheduler(prompt)
    scheduler.handle_streaming_new_request("speech", payload())
    scheduler.handle_stream_chunk("speech", codes(1))
    scheduler.handle_streaming_new_request("speech", payload(1))
    scheduler.handle_stream_done("speech")
    decode = scheduler.model.token2wav.stream_waveforms
    decode.assert_not_called()
    assert scheduler.outbox.empty()
    if outcome == "abort":
        scheduler.abort("speech")
    elif outcome == "decode_error":
        decode.side_effect = RuntimeError("tail decode failed")
    prompt.set_result(Mock(spec=SpeakerPrompt))
    assert scheduler.service_deferred_work(None) == (outcome != "abort")
    if outcome == "abort":
        decode.assert_not_called()
    elif outcome == "decode_error":
        error = scheduler.outbox.get_nowait()
        assert error.type == "error" and str(error.data) == "tail decode failed"
        assert scheduler.is_aborted("speech")
    else:
        assert scheduler.outbox.get_nowait().type == "stream"
        assert scheduler.outbox.get_nowait().type == "result"
    assert scheduler.outbox.empty() and not scheduler.stream_states
    scheduler.model.release_reference.assert_called_once_with("speech")


@pytest.mark.parametrize("cancel", [False, True])
def test_prompt_failure_wakes_and_aborts_before_done(cancel: bool) -> None:
    prompt = Future()
    scheduler = make_scheduler(prompt)
    scheduler.handle_streaming_new_request("speech", payload())
    if cancel:
        assert prompt.cancel()
        reason = "cancelled"
    else:
        reason = "corrupt reference"
        prompt.set_exception(RuntimeError(reason))
    assert scheduler.inbox.get_nowait().type == "wakeup"
    assert scheduler.service_deferred_work(None)
    error = scheduler.outbox.get_nowait()
    assert error.type == "error" and isinstance(error.data, RuntimeError)
    assert reason in str(error.data) and scheduler.is_aborted("speech")
    assert not scheduler.stream_states and not scheduler.stream_payloads
    assert scheduler.outbox.empty()
    scheduler.model.release_reference.assert_called_once_with("speech")


@pytest.mark.parametrize(
    "counts, error",
    [
        ((None, None), "Duplicate speech reference payload"),
        ((1, 1), "Duplicate speech commit payload"),
        ((None, 2), "Expected 2 codec tokens, received 1"),
    ],
)
def test_invalid_payloads_abort_without_publishing_a_tail(
    counts: tuple[int | None, int | None], error: str
) -> None:
    """Serving must turn invalid input into a single error and retire the request."""
    scheduler = make_scheduler()
    scheduler.enqueue(IncomingMessage("speech", "stream_chunk", codes(1)))
    for count in counts:
        scheduler.enqueue(IncomingMessage("speech", "new_request", payload(count)))
    scheduler.enqueue(IncomingMessage("speech", "stream_done"))
    worker = threading.Thread(target=scheduler.start, daemon=True)
    worker.start()
    try:
        message = scheduler.outbox.get(timeout=5)
    finally:
        scheduler.stop()
        scheduler.enqueue(IncomingMessage("", "wakeup"))
        worker.join(timeout=5)
    assert not worker.is_alive()
    assert message.request_id == "speech" and message.type == "error"
    assert isinstance(message.data, ValueError) and str(message.data) == error
    assert scheduler.outbox.empty() and scheduler.is_aborted("speech")
    assert not scheduler.stream_states and not scheduler.stream_payloads
    scheduler.model.token2wav.stream_waveforms.assert_not_called()
    scheduler.model.release_reference.assert_called_once_with("speech")
    scheduler.abort_callback.assert_called_once_with("speech")


@pytest.mark.parametrize(
    "bad_codes", [torch.ones(1), torch.ones(1, 1, dtype=torch.long)]
)
def test_invalid_codec_does_not_abort_its_batch_peer(bad_codes: torch.Tensor) -> None:
    scheduler = make_scheduler()
    scheduler.handle_streaming_new_request("speech", payload())
    invalid = StreamItem(0, bad_codes, "talker", {"stream": True})
    scheduler.enqueue(IncomingMessage("bad", "stream_chunk", invalid))
    scheduler.enqueue(IncomingMessage("speech", "stream_chunk", codes(25)))
    assert scheduler.service_deferred_work(None)
    error, audio = scheduler.outbox.get_nowait(), scheduler.outbox.get_nowait()
    assert error.request_id == "bad" and error.type == "error"
    assert "vector of codec token ids" in str(error.data)
    assert scheduler.is_aborted("bad") and "bad" not in scheduler.stream_states
    assert audio.request_id == "speech" and audio.type == "stream"


def test_external_abort_during_decode_suppresses_current_and_later_windows() -> None:
    """Stage cancellation must return while the decoder still owns the state lock."""
    scheduler = make_scheduler()
    scheduler.handle_streaming_new_request("speech", payload())
    scheduler.handle_stream_chunk("speech", codes(60))
    scheduler.handle_streaming_new_request("speech", payload(60))
    decode = scheduler.model.token2wav.stream_waveforms
    with ThreadPoolExecutor(max_workers=1) as stage:

        def cancel_second(
            chunks: list[StreamChunk],
        ) -> list[tuple[np.ndarray, StreamCaches]]:
            if decode.call_count == 2:
                stage.submit(scheduler.abort, "speech").result(timeout=5)
            return decode_windows(chunks)

        decode.side_effect = cancel_second
        scheduler.handle_stream_done("speech")
    scheduler.drain_abort_cleanup()
    assert decode.call_count == 2 and scheduler.is_aborted("speech")
    assert scheduler.outbox.get_nowait().type == "stream"
    assert scheduler.outbox.empty()
    assert not scheduler.stream_states and not scheduler.stream_payloads
    scheduler.model.release_reference.assert_called_once_with("speech")
    scheduler.abort_callback.assert_called_once_with("speech")


def test_ready_streams_rotate_round_robin_above_batch_limit() -> None:
    scheduler = make_scheduler()
    scheduler.max_batch_size = 1
    for request_id in ("req-a", "req-b", "req-c"):
        scheduler.handle_streaming_new_request(request_id, payload())
        scheduler.handle_stream_chunk(request_id, codes(60))

    served: list[str] = []
    for _ in range(3):
        assert scheduler.service_deferred_work(None)
        served.append(scheduler.outbox.get_nowait().request_id)

    assert served == ["req-a", "req-b", "req-c"]
