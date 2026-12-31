# SPDX-License-Identifier: Apache-2.0
"""Codec windows, prompt readiness and request lifetime in speech streaming."""

from __future__ import annotations

import asyncio
import threading
import time
from collections import Counter, OrderedDict
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from sglang_omni.models.minicpm_o.components.code2wav import (
    STREAM_BASE_CACHE_CAPACITY,
    MiniCPMOCode2Wav,
)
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
    model.token2wav.flow.decoder.chunk_graphs = ()
    model.open_stream_caches.side_effect = (
        lambda request_id, prompt, *, should_publish=None, publish_lock=None: ({}, {})
    )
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


@contextmanager
def running_scheduler(scheduler: SpeechVocoderScheduler) -> Iterator[None]:
    """Run scheduler.start() on a daemon thread and stop/join cleanly on exit."""
    worker = threading.Thread(target=scheduler.start, daemon=True)
    worker.start()
    try:
        yield
    finally:
        scheduler.stop()
        scheduler.enqueue(IncomingMessage("", "wakeup"))
        worker.join(timeout=5)
    assert not worker.is_alive()


def make_bare_code2wav(
    *,
    base_caches: list[tuple[str, StreamCaches]] | None = None,
    reserved_by_request: dict[str, str] | None = None,
    reservations: dict[str, int] | None = None,
    open_stream_effect: object = None,
) -> MiniCPMOCode2Wav:
    """Build a minimal MiniCPMOCode2Wav instance for cache-lock and abort-race tests."""
    code2wav = MiniCPMOCode2Wav.__new__(MiniCPMOCode2Wav)
    torch.nn.Module.__init__(code2wav)
    code2wav.sample_rate = 24000
    code2wav.device_context = nullcontext()
    code2wav.decode_stream = torch.cpu.Stream()
    code2wav.reference_lock = threading.RLock()
    code2wav.prompt_cache = OrderedDict()
    code2wav.stream_base_caches = OrderedDict(base_caches or [])
    code2wav.pending_references = {}
    code2wav.prepared_reference_keys = set()
    code2wav.reserved_reference_keys_by_request = dict(reserved_by_request or {})
    code2wav.reference_reservations = Counter(reservations or {})
    code2wav.reference_publish_guards = {}
    code2wav.unscoped_pending_references = set()
    code2wav.prompt_cache_capacity = 4
    code2wav.stream_base_cache_capacity = STREAM_BASE_CACHE_CAPACITY
    code2wav.default_prompt_wav = None
    code2wav.reference_executor = Mock()
    code2wav.token2wav = Mock(device=torch.device("cpu"))
    code2wav.token2wav.flow = Mock(pre_lookahead_len=LOOKAHEAD)
    code2wav.token2wav.flow.decoder.chunk_graphs = ()
    code2wav.token2wav.stream_waveforms = Mock(side_effect=decode_windows)
    if callable(open_stream_effect):
        code2wav.token2wav.open_stream = Mock(side_effect=open_stream_effect)
    elif open_stream_effect is not None:
        code2wav.token2wav.open_stream = Mock(return_value=open_stream_effect)
    return code2wav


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


@pytest.mark.parametrize("previous_stream", [True, False])
@pytest.mark.parametrize(
    "order",
    [
        "seed chunk done commit",
        "chunk seed done commit",
        "chunk commit done seed",
        "chunk done commit seed",
        "chunk done seed commit",
        "done seed commit",
    ],
)
def test_reused_request_id_keeps_early_speech_events(
    previous_stream: bool, order: str
) -> None:
    """A completed request used to swallow its successor's first codes or end signal."""
    scheduler = make_scheduler()
    scheduler.compute_fn = lambda request: request
    first = payload()
    first.request.params["stream"] = previous_stream
    scheduler.handle_new_request_batch(
        [IncomingMessage("speech", "new_request", first, 1)]
    )
    if previous_stream:
        scheduler.classify_and_ingest_messages(
            [
                IncomingMessage("speech", "stream_chunk", codes(1), 1),
                IncomingMessage("speech", "stream_done", generation=1),
                IncomingMessage("speech", "new_request", payload(1), 1),
            ]
        )
        assert scheduler.outbox.get_nowait().type == "stream"
    assert scheduler.outbox.get_nowait().type == "result"

    count = int("chunk" in order)
    events = {
        "seed": IncomingMessage("speech", "new_request", payload(), 2),
        "chunk": IncomingMessage("speech", "stream_chunk", codes(1, 9), 2),
        "done": IncomingMessage("speech", "stream_done", generation=2),
        "commit": IncomingMessage("speech", "new_request", payload(count), 2),
    }
    for action in order.split():
        scheduler.enqueue(events[action])
    scheduler.service_deferred_work(None)
    if count:
        audio = scheduler.outbox.get_nowait()
        assert audio.type == "stream"
        samples = np.frombuffer(audio.data["audio_waveform"], dtype=np.float32)
        np.testing.assert_array_equal(samples, np.full(SAMPLES_PER_TOKEN, 9))
    result = scheduler.outbox.get_nowait()
    assert result.type == "result" and result.data.data["completion_tokens"] == count
    assert scheduler.outbox.empty() and not scheduler.pending_done
    assert not scheduler.stream_states and not scheduler.stream_payloads


def test_late_generation_cannot_finish_or_revive_reused_speech() -> None:
    """Queued old events cannot supply the new stream's codes, commit or end."""
    scheduler = make_scheduler()
    loop = asyncio.new_event_loop()
    try:

        def deliver(generation: int) -> None:
            for message in (
                IncomingMessage("speech", "stream_chunk", codes(1), generation),
                IncomingMessage("speech", "stream_done", generation=generation),
                IncomingMessage("speech", "new_request", payload(1), generation),
                IncomingMessage("speech", "new_request", payload(), generation),
            ):
                scheduler.handle_message(message, loop)

        deliver(1)
        assert scheduler.outbox.get_nowait().type == "stream"
        assert scheduler.outbox.get_nowait().type == "result"
        deliver(1)
        assert scheduler.outbox.empty() and not scheduler.stream_states
        scheduler.handle_message(
            IncomingMessage("speech", "new_request", payload(), 2), loop
        )
        deliver(1)
        assert scheduler.outbox.empty()
        scheduler.abort("speech")
        deliver(2)
        assert scheduler.is_aborted("speech") and scheduler.outbox.empty()
        assert not scheduler.stream_states and not scheduler.pending_done
    finally:
        loop.close()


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
    scheduler.max_stream_batch_size = 1
    for request_id in ("req-a", "req-b", "req-c"):
        scheduler.handle_streaming_new_request(request_id, payload())
        scheduler.handle_stream_chunk(request_id, codes(60))

    served: list[str] = []
    for _ in range(3):
        assert scheduler.service_deferred_work(None)
        served.append(scheduler.outbox.get_nowait().request_id)

    assert served == ["req-a", "req-b", "req-c"]


def test_stream_batch_cap_follows_normalized_base_batch_size() -> None:
    """Constructor max_batch_size=0 normalizes to 1, so max_stream_batch_size never collapses to 0."""
    prompt: Future[SpeakerPrompt] = Future()
    prompt.set_result(Mock(spec=SpeakerPrompt))
    model = Mock(spec=MiniCPMOCode2Wav)
    model.sample_rate = 24000
    model.device_context = nullcontext()
    model.decode_stream = torch.cpu.Stream()
    model.prefetch_reference.return_value = prompt
    model.token2wav = Mock(device=torch.device("cpu"))
    model.token2wav.flow.pre_lookahead_len = LOOKAHEAD
    model.open_stream_caches.side_effect = (
        lambda request_id, speaker_prompt, *, should_publish=None, publish_lock=None: (
            {},
            {},
        )
    )
    model.token2wav.stream_waveforms.side_effect = decode_windows

    scheduler = SpeechVocoderScheduler(
        model, None, max_batch_size=0, max_stream_batch_size=4
    )
    assert scheduler.max_stream_batch_size == 1
    scheduler.handle_streaming_new_request("speech", payload())
    scheduler.handle_stream_chunk("speech", codes(25))
    assert scheduler.service_deferred_work(None)
    assert scheduler.outbox.get_nowait().type == "stream"


def test_serving_loop_coalesces_arriving_peer_during_drain_and_finishes_tail_without_idle_wait() -> (
    None
):
    """Under start(), an ended stream steps one window at a time so late peers coalesce and tails emit immediately even with an idle peer."""
    scheduler = make_scheduler()
    batch_sizes: list[int] = []
    decode = scheduler.model.token2wav.stream_waveforms

    def decode_and_arrive(
        chunks: list[StreamChunk],
    ) -> list[tuple[np.ndarray, StreamCaches]]:
        batch_sizes.append(len(chunks))
        if len(batch_sizes) == 1:
            # While stream A decodes its first window as an ended singleton, peer B arrives.
            scheduler.enqueue(
                IncomingMessage("peer-b", "new_request", payload(None, "peer-b"))
            )
            scheduler.enqueue(IncomingMessage("peer-b", "stream_chunk", codes(25, 100)))
            # Idle peer C also opens with 0 tokens and stays open while A finishes.
            scheduler.enqueue(
                IncomingMessage("idle-c", "new_request", payload(None, "idle-c"))
            )
        else:
            pass
        return decode_windows(chunks)

    decode.side_effect = decode_and_arrive
    scheduler.enqueue(
        IncomingMessage("stream-a", "new_request", payload(None, "stream-a"))
    )
    scheduler.enqueue(IncomingMessage("stream-a", "stream_chunk", codes(60, 0)))
    scheduler.enqueue(
        IncomingMessage("stream-a", "new_request", payload(60, "stream-a"))
    )
    scheduler.enqueue(IncomingMessage("stream-a", "stream_done"))

    stream_a_audio: list[np.ndarray] = []
    stream_a_results: list[object] = []
    peer_b_audio: list[np.ndarray] = []
    with running_scheduler(scheduler):
        while not stream_a_results or not peer_b_audio:
            message = scheduler.outbox.get(timeout=5)
            if message.request_id == "stream-a" and message.type == "stream":
                stream_a_audio.append(
                    np.frombuffer(message.data["audio_waveform"], dtype=np.float32)
                )
            elif message.request_id == "stream-a" and message.type == "result":
                stream_a_results.append(message.data)
            elif message.request_id == "peer-b" and message.type == "stream":
                peer_b_audio.append(
                    np.frombuffer(message.data["audio_waveform"], dtype=np.float32)
                )
            else:
                pass
    assert (
        2 in batch_sizes
    ), f"expected late peer-b to coalesce with stream-a, got {batch_sizes}"
    assert len(stream_a_results) == 1
    expected_a = np.repeat(np.arange(60, dtype=np.float32), SAMPLES_PER_TOKEN)
    np.testing.assert_array_equal(np.concatenate(stream_a_audio), expected_a)
    expected_b = np.repeat(np.arange(100, 118, dtype=np.float32), SAMPLES_PER_TOKEN)
    np.testing.assert_array_equal(np.concatenate(peer_b_audio), expected_b)
    assert "stream-a" not in scheduler.stream_states
    assert not scheduler.has_ready_terminal_stream()


def test_external_abort_during_open_stream_does_not_publish_or_evict_base_cache() -> (
    None
):
    """An external abort while open_stream runs off-lock must not insert or evict stream_base_caches."""
    entered_open = threading.Event()
    release_open = threading.Event()
    new_caches = ({"flow": torch.tensor([9.0])}, {"hift": torch.tensor([9.0])})

    def slow_open_stream(prompt: SpeakerPrompt) -> StreamCaches:
        entered_open.set()
        assert release_open.wait(timeout=5)
        return new_caches

    code2wav = make_bare_code2wav(
        base_caches=[
            ("ref-1", ({"flow": torch.tensor([1.0])}, {"hift": torch.tensor([1.0])})),
            ("ref-2", ({"flow": torch.tensor([2.0])}, {"hift": torch.tensor([2.0])})),
        ],
        reserved_by_request={"req-abort": "ref-3"},
        reservations={"ref-3": 1},
        open_stream_effect=slow_open_stream,
    )
    prompt_future: Future[SpeakerPrompt] = Future()
    prompt_future.set_result(Mock(spec=SpeakerPrompt))
    code2wav.prefetch_reference = Mock(return_value=prompt_future)
    code2wav.release_reference = Mock(
        side_effect=lambda request_id: code2wav.reserved_reference_keys_by_request.pop(
            request_id, None
        )
    )

    scheduler = SpeechVocoderScheduler(code2wav, None, max_stream_batch_size=4)
    scheduler.enqueue(
        IncomingMessage("req-abort", "new_request", payload(None, "req-abort"))
    )
    scheduler.enqueue(IncomingMessage("req-abort", "stream_chunk", codes(25, 0)))

    abort_thread = threading.Thread(
        target=scheduler.abort, args=("req-abort",), daemon=True
    )
    with running_scheduler(scheduler):
        try:
            assert entered_open.wait(timeout=5)
            abort_thread.start()
            deadline = time.monotonic() + 5.0
            while not scheduler.is_aborted("req-abort") and time.monotonic() < deadline:
                time.sleep(0.005)
            assert scheduler.is_aborted("req-abort")
            release_open.set()
            abort_thread.join(timeout=5)
            assert not abort_thread.is_alive()
        finally:
            release_open.set()
    assert "req-abort" not in code2wav.reserved_reference_keys_by_request
    assert list(code2wav.stream_base_caches.keys()) == ["ref-1", "ref-2"]
    assert len(code2wav.stream_base_caches) == STREAM_BASE_CACHE_CAPACITY


def test_ready_tail_drains_inbox_first_and_never_enters_idle_wait_after_late_prompt() -> (
    None
):
    """Under start(), queued inbox messages run before ready tails and late prompt completion skips next_message()."""
    prompt_future: Future[SpeakerPrompt] = Future()
    scheduler = make_scheduler(prompt_future)
    events: list[str] = []

    original_handle_new = scheduler.handle_streaming_new_request
    original_decode = scheduler.model.token2wav.stream_waveforms
    original_service = scheduler.service_deferred_work
    original_next_message = scheduler.next_message
    next_message_calls_before_decode = 0
    prompt_completed = False
    tail_decoded = False

    def tracked_new(request_id: str, stage_payload: StagePayload) -> None:
        events.append(f"new:{request_id}")
        original_handle_new(request_id, stage_payload)

    def tracked_decode(
        chunks: list[StreamChunk],
    ) -> list[tuple[np.ndarray, StreamCaches]]:
        nonlocal tail_decoded
        tail_decoded = True
        events.append(f"decode:{len(chunks)}")
        return original_decode(chunks)

    def tracked_service(loop: asyncio.AbstractEventLoop | None) -> bool:
        nonlocal prompt_completed
        ran = original_service(loop)
        if not prompt_completed and "tail-a" in scheduler.stream_states:
            state = scheduler.stream_states["tail-a"]
            if state.stream_ended and state.talker_commit is not None:
                scheduler.enqueue(
                    IncomingMessage("peer-b", "new_request", payload(None, "peer-b"))
                )
                prompt_future.set_result(Mock(spec=SpeakerPrompt))
                prompt_completed = True
            else:
                pass
        else:
            pass
        return ran

    def tracked_next_message() -> IncomingMessage | None:
        nonlocal next_message_calls_before_decode
        if prompt_completed and not tail_decoded:
            next_message_calls_before_decode += 1
        else:
            pass
        return original_next_message()

    scheduler.handle_streaming_new_request = tracked_new
    scheduler.model.token2wav.stream_waveforms = Mock(side_effect=tracked_decode)
    scheduler.service_deferred_work = tracked_service
    scheduler.next_message = tracked_next_message

    scheduler.enqueue(IncomingMessage("tail-a", "new_request", payload(None, "tail-a")))
    scheduler.enqueue(IncomingMessage("tail-a", "stream_chunk", codes(10, 0)))
    scheduler.enqueue(IncomingMessage("tail-a", "new_request", payload(10, "tail-a")))
    scheduler.enqueue(IncomingMessage("tail-a", "stream_done"))

    with running_scheduler(scheduler):
        while True:
            message = scheduler.outbox.get(timeout=5)
            if message.request_id == "tail-a" and message.type == "result":
                break
    assert next_message_calls_before_decode == 0
    assert events.index("new:peer-b") < events.index("decode:1")


def test_short_tail_with_ready_prompt_drains_queued_peer_before_decoding() -> None:
    """Under start(), even an already-ready short tail yields to inbox messages queued behind stream_done."""
    scheduler = make_scheduler()
    events: list[str] = []
    original_handle_new = scheduler.handle_streaming_new_request
    original_decode = scheduler.model.token2wav.stream_waveforms

    def tracked_new(request_id: str, stage_payload: StagePayload) -> None:
        events.append(f"new:{request_id}")
        original_handle_new(request_id, stage_payload)

    def tracked_decode(
        chunks: list[StreamChunk],
    ) -> list[tuple[np.ndarray, StreamCaches]]:
        events.append(f"decode:{len(chunks)}")
        return original_decode(chunks)

    scheduler.handle_streaming_new_request = tracked_new
    scheduler.model.token2wav.stream_waveforms = Mock(side_effect=tracked_decode)

    # Enqueue short stream-a (10 tokens < 28, prompt already ready) followed immediately by peer-b.
    scheduler.enqueue(
        IncomingMessage("short-a", "new_request", payload(None, "short-a"))
    )
    scheduler.enqueue(IncomingMessage("short-a", "stream_chunk", codes(10, 0)))
    scheduler.enqueue(IncomingMessage("short-a", "new_request", payload(10, "short-a")))
    scheduler.enqueue(IncomingMessage("short-a", "stream_done"))
    scheduler.enqueue(IncomingMessage("peer-b", "new_request", payload(None, "peer-b")))

    with running_scheduler(scheduler):
        while True:
            message = scheduler.outbox.get(timeout=5)
            if message.request_id == "short-a" and message.type == "result":
                break
    assert events.index("new:peer-b") < events.index("decode:1")


def test_open_stream_caches_holds_publish_lock_across_check_insert_and_eviction() -> (
    None
):
    """Check, cache insertion, and LRU eviction all execute atomically while holding publish_lock."""
    publish_lock = threading.Lock()
    lock_states: list[tuple[str, bool]] = []

    code2wav = make_bare_code2wav(
        base_caches=[
            ("ref-1", ({"flow": torch.tensor([1.0])}, {"hift": torch.tensor([1.0])})),
            ("ref-2", ({"flow": torch.tensor([2.0])}, {"hift": torch.tensor([2.0])})),
        ],
        reserved_by_request={"req-3": "ref-3"},
        reservations={"ref-3": 1},
        open_stream_effect=(
            {"flow": torch.tensor([3.0])},
            {"hift": torch.tensor([3.0])},
        ),
    )
    real_evict = code2wav.evict_unreserved_references

    def spy_evict() -> None:
        lock_states.append(("evict", publish_lock.locked()))
        real_evict()

    def spy_should_publish() -> bool:
        lock_states.append(("check", publish_lock.locked()))
        return True

    code2wav.evict_unreserved_references = spy_evict
    code2wav.open_stream_caches(
        "req-3",
        Mock(spec=SpeakerPrompt),
        should_publish=spy_should_publish,
        publish_lock=publish_lock,
    )
    assert lock_states == [("check", True), ("evict", True)]
    assert not publish_lock.locked()
    assert list(code2wav.stream_base_caches.keys()) == ["ref-2", "ref-3"]


def test_ready_short_tail_makes_progress_alongside_backlogged_peer() -> None:
    """A ready short tail does not starve behind a peer with 40 full windows queued, while keeping inbox-first admission."""
    for short_first in (False, True):
        scheduler = make_scheduler()
        events: list[str] = []
        short_completed = False
        original_handle_new = scheduler.handle_streaming_new_request
        original_decode = scheduler.model.token2wav.stream_waveforms

        def tracked_new(request_id: str, stage_payload: StagePayload) -> None:
            events.append(f"new:{request_id}")
            original_handle_new(request_id, stage_payload)

        def tracked_decode(
            chunks: list[StreamChunk],
        ) -> list[tuple[np.ndarray, StreamCaches]]:
            events.append(f"decode:{[chunk.is_last_chunk for chunk in chunks]}")
            return original_decode(chunks)

        scheduler.handle_streaming_new_request = tracked_new
        scheduler.model.token2wav.stream_waveforms = Mock(side_effect=tracked_decode)

        peer_messages = [
            IncomingMessage("peer-b", "new_request", payload(None, "peer-b")),
            IncomingMessage("peer-b", "stream_chunk", codes(40 * 28, 0)),
        ]
        short_messages = [
            IncomingMessage("short-a", "new_request", payload(None, "short-a")),
            IncomingMessage("short-a", "stream_chunk", codes(10, 0)),
            IncomingMessage("short-a", "new_request", payload(10, "short-a")),
            IncomingMessage("short-a", "stream_done"),
        ]
        ordered = (
            short_messages + peer_messages
            if short_first
            else peer_messages + short_messages
        )
        for msg in ordered:
            scheduler.enqueue(msg)
        scheduler.enqueue(
            IncomingMessage("peer-c", "new_request", payload(None, "peer-c"))
        )

        with running_scheduler(scheduler):
            while not short_completed:
                message = scheduler.outbox.get(timeout=5)
                assert message.type != "error", f"unexpected error: {message.data}"
                if message.request_id == "short-a" and message.type == "result":
                    short_completed = True
        assert short_completed
        first_decode_idx = next(
            idx for idx, event in enumerate(events) if event.startswith("decode:")
        )
        assert events.index("new:peer-c") < first_decode_idx
        final_decode_idx = events.index("decode:[True]")
        peer_windows_before_short_tail = sum(
            1 for event in events[:final_decode_idx] if event == "decode:[False]"
        )
        assert peer_windows_before_short_tail == (0 if short_first else 1)


@pytest.mark.parametrize("mode", ["steady", "terminal"])
def test_ready_stream_yields_after_first_offline_batch(mode: str) -> None:
    """A ready stream (steady window or short tail) must decode right after the first offline batch."""
    events: list[str] = []

    def offline_batch(payloads: list[StagePayload]) -> list[StagePayload]:
        events.append(f"offline:{len(payloads)}")
        return payloads

    scheduler = make_scheduler()
    scheduler.compute_fn = lambda item: offline_batch([item])[0]
    scheduler.batch_fn = offline_batch
    scheduler.max_batch_size = 16
    scheduler.max_batch_wait_s = 0.0
    original_decode = scheduler.model.token2wav.stream_waveforms

    def tracked_decode(
        chunks: list[StreamChunk],
    ) -> list[tuple[np.ndarray, StreamCaches]]:
        events.append(f"stream:{mode}")
        return original_decode(chunks)

    scheduler.model.token2wav.stream_waveforms = Mock(side_effect=tracked_decode)
    for idx in range(33):
        offline_payload = StagePayload(
            request_id=f"off-{idx}",
            request=OmniRequest(inputs="hello", params={"stream": False}),
            data={},
        )
        scheduler.enqueue(IncomingMessage(f"off-{idx}", "new_request", offline_payload))
    scheduler.enqueue(IncomingMessage("live", "new_request", payload(None, "live")))
    if mode == "steady":
        scheduler.enqueue(IncomingMessage("live", "stream_chunk", codes(28, 0)))
    else:
        scheduler.enqueue(IncomingMessage("live", "stream_chunk", codes(10, 0)))
        scheduler.enqueue(IncomingMessage("live", "new_request", payload(10, "live")))
        scheduler.enqueue(IncomingMessage("live", "stream_done"))

    with running_scheduler(scheduler):
        completed_offline = 0
        saw_stream = False
        while completed_offline < 33 or not saw_stream:
            message = scheduler.outbox.get(timeout=5)
            assert message.type != "error", f"unexpected error: {message.data}"
            if message.request_id.startswith("off-") and message.type == "result":
                completed_offline += 1
            elif message.request_id == "live" and message.type in ("stream", "result"):
                saw_stream = True
    first_stream_idx = events.index(f"stream:{mode}")
    offline_batches_before = [
        e for e in events[:first_stream_idx] if e.startswith("offline:")
    ]
    assert len(offline_batches_before) == 1


def test_late_talker_commit_after_abort_does_not_resurrect_stream() -> None:
    """A Talker commit arriving after client abort must be ignored without re-creating stream state."""
    scheduler = make_scheduler()
    scheduler.handle_streaming_new_request("req-1", payload(None, "req-1"))
    scheduler.abort("req-1")
    assert scheduler.is_aborted("req-1")

    scheduler.handle_streaming_new_request("req-1", payload(5, "req-1"))
    assert "req-1" not in scheduler.stream_states
    assert "req-1" not in scheduler.stream_payloads
    assert scheduler.is_aborted("req-1")


def test_graph_tier_isolation_and_round_robin_across_cloning_lengths() -> None:
    """Streams from distinct chunk-graph tiers never poison each other and rotate round-robin."""
    from types import SimpleNamespace

    scheduler = make_scheduler()
    scheduler.max_stream_batch_size = 4
    scheduler.model.token2wav.flow.decoder.chunk_graphs = (
        SimpleNamespace(stream_count=1, history_capacity=400),
        SimpleNamespace(stream_count=1, history_capacity=854),
        SimpleNamespace(stream_count=1, history_capacity=1762),
        SimpleNamespace(stream_count=2, history_capacity=400),
        SimpleNamespace(stream_count=2, history_capacity=854),
        SimpleNamespace(stream_count=4, history_capacity=400),
    )

    prompts_by_req = {
        "def-1": Mock(spec=SpeakerPrompt, prompt_mel=torch.zeros(1, 300, 80)),
        "long-1": Mock(spec=SpeakerPrompt, prompt_mel=torch.zeros(1, 840, 80)),
        "def-2": Mock(spec=SpeakerPrompt, prompt_mel=torch.zeros(1, 300, 80)),
        "med-1": Mock(spec=SpeakerPrompt, prompt_mel=torch.zeros(1, 355, 80)),
        "med-2": Mock(spec=SpeakerPrompt, prompt_mel=torch.zeros(1, 355, 80)),
        "def-3": Mock(spec=SpeakerPrompt, prompt_mel=torch.zeros(1, 300, 80)),
    }

    def prefetch_for(
        request_id: str, *_args: object, **_kwargs: object
    ) -> Future[SpeakerPrompt]:
        fut: Future[SpeakerPrompt] = Future()
        fut.set_result(prompts_by_req[request_id])
        return fut

    scheduler.model.prefetch_reference.side_effect = prefetch_for
    for request_id in prompts_by_req:
        scheduler.handle_streaming_new_request(request_id, payload(None, request_id))
        scheduler.handle_stream_chunk(request_id, codes(60, 0))

    batches: list[list[str]] = []
    for _ in range(3):
        selected = [req_id for req_id, _ in scheduler.select_step_participants()]
        batches.append(selected)
        scheduler.run_ready_step()

    assert batches == [
        ["def-1", "def-2", "def-3"],
        ["long-1"],
        ["med-1", "med-2"],
    ]


def test_forward_cache_byte_budget_splits_wide_batch_and_admits_solo_stream() -> None:
    """Eager forward byte budget caps wide batches while always admitting a solo stream."""
    mib = 1024 * 1024
    scheduler = make_scheduler()
    scheduler.max_stream_batch_size = 4
    scheduler.forward_cache_budget_bytes = 5 * mib
    for request_id in ("a", "b", "c"):
        scheduler.handle_streaming_new_request(request_id, payload(None, request_id))
        scheduler.handle_stream_chunk(request_id, codes(60, 0))
        scheduler.stream_states[request_id].vocoder_caches = (
            {"attn": torch.empty(mib, dtype=torch.uint8)},
            {},
        )
    # FORWARD_CACHE_COPIES=2 -> 2 * 1 MiB * 2 = 4 MiB fits 2 streams; 3 streams (6 MiB) exceeds 5 MiB.
    assert [req_id for req_id, _ in scheduler.select_step_participants()] == ["a", "b"]

    # Solo stream exceeding the budget is still admitted without starvation or rejection.
    scheduler.stream_states["a"].vocoder_caches = (
        {"attn": torch.empty(4 * mib, dtype=torch.uint8)},
        {},
    )
    assert [req_id for req_id, _ in scheduler.select_step_participants()] == ["a"]

    # Cold streams (vocoder_caches=None) with chunk graphs off must enforce the same budget from prompt_mel.
    cold_scheduler = make_scheduler()
    cold_scheduler.max_stream_batch_size = 4
    cold_scheduler.forward_cache_budget_bytes = 5 * mib
    cold_scheduler.model.token2wav.n_timesteps = 10
    cold_scheduler.model.token2wav.dtype = torch.float16
    cold_scheduler.model.token2wav.flow.decoder.estimator = SimpleNamespace(
        blocks=[
            SimpleNamespace(attn=SimpleNamespace(num_heads=4, head_dim=32))
            for _ in range(4)
        ]
    )
    # Per-frame bytes = 10 * 4 * 2 * 4 * (2 * 32) * 2 = 40,960 B; 26 frames = 1,064,960 B (> 1 MiB).
    cold_prompt = SpeakerPrompt(
        prompt_tokens=torch.zeros(1, 13, dtype=torch.long),
        prompt_token_lengths=torch.tensor([13]),
        speaker_embedding=torch.zeros(1, 4),
        prompt_mel=torch.zeros(1, 26, 80, dtype=torch.float16),
    )

    def ready_prompt_future(p: SpeakerPrompt) -> Future[SpeakerPrompt]:
        fut: Future[SpeakerPrompt] = Future()
        fut.set_result(p)
        return fut

    cold_scheduler.model.prefetch_reference = Mock(
        side_effect=lambda *_args, **_kwargs: ready_prompt_future(cold_prompt)
    )
    for request_id in ("cold-1", "cold-2", "cold-3", "cold-4"):
        cold_scheduler.handle_streaming_new_request(
            request_id, payload(None, request_id)
        )
        cold_scheduler.handle_stream_chunk(request_id, codes(60, 0))
        assert cold_scheduler.stream_states[request_id].vocoder_caches is None
    assert [req_id for req_id, _ in cold_scheduler.select_step_participants()] == [
        "cold-1",
        "cold-2",
    ]
    # A single cold stream exceeding the budget still falls back to solo admission.
    giant_prompt = SpeakerPrompt(
        prompt_tokens=torch.zeros(1, 60, dtype=torch.long),
        prompt_token_lengths=torch.tensor([60]),
        speaker_embedding=torch.zeros(1, 4),
        prompt_mel=torch.zeros(1, 120, 80, dtype=torch.float16),
    )
    cold_scheduler.stream_states["cold-1"].speaker_prompt_future = ready_prompt_future(
        giant_prompt
    )
    assert [req_id for req_id, _ in cold_scheduler.select_step_participants()] == [
        "cold-1"
    ]
    for disabled_budget in (0, None):
        cold_scheduler.forward_cache_budget_bytes = disabled_budget
        assert [req_id for req_id, _ in cold_scheduler.select_step_participants()] == [
            "cold-1",
            "cold-2",
            "cold-3",
            "cold-4",
        ]


@pytest.mark.parametrize("count", [None, 5])
def test_concurrent_abort_at_admission_boundary_never_recreates_stream_or_pins_reference(
    count: int | None,
) -> None:
    """Abort returning before admission or during prefetch must never recreate stream state or pin references."""
    code2wav = make_bare_code2wav()

    # Window A: abort() completes between dequeue check and handle_streaming_new_request().
    prompt_future: Future[SpeakerPrompt] = Future()
    prompt_future.set_result(Mock(spec=SpeakerPrompt))

    def pin_ref(
        request_id: str, *_args: object, **_kwargs: object
    ) -> Future[SpeakerPrompt]:
        with code2wav.reference_lock:
            code2wav.reserved_reference_keys_by_request[request_id] = "ref-a"
            code2wav.reference_reservations["ref-a"] = (
                code2wav.reference_reservations.get("ref-a", 0) + 1
            )
        return prompt_future

    def unpin_ref(request_id: str) -> None:
        with code2wav.reference_lock:
            key = code2wav.reserved_reference_keys_by_request.pop(request_id, None)
            if key is not None:
                rem = code2wav.reference_reservations.get(key, 0) - 1
                if rem <= 0:
                    code2wav.reference_reservations.pop(key, None)
                else:
                    code2wav.reference_reservations[key] = rem

    code2wav.prefetch_reference = Mock(side_effect=pin_ref)
    code2wav.release_reference = Mock(side_effect=unpin_ref)

    scheduler = SpeechVocoderScheduler(
        code2wav,
        None,
        max_stream_batch_size=4,
        abort_callback=code2wav.release_reference,
    )
    barrier = threading.Barrier(2)
    req_a = f"req-before-{count}"

    def abort_at_boundary() -> None:
        barrier.wait(timeout=5)
        scheduler.abort(req_a)
        barrier.wait(timeout=5)

    t_abort = threading.Thread(target=abort_at_boundary, daemon=True)
    t_abort.start()
    barrier.wait(timeout=5)
    barrier.wait(timeout=5)
    t_abort.join(timeout=5)
    scheduler.handle_streaming_new_request(req_a, payload(count, req_a))

    assert scheduler.is_aborted(req_a)
    assert req_a not in scheduler.stream_states
    assert req_a not in scheduler.stream_payloads
    assert code2wav.can_clear() is True

    # Window B: abort() arrives while prefetch_reference holds state_lock inside admission.
    if count is None:
        req_b = "req-during-prefetch"
        entered_prefetch = threading.Event()
        release_prefetch = threading.Event()

        def blocking_pin(
            request_id: str, *_args: object, **_kwargs: object
        ) -> Future[SpeakerPrompt]:
            entered_prefetch.set()
            assert release_prefetch.wait(timeout=5)
            return pin_ref(request_id)

        code2wav.prefetch_reference = Mock(side_effect=blocking_pin)
        admit_thread = threading.Thread(
            target=scheduler.handle_streaming_new_request,
            args=(req_b, payload(None, req_b)),
            daemon=True,
        )
        admit_thread.start()
        assert entered_prefetch.wait(timeout=5)
        scheduler.abort(req_b)
        release_prefetch.set()
        admit_thread.join(timeout=5)
        assert not admit_thread.is_alive()
        assert scheduler.is_aborted(req_b)
        assert req_b not in scheduler.stream_states
        assert req_b not in scheduler.stream_payloads
        assert code2wav.can_clear() is True


def test_offline_backlog_classifies_once_and_saturated_ingress_advances_ready_audio() -> (
    None
):
    """Offline backlog is classified O(N) times in FIFO order and saturated inbox ingress yields to ready audio."""
    import sglang_omni.models.minicpm_o.streaming_vocoder as sv_mod

    scheduler = make_scheduler()
    completed_order: list[str] = []

    def offline_one(item: StagePayload) -> StagePayload:
        completed_order.append(item.request_id)
        return item

    scheduler.compute_fn = offline_one
    scheduler.batch_fn = None
    scheduler.max_batch_size = 1
    classify_calls = 0
    original_is_streaming = scheduler.is_streaming_payload

    def counted_classify(item: StagePayload) -> bool:
        nonlocal classify_calls
        classify_calls += 1
        return original_is_streaming(item)

    scheduler.is_streaming_payload = counted_classify
    for idx in range(100):
        req_id = f"off-{idx}"
        scheduler.enqueue(
            IncomingMessage(
                req_id,
                "new_request",
                StagePayload(
                    request_id=req_id,
                    request=OmniRequest(inputs="hi", params={"stream": False}),
                    data={},
                ),
            )
        )

    with running_scheduler(scheduler):
        for _ in range(100):
            msg = scheduler.outbox.get(timeout=5)
            assert msg.type == "result"
    assert completed_order == [f"off-{idx}" for idx in range(100)]
    # Each message is classified once during intake + once in handle_new_request_batch (~200, not O(N^2) ~10,299).
    assert classify_calls <= 250

    # Saturated ingress (> MAX_INTAKE_MESSAGES_PER_TURN) must still advance ready audio on turn 1.
    sat_scheduler = make_scheduler()
    sat_scheduler.running = True
    sat_scheduler.handle_streaming_new_request("live", payload(None, "live"))
    sat_scheduler.handle_stream_chunk("live", codes(28, 0))
    for i in range(sv_mod.MAX_INTAKE_MESSAGES_PER_TURN + 20):
        sat_scheduler.enqueue(IncomingMessage("other", "stream_chunk", codes(1, i)))
    assert sat_scheduler.service_deferred_work(None) is True
    emitted = sat_scheduler.outbox.get_nowait()
    assert emitted.request_id == "live" and emitted.type == "stream"


def test_invalid_buffered_stage_reference_fails_only_bad_row_not_valid_peer() -> None:
    """One invalid non-inline buffered stage_params ref_audio fails only that row; a valid peer (>10 MiB chat) succeeds."""
    from sglang_omni.serve.speech_limits import MAX_REFERENCE_AUDIO_BYTES

    scheduler = make_scheduler()
    batch_seen: list[str] = []

    def offline_batch(payloads: list[StagePayload]) -> list[StagePayload]:
        batch_seen.extend(item.request_id for item in payloads)
        return payloads

    scheduler.compute_fn = lambda item: offline_batch([item])[0]
    scheduler.batch_fn = offline_batch
    scheduler.max_batch_size = 4
    bad_payload = StagePayload(
        request_id="bad-ref",
        request=OmniRequest(
            inputs="hi",
            params={
                "stream": False,
                "stage_params": {"code2wav": {"ref_audio": "/etc/passwd"}},
            },
        ),
        data={},
    )
    large_chat_bytes = b"RIFF" + (b"\x00" * MAX_REFERENCE_AUDIO_BYTES)
    good_payload = StagePayload(
        request_id="good-peer",
        request=OmniRequest(
            inputs="hi",
            params={"stream": False},
            metadata={"audio_config": {"ref_audio": large_chat_bytes}},
        ),
        data={},
    )
    scheduler.handle_new_request_batch(
        [
            IncomingMessage("bad-ref", "new_request", bad_payload),
            IncomingMessage("good-peer", "new_request", good_payload),
        ]
    )
    first = scheduler.outbox.get_nowait()
    second = scheduler.outbox.get_nowait()
    assert first.request_id == "bad-ref" and first.type == "error"
    assert "inline audio bytes" in str(first.data)
    assert second.request_id == "good-peer" and second.type == "result"
    assert batch_seen == ["good-peer"]


def test_canceled_admission_does_not_evict_unrelated_warm_speaker_cache() -> None:
    """When abort arrives while admission holds state_lock, the canceled reference callback must not evict a warm peer."""
    code2wav = make_bare_code2wav()
    code2wav.prompt_cache_capacity = 1
    code2wav.reference_executor = ThreadPoolExecutor(max_workers=1)
    code2wav.decode_stream = torch.cpu.Stream()
    code2wav.token2wav.device = torch.device("cpu")

    warm_key, _ = code2wav.resolve_reference_key(b"warm-voice")
    warm_prompt = Mock(spec=SpeakerPrompt)
    warm_base = ({"attn": torch.ones(2, 2)}, {"mel": torch.zeros(1)})
    code2wav.prompt_cache[warm_key] = warm_prompt
    code2wav.stream_base_caches[warm_key] = warm_base

    scheduler = SpeechVocoderScheduler(
        code2wav, None, max_batch_size=2, abort_callback=code2wav.release_reference
    )
    reserved_event = threading.Event()
    finish_future_event = threading.Event()
    release_admission_event = threading.Event()
    real_prefetch = code2wav.prefetch_reference

    def paused_prefetch(
        request_id: str,
        reference: str | bytes | None,
        *,
        features: object = None,
        should_publish: object = None,
        publish_lock: object = None,
    ) -> Future[SpeakerPrompt]:
        fut = real_prefetch(
            request_id,
            reference,
            features=features,
            should_publish=should_publish,
            publish_lock=publish_lock,
        )
        reserved_event.set()
        assert release_admission_event.wait(timeout=5)
        return fut

    def gated_prepare(_ref: object) -> SpeakerPrompt:
        assert finish_future_event.wait(timeout=5)
        return Mock(spec=SpeakerPrompt)

    code2wav.token2wav.prepare_prompt.side_effect = gated_prepare
    code2wav.prefetch_reference = paused_prefetch
    canceled_payload = StagePayload(
        request_id="canceled-req",
        request=OmniRequest(
            inputs=None, params={"stream": True, "ref_audio": b"new-voice"}
        ),
        data={},
    )
    try:
        admit_thread = threading.Thread(
            target=scheduler.handle_streaming_new_request,
            args=("canceled-req", canceled_payload),
            daemon=True,
        )
        admit_thread.start()
        assert reserved_event.wait(timeout=5)
        # Abort while admission holds state_lock (cleanup is deferred).
        scheduler.abort("canceled-req")
        # Let the real reference callback complete BEFORE deferred cleanup runs.
        finish_future_event.set()
        code2wav.reference_executor.submit(int).result(timeout=5)
        assert warm_key in code2wav.prompt_cache
        assert warm_key in code2wav.stream_base_caches
        assert len(code2wav.prompt_cache) == 1
        release_admission_event.set()
        admit_thread.join(timeout=5)
        assert not admit_thread.is_alive()
        assert warm_key in code2wav.prompt_cache
        assert warm_key in code2wav.stream_base_caches
        assert code2wav.can_clear() is True
    finally:
        finish_future_event.set()
        release_admission_event.set()
        code2wav.reference_executor.shutdown(wait=True)


def test_offline_batch_collection_bounds_canceled_entry_pops() -> None:
    """Offline batch collection must stop within MAX_INTAKE_MESSAGES_PER_TURN pops even across canceled bursts."""
    import sglang_omni.models.minicpm_o.streaming_vocoder as sv_mod

    scheduler = make_scheduler()
    scheduler.max_batch_size = 4
    scheduler.batch_fn = lambda payloads: payloads
    scheduler.handle_streaming_new_request("live-audio", payload(None, "live-audio"))
    scheduler.handle_stream_chunk("live-audio", codes(28, 0))
    assert scheduler.has_ready_work() is True

    first_offline = IncomingMessage(
        "off-live-0",
        "new_request",
        StagePayload(
            request_id="off-live-0",
            request=OmniRequest(inputs="hi", params={"stream": False}),
            data={},
        ),
    )
    burst = sv_mod.MAX_INTAKE_MESSAGES_PER_TURN * 4
    for idx in range(burst):
        req_id = f"aborted-{idx}"
        scheduler.record_aborted_request_id(req_id)
        scheduler.queued_offline_messages.append(
            IncomingMessage(
                req_id,
                "new_request",
                StagePayload(
                    request_id=req_id,
                    request=OmniRequest(inputs="hi", params={"stream": False}),
                    data={},
                ),
            )
        )
    scheduler.queued_offline_messages.append(
        IncomingMessage(
            "off-live-1",
            "new_request",
            StagePayload(
                request_id="off-live-1",
                request=OmniRequest(inputs="hi", params={"stream": False}),
                data={},
            ),
        )
    )
    before = len(scheduler.queued_offline_messages)
    batch = scheduler.collect_new_request_batch(first_offline)
    popped = before - len(scheduler.queued_offline_messages)
    assert [msg.request_id for msg in batch] == ["off-live-0"]
    assert popped == sv_mod.MAX_INTAKE_MESSAGES_PER_TURN - 1
    assert scheduler.queued_offline_messages[-1].request_id == "off-live-1"


def test_store_reference_atomicity_and_buffered_prepare_preserve_warm_cache() -> None:
    """store_reference holds abort_lock across check+publish+evict, and buffered prepare_references keeps request ownership."""
    # Case A: abort racing store_reference cannot observe abort returning before eviction of a warm peer.
    code2wav = make_bare_code2wav()
    code2wav.prompt_cache_capacity = 1
    code2wav.reference_executor = ThreadPoolExecutor(max_workers=1)
    code2wav.decode_stream = torch.cpu.Stream()
    code2wav.token2wav.device = torch.device("cpu")
    warm_key, _ = code2wav.resolve_reference_key(b"warm-voice")
    code2wav.prompt_cache[warm_key] = Mock(spec=SpeakerPrompt)
    code2wav.stream_base_caches[warm_key] = (
        {"attn": torch.ones(2, 2)},
        {"mel": torch.zeros(1)},
    )
    scheduler = SpeechVocoderScheduler(
        code2wav, None, max_batch_size=2, abort_callback=code2wav.release_reference
    )
    entered_evict = threading.Event()
    release_evict = threading.Event()
    abort_returned = threading.Event()
    real_evict = code2wav.evict_unreserved_references

    def observed_evict() -> None:
        entered_evict.set()
        assert release_evict.wait(timeout=5)
        real_evict()

    code2wav.evict_unreserved_references = observed_evict
    try:
        ready_new: Future[SpeakerPrompt] = Future()
        ready_new.set_result(Mock(spec=SpeakerPrompt))
        new_key, _ = code2wav.resolve_reference_key(b"race-voice")
        code2wav.reserved_reference_keys_by_request["race-req"] = new_key
        code2wav.reference_reservations[new_key] += 1
        code2wav.reference_publish_guards["race-req"] = (
            lambda: "race-req" not in scheduler.aborted_request_ids,
            scheduler.abort_lock,
        )
        store_thread = threading.Thread(
            target=code2wav.store_reference,
            args=(new_key, ready_new),
            daemon=True,
        )
        store_thread.start()
        assert entered_evict.wait(timeout=5)
        abort_thread = threading.Thread(
            target=lambda: (
                scheduler.record_aborted_request_id("race-req"),
                abort_returned.set(),
            ),
            daemon=True,
        )
        abort_thread.start()
        # Recording the abort marker (abort_lock only) MUST block while store_reference publishes/evicts.
        assert not abort_returned.wait(timeout=0.05)
        release_evict.set()
        store_thread.join(timeout=5)
        abort_thread.join(timeout=5)
        assert abort_returned.is_set()
    finally:
        release_evict.set()
        code2wav.reference_executor.shutdown(wait=True)

    # Case B: buffered prepare_references attaching to a request-owned pending future preserves ownership on abort.
    buf_model = make_bare_code2wav()
    buf_model.prompt_cache_capacity = 1
    buf_model.reference_executor = ThreadPoolExecutor(max_workers=1)
    buf_model.decode_stream = torch.cpu.Stream()
    buf_model.token2wav.device = torch.device("cpu")
    warm_k2, _ = buf_model.resolve_reference_key(b"warm-buf")
    buf_model.prompt_cache[warm_k2] = Mock(spec=SpeakerPrompt)
    buf_model.stream_base_caches[warm_k2] = (
        {"attn": torch.ones(2, 2)},
        {"mel": torch.zeros(1)},
    )
    buf_sched = SpeechVocoderScheduler(
        buf_model, None, max_batch_size=2, abort_callback=buf_model.release_reference
    )
    release_prep = threading.Event()
    buf_model.token2wav.prepare_prompt = Mock(
        side_effect=lambda _ref: (
            release_prep.wait(timeout=5),
            Mock(spec=SpeakerPrompt),
        )[1]
    )
    try:
        buf_model.prefetch_reference(
            "buf-req",
            b"buf-new",
            should_publish=lambda: "buf-req" not in buf_sched.aborted_request_ids,
            publish_lock=buf_sched.abort_lock,
        )
        waiter_out: list[list[SpeakerPrompt]] = []
        waiter = threading.Thread(
            target=lambda: waiter_out.append(
                buf_model.prepare_references([b"buf-new"])
            ),
            daemon=True,
        )
        waiter.start()
        # Give prepare_references time to attach to pending_references before aborting the owner.
        time.sleep(0.05)
        buf_sched.abort("buf-req")
        release_prep.set()
        waiter.join(timeout=5)
        buf_model.reference_executor.submit(int).result(timeout=5)
        assert len(waiter_out) == 1
        assert warm_k2 in buf_model.prompt_cache
        assert warm_k2 in buf_model.stream_base_caches
        assert len(buf_model.prompt_cache) == 1
    finally:
        release_prep.set()
        buf_model.reference_executor.shutdown(wait=True)


def test_serving_loop_bounds_parked_canceled_queue_heads_before_ready_audio() -> None:
    """Through start(), 1024 parked canceled entries must not delay the first ready audio step beyond one turn budget."""
    import sglang_omni.models.minicpm_o.streaming_vocoder as sv_mod

    scheduler = make_scheduler()
    scheduler.handle_streaming_new_request("live-audio", payload(None, "live-audio"))
    scheduler.handle_stream_chunk("live-audio", codes(28, 0))
    assert scheduler.has_ready_work() is True

    total_canceled = sv_mod.MAX_INTAKE_MESSAGES_PER_TURN * 4
    for idx in range(total_canceled):
        req_id = f"parked-canceled-{idx}"
        scheduler.record_aborted_request_id(req_id)
        scheduler.queued_offline_messages.append(
            IncomingMessage(
                req_id,
                "new_request",
                StagePayload(
                    request_id=req_id,
                    request=OmniRequest(inputs="hi", params={"stream": False}),
                    data={},
                ),
            )
        )
    remaining_at_first_decode: list[int] = []
    real_decode = scheduler.decode_windows

    def spy_decode(
        participants: list[tuple[str, object]], *, final: bool
    ) -> dict[str, torch.Tensor]:
        if not remaining_at_first_decode:
            remaining_at_first_decode.append(len(scheduler.queued_offline_messages))
        else:
            pass
        return real_decode(participants, final=final)

    scheduler.decode_windows = spy_decode
    with running_scheduler(scheduler):
        emitted = scheduler.outbox.get(timeout=5)
    assert emitted.request_id == "live-audio" and emitted.type == "stream"
    assert len(remaining_at_first_decode) == 1
    skipped_before_first_decode = total_canceled - remaining_at_first_decode[0]
    assert skipped_before_first_decode <= sv_mod.MAX_INTAKE_MESSAGES_PER_TURN


def test_aborted_buffered_cold_miss_does_not_evict_unrelated_warm_cache() -> None:
    """An aborted buffered row resuming into vocode() on a cold cache miss must not publish or evict a warm peer."""
    from sglang_omni.models.minicpm_o.stages import vocode_code2wav_payloads

    model = make_bare_code2wav()
    model.prompt_cache_capacity = 1
    model.reference_executor = ThreadPoolExecutor(max_workers=1)
    model.decode_stream = torch.cpu.Stream()
    model.token2wav.device = torch.device("cpu")
    warm_key, _ = model.resolve_reference_key(b"warm-peer")
    model.prompt_cache[warm_key] = Mock(spec=SpeakerPrompt)
    model.stream_base_caches[warm_key] = (
        {"attn": torch.ones(2, 2)},
        {"mel": torch.zeros(1)},
    )
    model.token2wav.prepare_prompt = Mock(
        side_effect=lambda _ref: Mock(spec=SpeakerPrompt)
    )
    model.decode_waveforms = Mock(
        side_effect=lambda seqs, _prompts: [np.zeros(4, dtype=np.float32) for _ in seqs]
    )
    scheduler = SpeechVocoderScheduler(
        model, None, max_batch_size=2, abort_callback=model.release_reference
    )
    release_first = threading.Event()
    calls = 0

    def gated_prepare(_ref: object) -> SpeakerPrompt:
        nonlocal calls
        calls += 1
        if calls == 1:
            assert release_first.wait(timeout=5)
        else:
            pass
        return SpeakerPrompt(
            prompt_tokens=torch.zeros(1, 4, dtype=torch.int32),
            prompt_token_lengths=torch.tensor([4], dtype=torch.int32),
            speaker_embedding=torch.zeros(1, 4),
            prompt_mel=torch.zeros(1, 8, 80),
        )

    model.token2wav.prepare_prompt.side_effect = gated_prepare
    try:
        # 1. Arrival-hook prefetch reserves the buffered row, then the row is aborted before settling.
        model.prefetch_reference(
            "buf-cold",
            b"canceled-voice",
            should_publish=lambda: "buf-cold" not in scheduler.aborted_request_ids,
            publish_lock=scheduler.abort_lock,
        )
        scheduler.abort("buf-cold")
        release_first.set()
        model.reference_executor.submit(int).result(timeout=5)
        assert warm_key in model.prompt_cache and len(model.prompt_cache) == 1

        # 2. The paused buffered row resumes into vocode_code2wav_payloads on a cold cache miss.
        canceled_payload = StagePayload(
            request_id="buf-cold",
            request=OmniRequest(
                inputs=None, params={"stream": False, "ref_audio": b"canceled-voice"}
            ),
            data={
                "engine_outputs": {
                    "talker": {"codec_tokens": torch.tensor([1, 2], dtype=torch.long)}
                }
            },
        )
        vocode_code2wav_payloads(model, [canceled_payload])
        model.reference_executor.submit(int).result(timeout=5)
        assert warm_key in model.prompt_cache
        assert warm_key in model.stream_base_caches
        assert len(model.prompt_cache) == 1
    finally:
        release_first.set()
        model.reference_executor.shutdown(wait=True)


def test_serving_loop_shares_single_intake_budget_across_mixed_canceled_and_live_buffered_queue() -> (
    None
):
    """Through start(), 256 canceled + 1 live buffered + 512 canceled skips <= 256 canceled entries before ready audio."""
    import sglang_omni.models.minicpm_o.streaming_vocoder as sv_mod

    scheduler = make_scheduler()
    buffered_ran: list[str] = []

    def offline_batch(payloads: list[StagePayload]) -> list[StagePayload]:
        buffered_ran.extend(item.request_id for item in payloads)
        return payloads

    scheduler.compute_fn = lambda item: offline_batch([item])[0]
    scheduler.batch_fn = offline_batch
    scheduler.max_batch_size = 4
    scheduler.handle_streaming_new_request("live-audio", payload(None, "live-audio"))
    scheduler.handle_stream_chunk("live-audio", codes(28, 0))
    assert scheduler.has_ready_work() is True

    prefix_canceled = sv_mod.MAX_INTAKE_MESSAGES_PER_TURN
    suffix_canceled = sv_mod.MAX_INTAKE_MESSAGES_PER_TURN * 2
    for idx in range(prefix_canceled):
        req_id = f"mix-pre-{idx}"
        scheduler.record_aborted_request_id(req_id)
        scheduler.queued_offline_messages.append(
            IncomingMessage(
                req_id,
                "new_request",
                StagePayload(
                    request_id=req_id,
                    request=OmniRequest(inputs="hi", params={"stream": False}),
                    data={},
                ),
            )
        )
    scheduler.queued_offline_messages.append(
        IncomingMessage(
            "mix-live-buf",
            "new_request",
            StagePayload(
                request_id="mix-live-buf",
                request=OmniRequest(inputs="hi", params={"stream": False}),
                data={},
            ),
        )
    )
    for idx in range(suffix_canceled):
        req_id = f"mix-post-{idx}"
        scheduler.record_aborted_request_id(req_id)
        scheduler.queued_offline_messages.append(
            IncomingMessage(
                req_id,
                "new_request",
                StagePayload(
                    request_id=req_id,
                    request=OmniRequest(inputs="hi", params={"stream": False}),
                    data={},
                ),
            )
        )

    canceled_remaining_at_first_decode: list[int] = []
    real_decode = scheduler.decode_windows

    def spy_decode(
        participants: list[tuple[str, object]], *, final: bool
    ) -> dict[str, torch.Tensor]:
        if not canceled_remaining_at_first_decode:
            canceled_remaining_at_first_decode.append(
                sum(
                    1
                    for msg in scheduler.queued_offline_messages
                    if msg.request_id.startswith("mix-p")
                )
            )
        else:
            pass
        return real_decode(participants, final=final)

    scheduler.decode_windows = spy_decode
    seen_types: dict[str, str] = {}
    with running_scheduler(scheduler):
        while "live-audio" not in seen_types:
            msg = scheduler.outbox.get(timeout=5)
            seen_types[msg.request_id] = msg.type
    assert seen_types["live-audio"] == "stream"
    assert buffered_ran == ["mix-live-buf"]
    skipped = (prefix_canceled + suffix_canceled) - canceled_remaining_at_first_decode[
        0
    ]
    assert skipped <= sv_mod.MAX_INTAKE_MESSAGES_PER_TURN


def test_open_stream_caches_clones_outside_reference_and_abort_locks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cloning published stream base caches must not hold abort_lock or block unrelated request aborts."""
    import sglang_omni.models.minicpm_o.components.code2wav as c2w_mod

    base_pair = ({"attn": torch.ones(2, 2)}, {"mel": torch.zeros(1)})
    code2wav = make_bare_code2wav(
        reserved_by_request={"req-1": "voice-a"},
        reservations={"voice-a": 1},
        open_stream_effect=base_pair,
    )
    scheduler = SpeechVocoderScheduler(
        code2wav, None, max_batch_size=2, abort_callback=code2wav.release_reference
    )
    entered_clone = threading.Event()
    release_clone = threading.Event()
    real_clone = c2w_mod.clone_stream_caches

    def blocking_clone(caches: StreamCaches) -> StreamCaches:
        entered_clone.set()
        assert release_clone.wait(timeout=5)
        return real_clone(caches)

    monkeypatch.setattr(c2w_mod, "clone_stream_caches", blocking_clone)
    opened: list[StreamCaches] = []
    worker = threading.Thread(
        target=lambda: opened.append(
            code2wav.open_stream_caches(
                "req-1",
                Mock(spec=SpeakerPrompt),
                should_publish=lambda: "req-1" not in scheduler.aborted_request_ids,
                publish_lock=scheduler.abort_lock,
            )
        ),
        daemon=True,
    )
    try:
        worker.start()
        assert entered_clone.wait(timeout=5)
        # Unrelated request abort must record its marker and return immediately while cloning is blocked.
        abort_done = threading.Event()
        abort_thread = threading.Thread(
            target=lambda: (scheduler.abort("other-req"), abort_done.set()),
            daemon=True,
        )
        abort_thread.start()
        assert abort_done.wait(timeout=1.0)
        assert scheduler.is_aborted("other-req")
        abort_thread.join(timeout=2)
    finally:
        release_clone.set()
        worker.join(timeout=5)
    assert len(opened) == 1
    assert "voice-a" in code2wav.stream_base_caches


def test_serving_loop_bounds_canceled_stream_chunks_after_pre_drain_spends_budget() -> (
    None
):
    """Through start(), 256 canceled buffered + 1 live chunk + 1024 canceled chunks skips <= 256 before first audio."""
    import sglang_omni.models.minicpm_o.streaming_vocoder as sv_mod

    scheduler = make_scheduler()
    scheduler.handle_streaming_new_request("live-audio", payload(None, "live-audio"))
    scheduler.handle_stream_chunk("live-audio", codes(28, 0))
    scheduler.handle_streaming_new_request("other-live", payload(None, "other-live"))
    assert scheduler.has_ready_work() is True

    prefix_canceled = sv_mod.MAX_INTAKE_MESSAGES_PER_TURN
    suffix_canceled = sv_mod.MAX_INTAKE_MESSAGES_PER_TURN * 4
    for idx in range(prefix_canceled):
        req_id = f"chk-pre-{idx}"
        scheduler.record_aborted_request_id(req_id)
        scheduler.queued_offline_messages.append(
            IncomingMessage(
                req_id,
                "new_request",
                StagePayload(
                    request_id=req_id,
                    request=OmniRequest(inputs="hi", params={"stream": False}),
                    data={},
                ),
            )
        )
    scheduler.queued_offline_messages.append(
        IncomingMessage("other-live", "stream_chunk", codes(1, 0))
    )
    for idx in range(suffix_canceled):
        req_id = f"chk-post-{idx}"
        scheduler.record_aborted_request_id(req_id)
        scheduler.queued_offline_messages.append(
            IncomingMessage(req_id, "stream_chunk", codes(1, idx))
        )

    canceled_remaining_at_first_decode: list[int] = []
    real_decode = scheduler.decode_windows

    def spy_decode(
        participants: list[tuple[str, object]], *, final: bool
    ) -> dict[str, torch.Tensor]:
        if not canceled_remaining_at_first_decode:
            canceled_remaining_at_first_decode.append(
                sum(
                    1
                    for msg in scheduler.queued_offline_messages
                    if msg.request_id.startswith("chk-p")
                )
            )
        else:
            pass
        return real_decode(participants, final=final)

    scheduler.decode_windows = spy_decode
    with running_scheduler(scheduler):
        emitted = scheduler.outbox.get(timeout=5)
    assert emitted.request_id == "live-audio" and emitted.type == "stream"
    skipped = (prefix_canceled + suffix_canceled) - canceled_remaining_at_first_decode[
        0
    ]
    assert skipped <= sv_mod.MAX_INTAKE_MESSAGES_PER_TURN


def test_handle_stream_done_ignores_aborted_request_without_recreating_pending_done() -> (
    None
):
    """Late EOS after abort must not re-add the canceled request id to pending_done."""
    scheduler = make_scheduler()
    scheduler.abort("aborted-before-eos")
    scheduler.handle_stream_done("aborted-before-eos")
    assert "aborted-before-eos" not in scheduler.pending_done
    assert "aborted-before-eos" not in scheduler.stream_states
