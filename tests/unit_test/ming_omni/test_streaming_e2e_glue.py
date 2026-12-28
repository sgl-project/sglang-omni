# SPDX-License-Identifier: Apache-2.0
"""Glue tests for streaming TTS: thinker emits + client merges."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from sglang_omni.client.client import Client
from sglang_omni.client.types import GenerateChunk
from sglang_omni.models.ming_omni.bootstrap import (
    make_combined_stream_output_builder,
    make_text_stream_output_builder,
    make_thinker_stream_output_builder,
)
from sglang_omni.models.ming_omni.components.streaming_segmenter import (
    MingStreamingSegmenterScheduler,
)
from sglang_omni.models.ming_omni.components.streaming_talker import (
    MingStreamingTalkerScheduler,
)
from sglang_omni.models.ming_omni.components.streaming_text import text_to_uint8_tensor
from sglang_omni.pipeline.stage.stream_queue import StreamItem
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.scheduling.message import IncomingMessage
from tests.unit_test.fixtures.pipeline_fakes import make_stage_payload

SpeechScheduler = MingStreamingSegmenterScheduler | MingStreamingTalkerScheduler


class FakeTokenizer:
    def __init__(self) -> None:
        self.vocab = {
            5: "Hello",
            6: " world",
            7: ".",
            8: " Tail",
        }

    def decode(self, ids, skip_special_tokens=True):
        return "".join(self.vocab.get(int(i), "") for i in ids)


def make_req():
    return SimpleNamespace(
        _ming_stream_token_ids=None,
        _ming_stream_emitted_text="",
    )


def make_req_data(req, *, stream=True, output_modalities=None):
    metadata = {}
    if output_modalities is not None:
        metadata["output_modalities"] = output_modalities
    request = OmniRequest(
        inputs={"text": "hi"},
        params={"stream": stream},
        metadata=metadata,
    )
    return SimpleNamespace(
        req=req,
        stage_payload=StagePayload(request_id="req", request=request, data={}),
    )


def make_req_output(token_id):
    return SimpleNamespace(data=token_id)


def test_streaming_tts_combined_builder_sends_token_to_decode_and_text_to_segmenter():
    builder = make_combined_stream_output_builder(
        make_text_stream_output_builder(),
        make_thinker_stream_output_builder(
            tokenizer=FakeTokenizer(),
            eos_token_id=None,
        ),
    )
    req = make_req()
    req_data = make_req_data(
        req,
        stream=True,
        output_modalities=["text", "audio"],
    )

    msgs = builder("req-5", req_data, make_req_output(5))

    assert [msg.target for msg in msgs] == ["decode", "segmenter"]
    assert int(msgs[0].data.item()) == 5
    assert msgs[0].metadata == {"token_id": 5}
    assert bytes(msgs[1].data.tolist()).decode("utf-8") == "Hello"
    assert msgs[1].metadata["token_id"] == 5
    assert msgs[1].metadata["text_len"] == len("Hello".encode("utf-8"))


def test_streaming_tts_combined_builder_keeps_audio_only_off_decode():
    builder = make_combined_stream_output_builder(
        make_text_stream_output_builder(),
        make_thinker_stream_output_builder(
            tokenizer=FakeTokenizer(),
            eos_token_id=None,
        ),
    )
    req = make_req()
    req_data = make_req_data(
        req,
        stream=True,
        output_modalities=["audio"],
    )

    msgs = builder("req-6", req_data, make_req_output(5))

    assert [msg.target for msg in msgs] == ["segmenter"]
    assert bytes(msgs[0].data.tolist()).decode("utf-8") == "Hello"


def test_thinker_stream_builder_buffers_incomplete_utf8():
    # Tokenizer that produces an incomplete UTF-8 sequence on first call.
    class IncompleteThenComplete:
        calls = 0

        def decode(self, ids, skip_special_tokens=True):
            type(self).calls += 1
            return "Hello\ufffd" if type(self).calls == 1 else "Hello\u4e16"

    builder = make_thinker_stream_output_builder(
        tokenizer=IncompleteThenComplete(),
        eos_token_id=None,
    )
    req = make_req()
    req_data = make_req_data(req)
    # First token: incomplete -> no emit.
    msgs1 = builder("req-3", req_data, make_req_output(5))
    assert msgs1 == []
    # Second token: completes UTF-8 -> emit one segmenter message with full delta.
    msgs2 = builder("req-3", req_data, make_req_output(6))
    assert len(msgs2) == 1
    assert msgs2[0].target == "segmenter"


def test_thinker_stream_builder_streams_text_after_a_literal_replacement_character():
    tokenizer = FakeTokenizer()
    tokenizer.vocab[9] = " �"
    builder = make_thinker_stream_output_builder(
        tokenizer=tokenizer,
        eos_token_id=None,
    )
    req_data = make_req_data(make_req())

    deltas = [
        bytes(message.data.tolist()).decode("utf-8")
        for token_id in (5, 9, 6, 8)
        for message in builder("req-6", req_data, make_req_output(token_id))
    ]

    assert "".join(deltas) == "Hello � world Tail"


@pytest.mark.parametrize(
    "scheduler_type", [MingStreamingSegmenterScheduler, MingStreamingTalkerScheduler]
)
def test_empty_stream_finishes_when_payload_follows_done(
    scheduler_type: type[SpeechScheduler],
) -> None:
    """An empty speech stream hung when completion arrived before the payload."""
    scheduler = scheduler_type()
    request_id = "empty"
    completion = IncomingMessage(request_id=request_id, type="stream_done")
    scheduler.handle_message(completion)
    assert scheduler.outbox.empty()
    payload = make_stage_payload(request_id=request_id)
    scheduler.handle_message(
        IncomingMessage(request_id=request_id, type="new_request", data=payload)
    )

    result = scheduler.outbox.get_nowait()
    assert result.type == "result"
    assert result.data.data["segment_count"] == 0
    assert not result.data.data["aborted"]
    assert scheduler.outbox.empty()
    assert request_id not in scheduler.states


@pytest.mark.parametrize(
    "scheduler_type", [MingStreamingSegmenterScheduler, MingStreamingTalkerScheduler]
)
@pytest.mark.parametrize("queued", [False, True])
def test_aborted_empty_stream_does_not_complete_the_next_request(
    scheduler_type: type[SpeechScheduler], queued: bool
) -> None:
    """An aborted completion must not carry over when a request ID is reused."""
    scheduler = scheduler_type()
    request_id = "reused"
    completion = IncomingMessage(request_id=request_id, type="stream_done")
    if queued:
        scheduler.running = True
        scheduler.inbox.put(completion)
    else:
        scheduler.handle_message(completion)
    scheduler.abort(request_id)
    while not scheduler.inbox.empty():
        scheduler.handle_message(scheduler.inbox.get_nowait())
    payload = make_stage_payload(request_id=request_id)
    scheduler.handle_message(
        IncomingMessage(request_id=request_id, type="new_request", data=payload)
    )
    assert scheduler.outbox.empty()
    scheduler.handle_message(completion)
    assert not scheduler.outbox.get_nowait().data.data["aborted"]


def test_abort_discards_queued_completion_after_a_text_chunk() -> None:
    """A queued completion could resurrect a cancelled segmenter's partial text."""
    scheduler = MingStreamingSegmenterScheduler()
    scheduler.running = True
    request_id = "partial"
    chunk = StreamItem(0, text_to_uint8_tensor("hello"), "thinker")
    scheduler.handle_message(
        IncomingMessage(request_id=request_id, type="stream_chunk", data=chunk)
    )
    scheduler.inbox.put(IncomingMessage(request_id=request_id, type="stream_done"))
    scheduler.abort(request_id)
    while not scheduler.inbox.empty():
        scheduler.handle_message(scheduler.inbox.get_nowait())
    assert scheduler.outbox.empty()
    assert request_id not in scheduler.states


def test_client_result_builder_merges_decode_with_talker_stream():
    audio_bytes = (0).to_bytes(4, "little") * 8  # 8 float32 zero samples
    merged = {
        "decode": {"text": "Hello world.", "modality": "text"},
        "talker_stream": {
            "modality": "audio",
            "audio_waveform": audio_bytes,
            "audio_waveform_dtype": "float32",
            "audio_waveform_shape": [8],
            "sample_rate": 44100,
        },
    }
    chunk: GenerateChunk = Client.default_result_builder("req-x", merged)
    assert chunk.text == "Hello world."
    assert chunk.modality == "audio"
    assert isinstance(chunk.audio_data, np.ndarray)
    assert int(chunk.audio_data.shape[0]) == 8
    assert chunk.sample_rate == 44100
