# SPDX-License-Identifier: Apache-2.0
"""HTTP and realtime tests for the native Cohere Transcribe 2 server."""

from __future__ import annotations

import base64
import difflib
import json
import time
from collections.abc import Iterator

import pytest
from test_model_servers import (
    ModelServer,
    check_disconnect_stops_the_decode,
    realtime_events,
)
from test_server_api import DATA_ROOT, RUNTIME_BIN, clip, long_wav, pcm16, sse_events
from websockets.sync.client import connect

pytestmark = pytest.mark.skipif(
    not RUNTIME_BIN or not DATA_ROOT, reason="set NATIVE_RUNTIME_BIN and CI_DATA_ROOT"
)
COHERE2_REPO = "CohereLabs/cohere-transcribe-2.0"


@pytest.fixture(scope="module")
def cohere2_server() -> Iterator[ModelServer]:
    running = ModelServer(
        "cohere2_transcribe_server", "cohere_transcribe_2", COHERE2_REPO
    )
    try:
        yield running
    finally:
        running.stop()


def pcm16_of(wav: bytes) -> bytes:
    """The PCM16 samples after a 44-byte WAV header."""
    return wav[44:]


def test_cohere2_final_request_streams_text_and_generation_metadata(
    cohere2_server: ModelServer,
) -> None:
    assert cohere2_server.ready["model_name"].startswith("voxt-cohere_transcribe_2-")
    status, body = cohere2_server.post_form(
        {
            "stream": "true",
            "language": "zh",
            "max_new_tokens": "1024",
            "temperature": "0.0",
            "include_generation_metadata": "true",
            # Fields of other servers' requests are accepted and ignored.
            "stop_at_end_of_text": "true",
            "preview": "true",
        },
        clip("0152_zh_short"),
    )
    assert status == 200
    events = sse_events(body)
    assert events[-1] == "[DONE]"
    assert events[0]["type"] == "transcript.text.done"
    assert events[0]["text"].strip()
    assert events[0]["generation_metadata"]["language"] == "zh"
    assert events[0]["generation_metadata"]["finish_reason"] == "stop"


def test_cohere2_detects_the_language_without_a_hint(
    cohere2_server: ModelServer,
) -> None:
    status, body = cohere2_server.post_form(
        {"stream": "true", "include_generation_metadata": "true"},
        clip("0006_en_short"),
    )
    assert status == 200
    done = sse_events(body)[0]
    assert done["text"].strip()
    # The model's detection is not reported.
    assert done["generation_metadata"]["language"] is None


def test_cohere2_cuts_long_audio_at_its_quietest_points(
    cohere2_server: ModelServer,
) -> None:
    fields = {
        "language": "en",
        "stream": "true",
        "include_generation_metadata": "true",
    }
    status, body = cohere2_server.post_form(fields, clip("0344_en_long"))
    assert status == 200
    whole = sse_events(body)[0]["text"].split()
    status, body = cohere2_server.post_form(
        {**fields, "chunk_duration": "10"}, clip("0344_en_long")
    )
    assert status == 200
    done = sse_events(body)[0]
    chunk_texts = done["generation_metadata"]["window_texts"]
    # At least a minute of speech in chunks of at most 10 s.
    assert len(chunk_texts) >= 6
    assert all(text.strip() for text in chunk_texts)
    # English chunks are joined with a space, not a line break.
    assert done["text"] == " ".join(chunk_texts)
    # Cuts at quiet points keep the words 35 s chunks give.
    matcher = difflib.SequenceMatcher(None, whole, done["text"].split())
    assert matcher.ratio() > 0.8


@pytest.mark.parametrize(
    ("field", "value"),
    [("transcript_mode", "literal"), ("temperature", "nan"), ("chunk_duration", "1")],
)
def test_cohere2_rejects_a_bad_field(
    cohere2_server: ModelServer, field: str, value: str
) -> None:
    status, body = cohere2_server.post_form({field: value}, clip("0006_en_short"))
    assert status == 400
    assert field in json.loads(body)["detail"]


def test_cohere2_disconnected_stream_stops_its_decode(
    cohere2_server: ModelServer,
) -> None:
    check_disconnect_stops_the_decode(cohere2_server, long_wav(900))


def test_cohere2_realtime_finalizes_segments_and_completes(
    cohere2_server: ModelServer,
) -> None:
    # 40 s: one segment cut at a quiet point before the 30 s limit, then the rest
    # at the commit.
    events = realtime_events(cohere2_server, pcm16_of(long_wav(40)), {"language": "en"})
    finals = [
        event
        for event in events
        if event["type"] == "transcription.segment" and event["is_final"]
    ]
    assert len(finals) == 2
    assert [event["segment_id"] for event in finals] == [0, 1]
    assert all(event["text"] for event in finals)
    assert events[-1]["text"] == " ".join(event["text"] for event in finals)


def test_cohere2_realtime_previews_the_open_segment(
    cohere2_server: ModelServer,
) -> None:
    pcm = pcm16("0006_en_short")
    with connect(f"ws://127.0.0.1:{cohere2_server.port}/v1/realtime") as socket:
        socket.send(
            json.dumps(
                {
                    "type": "session.update",
                    "session": {"turn_detection": None},
                }
            )
        )
        assert json.loads(socket.recv())["type"] == "transcription_session.updated"
        for start in range(0, len(pcm), 3200):
            socket.send(
                json.dumps(
                    {
                        "type": "input_audio_buffer.append",
                        "audio": base64.b64encode(pcm[start : start + 3200]).decode(),
                    }
                )
            )
            # Real time: a preview is due each second of audio.
            time.sleep(0.1)
        socket.send(json.dumps({"type": "transcription.done"}))
        events = []
        while not events or events[-1]["type"] != "transcription.completed":
            events.append(json.loads(socket.recv()))
    previews = [
        event
        for event in events
        if event["type"] == "transcription.segment" and not event["is_final"]
    ]
    assert len(previews) >= 2
    assert all(event["segment_id"] == 0 for event in previews)
    assert events[-1]["text"].strip()


def test_cohere2_realtime_rejects_an_unknown_transcript_mode(
    cohere2_server: ModelServer,
) -> None:
    with connect(f"ws://127.0.0.1:{cohere2_server.port}/v1/realtime") as socket:
        socket.send(
            json.dumps(
                {
                    "type": "session.update",
                    "session": {"turn_detection": None, "transcript_mode": "x"},
                }
            )
        )
        event = json.loads(socket.recv())
    assert event["type"] == "error"
    assert event["error"]["code"] == "invalid_transcript_mode"


@pytest.mark.parametrize(
    "fields",
    [{"chunk_duration": "36"}, {"language": "xx"}],
    ids=["long-chunk", "language"],
)
def test_invalid_request_before_decode(
    cohere2_server: ModelServer, fields: dict[str, str]
) -> None:
    status, body = cohere2_server.post_form(fields, clip("0006_en_short"))
    assert status == 400
    assert next(iter(fields)) in json.loads(body)["detail"]


def test_budget_can_end_inside_a_byte_sequence(cohere2_server: ModelServer) -> None:
    for budget in range(1, 5):
        status, body = cohere2_server.post_form(
            {
                "language": "zh",
                "stream": "true",
                "include_generation_metadata": "true",
                "max_new_tokens": str(budget),
            },
            clip("0152_zh_short"),
        )
        assert status == 200
        done = sse_events(body)[0]
        assert isinstance(done["text"], str)
        assert done["generation_metadata"]["finish_reason"] == "length"
