# SPDX-License-Identifier: Apache-2.0
"""POST /v1/audio/transcriptions, the JSON and event-stream API every native ASR server shares."""

from __future__ import annotations

import json
import math
import socket
from pathlib import Path

import pytest
from native_server import (
    SupervisedServer,
    float_wav,
    multipart_form,
    silent_wav,
    sse_payloads,
)

FRAME_COUNT = 1600
SEGMENT = {"start": 0.5, "end": 1.5, "speaker": "S01", "text": str(FRAME_COUNT)}


def test_a_request_returns_the_transcript_as_json(asr_server: SupervisedServer) -> None:
    response = asr_server.post_form({}, silent_wav(FRAME_COUNT))
    assert response.status == 200
    assert response.headers["Content-Type"] == "application/json"
    assert response.json() == {"text": str(FRAME_COUNT)}


def test_a_streamed_request_ends_with_its_metadata_and_done(
    asr_server: SupervisedServer,
) -> None:
    response = asr_server.post_form(
        {
            "stream": "true",
            "include_generation_metadata": "true",
            "language": "English",
            "max_new_tokens": "7",
        },
        silent_wav(FRAME_COUNT),
    )
    assert response.status == 200
    assert response.headers["Content-Type"] == "text/event-stream"
    payloads = sse_payloads(response.body)
    assert payloads[-1] == "[DONE]"
    assert [json.loads(payload) for payload in payloads[:-1]] == [
        {
            "type": "transcript.text.done",
            "text": str(FRAME_COUNT),
            "generation_metadata": {
                "generated_token_count": 7,
                "language": "English",
                "finish_reason": "stop",
            },
        }
    ]


def test_a_float_wav_with_full_scale_samples_is_accepted(
    asr_server: SupervisedServer,
) -> None:
    response = asr_server.post_form({}, float_wav([0.25, -1.0, 1.0] * 500))
    assert response.status == 200
    assert response.json() == {"text": "1500"}


@pytest.mark.parametrize("include_metadata", [False, True])
def test_draft_statistics_are_reported_only_with_generation_metadata(
    asr_server: SupervisedServer, include_metadata: bool
) -> None:
    """Draft counters must survive SSE serialization only when metadata is requested."""
    response = asr_server.post_form(
        {
            "outcome": "draft",
            "stream": "true",
            "include_generation_metadata": str(include_metadata).lower(),
        },
        silent_wav(FRAME_COUNT),
    )
    assert response.status == 200
    payloads = sse_payloads(response.body)
    assert payloads[-1] == "[DONE]"
    done = json.loads(payloads[0])
    if include_metadata:
        assert done["generation_metadata"] == {
            "generated_token_count": 0,
            "language": None,
            "finish_reason": "stop",
            "verify_round_count": 2,
            "proposed_draft_token_count": 7,
            "accepted_draft_token_count": 3,
        }
    else:
        assert "generation_metadata" not in done


@pytest.mark.parametrize("stream", [False, True])
def test_speaker_segments_come_with_the_text(
    asr_server: SupervisedServer, stream: bool
) -> None:
    response = asr_server.post_form(
        {"outcome": "segments", "stream": str(stream).lower()}, silent_wav(FRAME_COUNT)
    )
    assert response.status == 200
    if stream:
        done = json.loads(sse_payloads(response.body)[0])
        assert done["segments"] == [SEGMENT]
    else:
        assert response.json() == {"text": str(FRAME_COUNT), "segments": [SEGMENT]}


def test_a_client_that_waits_for_100_continue_gets_it_before_its_body(
    asr_server: SupervisedServer,
) -> None:
    boundary, body = multipart_form({}, silent_wav(FRAME_COUNT))
    statuses = asr_server.post_after_continue(
        "/v1/audio/transcriptions", f"multipart/form-data; boundary={boundary}", body
    )
    assert statuses == [100, 200]


@pytest.mark.parametrize(
    ("fields", "wav", "detail"),
    [
        ({}, None, "file is required"),
        ({"file": "audio.wav"}, None, "file is required"),
        ({}, b"not a wav file", "audio must be a RIFF/WAVE file"),
        ({}, silent_wav(FRAME_COUNT, sample_rate=8000), "audio must be 16 kHz mono"),
        ({}, silent_wav(FRAME_COUNT, channel_count=2), "audio must be 16 kHz mono"),
        ({}, float_wav([0.0, math.nan, 0.0]), "audio must be finite"),
        ({}, float_wav([0.0, math.inf, 0.0]), "audio must be finite"),
        ({"include_generation_metadata": "true"}, silent_wav(FRAME_COUNT), "include_generation_metadata requires stream=true"),
        ({"max_new_tokens": "ten"}, silent_wav(FRAME_COUNT), "max_new_tokens must be an integer"),
    ],
)  # fmt: skip
def test_invalid_requests_get_400(
    asr_server: SupervisedServer,
    fields: dict[str, str],
    wav: bytes | None,
    detail: str,
) -> None:
    response = asr_server.post_form(fields, wav)
    assert response.status == 400
    assert detail in response.json()["detail"]


@pytest.mark.parametrize("stream", [False, True])
def test_a_failed_transcription_is_reported(
    asr_server: SupervisedServer, stream: bool
) -> None:
    response = asr_server.post_form(
        {"outcome": "fail", "stream": str(stream).lower()}, silent_wav(FRAME_COUNT)
    )
    if stream:
        assert response.status == 200
        payloads = sse_payloads(response.body)
        assert json.loads(payloads[0])["error"]["code"] == "transcription_failed"
        assert payloads[1:] == ["[DONE]"]
    else:
        assert response.status == 500
        assert response.json() == {"detail": "Transcription failed."}


def test_a_disconnected_stream_cancels_its_transcription(
    asr_server: SupervisedServer,
) -> None:
    """A client that leaves a streamed request must not hold the worker."""
    boundary, body = multipart_form(
        {"outcome": "block", "stream": "true"}, silent_wav(FRAME_COUNT)
    )
    client = asr_server.open_request(
        "/v1/audio/transcriptions", f"multipart/form-data; boundary={boundary}", body
    )
    asr_server.wait_for_request_states({"running": 1})
    queued = asr_server.open_request(
        "/v1/audio/transcriptions", f"multipart/form-data; boundary={boundary}", body
    )
    asr_server.wait_for_request_states({"running": 1, "queued": 1})
    client.close()
    queued.close()
    asr_server.wait_for_request_states({})
    assert asr_server.post_form({}, silent_wav(FRAME_COUNT)).status == 200


def test_a_disconnected_request_cancels_its_transcription(
    asr_server: SupervisedServer,
) -> None:
    """A client that leaves a non-streamed request must not hold the worker."""
    boundary, body = multipart_form({"outcome": "block"}, silent_wav(FRAME_COUNT))
    client = asr_server.open_request(
        "/v1/audio/transcriptions", f"multipart/form-data; boundary={boundary}", body
    )
    asr_server.wait_for_request_states({"running": 1})
    queued = asr_server.open_request(
        "/v1/audio/transcriptions", f"multipart/form-data; boundary={boundary}", body
    )
    asr_server.wait_for_request_states({"running": 1, "queued": 1})
    # The queued client leaves while the first still holds the worker.
    queued.shutdown(socket.SHUT_WR)
    assert queued.recv(65536) == b""
    queued.close()
    client.close()
    asr_server.wait_for_request_states({})
    assert asr_server.post_form({}, silent_wav(FRAME_COUNT)).status == 200


def test_a_half_closed_request_counts_as_gone(asr_server: SupervisedServer) -> None:
    """A client that shuts down its sending side is cancelled and sent nothing,
    as on /v1/audio/speech."""
    boundary, body = multipart_form({"outcome": "block"}, silent_wav(FRAME_COUNT))
    client = asr_server.open_request(
        "/v1/audio/transcriptions", f"multipart/form-data; boundary={boundary}", body
    )
    asr_server.wait_for_request_states({"running": 1})
    client.shutdown(socket.SHUT_WR)
    assert client.recv(65536) == b""
    client.close()
    asr_server.wait_for_request_states({})


def test_shutdown_cancels_a_running_transcription(
    stub_server_binary: Path, model_directory: Path
) -> None:
    server = SupervisedServer(stub_server_binary, "stub_asr", model_directory)
    boundary, body = multipart_form({"outcome": "block"}, silent_wav(FRAME_COUNT))
    client = server.open_request(
        "/v1/audio/transcriptions", f"multipart/form-data; boundary={boundary}", body
    )
    server.wait_for_request_states({"running": 1})
    server.send_line('{"command": "shutdown"}')
    assert server.read_event() == {"event": "stopped"}
    assert server.wait() == 0
    client.close()
