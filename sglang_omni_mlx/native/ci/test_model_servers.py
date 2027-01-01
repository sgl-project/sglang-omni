# SPDX-License-Identifier: Apache-2.0
"""API tests for the native model servers beside qwen3_asr_server, run against
the real models.

    NATIVE_RUNTIME_BIN=<dir with the servers> CI_DATA_ROOT=<provisioned root> \
        python -m pytest sglang_omni_mlx/native/ci/test_model_servers.py
"""

from __future__ import annotations

import base64
import http.client
import io
import json
import socket
import struct
import subprocess
import time
import uuid
import wave
import zipfile
from collections.abc import Iterator
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import pytest
from test_server_api import (
    DATA_ROOT,
    RUNTIME_BIN,
    Server,
    assert_transcription_response_formats,
    clip,
    long_wav,
    pcm16,
    sse_events,
    wav_bytes,
)
from websockets.exceptions import InvalidHandshake
from websockets.sync.client import connect

pytestmark = pytest.mark.skipif(
    not RUNTIME_BIN or not DATA_ROOT, reason="set NATIVE_RUNTIME_BIN and CI_DATA_ROOT"
)
WHISPER_REPO = "mlx-community/whisper-large-v3-turbo"
WHISPER_LARGE_V3_REPO = "mlx-community/whisper-large-v3-mlx"
WHISPER_DRAFT_REPO = "wilsonzheng0327/Whisper-large-v3-distil-draft"
WHISPER_SMALL_REPO = "mlx-community/whisper-small-mlx"
COHERE_REPO = "beshkenadze/cohere-transcribe-03-2026-mlx-fp16"
VAD_REPO = "mlx-community/silero-vad-v6"
# Voxt's settings for cutting long audio at speech.
VAD_FIELDS = {
    "vad_threshold": "0.5",
    "vad_min_speech_ms": "220",
    "vad_min_silence_ms": "420",
    "vad_speech_pad_ms": "180",
    "vad_merge_gap_seconds": "1.0",
    "vad_max_chunk_seconds": "24.0",
}
MOSS_REPO = "OpenMOSS-Team/MOSS-Transcribe-Diarize"
MOSS_DRAFT_REPO = "wilsonzheng0327/MOSS-Transcribe-Diarize-dflash"
NEMOTRON_REPO = "mlx-community/nemotron-3.5-asr-streaming-0.6b-8bit"
SENSEVOICE_REPO = "mlx-community/SenseVoiceSmall"
FUNASR_REPO = "FunAudioLLM/Fun-ASR-Nano-2512-hf"
FUNASR_DRAFT_REPO = "wilsonzheng0327/Fun-ASR-Nano-dflash"
# Voxt's SenseVoice settings for long audio: speech runs cut into overlapping chunks.
SENSEVOICE_VAD_FIELDS = {
    "vad_threshold": "0.5",
    "vad_min_speech_ms": "220",
    "vad_min_silence_ms": "420",
    "vad_speech_pad_ms": "180",
    "vad_max_chunk_seconds": "24.0",
    "vad_chunk_overlap_seconds": "0.35",
}


class ModelServer(Server):
    """Another model's server binary, started and spoken to as qwen3_asr_server is."""

    def __init__(
        self, binary: str, model_kind: str, repo: str, flags: tuple[str, ...] = ()
    ) -> None:
        super().__init__(
            binary,
            model_kind,
            Path(DATA_ROOT) / "models" / repo.replace("/", "_"),
            flags,
        )


@pytest.fixture(scope="module")
def whisper_server() -> Iterator[ModelServer]:
    running = ModelServer("whisper_server", "whisper", WHISPER_REPO)
    yield running
    running.stop()


def test_whisper_ready_event_names_a_loopback_endpoint(
    whisper_server: ModelServer,
) -> None:
    assert whisper_server.ready["event"] == "ready"
    assert whisper_server.ready["host"] == "127.0.0.1"
    assert whisper_server.ready["server_pid"] == whisper_server.process.pid
    assert whisper_server.ready["model_name"].startswith("voxt-whisper-")
    status, body = whisper_server.request("GET", "/health")
    assert (status, json.loads(body)) == (
        200,
        {"status": "healthy", "running": True, "request_states": {}},
    )


def test_whisper_final_request_streams_text_and_generation_metadata(
    whisper_server: ModelServer,
) -> None:
    status, body = whisper_server.post_form(
        {
            "stream": "true",
            "language": "en",
            "max_new_tokens": "1024",
            "temperature": "0.0",
            "include_generation_metadata": "true",
        },
        clip("0006_en_short"),
    )
    assert status == 200
    assert sse_events(body) == [
        {
            "type": "transcript.text.done",
            "text": "Surely you are not thinking of going off there.",
            "generation_metadata": {
                "generated_token_count": 10,
                "language": "en",
                "finish_reason": "stop",
            },
        },
        "[DONE]",
    ]


def test_whisper_plain_request_returns_json_text(whisper_server: ModelServer) -> None:
    status, body = whisper_server.post_form({"language": "zh"}, clip("0152_zh_short"))
    assert (status, json.loads(body)) == (
        200,
        {"text": "互联网结合了大众传播和人际传播的要素"},
    )


def test_whisper_transcription_response_formats(whisper_server: ModelServer) -> None:
    assert_transcription_response_formats(whisper_server)


@pytest.mark.parametrize("repo", [WHISPER_LARGE_V3_REPO, WHISPER_SMALL_REPO])
def test_whisper_fp16_variant_server_transcribes(repo: str) -> None:
    server = ModelServer("whisper_server", "whisper", repo)
    try:
        status, body = server.post_form(
            {"language": "en", "max_new_tokens": "128"}, clip("0006_en_short")
        )
        assert status == 200
        assert json.loads(body)["text"].strip()
    finally:
        server.stop()


def test_whisper_uses_the_published_distil_draft() -> None:
    draft = Path(DATA_ROOT) / "models" / WHISPER_DRAFT_REPO.replace("/", "_")
    server = ModelServer(
        "whisper_server",
        "whisper",
        WHISPER_LARGE_V3_REPO,
        ("--draft-model-path", str(draft)),
    )
    try:
        status, body = server.post_form(
            {
                "stream": "true",
                "language": "en",
                "include_generation_metadata": "true",
            },
            clip("0006_en_short"),
        )
        assert status == 200
        result, end = sse_events(body)
        assert end == "[DONE]"
        assert result["text"].strip()
        assert result["generation_metadata"]["accepted_draft_token_count"] > 0
    finally:
        server.stop()


def corrupt_npz(path: Path, field: str) -> None:
    """A stored one-member archive whose directory lies about a size."""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as archive:
        archive.writestr("w.npy", b"\0" * 64)
    data = bytearray(path.read_bytes())
    end = len(data) - 22
    directory = struct.unpack_from("<I", data, end + 16)[0]
    if field == "directory_offset":
        struct.pack_into("<I", data, end + 16, len(data))
    else:
        struct.pack_into("<H", data, directory + 28, 0xFFFF)
    path.write_bytes(bytes(data))


@pytest.mark.parametrize("field", ["directory_offset", "name_length"])
def test_whisper_corrupt_npz_fails_to_start(tmp_path: Path, field: str) -> None:
    source = Path(DATA_ROOT) / "models" / WHISPER_LARGE_V3_REPO.replace("/", "_")
    for item in source.iterdir():
        if item.name != "weights.npz":
            (tmp_path / item.name).symlink_to(item)
    corrupt_npz(tmp_path / "weights.npz", field)
    server = Server("whisper_server", "whisper", tmp_path)
    assert server.ready["event"] == "failed"
    assert "corrupt" in server.ready["reason"]
    assert server.process.wait(timeout=30) != 0


@pytest.mark.parametrize(
    ("fields", "wav"),
    [
        ({}, None),
        ({}, b"not audio"),
        ({"include_generation_metadata": "true"}, "wav"),
        ({"max_new_tokens": "many"}, "wav"),
        ({"temperature": "warm"}, "wav"),
        ({"temperature": "nan"}, "wav"),
        ({"temperature": "inf"}, "wav"),
        ({"temperature": "-1"}, "wav"),
        ({"max_new_tokens": "-1"}, "wav"),
    ],
)
def test_whisper_invalid_requests_are_rejected(
    whisper_server: ModelServer, fields: dict[str, str], wav: bytes | str | None
) -> None:
    status, body = whisper_server.post_form(
        fields, clip("0006_en_short") if wav == "wav" else wav
    )
    assert status == 400
    assert "detail" in json.loads(body)


def test_whisper_bad_number_error_names_its_field(whisper_server: ModelServer) -> None:
    status, body = whisper_server.post_form(
        {"max_new_tokens": "many"}, clip("0006_en_short")
    )
    assert status == 400
    assert "max_new_tokens" in json.loads(body)["detail"]


def test_whisper_language_with_a_truncated_utf8_sequence_is_unknown(
    whisper_server: ModelServer,
) -> None:
    boundary = uuid.uuid4().hex
    body = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="language"\r\n\r\n'.encode()
        + b"en\xf0\r\n"
        + f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n\r\n'.encode()
        + clip("0006_en_short")
        + f"\r\n--{boundary}--\r\n".encode()
    )
    status, response = whisper_server.request(
        "POST",
        "/v1/audio/transcriptions",
        body,
        {"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    # Note (khazic): an unknown language sends no language token, as Swift does; the
    # truncated sequence must not be read past.
    assert status == 200
    assert "text" in json.loads(response)
    assert whisper_server.request("GET", "/health")[0] == 200


def test_whisper_disconnected_stream_stops_its_decode(
    whisper_server: ModelServer,
) -> None:
    boundary = uuid.uuid4().hex
    body = (
        (
            f'--{boundary}\r\nContent-Disposition: form-data; name="stream"\r\n\r\ntrue\r\n'
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n\r\n'
        ).encode()
        + long_wav(600)
        + f"\r\n--{boundary}--\r\n".encode()
    )
    connection = http.client.HTTPConnection(
        "127.0.0.1", whisper_server.port, timeout=30
    )
    connection.request(
        "POST",
        "/v1/audio/transcriptions",
        body,
        {"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    response = connection.getresponse()
    assert response.status == 200
    time.sleep(2.0)
    assert json.loads(whisper_server.request("GET", "/health")[1])[
        "request_states"
    ] == {"running": 1}
    closed_at = time.monotonic()
    # Note (khazic): http.client keeps the socket open while the response object is.
    response.close()
    connection.close()
    while (
        json.loads(whisper_server.request("GET", "/health")[1])["request_states"] != {}
    ):
        assert (
            time.monotonic() - closed_at < 2.0
        ), "the decode kept running after its client left"
        time.sleep(0.05)


def test_whisper_serves_no_realtime_api(whisper_server: ModelServer) -> None:
    with pytest.raises(InvalidHandshake):
        connect(f"ws://127.0.0.1:{whisper_server.port}/v1/realtime")


def test_whisper_shutdown_reports_stopped() -> None:
    running = ModelServer("whisper_server", "whisper", WHISPER_REPO)
    running.process.stdin.write('{"command": "shutdown"}\n')
    running.process.stdin.flush()
    assert json.loads(running.process.stdout.readline()) == {"event": "stopped"}
    assert running.process.wait(timeout=10) == 0


@pytest.fixture(scope="module")
def cohere_server() -> Iterator[ModelServer]:
    running = ModelServer("cohere_transcribe_server", "cohere_transcribe", COHERE_REPO)
    yield running
    running.stop()


def test_cohere_final_request_streams_text_and_generation_metadata(
    cohere_server: ModelServer,
) -> None:
    assert cohere_server.ready["model_name"].startswith("voxt-cohere_transcribe-")
    status, body = cohere_server.post_form(
        {
            "stream": "true",
            "language": "zh",
            "use_punctuation": "true",
            "max_new_tokens": "1024",
            "temperature": "0.0",
            "chunk_duration": "1200",
            "min_chunk_duration": "1",
            "include_generation_metadata": "true",
        },
        clip("0152_zh_short"),
    )
    assert status == 200
    assert sse_events(body) == [
        {
            "type": "transcript.text.done",
            "text": "互联网结合了大众传播和人际传播的要素。",
            "generation_metadata": {
                "generated_token_count": 20,
                "language": "zh",
                "finish_reason": "stop",
            },
        },
        "[DONE]",
    ]


def test_cohere_cuts_long_audio_at_speech(cohere_server: ModelServer) -> None:
    vad_directory = str(Path(DATA_ROOT) / "models" / VAD_REPO.replace("/", "_"))
    status, body = cohere_server.post_form(
        {"language": "en", "vad_model_directory": vad_directory, **VAD_FIELDS},
        clip("0344_en_long"),
    )
    assert status == 200
    text = json.loads(body)["text"]
    assert text.startswith("In every way they sought to undermine the authority")
    assert len(text.split("\n")) > 1


def test_cohere_voice_activity_needs_every_setting(cohere_server: ModelServer) -> None:
    fields = {"vad_model_directory": "x", **VAD_FIELDS}
    fields.pop("vad_threshold")
    status, body = cohere_server.post_form(fields, clip("0006_en_short"))
    assert status == 400
    assert "vad_threshold" in json.loads(body)["detail"]


def test_cohere_transcribes_all_of_long_audio_by_default(
    cohere_server: ModelServer,
) -> None:
    status, body = cohere_server.post_form({"language": "en"}, clip("0344_en_long"))
    assert status == 200
    text = json.loads(body)["text"]
    assert text.startswith("In every way they sought to undermine the authority")
    # Decoded whole, the minute loses the sentences in its middle.
    assert "Paul takes pride in his ministry" in text
    assert text.endswith("neither by men nor by man.")


def test_cohere_decodes_a_language_with_a_region(cohere_server: ModelServer) -> None:
    status, body = cohere_server.post_form(
        {"language": "zh-CN", "stream": "true", "include_generation_metadata": "true"},
        clip("0152_zh_short"),
    )
    assert status == 200
    done = sse_events(body)[0]
    assert done["text"] == "互联网结合了大众传播和人际传播的要素。"
    assert done["generation_metadata"]["language"] == "zh"


@pytest.mark.parametrize("temperature", ["nan", "-1"])
def test_cohere_rejects_a_bad_temperature(
    cohere_server: ModelServer, temperature: str
) -> None:
    status, body = cohere_server.post_form(
        {"temperature": temperature}, clip("0006_en_short")
    )
    assert status == 400
    assert "temperature" in json.loads(body)["detail"]


MOSS_SERVER_MODES = [
    pytest.param(False, id="plain"),
    pytest.param(True, id="dflash"),
]


@pytest.fixture(scope="module", params=[False], ids=["plain"])
def moss_server(request: pytest.FixtureRequest) -> Iterator[ModelServer]:
    flags = (
        (
            "--draft-model-path",
            str(Path(DATA_ROOT) / "models" / MOSS_DRAFT_REPO.replace("/", "_")),
        )
        if request.param
        else ()
    )
    running = ModelServer(
        "moss_transcribe_diarize_server", "moss_transcribe_diarize", MOSS_REPO, flags
    )
    yield running
    running.stop()


def two_speaker_wav() -> bytes:
    """Two LibriSpeech speakers half a second apart."""
    out = io.BytesIO()
    with wave.open(out, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(16000)
        writer.writeframes(
            pcm16("0000_en_short") + bytes(16000) + pcm16("0001_en_short")
        )
    return out.getvalue()


@pytest.mark.parametrize("moss_server", MOSS_SERVER_MODES, indirect=True)
def test_moss_request_returns_speaker_segments(moss_server: ModelServer) -> None:
    assert moss_server.ready["model_name"].startswith("voxt-moss_transcribe_diarize-")
    status, body = moss_server.post_form({}, two_speaker_wav())
    assert status == 200
    result = json.loads(body)
    # Greedy decoding follows the chip's arithmetic, so the exact text and
    # timestamps are a golden-file concern: assert the structure here.
    segments = result["segments"]
    assert [segment["speaker"] for segment in segments] == ["S01", "S02"]
    assert [segment["start"] for segment in segments] == sorted(
        segment["start"] for segment in segments
    )
    assert all(segment["end"] >= segment["start"] for segment in segments)
    assert "Socrates begins the timaeus" in segments[0]["text"]
    assert "no signs here" in segments[1]["text"]
    assert "[S01]" in result["text"] and "[S02]" in result["text"]


@pytest.mark.parametrize("max_new_tokens", [1, 2, 8, 9])
def test_moss_draft_stops_at_the_token_budget(max_new_tokens: int) -> None:
    """A budget ending inside a draft block must not commit extra tokens."""
    result = subprocess.run(
        [
            str(Path(RUNTIME_BIN) / "moss_transcribe"),
            "--model-path",
            str(Path(DATA_ROOT) / "models" / MOSS_REPO.replace("/", "_")),
            "--draft-model-path",
            str(Path(DATA_ROOT) / "models" / MOSS_DRAFT_REPO.replace("/", "_")),
            "--max-new-tokens",
            str(max_new_tokens),
            str(Path(DATA_ROOT) / "corpus" / "v1" / "clips" / "0006_en_short.wav"),
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    output = json.loads(result.stdout)
    assert output["generated_token_count"] == max_new_tokens
    assert output["finish_reason"] == "length"
    assert (output["verify_rounds"] > 0) == (max_new_tokens > 1)


@pytest.mark.parametrize("moss_server", MOSS_SERVER_MODES, indirect=True)
def test_moss_streamed_request_ends_with_segments(moss_server: ModelServer) -> None:
    status, body = moss_server.post_form(
        {"stream": "true", "include_generation_metadata": "true"},
        clip("0006_en_short"),
    )
    assert status == 200
    done, end = sse_events(body)
    assert end == "[DONE]"
    assert done["type"] == "transcript.text.done"
    assert done["segments"] and done["generation_metadata"]["language"] is None


@pytest.mark.parametrize("moss_server", MOSS_SERVER_MODES, indirect=True)
@pytest.mark.parametrize(
    ("hotwords", "word_count", "is_empty"),
    [("OpenAI", 1, False), ("1.1.1.1.1.1.1.1", 0, True)],
    ids=["word", "digits"],
)
def test_moss_token_loop_keeps_one_copy_of_a_word_and_no_digits(
    moss_server: ModelServer, hotwords: str, word_count: int, is_empty: bool
) -> None:
    """The dictionary's word came back 8 times and its digits as 1.1.1.1.1.1.1.1.1.1.1.1. from a second without clear speech."""
    status, body = moss_server.post_form(
        {
            "stream": "true",
            "prompt": f"Transcribe the audio as plain text without timestamps or speaker labels. Hotwords: {hotwords}",
            "stop_at_end_of_text": "true",
            "stop_on_token_loop": "true",
            "include_generation_metadata": "true",
        },
        wav_bytes(pcm16("0366_zh_long")[int(30.0 * 32000) : int(31.1 * 32000)]),
    )
    assert status == 200
    done = sse_events(body)[0]
    assert done["generation_metadata"]["finish_reason"] == "stop"
    assert done["generation_metadata"]["generated_token_count"] >= 24
    assert (done["text"].count("OpenAI"), done["text"] == "") == (word_count, is_empty)
    assert ("segments" in done) == (not is_empty)


def minutes_wav() -> bytes:
    """About 105 s of LibriSpeech, longer than independent chunks keep whole."""
    out = io.BytesIO()
    with wave.open(out, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(16000)
        writer.writeframes(b"".join(pcm16(f"00{n}_en_mid") for n in range(72, 80)))
    return out.getvalue()


@pytest.mark.parametrize("moss_server", MOSS_SERVER_MODES, indirect=True)
def test_moss_independent_chunks_all_decode(moss_server: ModelServer) -> None:
    """Past 65 s, independent chunks decode together, in order."""
    status, body = moss_server.post_form(
        {"independent_chunks": "true"},
        minutes_wav(),
    )
    assert status == 200
    result = json.loads(body)
    text = result["text"].lower()
    # The first and the last clip's opening words, one line per chunk.
    assert "here she would stay" in text
    assert "i hope thee told the elders" in text
    assert text.index("here she would stay") < text.index("i hope thee told")
    assert result["text"].count("\n") >= 1
    starts = [segment["start"] for segment in result["segments"]]
    assert starts == sorted(starts) and starts[-1] >= 40


def test_moss_long_recording_stays_whole_for_its_speakers(
    moss_server: ModelServer,
) -> None:
    """Whatever the prompt, only independent_chunks may number speakers anew."""
    status, body = moss_server.post_form(
        {"prompt": "Transcribe the audio into text. Hotwords: Hester"},
        minutes_wav(),
    )
    assert status == 200
    # The server writes each chunk on a line of its own.
    text = json.loads(body)["text"].lower()
    assert "here she would stay" in text and "\n" not in text


@pytest.mark.parametrize("moss_server", MOSS_SERVER_MODES, indirect=True)
def test_moss_final_starts_after_the_prefilled_window(
    moss_server: ModelServer,
) -> None:
    """A prefilled 30 s window saves the next request that begins with it, once.

    A provisional request (preview) leaves it for the next one.
    """
    fields = {"stream": "true", "include_generation_metadata": "true"}

    def final(audio: bytes, extra_fields: dict[str, str]) -> dict[str, Any]:
        status, body = moss_server.post_form(fields | extra_fields, audio)
        assert status == 200
        return sse_events(body)[0]

    audio = long_wav(40)
    prefilled = final(audio, {"prefill_only": "true"})
    assert prefilled["text"] == ""
    assert prefilled["generation_metadata"]["generated_token_count"] == 0
    other = final(clip("0006_en_short"), {})
    assert "reused_prompt_token_count" not in other["generation_metadata"]
    provisional = final(audio, {"preview": "true"})
    reused = final(audio, {})
    for result in (provisional, reused):
        # 375 audio tokens, the time markers between them and the prompt's start.
        assert result["generation_metadata"]["reused_prompt_token_count"] > 375
    again = final(audio, {})
    assert "reused_prompt_token_count" not in again["generation_metadata"]
    # What is said in the window and after it, each once. The rest may differ:
    # the draft falls back to plain decoding by the clock, which rounds
    # differently.
    for result in (provisional, reused, again):
        text = result["text"].lower()
        assert text.count("he was the last to turn to christ") == 1
        assert text.count("the minister of christ should exalt his office") == 1


@pytest.mark.parametrize(
    "fields",
    [
        {"prompt": "<|audio_pad|> and <|audio_pad|>"},
        {"max_new_tokens": "-1"},
        {"max_new_tokens": "many"},
    ],
)
def test_moss_invalid_requests_are_rejected(
    moss_server: ModelServer, fields: dict[str, str]
) -> None:
    status, body = moss_server.post_form(fields, clip("0006_en_short"))
    assert status == 400
    assert "detail" in json.loads(body)


def test_moss_realtime_rejects_a_prompt_it_cannot_render(
    moss_server: ModelServer,
) -> None:
    with connect(f"ws://127.0.0.1:{moss_server.port}/v1/realtime") as socket:
        socket.send(
            json.dumps(
                {
                    "type": "session.update",
                    "session": {
                        "turn_detection": None,
                        "prompt": "<|audio_pad|><|audio_pad|>",
                    },
                }
            )
        )
        error = json.loads(socket.recv())
        assert error["type"] == "error"
        assert error["error"]["type"] == "invalid_request_error"
        assert error["error"]["code"] == "invalid_prompt"
        socket.send(
            json.dumps({"type": "session.update", "session": {"turn_detection": None}})
        )
        assert json.loads(socket.recv())["type"] == "transcription_session.updated"


@pytest.mark.parametrize("moss_server", MOSS_SERVER_MODES, indirect=True)
def test_moss_realtime_finalizes_windows_with_segments(
    moss_server: ModelServer,
) -> None:
    pcm = pcm16("0344_en_long")[: 10 * 32000]
    with connect(f"ws://127.0.0.1:{moss_server.port}/v1/realtime") as socket:
        socket.send(
            json.dumps({"type": "session.update", "session": {"turn_detection": None}})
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
            # Twice real time: a window decodes well within its 2 s of sending.
            time.sleep(0.05)
        socket.send(json.dumps({"type": "input_audio_buffer.commit"}))
        socket.send(json.dumps({"type": "transcription.done"}))
        events = []
        while not events or events[-1]["type"] != "transcription.completed":
            events.append(json.loads(socket.recv()))
    finals = [
        event
        for event in events
        if event["type"] == "transcription.segment" and event["is_final"]
    ]
    # Windows are finalized as they fill; one that fills during a decode waits
    # for it, and may be joined by the tail at the commit.
    assert len(finals) >= 2
    assert [event["segment_id"] for event in finals] == list(range(len(finals)))
    completed = events[-1]
    assert completed["text"] == "\n".join(event["text"] for event in finals)
    starts = [segment["start"] for segment in completed["segments"]]
    assert starts == sorted(starts)
    assert finals[1]["segments"][0]["start"] >= 4.0


@pytest.fixture(scope="module")
def nemotron_server() -> Iterator[ModelServer]:
    running = ModelServer("nemotron_asr_server", "nemotron_asr", NEMOTRON_REPO)
    yield running
    running.stop()


def realtime_events(
    server: ModelServer,
    pcm: bytes,
    session: dict[str, object],
    append_bytes: int = 3200,
) -> list[dict[str, object]]:
    """Every event of one realtime session fed pcm in appends of append_bytes."""
    with connect(f"ws://127.0.0.1:{server.port}/v1/realtime") as socket:
        socket.send(
            json.dumps(
                {
                    "type": "session.update",
                    "session": {"turn_detection": None, **session},
                }
            )
        )
        assert json.loads(socket.recv())["type"] == "transcription_session.updated"
        for start in range(0, len(pcm), append_bytes):
            socket.send(
                json.dumps(
                    {
                        "type": "input_audio_buffer.append",
                        "audio": base64.b64encode(
                            pcm[start : start + append_bytes]
                        ).decode(),
                    }
                )
            )
        socket.send(json.dumps({"type": "input_audio_buffer.commit"}))
        socket.send(json.dumps({"type": "transcription.done"}))
        events = []
        while not events or events[-1]["type"] != "transcription.completed":
            events.append(json.loads(socket.recv()))
    return events


def test_nemotron_final_request_streams_text_and_segments(
    nemotron_server: ModelServer,
) -> None:
    assert nemotron_server.ready["model_name"].startswith("voxt-nemotron_asr-")
    status, body = nemotron_server.post_form(
        {"stream": "true", "include_generation_metadata": "true", "language": "en-US"},
        clip("0006_en_short"),
    )
    assert status == 200
    events = sse_events(body)
    assert events[-1] == "[DONE]"
    done = events[0]
    assert done["type"] == "transcript.text.done"
    assert done["text"].lower().startswith("surely you are not thinking")
    assert done["generation_metadata"]["language"] == "en-US"
    assert done["generation_metadata"]["finish_reason"] == "stop"
    assert all(
        segment["start"] <= segment["end"] and segment["speaker"] == ""
        for segment in done["segments"]
    )


@pytest.mark.parametrize("append_bytes", [3200, None])
def test_nemotron_realtime_at_the_native_chunk_equals_the_final_pass(
    nemotron_server: ModelServer, append_bytes: int | None
) -> None:
    status, body = nemotron_server.post_form({}, clip("0344_en_long"))
    assert status == 200
    pcm = pcm16("0344_en_long")
    # Note (Jiaxin Deng): None sends the whole clip in one append, which the
    # stream still decodes one block of audio at a time.
    events = realtime_events(nemotron_server, pcm, {}, append_bytes or len(pcm))
    # Note (Dayuxiaoshui): the stream only encodes mel frames later audio can no
    # longer change, so however the audio is split, every chunk sees the context
    # one pass over all of it gives.
    # Note (XXXXRT666): one append encodes the same blocks of chunks as the
    # Final pass; 0.1 s appends encode one chunk at a time, whose kernels round
    # differently, so their text only nearly matches.
    final_text = json.loads(body)["text"]
    if append_bytes is None:
        assert events[-1]["text"] == final_text
    else:
        assert SequenceMatcher(None, events[-1]["text"], final_text).ratio() > 0.98
    finals = [
        event
        for event in events
        if event["type"] == "transcription.segment" and event["is_final"]
    ]
    assert [event["text"] for event in finals] == [events[-1]["text"]]


def test_nemotron_realtime_previews_at_the_live_latency(
    nemotron_server: ModelServer,
) -> None:
    events = realtime_events(
        nemotron_server, pcm16("0006_en_short"), {"chunk_ms": 560, "language": "en-US"}
    )
    previews = [
        event["text"]
        for event in events
        if event["type"] == "transcription.segment" and not event["is_final"]
    ]
    assert previews
    assert events[-1]["text"].lower().startswith("surely you are not thinking")
    indexes = [event["event_index"] for event in events]
    assert indexes == sorted(indexes)


def test_nemotron_realtime_rejects_settings_after_audio(
    nemotron_server: ModelServer,
) -> None:
    with connect(f"ws://127.0.0.1:{nemotron_server.port}/v1/realtime") as socket:
        socket.send(
            json.dumps({"type": "session.update", "session": {"turn_detection": None}})
        )
        assert json.loads(socket.recv())["type"] == "transcription_session.updated"
        socket.send(
            json.dumps(
                {
                    "type": "input_audio_buffer.append",
                    "audio": base64.b64encode(pcm16("0006_en_short")[:3200]).decode(),
                }
            )
        )
        socket.send(
            json.dumps(
                {
                    "type": "session.update",
                    "session": {"turn_detection": None, "chunk_ms": 80},
                }
            )
        )
        event = json.loads(socket.recv())
        while event["type"] == "transcription.segment":
            event = json.loads(socket.recv())
        assert event["error"]["code"] == "session_started"


@pytest.mark.parametrize("chunk_ms", [0, -80, "560", True])
def test_nemotron_realtime_rejects_a_bad_latency(
    nemotron_server: ModelServer, chunk_ms: object
) -> None:
    with connect(f"ws://127.0.0.1:{nemotron_server.port}/v1/realtime") as socket:
        socket.send(
            json.dumps(
                {
                    "type": "session.update",
                    "session": {"turn_detection": None, "chunk_ms": chunk_ms},
                }
            )
        )
        assert json.loads(socket.recv())["error"]["code"] == "invalid_chunk"


def append_event(pcm: bytes) -> str:
    return json.dumps(
        {"type": "input_audio_buffer.append", "audio": base64.b64encode(pcm).decode()}
    )


def test_nemotron_realtime_rejects_audio_after_commit(
    nemotron_server: ModelServer,
) -> None:
    pcm = pcm16("0006_en_short")
    with connect(f"ws://127.0.0.1:{nemotron_server.port}/v1/realtime") as socket:
        socket.send(
            json.dumps({"type": "session.update", "session": {"turn_detection": None}})
        )
        assert json.loads(socket.recv())["type"] == "transcription_session.updated"
        socket.send(append_event(pcm))
        socket.send(json.dumps({"type": "input_audio_buffer.commit"}))
        socket.send(append_event(pcm[:3200]))
        event = json.loads(socket.recv())
        while event["type"] == "transcription.segment" and not event["is_final"]:
            event = json.loads(socket.recv())
        assert event["text"].lower().startswith("surely you are not thinking")
        assert json.loads(socket.recv())["error"]["code"] == "session_finished"


def test_nemotron_realtime_disconnect_stops_its_decode(
    nemotron_server: ModelServer,
) -> None:
    clip_pcm = pcm16("0344_en_long")
    pcm = (clip_pcm * (600 * 32000 // len(clip_pcm) + 1))[: 600 * 32000]
    with connect(f"ws://127.0.0.1:{nemotron_server.port}/v1/realtime") as socket:
        socket.send(
            json.dumps(
                {
                    "type": "session.update",
                    "session": {"turn_detection": None, "chunk_ms": 80},
                }
            )
        )
        assert json.loads(socket.recv())["type"] == "transcription_session.updated"
        for start in range(0, len(pcm), 320000):
            socket.send(append_event(pcm[start : start + 320000]))
        time.sleep(2.0)
        assert json.loads(nemotron_server.request("GET", "/health")[1])[
            "request_states"
        ] == {"running": 1}
        closed_at = time.monotonic()
    # Note (Dayuxiaoshui): the stream checks the cancel flag before each chunk,
    # so the decode of ten minutes of audio stops within a chunk of the close.
    while (
        json.loads(nemotron_server.request("GET", "/health")[1])["request_states"] != {}
    ):
        assert (
            time.monotonic() - closed_at < 1.5
        ), "the decode kept running after its client left"
        time.sleep(0.05)


@pytest.fixture(scope="module")
def sensevoice_server() -> Iterator[ModelServer]:
    running = ModelServer("sensevoice_server", "sensevoice", SENSEVOICE_REPO)
    yield running
    running.stop()


def test_sensevoice_final_request_returns_text_and_its_metadata(
    sensevoice_server: ModelServer,
) -> None:
    assert sensevoice_server.ready["model_name"].startswith("voxt-sensevoice-")
    status, body = sensevoice_server.post_form(
        {"language": "zh", "use_itn": "false"}, clip("0152_zh_short")
    )
    assert status == 200
    result = json.loads(body)
    assert result["text"] == "互联网结合了大众传播和人际传播的要素"
    [segment] = result["segments"]
    assert segment["start"] == 0
    assert segment["text"] == result["text"]
    assert segment["language"] == "zh"
    assert segment["event"] == "Speech"
    assert segment["emotion"]


def test_sensevoice_itn_writes_punctuation(sensevoice_server: ModelServer) -> None:
    status, body = sensevoice_server.post_form(
        {"language": "en", "use_itn": "true"}, clip("0006_en_short")
    )
    assert status == 200
    assert json.loads(body)["text"] == "Surely you are not thinking of going off there."


def test_sensevoice_detects_the_language_without_a_hint(
    sensevoice_server: ModelServer,
) -> None:
    # Note (Dayuxiaoshui): an unsupported hint detects the language, as Voxt
    # sends a hint only for a single main language SenseVoice supports.
    status, body = sensevoice_server.post_form(
        {"language": "fr", "stream": "true", "include_generation_metadata": "true"},
        clip("0152_zh_short"),
    )
    assert status == 200
    assert sse_events(body)[0]["generation_metadata"]["language"] == "zh"


def test_sensevoice_cuts_long_audio_into_overlapping_chunks(
    sensevoice_server: ModelServer,
) -> None:
    vad_directory = str(Path(DATA_ROOT) / "models" / VAD_REPO.replace("/", "_"))
    status, body = sensevoice_server.post_form(
        {
            "language": "en",
            "vad_model_directory": vad_directory,
            **SENSEVOICE_VAD_FIELDS,
        },
        clip("0344_en_long"),
    )
    assert status == 200
    result = json.loads(body)
    assert result["text"].startswith("in every way they sought to undermine")
    segments = result["segments"]
    assert len(segments) > 1
    assert all(segment["end"] - segment["start"] <= 24 for segment in segments)
    assert [segment["start"] for segment in segments] == sorted(
        segment["start"] for segment in segments
    )


def test_sensevoice_chunks_overlap_by_voxts_sample_count(
    sensevoice_server: ModelServer,
) -> None:
    # Note (Jiaxin Deng): 4 s chunks split this clip's speech runs, and each
    # chunk of a run starts 5600 samples (0.35 s, truncated in double as Voxt
    # does) before the previous one ends.
    vad_directory = str(Path(DATA_ROOT) / "models" / VAD_REPO.replace("/", "_"))
    status, body = sensevoice_server.post_form(
        {
            "language": "en",
            "vad_model_directory": vad_directory,
            **SENSEVOICE_VAD_FIELDS,
            "vad_max_chunk_seconds": "4.0",
        },
        clip("0344_en_long"),
    )
    assert status == 200
    bounds = [
        (round(segment["start"] * 16000), round(segment["end"] * 16000))
        for segment in json.loads(body)["segments"]
    ]
    overlaps = [
        previous_end - start
        for (_, previous_end), (start, _) in zip(bounds, bounds[1:])
        if start < previous_end
    ]
    assert overlaps
    assert set(overlaps) == {5600}


# Note (Jiaxin Deng): the last case differs in seconds but not in whole
# samples, where chunking would never advance.
@pytest.mark.parametrize(
    ("max_chunk", "overlap"),
    [("24.0", None), ("24.0", "24.0"), ("0.0001", "0.00009")],
)
def test_sensevoice_voice_activity_needs_an_overlap_shorter_than_a_chunk(
    sensevoice_server: ModelServer, max_chunk: str, overlap: str | None
) -> None:
    fields = {
        "vad_model_directory": "x",
        **SENSEVOICE_VAD_FIELDS,
        "vad_max_chunk_seconds": max_chunk,
    }
    if overlap is None:
        fields.pop("vad_chunk_overlap_seconds")
    else:
        fields["vad_chunk_overlap_seconds"] = overlap
    status, body = sensevoice_server.post_form(fields, clip("0006_en_short"))
    assert status == 400
    assert "overlap" in json.loads(body)["detail"]


@pytest.fixture(scope="module")
def funasr_server() -> Iterator[ModelServer]:
    running = ModelServer("funasr_server", "funasr", FUNASR_REPO)
    yield running
    running.stop()


def test_funasr_final_request_streams_text_and_generation_metadata(
    funasr_server: ModelServer,
) -> None:
    assert funasr_server.ready["model_name"].startswith("voxt-funasr-")
    status, body = funasr_server.post_form(
        {"stream": "true", "language": "zh", "include_generation_metadata": "true"},
        clip("0152_zh_short"),
    )
    assert status == 200
    [done, end] = sse_events(body)
    assert end == "[DONE]"
    assert done["type"] == "transcript.text.done"
    assert done["text"]
    metadata = done["generation_metadata"]
    assert metadata["language"] == "zh"
    assert metadata["finish_reason"] == "stop"
    assert metadata["generated_token_count"] > 0


@pytest.mark.parametrize(
    "fields", [{}, {"language": "en", "prompt": "Socrates, Timaeus"}]
)
def test_funasr_plain_request_returns_json_text(
    funasr_server: ModelServer, fields: dict[str, str]
) -> None:
    status, body = funasr_server.post_form(fields, clip("0000_en_short"))
    assert status == 200
    assert "Socrates" in json.loads(body)["text"]


def test_funasr_transcription_response_formats(funasr_server: ModelServer) -> None:
    assert_transcription_response_formats(funasr_server)


def test_funasr_decodes_long_audio_one_window_at_a_time(
    funasr_server: ModelServer,
) -> None:
    # The reference stops at 30 s, so the text past it comes only from the
    # later windows.
    fields = {"stream": "true", "include_generation_metadata": "true"}
    status, body = funasr_server.post_form(fields, long_wav(30))
    assert status == 200
    one_window = sse_events(body)[0]["generation_metadata"]
    status, body = funasr_server.post_form(fields, long_wav(75))
    assert status == 200
    three_windows = sse_events(body)[0]["generation_metadata"]
    assert three_windows["finish_reason"] == "stop"
    assert (
        three_windows["generated_token_count"] > 2 * one_window["generated_token_count"]
    )
    assert len(three_windows["window_texts"]) == 3


def test_funasr_leaves_the_silence_marker_out_of_the_text(
    funasr_server: ModelServer,
) -> None:
    """The checkpoint writes the /sil marker at this clip's pauses between sentences, and the transcript kept it."""
    status, body = funasr_server.post_form(
        {"stream": "true", "language": "zh"}, clip("0360_zh_long")
    )
    assert status == 200
    done = sse_events(body)[0]
    assert "/sil" not in done["text"]


def test_funasr_token_budget_covers_the_whole_request(
    funasr_server: ModelServer,
) -> None:
    status, body = funasr_server.post_form(
        {
            "stream": "true",
            "include_generation_metadata": "true",
            "max_new_tokens": "2",
        },
        long_wav(75),
    )
    assert status == 200
    metadata = sse_events(body)[0]["generation_metadata"]
    assert metadata["finish_reason"] == "length"
    assert metadata["generated_token_count"] == 2


@pytest.mark.parametrize(
    ("fields", "wav"),
    [
        ({}, None),
        ({}, b"not audio"),
        ({"include_generation_metadata": "true"}, "wav"),
        ({"max_new_tokens": "many"}, "wav"),
        ({"max_new_tokens": "-1"}, "wav"),
        ({"repetition_penalty": "0"}, "wav"),
    ],
)
def test_funasr_invalid_requests_are_rejected(
    funasr_server: ModelServer, fields: dict[str, str], wav: bytes | str | None
) -> None:
    status, body = funasr_server.post_form(
        fields, clip("0006_en_short") if wav == "wav" else wav
    )
    assert status == 400
    assert "detail" in json.loads(body)


def check_disconnect_stops_the_decode(server: ModelServer, wav: bytes) -> None:
    """A stream closed two seconds into decoding wav leaves the server idle."""
    boundary = uuid.uuid4().hex
    body = (
        (
            f'--{boundary}\r\nContent-Disposition: form-data; name="stream"\r\n\r\ntrue\r\n'
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n\r\n'
        ).encode()
        + wav
        + f"\r\n--{boundary}--\r\n".encode()
    )
    connection = http.client.HTTPConnection("127.0.0.1", server.port, timeout=30)
    connection.request(
        "POST",
        "/v1/audio/transcriptions",
        body,
        {"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    response = connection.getresponse()
    assert response.status == 200
    time.sleep(2.0)
    assert json.loads(server.request("GET", "/health")[1])["request_states"] == {
        "running": 1
    }
    closed_at = time.monotonic()
    response.close()
    connection.close()
    while json.loads(server.request("GET", "/health")[1])["request_states"] != {}:
        assert (
            time.monotonic() - closed_at < 2.0
        ), "the decode kept running after its client left"
        time.sleep(0.05)


def test_funasr_disconnected_stream_stops_its_decode(
    funasr_server: ModelServer,
) -> None:
    check_disconnect_stops_the_decode(funasr_server, long_wav(600))


def test_funasr_uses_the_published_dflash_draft() -> None:
    draft = Path(DATA_ROOT) / "models" / FUNASR_DRAFT_REPO.replace("/", "_")
    server = ModelServer(
        "funasr_server", "funasr", FUNASR_REPO, ("--draft-model-path", str(draft))
    )
    try:
        fields = {"stream": "true", "include_generation_metadata": "true"}
        for penalty_fields in ({}, {"repetition_penalty": "1.1"}):
            status, body = server.post_form(
                fields | penalty_fields, clip("0064_en_mid")
            )
            assert status == 200
            result, end = sse_events(body)
            assert end == "[DONE]"
            assert result["text"]
            metadata = result["generation_metadata"]
            assert metadata["verify_round_count"] > 0
            assert (
                0
                < metadata["accepted_draft_token_count"]
                <= metadata["proposed_draft_token_count"]
            )
    finally:
        server.stop()


def test_funasr_serves_no_realtime_api(funasr_server: ModelServer) -> None:
    with pytest.raises(InvalidHandshake):
        connect(f"ws://127.0.0.1:{funasr_server.port}/v1/realtime")


# Note (Jiaxin Deng): a cold short request takes over a minute on a Mac that
# pages the weights back in, so only the deadline test uses a short timeout.
MUSIC3_REQUEST_TIMEOUT_SECONDS = 600
MUSIC3_SHORT_REQUEST_TIMEOUT_SECONDS = 5
# A cancelled Music3 generation stops at its next frame, acoustic window or
# Euler step.
MUSIC3_CANCEL_SECONDS = 30.0
MUSIC3_LONG_REQUEST = {
    "input": "[Verse]\nWalking through the morning light",
    "instructions": "Gentle acoustic folk",
    "max_new_tokens": 9000,
    "seed": 42,
}


MUSIC3_SERVER_MODES = [
    pytest.param((), id="resident"),
    pytest.param(("--stage-offload-components", " DIT , ar "), id="offload"),
]


@pytest.fixture(scope="module", params=[()], ids=["resident"])
def music3_server(request: pytest.FixtureRequest) -> Iterator[ModelServer]:
    music3_process = ModelServer(
        "music3_server",
        "minimax_music3",
        "mlx-community/MiniMax-Music3-mxfp8",
        (
            *request.param,
            "--request-timeout-s",
            str(MUSIC3_REQUEST_TIMEOUT_SECONDS),
        ),
    )
    yield music3_process
    music3_process.stop()


@pytest.mark.parametrize("server_flags", MUSIC3_SERVER_MODES)
@pytest.mark.parametrize(
    ("tensor_name", "expected_error"),
    [
        ("language_model.model.norm.weight", "missing or incompatible Music3 tensor"),
        ("unassigned.weight", "unassigned or ambiguous Music3 tensor"),
    ],
)
def test_music3_rejects_invalid_checkpoint_before_ready(
    tmp_path: Path,
    server_flags: tuple[str, ...],
    tensor_name: str,
    expected_error: str,
) -> None:
    """Offload must reject incompatible and unassigned weights before serving."""
    checkpoint_directory = Path(DATA_ROOT) / "models/mlx-community_MiniMax-Music3-mxfp8"
    for checkpoint_file in checkpoint_directory.iterdir():
        (tmp_path / checkpoint_file.name).symlink_to(checkpoint_file)
    tensor_header = json.dumps(
        {tensor_name: {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}
    ).encode()
    tensor_header += b" " * (-len(tensor_header) % 8)
    (tmp_path / "zz-invalid.safetensors").write_bytes(
        struct.pack("<Q", len(tensor_header)) + tensor_header + struct.pack("<f", 0)
    )
    music3_process = Server("music3_server", "minimax_music3", tmp_path, server_flags)
    assert music3_process.ready["event"] == "failed"
    assert expected_error in music3_process.ready["reason"]
    assert music3_process.process.wait(timeout=30) != 0


def test_music3_recovers_after_cancellation_at_ar_handoff(tmp_path: Path) -> None:
    """Cancellation after AR must release stage weights and allow seeded retries."""
    synthesis_request = {
        "input": "[Verse]\nWalking through the morning light",
        "instructions": "Gentle acoustic folk",
        "max_new_tokens": 10,
        "dit_steps": 2,
        "seed": 42,
    }
    request_file = tmp_path / "requests.jsonl"
    request_file.write_text(
        "".join(
            json.dumps({"id": case_id, **synthesis_request}) + "\n"
            for case_id in ("after_cancel", "repeat")
        )
    )
    process_result = subprocess.run(
        [
            str(Path(RUNTIME_BIN) / "music3_synthesize"),
            "--model-path",
            str(Path(DATA_ROOT) / "models/mlx-community_MiniMax-Music3-mxfp8"),
            "--stage-offload-components",
            " AR, dit,AR, ",
            "--requests",
            str(request_file),
            "--output-directory",
            str(tmp_path / "audio"),
            "--check-cancellation",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert process_result.returncode == 0, process_result.stderr
    synthesis_results = [
        json.loads(result_line) for result_line in process_result.stdout.splitlines()
    ]
    assert [result["id"] for result in synthesis_results] == ["after_cancel", "repeat"]
    for synthesis_result in synthesis_results:
        assert synthesis_result["cancelled_after_ar"] is True
        assert (
            synthesis_result["cancelled_active_memory_bytes"]
            == synthesis_result["idle_active_memory_bytes"]
        )
        assert synthesis_result["generated_frames"] == 10
    assert (
        Path(synthesis_results[0]["file"]).read_bytes()
        == Path(synthesis_results[1]["file"]).read_bytes()
    )


def music3_request_states(server: ModelServer) -> dict[str, int]:
    return json.loads(server.request("GET", "/health")[1])["request_states"]


def wait_for_music3_states(
    server: ModelServer, states: dict[str, int], timeout_seconds: float
) -> None:
    started_at = time.monotonic()
    while music3_request_states(server) != states:
        assert (
            time.monotonic() - started_at < timeout_seconds
        ), f"Music3 did not reach request states {states}"
        time.sleep(0.05)


def send_music3_request(server: ModelServer, body: dict) -> socket.socket:
    """Sends a Music3 request on a socket of its own, without reading the answer."""
    encoded_body = json.dumps(body)
    client = socket.create_connection(("127.0.0.1", server.port), timeout=300)
    client.sendall(
        b"POST /v1/audio/speech HTTP/1.1\r\nHost: test\r\n"
        b"Content-Type: application/json\r\n"
        + f"Content-Length: {len(encoded_body)}\r\n\r\n{encoded_body}".encode()
    )
    return client


@pytest.mark.parametrize(
    ("section", "replacement", "error"),
    [
        ("pre_tokenizer", {"type": "ByteLevel"}, "requires NFC and byte-level BPE"),
        ("model", {"type": "WordPiece"}, "requires NFC and byte-level BPE"),
        (
            "model",
            {"type": "BPE", "continuing_subword_prefix": "##"},
            "requires NFC and byte-level BPE",
        ),
        (
            "model",
            {"type": "BPE", "end_of_word_suffix": "</w>"},
            "requires NFC and byte-level BPE",
        ),
        (
            "added_tokens",
            [
                {
                    "id": 151643,
                    "content": "<|endoftext|>",
                    "single_word": False,
                    "lstrip": False,
                    "rstrip": False,
                    "normalized": True,
                    "special": True,
                }
            ],
            "unsupported added token matching rules",
        ),
    ],
)
def test_music3_rejects_unsupported_tokenizer_rules(
    tmp_path: Path,
    section: str,
    replacement: dict[str, str] | list[dict[str, str | int | bool]],
    error: str,
) -> None:
    source = (
        Path(DATA_ROOT)
        / "models/mlx-community_MiniMax-Music3-mxfp8/tokenizer/tokenizer.json"
    )
    tokenizer = json.loads(source.read_text())
    tokenizer[section] = replacement
    (tmp_path / "tokenizer").mkdir()
    (tmp_path / "tokenizer/tokenizer.json").write_text(json.dumps(tokenizer))
    requests = tmp_path / "requests.jsonl"
    requests.write_text(
        json.dumps({"id": "prompt", "input": "Hello", "instructions": "Folk"}) + "\n"
    )
    completed = subprocess.run(
        [
            str(Path(RUNTIME_BIN) / "music3_synthesize"),
            "--model-path",
            str(tmp_path),
            "--requests",
            str(requests),
            "--prompt-only",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode != 0
    assert error in completed.stderr


def test_music3_health_and_models(music3_server: ModelServer) -> None:
    assert music3_server.ready["event"] == "ready"
    status, body = music3_server.request("GET", "/health")
    assert status == 200
    assert json.loads(body)["request_states"] == {}
    status, body = music3_server.request("GET", "/v1/models")
    assert status == 200
    assert json.loads(body)["data"][0]["id"] == music3_server.ready["model_name"]


@pytest.mark.parametrize(
    "fields",
    [
        {"input": ""},
        {"instructions": ""},
        {"input": None},
        {"max_new_tokens": 0},
        {"max_new_tokens": True},
        {"max_new_tokens": 9001},
        {"max_new_tokens": 1.5},
        {"seed": -1},
        {"seed": True},
        {"seed": 2**63},
        {"dit_steps": 0},
        {"dit_cfg_scale": -1},
        {"dit_cfg_scale": True},
        {"response_format": "mp3"},
        {"stream": True},
        {"input": "hello " * 5100},
        {"input": "x" * (64 * 1024 + 1)},
        {"instructions": "x" * (64 * 1024 + 1)},
        {"input": "[ab" * 13000},
    ],
)
def test_music3_rejects_invalid_requests_before_generation(
    music3_server: ModelServer, fields: dict[str, str | int | float | bool | None]
) -> None:
    request = {
        "input": "[Verse]\nHello, morning light",
        "instructions": "Acoustic folk",
        **fields,
    }
    status, body = music3_server.request(
        "POST",
        "/v1/audio/speech",
        json.dumps(request).encode(),
        {"Content-Type": "application/json"},
    )
    assert status == 400
    assert json.loads(body)["detail"]
    status, body = music3_server.request("GET", "/health")
    assert json.loads(body)["request_states"] == {}


@pytest.mark.parametrize("music3_server", MUSIC3_SERVER_MODES, indirect=True)
def test_music3_seeded_wav_matches_pcm_and_repeated_requests(
    music3_server: ModelServer,
) -> None:
    synthesis_request = {
        "input": "[Verse]\nWalking through the morning light",
        "instructions": "Gentle acoustic folk",
        "max_new_tokens": 10,
        "dit_steps": 2,
        "seed": 42,
        # No --model-name was chosen, so an OpenAI client's model is accepted.
        "model": "tts-1",
    }
    audio_responses: list[bytes] = []
    for response_format in ("wav", "pcm"):
        status_code, response_body = music3_server.request(
            "POST",
            "/v1/audio/speech",
            json.dumps(
                {**synthesis_request, "response_format": response_format}
            ).encode(),
            {"Content-Type": "application/json"},
        )
        assert status_code == 200
        audio_responses.append(response_body)
    with wave.open(io.BytesIO(audio_responses[0])) as audio:
        assert (audio.getnchannels(), audio.getframerate(), audio.getsampwidth()) == (
            2,
            32000,
            2,
        )
        pcm_bytes = audio.readframes(audio.getnframes())
        assert pcm_bytes == audio_responses[1]
        assert any(pcm_bytes)
    status_code, response_body = music3_server.request(
        "POST",
        "/v1/audio/speech",
        json.dumps({**synthesis_request, "response_format": "wav"}).encode(),
        {"Content-Type": "application/json"},
    )
    assert status_code == 200
    assert response_body == audio_responses[0]


@pytest.mark.parametrize(
    ("uppercase_tag", "lowercase_tag"),
    [("CHŒUR", "chœur"), ("ΟΣ", "ος"), ("İNTRO", "i\u0307ntro")],
)
def test_music3_unicode_tag_case_preserves_seeded_audio(
    music3_server: ModelServer, uppercase_tag: str, lowercase_tag: str
) -> None:
    """Non-ASCII uppercase section tags must normalize to the same audio."""
    responses = []
    for tag in [uppercase_tag, lowercase_tag]:
        request = {
            "input": f"[{tag}]\nWalking through the morning light",
            "instructions": "Gentle acoustic folk",
            "max_new_tokens": 10,
            "dit_steps": 2,
            "seed": 42,
        }
        status, body = music3_server.request(
            "POST",
            "/v1/audio/speech",
            json.dumps(request).encode(),
            {"Content-Type": "application/json"},
        )
        assert status == 200
        responses.append(body)
    assert responses[0] == responses[1]


@pytest.mark.parametrize("music3_server", MUSIC3_SERVER_MODES, indirect=True)
def test_music3_busy_request_returns_503(music3_server: ModelServer) -> None:
    with send_music3_request(music3_server, MUSIC3_LONG_REQUEST):
        wait_for_music3_states(music3_server, {"running": 1}, MUSIC3_CANCEL_SECONDS)
        for busy_request in (json.dumps(MUSIC3_LONG_REQUEST).encode(), b"{invalid"):
            status, body = music3_server.request(
                "POST",
                "/v1/audio/speech",
                busy_request,
                {"Content-Type": "application/json"},
            )
            assert (status, json.loads(body)) == (503, {"detail": "Music3 is busy"})
    wait_for_music3_states(music3_server, {}, MUSIC3_CANCEL_SECONDS)


def test_music3_disconnect_cancels_its_generation(music3_server: ModelServer) -> None:
    with send_music3_request(music3_server, MUSIC3_LONG_REQUEST):
        wait_for_music3_states(music3_server, {"running": 1}, MUSIC3_CANCEL_SECONDS)
    wait_for_music3_states(music3_server, {}, MUSIC3_CANCEL_SECONDS)
    # The freed slot takes the next request.
    status, _ = music3_server.request(
        "POST",
        "/v1/audio/speech",
        json.dumps(
            {**MUSIC3_LONG_REQUEST, "max_new_tokens": 10, "dit_steps": 2}
        ).encode(),
        {"Content-Type": "application/json"},
    )
    assert status == 200


def test_music3_half_closed_client_counts_as_gone(music3_server: ModelServer) -> None:
    with send_music3_request(music3_server, MUSIC3_LONG_REQUEST) as client:
        client.shutdown(socket.SHUT_WR)
        received = b""
        while chunk := client.recv(65536):
            received += chunk
        assert received == b""
    wait_for_music3_states(music3_server, {}, MUSIC3_CANCEL_SECONDS)


# Note (Jiaxin Deng): last, since it replaces the module's server with one
# whose deadline any long song passes.
def test_music3_times_out_a_request_past_its_deadline(
    music3_server: ModelServer,
) -> None:
    music3_server.stop()
    short_deadline_server = ModelServer(
        "music3_server",
        "minimax_music3",
        "mlx-community/MiniMax-Music3-mxfp8",
        ("--request-timeout-s", str(MUSIC3_SHORT_REQUEST_TIMEOUT_SECONDS)),
    )
    try:
        started_at = time.monotonic()
        status, body = short_deadline_server.request(
            "POST",
            "/v1/audio/speech",
            json.dumps(MUSIC3_LONG_REQUEST).encode(),
            {"Content-Type": "application/json"},
        )
        assert (status, json.loads(body)) == (
            504,
            {"detail": "Music3 generation timed out"},
        )
        assert time.monotonic() - started_at >= MUSIC3_SHORT_REQUEST_TIMEOUT_SECONDS
        wait_for_music3_states(short_deadline_server, {}, MUSIC3_CANCEL_SECONDS)
    finally:
        short_deadline_server.stop()
