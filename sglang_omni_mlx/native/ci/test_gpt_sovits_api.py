# SPDX-License-Identifier: Apache-2.0
"""API tests for gpt_sovits_server, run against the real models of both SoVITS families; the speech it returns is checked by transcribing it with qwen3_asr_server.

    NATIVE_RUNTIME_BIN=<dir with the servers> CI_DATA_ROOT=<provisioned root> \
        python -m pytest sglang_omni_mlx/native/ci/test_gpt_sovits_api.py

Request parsing is covered without weights in tests/test_gpt_sovits_protocol.py; here are the requests only the model can refuse.
"""

from __future__ import annotations

import base64
import http.client
import io
import json
import wave
from collections.abc import Iterator
from dataclasses import dataclass

import pytest
from speech_api import (
    open_speech_stream,
    request_states,
    send_speech_request,
    speak,
    transcript_words,
    wait_until_idle,
    wait_until_running,
    word_errors,
    words,
)
from test_server_api import DATA_ROOT, RUNTIME_BIN, Server, clip, model_directory

pytestmark = pytest.mark.skipif(
    not RUNTIME_BIN or not DATA_ROOT, reason="set NATIVE_RUNTIME_BIN and CI_DATA_ROOT"
)
REFERENCE_CLIP = "0000_en_short"
REFERENCE_TEXT = "Socrates begins the Timaeus with a summary of the Republic."
SENTENCE = "Please remember to bring your passport and boarding pass to the airport."
SENTENCES = (
    "The weather is lovely today, so let us take a walk in the park. "
    "We will have lunch by the lake. "
    "After that, the train to the city leaves at eight."
)
MIXED_TEXT = "今天天气很好，we are going to the park，晚上再一起吃饭。"
# Ten minutes of speech, close to the longest input.
PASSAGE = " ".join([SENTENCE] * 130)
# Note (XXXXRT666): the transcript may miss a word without the speech being
# wrong.
MAX_WORD_ERRORS = 2
# A cancelled synthesis stops within one semantic token, one decoder stage of a
# batch or the reading of a few sentences.
CANCEL_SECONDS = 8.0
ADMISSION_SECONDS = 30.0
REFERENCE_LENGTH = "Reference audio must be 3-10 seconds long"


@dataclass(frozen=True, kw_only=True)
class ServedVersion:
    """A running server and what its checkpoint's output looks like."""

    server: Server
    sample_rate: int
    decode_settings: dict[str, float]
    rejected_setting: str

    @property
    def token_bytes(self) -> int:
        """The 16-bit audio of one semantic token, 40 ms."""
        return self.sample_rate // 25 * 2


@pytest.fixture(scope="module", params=["v2ProPlus", "v5turbo"])
def served(request: pytest.FixtureRequest) -> Iterator[ServedVersion]:
    running = Server(
        "gpt_sovits_server",
        "gpt_sovits",
        model_directory(f"XXXXRT/GPT-SoVITS-{request.param}"),
    )
    assert running.ready["event"] == "ready", running.ready
    if request.param == "v2ProPlus":
        yield ServedVersion(
            server=running,
            sample_rate=32000,
            decode_settings={"noise_scale": 0.0},
            rejected_setting="sample_steps",
        )
    else:
        yield ServedVersion(
            server=running,
            sample_rate=48000,
            decode_settings={"sample_steps": 2, "cfg_rate": 1.0},
            rejected_setting="noise_scale",
        )
    running.stop()


@pytest.fixture(scope="module")
def asr_server() -> Iterator[Server]:
    running = Server()
    yield running
    running.stop()


def data_url(audio: bytes) -> str:
    return "data:audio/wav;base64," + base64.b64encode(audio).decode()


def silence_url(seconds: float, sample_rate: int = 16000) -> str:
    output = io.BytesIO()
    with wave.open(output, "wb") as writer:
        writer.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
        writer.writeframes(b"\0\0" * round(seconds * sample_rate))
    return data_url(output.getvalue())


def cloned(text: str, **changes: object) -> dict[str, object]:
    """A request for text in the reference clip's voice."""
    return {
        "input": text,
        "ref_audio": data_url(clip(REFERENCE_CLIP)),
        "ref_text": REFERENCE_TEXT,
        "language": "English",
        "response_format": "pcm",
        "seed": 1,
        **changes,
    }


def test_a_wav_speaks_its_input(served: ServedVersion, asr_server: Server) -> None:
    status, headers, audio = speak(
        served.server, cloned(SENTENCE, response_format="wav")
    )
    assert status == 200, audio
    assert headers["Content-Type"] == "audio/wav"
    assert headers["X-Finish-Reason"] == "stop"
    assert int(headers["X-Prompt-Tokens"]) > 0
    with wave.open(io.BytesIO(audio)) as reader:
        assert (reader.getnchannels(), reader.getsampwidth()) == (1, 2)
        assert reader.getframerate() == served.sample_rate
        pcm = reader.readframes(reader.getnframes())
    heard = transcript_words(asr_server, pcm, served.sample_rate)
    assert word_errors(words(SENTENCE), heard) <= MAX_WORD_ERRORS, heard


def test_a_stream_sends_sentences_in_order_as_they_are_decoded(
    served: ServedVersion, asr_server: Server
) -> None:
    body = cloned(SENTENCES, stream=True)
    body.pop("response_format")
    connection = http.client.HTTPConnection(
        "127.0.0.1", served.server.port, timeout=300
    )
    connection.request("POST", "/v1/audio/speech", body=json.dumps(body))
    response = connection.getresponse()
    assert response.status == 200
    assert response.getheader("Content-Type") == "audio/pcm"
    assert response.getheader("X-Sample-Rate") == str(served.sample_rate)
    pcm = response.read(2)
    assert request_states(served.server) == {"running": 1}
    pcm += response.read()
    connection.close()
    heard = transcript_words(asr_server, pcm, served.sample_rate)
    assert word_errors(words(SENTENCES), heard) <= MAX_WORD_ERRORS, heard


def test_chinese_and_english_are_read_together(served: ServedVersion) -> None:
    status, headers, pcm = speak(served.server, cloned(MIXED_TEXT, language="Chinese"))
    assert (status, headers["X-Finish-Reason"]) == (200, "stop")
    assert 2.0 < len(pcm) / 2 / served.sample_rate < 12.0


def test_a_seed_repeats_its_speech(served: ServedVersion) -> None:
    body = cloned("Good morning, everyone.", seed=9)
    first, second = speak(served.server, body), speak(served.server, body)
    other = speak(served.server, {**body, "seed": 10})
    assert first[0] == second[0] == other[0] == 200
    assert first[2] == second[2] != other[2]


def test_max_new_tokens_cuts_the_speech(served: ServedVersion) -> None:
    status, headers, pcm = speak(served.server, cloned(SENTENCES, max_new_tokens=10))
    assert status == 200
    assert headers["X-Finish-Reason"] == "length"
    assert headers["X-Completion-Tokens"] == "10"
    assert 0 < len(pcm) <= 10 * served.token_bytes


def test_speed_shortens_the_same_tokens(served: ServedVersion) -> None:
    _, headers, pcm = speak(served.server, cloned(SENTENCE))
    status, fast_headers, fast_pcm = speak(served.server, cloned(SENTENCE, speed=2))
    assert status == 200
    assert fast_headers["X-Completion-Tokens"] == headers["X-Completion-Tokens"]
    assert 0.4 < len(fast_pcm) / len(pcm) < 0.6


def test_a_version_takes_only_its_own_decode_settings(served: ServedVersion) -> None:
    status, _, pcm = speak(
        served.server,
        cloned(SENTENCE, stage_params={"vocoder": served.decode_settings}),
    )
    assert status == 200 and pcm
    status, _, body = speak(
        served.server,
        cloned(SENTENCE, stage_params={"vocoder": {served.rejected_setting: 1}}),
    )
    assert status == 400
    assert served.rejected_setting in json.loads(body)["detail"]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("changes", "detail"),
    [
        ({"ref_audio": silence_url(2.9)}, REFERENCE_LENGTH),
        ({"ref_audio": silence_url(10.1)}, REFERENCE_LENGTH),
        ({"ref_audio": silence_url(4.0, 44099)}, "reference WAV sample rate 44099 Hz is not supported"),
        ({"ref_audio": data_url(b"not a wav")}, "reference audio must be a RIFF/WAVE file"),
        ({"ref_text": "これは参考音声です。"}, "Japanese and Korean text is not supported"),
        ({"ref_text": "参考" * 300}, "ref_text must be at most 510 characters"),
        ({"input": "。。。！？"}, "Text has nothing to speak"),
        ({"input": "안녕하세요.", "language": "Chinese"}, "Japanese and Korean text is not supported"),
        ({"input": SENTENCES + " これは日本語です。"}, "Japanese and Korean text is not supported"),
        ({"input": SENTENCE * 8, "stage_params": {"preprocessing": {"split_sentences": False}}}, "Text is longer than 510 characters"),
    ],
    ids=["short_reference", "long_reference", "odd_rate", "not_wav", "japanese_transcript", "long_transcript", "only_punctuation", "korean", "japanese_last_sentence", "long_unsplit"],
)  # fmt: skip
def test_what_the_model_cannot_use_gets_400(
    served: ServedVersion, changes: dict[str, object], detail: str, stream: bool
) -> None:
    status, _, body = speak(
        served.server, cloned(SENTENCE, **{"stream": stream, **changes})
    )
    assert status == 400
    assert json.loads(body)["detail"].startswith(detail)


def test_a_disconnect_stops_a_stream(served: ServedVersion) -> None:
    with open_speech_stream(served.server, cloned(PASSAGE)):
        assert request_states(served.server) == {"running": 1}
    wait_until_idle(served.server, CANCEL_SECONDS)


def test_a_disconnect_stops_a_synthesis_not_yet_answered(
    served: ServedVersion,
) -> None:
    with send_speech_request(served.server, cloned(PASSAGE)):
        wait_until_running(served.server, ADMISSION_SECONDS)
    wait_until_idle(served.server, CANCEL_SECONDS)
