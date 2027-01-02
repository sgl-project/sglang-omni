# SPDX-License-Identifier: Apache-2.0
"""VibeVoice speaker turns through the transcription API."""

import json

import pytest

from sglang_omni.serve.speech_to_text import assemble_speech_to_text_response
from sglang_omni.serve.transcriptions import TRANSCRIPTION_RESPONSE_FORMATS

TURNS = (
    'assistant\n[{"Start":0,"End":0.5,"Speaker":0,"Content":"Hello."},'
    '{"Start":0.4,"End":1.2,"Speaker":1,"Content":"你好！"}]'
)


def transcript(text: str, response_format: str, duration: float = 1.0) -> bytes:
    return assemble_speech_to_text_response(
        text=text,
        response_format=response_format,
        endpoint_path="/v1/audio/transcriptions",
        task="transcribe",
        language=None,
        audio_bytes=b"",
        duration_s=duration,
        architectures=["VibeVoiceAsrForConditionalGeneration"],
        response_formats=TRANSCRIPTION_RESPONSE_FORMATS,
    ).body


def test_plain_and_verbose_preserve_overlapping_speech():
    assert transcript(TURNS, "text").decode() == "Hello. 你好！"
    result = json.loads(transcript(TURNS, "verbose_json"))
    assert result["text"] == "Hello. 你好！"
    assert result["segments"] == [
        {"id": 0, "start": 0, "end": 0.5, "text": "[S00] Hello."},
        {"id": 1, "start": 0.4, "end": 1, "text": "[S01] 你好！"},
    ]


@pytest.mark.parametrize("cut", ["好", '2,"Speaker'])
def test_truncated_speaker_turn_does_not_leak_json_into_subtitles(cut: str) -> None:
    partial = TURNS.split(cut)[0]
    subtitles = transcript(partial, "srt").decode()
    assert "00:00:00,000 --> 00:00:00,500" in subtitles
    assert "[S00] Hello." in subtitles
    assert "Content" not in subtitles
    assert "[S01]" not in subtitles


def test_filter_bad_and_out_of_range_turns_before_numbering():
    bad = '{"Start":2,"End":3,"Speaker":1,"Content":"Extra"}'
    raw = TURNS.replace("[", "[null," + bad + ",")
    assert transcript(raw, "verbose_json") == transcript(TURNS, "verbose_json")
    unknown = json.loads(transcript(TURNS, "verbose_json", duration=0))
    assert unknown["segments"][-1]["end"] == 1.2
    assert transcript("malformed", "text") == b""
